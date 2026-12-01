"""Independent Wasserstein calibration followed by the existing ANOR test data."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT = Path(os.environ.get('ANOR_WASSERSTEIN_OUTPUT', str(Path(__file__).resolve().parents[2]/'experiments/02_wasserstein/outputs')))
from bounded_wasserstein_solver import solve_wasserstein_newsvendor
from supplement_exact_solvers import solve_ad
from dual_wasserstein_cdf_solver import build_template, solve_template
from experiment_data import load_or_prepare, expected_cost

SINGLE_GRID = [0., .1, .25, .5, 1., 2., 3., 5., 8., 12., 18., 25.,
               40., 60., 90., 140., 200., 300.]
DUAL_GRID = [0., .5, 2., 5., 12., 25., 60., 140., 300.]
AD_RADII = [.10*np.sqrt(np.log(16/.025)/30),
            .24*np.sqrt(np.log(11/.025)/20)]
CONFIG = {
    "single_source": "retailer only",
    "dual_source": "two Wasserstein balls with endogenous weighted repair",
    "weights": [3., 1.], "kappa": 1.1,
    "radius_bounds": [0., 300.], "single_initial_grid": SINGLE_GRID,
    "dual_cartesian_grid": DUAL_GRID, "dual_sobol_points": 64,
    "sobol_seed": 20261116, "coarse_trials_per_condition": 20,
    "full_validation_top_k": 8, "local_leaders": 2,
    "local_grid_offsets": [-1, 0, 1], "local_steps": [5., 1., .2, .05],
    "confirmation_top_k": 5,
    "selection": "equal alpha-by-distribution mean regret; independent confirmation selects among five validation finalists",
    "score_tie_tolerance": 1e-10,
    "test": "existing 1800 cost_ratio instances, alpha=0.4/0.5/0.6",
    "support": "all models use max(200, max(platform), max(retailer)) per instance",
    "cost": "normal conditional on D>=0; lognormal and uniform unchanged; no upper truncation",
    "ad": {"radius_multipliers": [.10, .24], "radii": AD_RADII,
           "weights": [3., 1.], "kappa": 1.1,
           "solver": "verified exact node LP; minimize order among objective-tolerance optimal solutions"},
    "tie_break": "minimize y with robust objective <= optimum + 1e-8 + 1e-10*abs(optimum)",
}
DATA = None
TEMPLATES = {}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def initializer():
    global DATA
    DATA = load_or_prepare()


def candidate_path(stage, model, params):
    key = hashlib.sha256(json.dumps(list(params)).encode()).hexdigest()[:16]
    return ROOT / "calibration" / "candidates" / f"{stage}_{model}_{key}.json"


def stage_cases(stage):
    if stage == "coarse":
        return [(k, c) for k, c in enumerate(DATA["validation"]) if c["trial"] < 20]
    return list(enumerate(DATA[stage]))


def solve(model, case, params, template_key):
    if model == "W-Single":
        result = solve_wasserstein_newsvendor(case["retailer"], case["h"], case["s"],
                                             params[0], case["upper"])
        return {**result, "conflict": False, "budget": 0.}
    if model == "W-Dual":
        if template_key not in TEMPLATES:
            TEMPLATES[template_key] = build_template(case["platform"], case["retailer"],
                case["h"], case["s"], case["upper"], weights=(3., 1.))
        return solve_template(TEMPLATES[template_key], *params, kappa=1.1)
    result = solve_ad(case["platform"], case["retailer"], case["upper"],
                      case["h"], case["s"], *AD_RADII, rho_p=3., rho_r=1., kappa=1.1)
    return {**result, "y": result["q"], "robust_obj": result["robust_cost"],
            "selected_robust_obj": result["selected_robust_cost"],
            "budget": result["gamma"], "conflict": not result["hard_feasible"]}


def calibration_job(task):
    stage, model, params = task
    path = candidate_path(stage, model, params)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    started = time.perf_counter()
    cases = stage_cases(stage)
    values, errors, by_group = [], [], {}
    max_violation = 0.
    for idx, case in cases:
        try:
            result = solve(model, case, params, ("validation" if stage == "coarse" else stage, idx))
            cost = expected_cost(result["y"], case["distribution"], case["h"], case["s"])
            regret = (cost-case["true_obj"])/case["true_obj"]
            values.append([result["y"], cost, regret, result["robust_obj"]])
            by_group.setdefault((case["alpha"], case["distribution"]), []).append(regret)
            max_violation = max(max_violation, result.get("max_constraint_violation", 0.))
        except Exception as exc:
            errors.append({"instance_id": case["instance_id"], "error": repr(exc)})
            values.append([np.nan]*4)
    score = None if errors else float(np.mean([np.mean(v) for v in by_group.values()]))
    result = {"stage": stage, "model": model, "params": list(params), "n": len(cases),
              "score": score, "failures": len(errors), "errors": errors,
              "elapsed_seconds": time.perf_counter()-started,
              "max_constraint_violation": max_violation,
              "group_scores": [{"alpha": a, "distribution": d, "regret": float(np.mean(v))}
                                for (a, d), v in sorted(by_group.items())]}
    np.savez_compressed(path.with_suffix(".npz"), values=np.asarray(values),
                        instance_id=np.asarray([c["instance_id"] for _, c in cases]))
    dump(path, result)
    return result


def batch(pool, tasks, label):
    if not tasks:
        return []
    futures = {pool.submit(calibration_job, t): t for t in tasks}
    results = []
    started = time.perf_counter()
    for future in as_completed(futures):
        result = future.result()
        results.append(result)
        print(f"[{label}] {len(results)}/{len(tasks)} {result['model']} {result['params']} "
              f"score={result['score']} failures={result['failures']} "
              f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
    return results


def ranked(results):
    left = [r for r in results if not r["failures"] and r["score"] is not None]
    ordered = []
    while left:
        best = min(r["score"] for r in left)
        tied = [r for r in left if r["score"] <= best+1e-10]
        winner = min(tied, key=lambda r: tuple(r["params"]))
        ordered.append(winner)
        left.remove(winner)
    return ordered


def initial_candidates(model):
    if model == "W-Single":
        return [(x,) for x in SINGLE_GRID]
    candidates = list(itertools.product(DUAL_GRID, repeat=2))
    points = qmc.Sobol(d=2, scramble=True, seed=20261116).random_base2(6)
    candidates.extend(tuple(np.round(np.expm1(point*np.log1p(300)), 8)) for point in points)
    return sorted(set(candidates))


def calibrate(workers):
    dump(ROOT/"calibration"/"search_configuration.json", CONFIG)
    (ROOT/"calibration"/"candidates").mkdir(parents=True, exist_ok=True)
    frozen = {"configuration": CONFIG, "models": {"AD": CONFIG["ad"]}}
    with ProcessPoolExecutor(max_workers=workers, initializer=initializer) as pool:
        for model in ("W-Single", "W-Dual"):
            candidates = initial_candidates(model)
            coarse = batch(pool, [("coarse", model, p) for p in candidates], model+" coarse")
            seeds = ranked(coarse)[:8]
            if not seeds:
                raise RuntimeError(f"No valid calibration candidates for {model}")
            complete = batch(pool, [("validation", model, tuple(r["params"])) for r in seeds],
                             model+" full validation")
            seen = {tuple(r["params"]) for r in complete}
            for step in CONFIG["local_steps"]:
                leaders = ranked(complete)[:2]
                proposals = set()
                for leader in leaders:
                    p = leader["params"]
                    for offsets in itertools.product((-1, 0, 1), repeat=len(p)):
                        candidate = tuple(round(float(np.clip(v+step*o, 0, 300)), 8)
                                          for v, o in zip(p, offsets))
                        if candidate not in seen:
                            proposals.add(candidate)
                complete += batch(pool, [("validation", model, p) for p in sorted(proposals)],
                                  f"{model} local step {step}")
                seen.update(proposals)
            finalists = ranked(complete)[:5]
            confirmation = batch(pool, [("confirmation", model, tuple(r["params"])) for r in finalists],
                                 model+" independent confirmation")
            winner = ranked(confirmation)[0]
            validation = next(r for r in complete if r["params"] == winner["params"])
            selected = {"eps_r": winner["params"][-1],
                        "validation_mean_regret": validation["score"],
                        "confirmation_mean_regret": winner["score"],
                        "validation_n": validation["n"], "confirmation_n": winner["n"],
                        "full_validation_candidates": len(complete),
                        "coarse_candidates": len(coarse)}
            if model == "W-Dual":
                selected.update(eps_p=winner["params"][0], weights=[3., 1.], kappa=1.1)
            frozen["models"][model] = selected
            dump(ROOT/"calibration"/f"{model}_selection.json", {"selected": selected, "finalists": confirmation})
            print(f"FROZEN {model}: {selected}", flush=True)
    dump(ROOT/"calibration"/"frozen_parameters.json", frozen)


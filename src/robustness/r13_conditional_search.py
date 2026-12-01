"""Prespecified calibration by source environment; calibration data only."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc

import r12_core as core
import r13_distributions as distributions


HERE = Path(__file__).resolve().parent
MODELS = ("AD", "AM", "DRO_S", "WSAA_D")
LOWER = {"AD": [0., 0., 1/3, 1.], "AM": [0., 0.], "DRO_S": [0.], "WSAA_D": [0.]}
UPPER = {"AD": [1/core.R_P, 1/core.R_R_AD, 3., 2.],
         "AM": [1/core.R_R, 3.], "DRO_S": [1/core.R_R], "WSAA_D": [1.]}
ORIGINAL = {"AD": [.08, .32, 3., 1.1], "AM": [.21, .75], "DRO_S": [.2]}
LOCAL_STEPS = {"AD": [[.10, .10, .20, .10], [.04, .04, .08, .04], [.01, .01, .02, .01]],
               "AM": [[.10, .25], [.04, .10], [.01, .025]],
               "DRO_S": [[.10], [.04], [.01]]}
LOCAL_SEED, SCORE_TOL = 20261121, 1e-10
HISTORY_FILES = ("previous_joint_parameters.json", "previous_radius_parameters.json",
                 "previous_diagnostic_parameters.json")
SOURCE_FILES = ("r13_conditional_search.py", "r13_conditional_core.py", "r13_tuned_core.py",
                "r13_distributions.py", "r12_core.py", "supplement_exact_solvers.py",
                "hard_intersection_solver.py")
WORKER_DATA, WORKER_CELLS = {}, {}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def key(params):
    return tuple(round(float(value), 12) for value in params)


def score_value(record):
    return float(record["score"]) if record.get("score") is not None and not record.get("failures") else math.inf


def rank(records, limit=None):
    remaining = [record for record in records if math.isfinite(score_value(record))]
    ordered = []
    while remaining and (limit is None or len(ordered) < limit):
        minimum = min(score_value(record) for record in remaining)
        best = min((record for record in remaining if score_value(record) <= minimum + SCORE_TOL),
                   key=lambda record: key(record["params"]))
        ordered.append(best)
        remaining.remove(best)
    return ordered


def build_candidate_bank(model, anchors):
    bank = {}
    def add(points, tag):
        for point in points:
            bank.setdefault(key(point), set()).add(tag)
    lower, upper = np.asarray(LOWER[model]), np.asarray(UPPER[model])
    if model == "AD":
        add(lower + qmc.Sobol(4, scramble=True, seed=20261111).random_base2(8)*(upper-lower), "global_sobol")
        focus_lower = np.array([0., 0., .75, 1.])
        focus_upper = np.array([.25/core.R_P, .25/core.R_R_AD, 1.25, 1.2])
        add(focus_lower + qmc.Sobol(4, scramble=True, seed=20261113).random_base2(7)
            *(focus_upper-focus_lower), "focused_sobol")
        add(([ep/core.R_P, er/core.R_R_AD, weight, kappa]
             for ep, er, weight, kappa in itertools.product((0., .025, .1), (0., .025, .1),
                                                           (.8, 1., 1.2), (1., 1.05, 1.1))), "structured_grid")
    elif model == "AM":
        add(lower + qmc.Sobol(2, scramble=True, seed=20261114).random_base2(8)*(upper-lower), "global_sobol")
        add(qmc.Sobol(2, scramble=True, seed=20261115).random_base2(6)
            *np.array([.25/core.R_R, 1.]), "focused_sobol")
    elif model == "DRO_S":
        add(([epsilon/core.R_R] for epsilon in np.linspace(0., 1., 129)), "global_grid")
        add(([epsilon/core.R_R] for epsilon in np.linspace(0., .2, 41)), "focused_grid")
    elif model == "WSAA_D":
        add(([weight] for weight in np.linspace(0., 1., 101)), "full_weight_grid")
    if model in ("AD", "AM"):
        add((lower+np.asarray(point)*(upper-lower)
             for point in itertools.product((0., 1.), repeat=len(lower))), "domain_corner")
    for tag, params in anchors.items():
        add([params], tag)
    return [dict(params=list(point), tags=sorted(tags)) for point, tags in sorted(bank.items())]


def prepare(root):
    """Save shared candidate banks and history provenance, without evaluating candidates."""
    root = Path(root)
    groups = read_json(root / "calibration" / "groups.json")
    history = {name: read_json(root / "calibration" / name) for name in HISTORY_FILES}
    joint = history["previous_joint_parameters.json"]["parameters"]["I_reliability"]
    radius = history["previous_radius_parameters.json"]["parameters"]["I_reliability"]
    diagnostic = history["previous_diagnostic_parameters.json"]["parameters"]
    model_anchors = {model: dict(original=ORIGINAL[model], previous_joint=joint[model])
                     for model in ("AD", "AM", "DRO_S")}
    model_anchors["AD"].update(radius_only=radius["AD"][:2]+[3., 1.1],
                               AD_POOLED=diagnostic["rep0"]["I_reliability"])
    model_anchors["AD"].update({f"diagnostic_{rep}": diagnostic[rep]["I_reliability"]
                                for rep in ("rep0", "rep1", "rep2")})
    model_anchors["WSAA_D"] = {"pooled_sample_weight": [.6]}
    anchors = dict(models=model_anchors, source_sha256={name: sha(root / "calibration" / name) for name in HISTORY_FILES})
    for model, entries in model_anchors.items():
        for tag, params in entries.items():
            point = np.asarray(params)
            if point.shape != (len(LOWER[model]),) or np.any(point < np.asarray(LOWER[model])-1e-12) or np.any(point > np.asarray(UPPER[model])+1e-12):
                raise ValueError(f"Historical anchor outside search bounds: {model}/{tag}")
    banks = dict(schema_version=1, shared_across_groups=[group["group_id"] for group in groups],
                 lower=LOWER, upper=UPPER,
                 seeds=dict(AD_global=20261111, AD_focused=20261113, AM_global=20261114, AM_focused=20261115),
                 models={model: build_candidate_bank(model, model_anchors[model]) for model in MODELS})
    for name, value in (("anchor_parameters.json", anchors), ("initial_candidate_banks.json", banks)):
        path = root / "calibration" / name
        if path.exists() and read_json(path) != value:
            raise RuntimeError(f"Predetermined calibration metadata changed: {name}")
        if not path.exists():
            save_json(path, value)
    return groups, anchors, banks


def read_samples(path):
    by_cell = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if len(row["platform"]) != 15 or len(row["retailer"]) != 10:
            raise ValueError("Unexpected sample sizes")
        by_cell.setdefault(row["cell_id"], []).append(row)
    for rows in by_cell.values():
        rows.sort(key=lambda row: (row["trial"], row.get("instance_id", "")))
    return by_cell


def group_samples(group, by_cell, subset):
    size = group[f"{subset}_per_cell"]
    if not 0 < group["coarse_per_cell"] <= group["full_per_cell"]:
        raise ValueError("Invalid coarse/full calibration sizes")
    if any(len(by_cell[cell_id]) != group["full_per_cell"] for cell_id in group["cell_ids"]):
        raise ValueError(f"Unexpected full calibration count: {group['group_id']}")
    return [row for cell_id in sorted(group["cell_ids"]) for row in by_cell[cell_id][:size]]


def initialize_worker(root):
    global WORKER_DATA, WORKER_CELLS
    WORKER_DATA = read_samples(Path(root) / "data" / "calibration_instances.jsonl")
    WORKER_CELLS = {cell["cell_id"]: cell for cell in distributions.design_cells()}


def score_candidate(group, model, params, subset, stage):
    from r13_conditional_core import solve_one
    started = time.perf_counter()
    alpha = float(group["alpha"])
    h, s = 4*(1-alpha), 4*alpha
    samples = group_samples(group, WORKER_DATA, subset)
    errors, retries, messages, cells = [], [], [], []
    for cell_id in sorted(group["cell_ids"]):
        target = WORKER_CELLS[cell_id]["target"]
        oracle_q = float(target.ppf(alpha))
        oracle_cost = float(target.cost(oracle_q, h, s))
        rows = [row for row in samples if row["cell_id"] == cell_id]
        quantities, failed = [], 0
        for instance in rows:
            tag = dict(cell_id=cell_id, trial=instance["trial"], instance_id=instance["instance_id"])
            try:
                result = solve_one(model, instance["platform"], instance["retailer"], alpha, list(params))
                if result.get("status") != "optimal" or not math.isfinite(float(result["q"])):
                    raise RuntimeError(str(result))
                quantities.append(float(result["q"]))
                if result.get("numerical_retry_count", 0):
                    retries.append(dict(tag, retry_count=result["numerical_retry_count"],
                                        log=result.get("numerical_retry_log", []),
                                        final_options=result.get("solver_options", {})))
                for name in ("numerical_messages", "solver_message", "message"):
                    if result.get(name):
                        messages.append(dict(tag, field=name, value=result[name]))
            except Exception as error:
                failed += 1
                errors.append(dict(tag, error=f"{type(error).__name__}: {error}"))
        costs = np.asarray(target.cost(np.asarray(quantities), h, s))
        regrets = (costs-oracle_cost)/oracle_cost
        if np.any(~np.isfinite(costs)) or np.any(regrets < -1e-8):
            raise RuntimeError("Calibration evaluation disagrees with the true optimum")
        cells.append(dict(cell_id=cell_id, n=len(rows), failures=failed, oracle_q=oracle_q,
                          oracle_cost=oracle_cost, cost_sum=float(costs.sum()), regret_sum=float(regrets.sum()),
                          mean_cost=float(costs.mean()) if not failed else None,
                          mean_regret=float(regrets.mean()) if not failed else None))
    return dict(group_id=group["group_id"], model=model, params=list(params), subset=subset,
                n=len(samples), score=sum(c["regret_sum"] for c in cells)/len(samples) if not errors else None,
                failures=len(errors), errors=errors, numerical_retries=retries, numerical_messages=messages,
                cells=cells, first_requested_stage=stage, elapsed_seconds=time.perf_counter()-started,
                completed_at_utc=now())


class Store:
    def __init__(self, root, group, model):
        self.group, self.model = group, model
        self.folder = Path(root) / "calibration" / group["group_id"] / model
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = {}
        for path in self.folder.glob("candidate_*.json"):
            record = read_json(path)
            if record["group_id"] != group["group_id"] or record["model"] != model:
                raise RuntimeError("Candidate checkpoint has the wrong group/model")
            self.records[(record["subset"], key(record["params"]))] = record

    def put(self, record):
        identity = (record["subset"], key(record["params"]))
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        save_json(self.folder / f"candidate_{digest}.json", record)
        self.records[identity] = record

    def export(self):
        columns = ["group_id", "model", "subset", "params", "n", "score", "failures",
                   "retry_instances", "elapsed_seconds", "first_requested_stage"]
        errors = []
        with (self.folder / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for identity, record in sorted(self.records.items()):
                row = {name: record.get(name) for name in columns}
                row["params"] = json.dumps(record["params"])
                row["retry_instances"] = len(record["numerical_retries"])
                writer.writerow(row)
                errors.extend(dict(group_id=self.group["group_id"], model=self.model,
                                   subset=identity[0], params=list(identity[1]), **error)
                              for error in record["errors"])
        save_json(self.folder / "failures.json", errors)


def evaluate_parallel(pool, stores, requests, subset, stage):
    futures = {}
    for identity, points in requests.items():
        store = stores[identity]
        for params in sorted(set(key(point) for point in points)):
            if (subset, params) not in store.records:
                future = pool.submit(score_candidate, store.group, store.model, params, subset, stage)
                futures[future] = identity
    for done, future in enumerate(as_completed(futures), 1):
        stores[futures[future]].put(future.result())
        if done == 1 or done % 50 == 0 or done == len(futures):
            print(f"CONDITIONAL {stage}: {done}/{len(futures)} new candidates", flush=True)
    return {identity: [stores[identity].records[(subset, params)]
                      for params in sorted(set(key(point) for point in points))]
            for identity, points in requests.items()}


def local_candidates(model, center, start_index, round_index):
    steps = np.asarray(LOCAL_STEPS[model][round_index])
    seed = LOCAL_SEED+100*start_index+round_index
    perturbations = (2*qmc.Sobol(len(steps), scramble=True, seed=seed).random_base2(5)-1)*steps
    axes = np.r_[np.diag(steps), -np.diag(steps)]
    return sorted(set(key(np.clip(np.asarray(center)+direction, LOWER[model], UPPER[model]))
                      for direction in np.r_[perturbations, axes]))


def search(root: Path, workers: int = 8):
    root = Path(root)
    groups, anchors, banks = prepare(root)
    data = read_samples(root / "data" / "calibration_instances.jsonl")
    for group in groups:
        group_samples(group, data, "full")
    fingerprint = dict(schema_version=1,
                       calibration_data_sha256=sha(root / "data" / "calibration_instances.jsonl"),
                       groups_sha256=sha(root / "calibration" / "groups.json"),
                       history_sha256=anchors["source_sha256"],
                       anchor_parameters_sha256=sha(root / "calibration" / "anchor_parameters.json"),
                       initial_banks_sha256=sha(root / "calibration" / "initial_candidate_banks.json"),
                       source_hashes={name: sha(HERE/name) for name in SOURCE_FILES},
                       algorithm=dict(lower=LOWER, upper=UPPER, reevaluate=16, local_starts=3,
                                      local_steps=LOCAL_STEPS, local_sobol=32, local_axes="2*parameter_dimension",
                                      local_seed_rule="20261121+100*zero_based_start+zero_based_round; shared across groups",
                                      local_full_top=2, score_tolerance=SCORE_TOL,
                                      forced_full="all historical anchors; WSAA_D entire 101-point grid"))
    manifest = root / "calibration" / "search_manifest.json"
    if manifest.exists() and read_json(manifest) != fingerprint:
        raise RuntimeError("Search code, groups, or data changed; preserve old checkpoints before restarting")
    if not manifest.exists():
        if any((root / "calibration").glob("*/*/candidate_*.json")):
            raise RuntimeError("Candidate checkpoints lack their provenance manifest")
        save_json(manifest, fingerprint)
    frozen_path = root / "calibration" / "selected_parameters.json"
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        if frozen["search_manifest_sha256"] != sha(manifest):
            raise RuntimeError("Frozen parameter fingerprint differs from the current search")
        return frozen["parameters"]
    started = time.perf_counter()
    stores = {(group["group_id"], model): Store(root, group, model) for group in groups for model in MODELS}
    search_ids = [identity for identity in stores if identity[1] != "WSAA_D"]
    traces = {identity: [] for identity in stores}
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=(root,)) as pool:
        requests = {identity: [entry["params"] for entry in banks["models"][identity[1]]] for identity in search_ids}
        coarse = evaluate_parallel(pool, stores, requests, "coarse", "initial_coarse")
        leaders = {identity: rank(records, 16) for identity, records in coarse.items()}
        if any(not records for records in leaders.values()):
            raise RuntimeError("A group/model has no successful coarse candidate")
        requests = {identity: [record["params"] for record in leaders[identity]]+
                    list(anchors["models"][identity[1]].values()) for identity in search_ids}
        requests.update({identity: [entry["params"] for entry in banks["models"]["WSAA_D"]]
                         for identity in stores if identity[1] == "WSAA_D"})
        full = evaluate_parallel(pool, stores, requests, "full", "initial_top16_anchors_and_weight_grid")
        starts = {identity: rank(full[identity], 3) for identity in search_ids}
        if any(len(records) < 3 for records in starts.values()):
            raise RuntimeError("A group/model has fewer than three successful full candidates")
        for round_index in range(3):
            neighbourhoods = {(identity, index): local_candidates(identity[1], record["params"], index, round_index)
                              for identity, records in starts.items() for index, record in enumerate(records)}
            requests = {identity: [point for index in range(3) for point in neighbourhoods[(identity, index)]]
                        for identity in search_ids}
            evaluate_parallel(pool, stores, requests, "coarse", f"local_round{round_index+1}_coarse")
            chosen = {(identity, index): rank([stores[identity].records[("coarse", point)] for point in points], 2)
                      for (identity, index), points in neighbourhoods.items()}
            requests = {identity: [record["params"] for index in range(3) for record in chosen[(identity, index)]]
                        for identity in search_ids}
            evaluate_parallel(pool, stores, requests, "full", f"local_round{round_index+1}_top2")
            for identity, current in starts.items():
                store = stores[identity]
                for index, old in enumerate(current):
                    competitors = [old]+[store.records[("full", key(record["params"]))]
                                        for record in chosen[(identity, index)]]
                    best = rank(competitors, 1)[0]
                    if score_value(best) > score_value(old)+SCORE_TOL:
                        raise AssertionError("Local full-set score increased")
                    traces[identity].append(dict(round=round_index+1, start_index=index+1,
                                                 seed=LOCAL_SEED+100*index+round_index,
                                                 center_params=old["params"], center_score=old["score"],
                                                 coarse_candidate_count=len(neighbourhoods[(identity, index)]),
                                                 promoted_params=[record["params"] for record in chosen[(identity, index)]],
                                                 selected_params=best["params"], selected_score=best["score"]))
                    current[index] = best
                save_json(store.folder / "search_trace.json", traces[identity])
                print(f"CONDITIONAL round {round_index+1} {identity[0]}/{identity[1]}: "
                      f"best full score={min(score_value(record) for record in current):.9f}", flush=True)
    records, parameters = [], {group["group_id"]: {} for group in groups}
    for (group_id, model), store in stores.items():
        store.export()
        save_json(store.folder / "search_trace.json", traces[(group_id, model)])
        selected = rank([record for (subset, _), record in store.records.items() if subset == "full"], 1)[0]
        baselines = {tag: store.records[("full", key(params))] for tag, params in anchors["models"][model].items()}
        if any(score_value(selected) > score_value(baseline)+SCORE_TOL for baseline in baselines.values()):
            raise AssertionError("Selected score is worse than a historical anchor")
        pooled_saa = stores[(group_id, "WSAA_D")].records[("full", (.6,))]
        record = dict(group_id=group_id, model=model, params=selected["params"], score=selected["score"], n=selected["n"],
                      baseline_params=anchors["models"][model],
                      baseline_scores={tag: item["score"] for tag, item in baselines.items()},
                      baseline_failures={tag: item["failures"] for tag, item in baselines.items()},
                      previous_score=baselines.get("previous_joint", {}).get("score"),
                      original_score=baselines.get("original", {}).get("score"),
                      pooled_score=baselines.get("AD_POOLED", {}).get("score"),
                      saa_score=pooled_saa["score"],
                      coarse_candidates=sum(subset == "coarse" for subset, _ in store.records),
                      full_candidates=sum(subset == "full" for subset, _ in store.records),
                      failed_candidates=sum(bool(item["failures"]) for item in store.records.values()))
        records.append(record)
        parameters[group_id][model] = selected["params"]
        save_json(store.folder / "selected.json", record)
    frozen = dict(schema_version=1, frozen_at_utc=now(), parameters=parameters, records=records,
                  objective="mean population regret within each full source-environment calibration group",
                  selection_rule="minimum successful complete-calibration score with 1e-10 lexicographic tie rule; not a global-optimum claim",
                  calibration_data_sha256=fingerprint["calibration_data_sha256"],
                  groups_sha256=fingerprint["groups_sha256"], source_hashes=fingerprint["source_hashes"],
                  history_sha256=fingerprint["history_sha256"], search_manifest_sha256=sha(manifest),
                  elapsed_seconds=time.perf_counter()-started)
    save_json(frozen_path, frozen)
    return parameters



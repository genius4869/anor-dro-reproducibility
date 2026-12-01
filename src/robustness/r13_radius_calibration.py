"""Independent, pooled radius calibration for Reviewer 1.3.

Only saved calibration samples are read here. Each group/model search has its
own candidate checkpoints; no formal evaluation data or results are consulted.
"""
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
MODELS = ("AD", "AM", "DRO_S")
BOUNDS = {"AD": [1 / core.R_P, 1 / core.R_R_AD],
          "AM": [1 / core.R_R, 3.0], "DRO_S": [1 / core.R_R]}
STARTS = {"AD": [.08, .32], "AM": [.21, .75], "DRO_S": [.20]}
SEEDS = {"AD": 20261111, "AM": 20261112, "DRO_S": 20261113}
SCORE_TOL = 1e-10
SOURCE_FILES = ("r13_radius_calibration.py", "r13_tuned_core.py", "r13_distributions.py",
                "r12_core.py", "supplement_exact_solvers.py", "hard_intersection_solver.py")
WORKER_ROWS = {}
WORKER_CELLS = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def vector_key(params):
    return tuple(round(float(x), 12) for x in params)


def score_value(record):
    if record.get("score") is None or record.get("failures"):
        return math.inf
    return float(record["score"])


def rank(records, limit=None):
    remaining = [row for row in records if math.isfinite(score_value(row))]
    ordered = []
    while remaining and (limit is None or len(ordered) < limit):
        minimum = min(score_value(row) for row in remaining)
        tied = [row for row in remaining if score_value(row) <= minimum + SCORE_TOL]
        best = min(tied, key=lambda row: vector_key(row["params"]))
        ordered.append(best)
        remaining.remove(best)
    return ordered


def initial_candidates(model):
    bounds = np.asarray(BOUNDS[model])
    sobol = qmc.Sobol(len(bounds), scramble=True, seed=SEEDS[model]).random_base2(7) * bounds
    corners = [np.asarray(point) * bounds
               for point in itertools.product((0., 1.), repeat=len(bounds))]
    return sorted(set(vector_key(point) for point in [*sobol, *corners, STARTS[model]]))


def read_calibration(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    by_cell = {}
    for row in records:
        if len(row["platform"]) != 15 or len(row["retailer"]) != 10:
            raise ValueError("Calibration sample sizes differ from 15/10")
        by_cell.setdefault(row["cell_id"], []).append(row)
    for rows in by_cell.values():
        rows.sort(key=lambda row: (row["trial"], row.get("instance_id", "")))
    return by_cell


def group_samples(group, by_cell):
    cell_ids = sorted(group["cell_ids"])
    full_per_cell = group["full_per_cell"]
    coarse_per_cell = group["coarse_per_cell"]
    if (not cell_ids or len(cell_ids) != len(set(cell_ids))
            or not isinstance(full_per_cell, int) or not isinstance(coarse_per_cell, int)
            or not 0 < coarse_per_cell <= full_per_cell):
        raise ValueError(f"Invalid calibration strata: {group['group_id']}")
    if any(len(by_cell[cell_id]) != full_per_cell for cell_id in cell_ids):
        raise ValueError(f"Expected {full_per_cell} samples per cell: {group['group_id']}")
    full = [row for cell_id in cell_ids for row in by_cell[cell_id]]
    coarse = [row for cell_id in cell_ids for row in by_cell[cell_id][:coarse_per_cell]]
    return {"full": full, "coarse": coarse}


def initialize_worker(data_path):
    global WORKER_ROWS, WORKER_CELLS
    WORKER_ROWS = read_calibration(data_path)
    WORKER_CELLS = {cell["cell_id"]: cell for cell in distributions.design_cells()}


def score_candidate(group, model, params, subset, samples):
    from r13_tuned_core import solve_one

    started = time.perf_counter()
    alpha = float(group["alpha"])
    h, s = 4 * (1 - alpha), 4 * alpha
    errors, retries, numerical_messages, cell_records = [], [], [], []
    for cell_id in sorted(group["cell_ids"]):
        target = WORKER_CELLS[cell_id]["target"]
        oracle_q = float(target.ppf(alpha))
        oracle_cost = float(target.cost(oracle_q, h, s))
        rows = [row for row in samples if row["cell_id"] == cell_id]
        quantities, failed = [], 0
        for instance in rows:
            tag = {key: instance[key] for key in ("cell_id", "trial")}
            if "instance_id" in instance:
                tag["instance_id"] = instance["instance_id"]
            try:
                result = solve_one(model, instance["platform"], instance["retailer"], alpha,
                                   list(params))
                if result.get("status") != "optimal" or not math.isfinite(float(result["q"])):
                    raise RuntimeError(str(result))
                quantities.append(float(result["q"]))
                if result.get("numerical_retry_count", 0):
                    retries.append(dict(tag, retry_count=result["numerical_retry_count"],
                                        log=result.get("numerical_retry_log", []),
                                        final_options=result.get("solver_options", {})))
                for name in ("numerical_messages", "solver_message", "message"):
                    if result.get(name):
                        numerical_messages.append(dict(tag, field=name, value=result[name]))
            except Exception as error:
                failed += 1
                errors.append(dict(tag, error=f"{type(error).__name__}: {error}"))
        costs = np.asarray(target.cost(np.asarray(quantities), h, s))
        regrets = (costs - oracle_cost) / oracle_cost
        if np.any(~np.isfinite(costs)) or np.any(regrets < -1e-8):
            raise RuntimeError(f"Calibration evaluation disagrees with true optimum: {group['group_id']}")
        cell_records.append(dict(cell_id=cell_id, n=len(rows), failures=failed,
                                 oracle_q=oracle_q, oracle_cost=oracle_cost,
                                 cost_sum=float(costs.sum()), regret_sum=float(regrets.sum()),
                                 mean_cost=float(costs.mean()) if not failed else None,
                                 mean_regret=float(regrets.mean()) if not failed else None))
    score = (sum(row["regret_sum"] for row in cell_records) / len(samples)
             if not errors else None)
    return dict(group_id=group["group_id"], model=model, params=list(params), subset=subset,
                n=len(samples), score=score, failures=len(errors), errors=errors,
                numerical_retries=retries, numerical_messages=numerical_messages,
                cells=cell_records, elapsed_seconds=time.perf_counter()-started,
                completed_at_utc=now())


class CalibrationStore:
    def __init__(self, root, group, model):
        self.group, self.model = group, model
        self.folder = Path(root) / "calibration" / group["group_id"] / model
        self.folder.mkdir(parents=True, exist_ok=True)
        self.samples = group_samples(group, WORKER_ROWS)
        self.records = {}
        for path in self.folder.glob("candidate_*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            self.records[(record["subset"], vector_key(record["params"]))] = record

    def evaluate(self, candidates, subset, stage):
        candidates = sorted(set(vector_key(point) for point in candidates))
        for params in candidates:
            key = (subset, params)
            if key in self.records:
                continue
            record = score_candidate(self.group, self.model, params, subset, self.samples[subset])
            record["first_requested_stage"] = stage
            digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
            save_json(self.folder / f"candidate_{digest}.json", record)
            self.records[key] = record
        return [self.records[(subset, params)] for params in candidates]

    def export(self):
        columns = ["group_id", "model", "subset", "params", "n", "score", "failures",
                   "retry_instances", "elapsed_seconds", "first_requested_stage"]
        failures = []
        with (self.folder / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for key in sorted(self.records):
                record = self.records[key]
                row = {name: record.get(name) for name in columns}
                row["params"] = json.dumps(record["params"])
                row["retry_instances"] = len(record["numerical_retries"])
                writer.writerow(row)
                failures.extend(dict(group_id=self.group["group_id"], model=self.model,
                                     subset=key[0], params=list(key[1]), **error)
                                for error in record["errors"])
        save_json(self.folder / "failures.json", failures)


def calibrate_task(root, group, model):
    started = time.perf_counter()
    store = CalibrationStore(root, group, model)
    selected_path = store.folder / "selected.json"
    if selected_path.exists():
        return json.loads(selected_path.read_text(encoding="utf-8"))
    coarse = store.evaluate(initial_candidates(model), "coarse", "coarse")
    leaders = rank(coarse, 10)
    if not leaders:
        store.export()
        raise RuntimeError(f"No feasible coarse candidate: {group['group_id']}/{model}")
    full = store.evaluate([row["params"] for row in leaders], "full", "reevaluate_top10")
    original = store.evaluate([STARTS[model]], "full", "original_parameters_full")[0]
    starts = rank(full, 3)
    if not starts:
        store.export()
        raise RuntimeError(f"No feasible full candidate: {group['group_id']}/{model}")
    bounds = np.asarray(BOUNDS[model])
    traces = []
    for start_index, initial in enumerate(starts):
        current = initial
        for scale_index in range(2):
            steps = np.full(len(bounds), [.05, .01][scale_index])
            if model == "AM":
                steps[1] = [.25, .05][scale_index]
            for sweep in range(2):
                changed = False
                for coordinate, step in enumerate(steps):
                    center = np.asarray(current["params"])
                    neighbours = [center.tolist()]
                    for direction in (-2, -1, 1, 2):
                        point = center.copy()
                        point[coordinate] = np.clip(point[coordinate] + direction*step,
                                                    0., bounds[coordinate])
                        neighbours.append(point.tolist())
                    stage = (f"local_start{start_index+1}_scale{scale_index+1}_"
                             f"sweep{sweep+1}_coord{coordinate+1}")
                    best = rank(store.evaluate(neighbours, "full", stage), 1)[0]
                    changed |= vector_key(best["params"]) != vector_key(current["params"])
                    current = best
                    traces.append(dict(stage=stage, params=current["params"], score=current["score"]))
                    save_json(store.folder / "search_trace.json", traces)
                if not changed:
                    break
    store.export()
    selected = rank([row for (subset, _), row in store.records.items() if subset == "full"], 1)[0]
    if score_value(selected) > score_value(original) + SCORE_TOL:
        raise AssertionError("Selected candidate is worse than the original full-set candidate")
    selected = dict(selected, original_params=STARTS[model], original_score=original["score"],
                    original_failures=original["failures"], search_elapsed_seconds=time.perf_counter()-started,
                    candidate_evaluations=len(store.records),
                    coarse_candidates=sum(key[0] == "coarse" for key in store.records),
                    full_candidates=sum(key[0] == "full" for key in store.records))
    save_json(selected_path, selected)
    core._skeleton.cache_clear()
    return selected


def calibrate(root: Path, workers: int = 8):
    root = Path(root)
    data_path = root / "data" / "calibration_instances.jsonl"
    groups_path = root / "calibration" / "groups.json"
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    if len({group["group_id"] for group in groups}) != len(groups):
        raise ValueError("Duplicate calibration group IDs")
    calibration_rows = read_calibration(data_path)
    cells = {cell["cell_id"] for cell in distributions.design_cells()}
    for group in groups:
        group_samples(group, calibration_rows)
        if not set(group["cell_ids"]).issubset(cells):
            raise ValueError(f"Unknown source cell: {group['group_id']}")
    fingerprint = dict(schema_version=1, calibration_data_sha256=sha(data_path),
                       groups_sha256=sha(groups_path),
                       source_hashes={name: sha(HERE / name) for name in SOURCE_FILES},
                       algorithm=dict(sobol_points=128, seeds=SEEDS, bounds=BOUNDS,
                                      original_points=STARTS,
                                      sample_sizes={group["group_id"]:
                                                    dict(cell_count=len(group["cell_ids"]),
                                                         full_per_cell=group["full_per_cell"],
                                                         coarse_per_cell=group["coarse_per_cell"],
                                                         full_n=len(group["cell_ids"])*group["full_per_cell"],
                                                         coarse_n=len(group["cell_ids"])*group["coarse_per_cell"])
                                                    for group in groups},
                                      reevaluate=10, local_starts=3, sweeps_per_scale=2,
                                      radius_steps=[.05, .01], mean_steps=[.25, .05],
                                      score_tolerance=SCORE_TOL))
    manifest = root / "calibration" / "calibration_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != fingerprint:
            raise RuntimeError("Calibration code/data changed; preserve the old checkpoints before restarting.")
    elif any((root / "calibration").glob("*/*/candidate_*.json")):
        raise RuntimeError("Calibration checkpoints exist without their provenance manifest.")
    else:
        save_json(manifest, fingerprint)
    frozen_path = root / "calibration" / "selected_parameters.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen["calibration_data_sha256"] != fingerprint["calibration_data_sha256"]:
            raise RuntimeError("Frozen parameter provenance does not match the calibration data.")
        return frozen["parameters"]
    started = time.perf_counter()
    selected = {}
    failures = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             initargs=(data_path,)) as pool:
        futures = {pool.submit(calibrate_task, root, group, model): (group["group_id"], model)
                   for group in groups for model in MODELS}
        for completed, future in enumerate(as_completed(futures), 1):
            group_id, model = futures[future]
            try:
                record = future.result()
                selected.setdefault(group_id, {})[model] = record
                print(f"CALIBRATION {completed}/{len(futures)} {group_id}/{model}: "
                      f"score={record['score']:.8f}, params={record['params']}, "
                      f"full_candidates={record['full_candidates']}", flush=True)
            except Exception as error:
                failures.append(dict(group_id=group_id, model=model,
                                     error=f"{type(error).__name__}: {error}"))
                save_json(root / "calibration" / "task_failures.json", failures)
                print(f"CALIBRATION FAILED {completed}/{len(futures)} {group_id}/{model}: {error}",
                      flush=True)
    save_json(root / "calibration" / "task_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} calibration task(s) unresolved; parameters were not frozen.")
    parameters = {group["group_id"]: {model: selected[group["group_id"]][model]["params"]
                                     for model in MODELS} for group in groups}
    scores = {group["group_id"]: {model: selected[group["group_id"]][model]["score"]
                                 for model in MODELS} for group in groups}
    frozen = dict(schema_version=1, frozen_at_utc=now(),
                  objective="mean population regret on independent calibration samples within each group",
                  parameters=parameters, scores=scores,
                  original_scores={group["group_id"]:
                                   {model: selected[group["group_id"]][model]["original_score"]
                                    for model in MODELS} for group in groups},
                  group_count=len(groups), selected_count=len(groups)*len(MODELS),
                  calibration_unique_instances=sum(len(rows) for rows in calibration_rows.values()),
                  calibration_data_sha256=fingerprint["calibration_data_sha256"],
                  groups_sha256=fingerprint["groups_sha256"], source_hashes=fingerprint["source_hashes"],
                  algorithm=fingerprint["algorithm"], elapsed_seconds=time.perf_counter()-started)
    save_json(frozen_path, frozen)
    return parameters



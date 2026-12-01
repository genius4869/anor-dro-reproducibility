"""Joint AD radius, weight and budget calibration for Reviewer 1.3.

Only saved calibration samples are read here. Candidate screening uses one
process pool; local starts write separate checkpoints before serial merging.
AM and DRO-S retain their previously frozen parameters and calibration scores.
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
BOUNDS = {"AD": [1 / core.R_P, 1 / core.R_R_AD, 3.0, 2.0],
          "AM": [1 / core.R_R, 3.0], "DRO_S": [1 / core.R_R]}
LOWERS = {"AD": [0.0, 0.0, 1 / 3, 1.0], "AM": [0.0, 0.0], "DRO_S": [0.0]}
STARTS = {"AD": [.08, .32, 3.0, 1.1], "AM": [.21, .75], "DRO_S": [.20]}
LOCAL_STEPS = [[.05, .05, .1, .1], [.01, .01, .02, .02]]
SEEDS = {"AD": 20261111, "AM": 20261112, "DRO_S": 20261113}
SCORE_TOL = 1e-10
SOURCE_FILES = ("r13_calibration.py", "r13_tuned_core.py", "r13_distributions.py",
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


def initial_candidates(model="AD", previous_params=None):
    if model != "AD":
        raise ValueError("Only AD is recalibrated in this experiment")
    lower, upper = np.asarray(LOWERS[model]), np.asarray(BOUNDS[model])
    sobol = (lower + qmc.Sobol(4, scramble=True, seed=SEEDS[model]).random_base2(7)
             * (upper - lower))
    corners = [lower + np.asarray(point) * (upper - lower)
               for point in itertools.product((0., 1.), repeat=4)]
    previous = list(STARTS[model][:2] if previous_params is None else previous_params[:2])
    anchors = [STARTS[model], previous + [3.0, 1.1]]
    for radii in (STARTS[model][:2], previous):
        anchors.extend(list(radii) + [weight, budget]
                       for weight in (1 / 3, 1.0, 3.0) for budget in (1.0, 1.1, 2.0))
    return sorted(set(vector_key(point) for point in [*sobol, *corners, *anchors]))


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
    def __init__(self, root, group, lane=None):
        self.group = group
        self.base_folder = Path(root) / "calibration" / group["group_id"] / "AD"
        self.folder = self.base_folder if lane is None else self.base_folder / lane
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = {}
        # Local workers read the completed shared stages, but only write their lane.
        for folder in dict.fromkeys((self.base_folder, self.folder)):
            for path in folder.glob("candidate_*.json"):
                record = json.loads(path.read_text(encoding="utf-8"))
                self.records[(record["subset"], vector_key(record["params"]))] = record

    def put(self, record):
        key = (record["subset"], vector_key(record["params"]))
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        save_json(self.folder / f"candidate_{digest}.json", record)
        self.records[key] = record

    def evaluate_local(self, candidates, stage):
        candidates = sorted(set(vector_key(point) for point in candidates))
        for params in candidates:
            if ("full", params) not in self.records:
                self.put(score_task(self.group, params, "full", stage))
        return [self.records[("full", params)] for params in candidates]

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
                failures.extend(dict(group_id=self.group["group_id"], model="AD",
                                     subset=key[0], params=list(key[1]), **error)
                                for error in record["errors"])
        save_json(self.folder / "failures.json", failures)


def score_task(group, params, subset, stage):
    samples = group_samples(group, WORKER_ROWS)[subset]
    record = score_candidate(group, "AD", params, subset, samples)
    record["first_requested_stage"] = stage
    return record


def evaluate_parallel(pool, stores, requests, subset, stage):
    """One parent writer per shared checkpoint; workers only return scores."""
    futures = {}
    for group_id, candidates in requests.items():
        store = stores[group_id]
        for params in sorted(set(vector_key(point) for point in candidates)):
            if (subset, params) not in store.records:
                future = pool.submit(score_task, store.group, params, subset, stage)
                futures[future] = group_id
    for completed, future in enumerate(as_completed(futures), 1):
        group_id = futures[future]
        stores[group_id].put(future.result())
        if completed == 1 or completed % 10 == 0 or completed == len(futures):
            print(f"AD JOINT {stage}: {completed}/{len(futures)} new candidates", flush=True)
    return {group_id: [stores[group_id].records[(subset, params)]
                      for params in sorted(set(vector_key(point) for point in candidates))]
            for group_id, candidates in requests.items()}


def local_search_task(root, group, start_index, initial):
    started = time.perf_counter()
    store = CalibrationStore(root, group, f"local_start_{start_index+1}")
    completed_path = store.folder / "local_selected.json"
    if completed_path.exists():
        completed = json.loads(completed_path.read_text(encoding="utf-8"))
        if vector_key(completed["initial_params"]) != vector_key(initial["params"]):
            raise RuntimeError("Local search initial point changed during resume")
        return completed
    current, traces = initial, []
    lower, upper = np.asarray(LOWERS["AD"]), np.asarray(BOUNDS["AD"])
    for scale_index, steps in enumerate(LOCAL_STEPS):
        for sweep in range(2):
            changed = False
            for coordinate, step in enumerate(steps):
                center = np.asarray(current["params"])
                neighbours = [center.tolist()]
                for direction in (-2, -1, 1, 2):
                    point = center.copy()
                    point[coordinate] = np.clip(point[coordinate] + direction*step,
                                                lower[coordinate], upper[coordinate])
                    neighbours.append(point.tolist())
                stage = (f"local_start{start_index+1}_scale{scale_index+1}_"
                         f"sweep{sweep+1}_coord{coordinate+1}")
                best = rank(store.evaluate_local(neighbours, stage), 1)[0]
                changed |= vector_key(best["params"]) != vector_key(current["params"])
                current = best
                traces.append(dict(stage=stage, params=current["params"], score=current["score"]))
                save_json(store.folder / "search_trace.json", traces)
            if not changed:
                break
    store.export()
    completed = dict(group_id=group["group_id"], start_index=start_index+1,
                     initial_params=initial["params"], final_params=current["params"],
                     final_score=current["score"], elapsed_seconds=time.perf_counter()-started)
    save_json(completed_path, completed)
    core._skeleton.cache_clear()
    return completed


def finalize_group(store, previous_params):
    # All local tasks have ended. Merge their unique candidates using one writer.
    traces, duplicate_checks = [], []
    for folder in sorted(store.base_folder.glob("local_start_*")):
        traces.extend(json.loads((folder / "search_trace.json").read_text(encoding="utf-8")))
        for path in sorted(folder.glob("candidate_*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            key = (record["subset"], vector_key(record["params"]))
            if key in store.records:
                existing = store.records[key]
                consistent = ((existing["failures"] == record["failures"])
                              and (existing["score"] is None and record["score"] is None
                                   or existing["score"] is not None and record["score"] is not None
                                   and abs(existing["score"]-record["score"]) <= SCORE_TOL))
                duplicate_checks.append(dict(params=record["params"], consistent=consistent,
                                             retained_score=existing["score"], repeated_score=record["score"]))
                if not consistent:
                    raise RuntimeError("Repeated local candidate gave inconsistent calibration results")
            else:
                store.put(record)
    store.export()
    save_json(store.folder / "search_trace.json", traces)
    save_json(store.folder / "duplicate_candidate_checks.json", duplicate_checks)
    selected = rank([row for (subset, _), row in store.records.items() if subset == "full"], 1)[0]
    original = store.records[("full", vector_key(STARTS["AD"]))]
    previous_point = list(previous_params[:2]) + [3.0, 1.1]
    previous = store.records[("full", vector_key(previous_point))]
    if score_value(selected) > min(score_value(original), score_value(previous)) + SCORE_TOL:
        raise AssertionError("Selected candidate is worse than a fully evaluated baseline")
    selected = dict(selected, original_params=STARTS["AD"], original_score=original["score"],
                    original_failures=original["failures"], previous_params=previous_point,
                    previous_score=previous["score"], previous_failures=previous["failures"],
                    candidate_evaluations=len(store.records),
                    coarse_candidates=sum(key[0] == "coarse" for key in store.records),
                    full_candidates=sum(key[0] == "full" for key in store.records))
    save_json(store.folder / "selected.json", selected)
    return selected


def calibrate(root: Path, workers: int = 8):
    root = Path(root)
    data_path = root / "data" / "calibration_instances.jsonl"
    groups_path = root / "calibration" / "groups.json"
    previous_path = root / "calibration" / "previous_parameters.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    if len({group["group_id"] for group in groups}) != len(groups):
        raise ValueError("Duplicate calibration group IDs")
    calibration_rows = read_calibration(data_path)
    cells = {cell["cell_id"] for cell in distributions.design_cells()}
    for group in groups:
        group_samples(group, calibration_rows)
        if not set(group["cell_ids"]).issubset(cells):
            raise ValueError(f"Unknown source cell: {group['group_id']}")
        for model, size in (("AD", 2), ("AM", 2), ("DRO_S", 1)):
            if len(previous["parameters"][group["group_id"]][model]) != size:
                raise ValueError(f"Unexpected previous parameter dimensions: {group['group_id']}/{model}")
    if (previous["calibration_data_sha256"] != sha(data_path)
            or previous["groups_sha256"] != sha(groups_path)):
        raise RuntimeError("Previous calibration used different groups or samples")
    fingerprint = dict(schema_version=2, calibration_data_sha256=sha(data_path),
                       groups_sha256=sha(groups_path),
                       previous_parameters_sha256=sha(previous_path),
                       source_hashes={name: sha(HERE / name) for name in SOURCE_FILES},
                       algorithm=dict(tuned_models=["AD"], inherited_models=["AM", "DRO_S"],
                                      parameter_order=["lambda_P", "lambda_R", "rho_P_over_rho_R", "kappa"],
                                      sobol_points=128, seed=SEEDS["AD"], lower=LOWERS["AD"], upper=BOUNDS["AD"],
                                      original_point=STARTS["AD"],
                                      anchor_rule="original and previous radii crossed with w=1/3,1,3 and kappa=1,1.1,2",
                                      fixed_rho_r=1.0,
                                      budget_rule="Gamma=kappa*min(w,1)*positive_KS_gap",
                                      sample_sizes={group["group_id"]:
                                                    dict(cell_count=len(group["cell_ids"]),
                                                         full_per_cell=group["full_per_cell"],
                                                         coarse_per_cell=group["coarse_per_cell"],
                                                         full_n=len(group["cell_ids"])*group["full_per_cell"],
                                                         coarse_n=len(group["cell_ids"])*group["coarse_per_cell"])
                                                    for group in groups},
                                      reevaluate=10, local_starts=3, sweeps_per_scale=2,
                                      local_steps=LOCAL_STEPS, coordinates=[0, 1, 2, 3],
                                      neighbour_multipliers=[-2, -1, 1, 2],
                                      score_tolerance=SCORE_TOL))
    manifest = root / "calibration" / "calibration_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != fingerprint:
            raise RuntimeError("Calibration code/data changed; preserve the old checkpoints before restarting.")
    elif any((root / "calibration").rglob("candidate_*.json")):
        raise RuntimeError("Calibration checkpoints exist without their provenance manifest.")
    else:
        save_json(manifest, fingerprint)
    frozen_path = root / "calibration" / "selected_parameters.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if (frozen["calibration_data_sha256"] != fingerprint["calibration_data_sha256"]
                or frozen["inherited_provenance"]["previous_parameters_sha256"] != sha(previous_path)):
            raise RuntimeError("Frozen parameter provenance does not match the calibration data.")
        return frozen["parameters"]
    started = time.perf_counter()
    stores = {group["group_id"]: CalibrationStore(root, group) for group in groups}
    failures = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             initargs=(data_path,)) as pool:
        requests = {group["group_id"]: initial_candidates("AD", previous["parameters"][group["group_id"]]["AD"])
                    for group in groups}
        coarse = evaluate_parallel(pool, stores, requests, "coarse", "coarse")
        leaders = {group_id: rank(records, 10) for group_id, records in coarse.items()}
        if any(not records for records in leaders.values()):
            raise RuntimeError("A calibration group has no successful coarse candidate")
        requests = {group_id: [record["params"] for record in records] +
                    [STARTS["AD"], previous["parameters"][group_id]["AD"] + [3.0, 1.1]]
                    for group_id, records in leaders.items()}
        evaluate_parallel(pool, stores, requests, "full", "reevaluate_top10_and_baselines")
        starts = {group_id: rank([store.records[("full", vector_key(record["params"]))]
                                 for record in leaders[group_id]], 3)
                  for group_id, store in stores.items()}
        if any(not records for records in starts.values()):
            raise RuntimeError("A calibration group has no successful full candidate")
        futures = {pool.submit(local_search_task, root, group, start_index, initial):
                   (group["group_id"], start_index+1)
                   for group in groups for start_index, initial in enumerate(starts[group["group_id"]])}
        for completed, future in enumerate(as_completed(futures), 1):
            group_id, start_index = futures[future]
            try:
                record = future.result()
                print(f"AD JOINT LOCAL {completed}/{len(futures)} {group_id}/start{start_index}: "
                      f"score={record['final_score']:.8f}, params={record['final_params']}", flush=True)
            except Exception as error:
                failures.append(dict(group_id=group_id, model="AD", local_start=start_index,
                                     error=f"{type(error).__name__}: {error}"))
                save_json(root / "calibration" / "task_failures.json", failures)
                print(f"AD JOINT LOCAL FAILED {group_id}/start{start_index}: {error}",
                      flush=True)
    save_json(root / "calibration" / "task_failures.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} calibration task(s) unresolved; parameters were not frozen.")
    selected = {group_id: finalize_group(store, previous["parameters"][group_id]["AD"])
                for group_id, store in stores.items()}
    parameters = {group_id: {model: (selected[group_id]["params"] if model == "AD"
                                    else previous["parameters"][group_id][model])
                            for model in MODELS} for group_id in stores}
    scores = {group_id: {model: (selected[group_id]["score"] if model == "AD"
                                else previous["scores"][group_id][model])
                        for model in MODELS} for group_id in stores}
    frozen = dict(schema_version=2, frozen_at_utc=now(),
                  objective="mean population regret on independent calibration samples within each group",
                  parameters=parameters, scores=scores,
                  original_scores={group_id:
                                   {model: (selected[group_id]["original_score"] if model == "AD"
                                            else previous["original_scores"][group_id][model])
                                    for model in MODELS} for group_id in stores},
                  previous_scores={group_id:
                                   {model: (selected[group_id]["previous_score"] if model == "AD"
                                            else previous["scores"][group_id][model])
                                    for model in MODELS} for group_id in stores},
                  tuned_models=["AD"], inherited_models=["AM", "DRO_S"],
                  inherited_provenance=dict(source="校准/previous_parameters.json",
                                            previous_parameters_sha256=sha(previous_path),
                                            previous_frozen_at_utc=previous["frozen_at_utc"],
                                            previous_source_hashes=previous["source_hashes"]),
                  group_count=len(groups), selected_count=len(groups)*len(MODELS),
                  newly_calibrated_count=len(groups),
                  calibration_unique_instances=sum(len(rows) for rows in calibration_rows.values()),
                  calibration_data_sha256=fingerprint["calibration_data_sha256"],
                  groups_sha256=fingerprint["groups_sha256"], source_hashes=fingerprint["source_hashes"],
                  algorithm=fingerprint["algorithm"], elapsed_seconds=time.perf_counter()-started)
    save_json(frozen_path, frozen)
    return parameters



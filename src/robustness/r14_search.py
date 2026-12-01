"""Calibration by retailer sample size, using calibration observations only."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import qmc

import r14_core as core


HERE = Path(__file__).resolve().parent
MODELS = ("AD", "AM", "DRO_S", "WSAA_D")
ORIGINAL = {"AD": [.08, .32, 3., 1.1], "AM": [.21, .75], "DRO_S": [.2]}
LOCAL_STEPS = {
    "AD": [[.10, .10, .20, .10], [.04, .04, .08, .04], [.01, .01, .02, .01]],
    "AM": [[.10, .25], [.04, .10], [.01, .025]],
    "DRO_S": [[.10], [.04], [.01]],
}
LOCAL_SEED, SCORE_TOL = 20261121, 1e-10
SOURCE_FILES = ("r14_search.py", "r14_core.py", "r12_core.py", "r13_distributions.py",
                "supplement_exact_solvers.py", "hard_intersection_solver.py")
WORKER_DATA, WORKER_CELLS = {}, {}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def key(params):
    return tuple(round(float(value), 12) for value in params)


def bounds(nr, model):
    rp = core.radius_base(15, .025)
    rr_ad, rr = core.radius_base(nr, .025), core.radius_base(nr, .05)
    lower = {"AD": [0., 0., 1/3, 1.], "AM": [0., 0.], "DRO_S": [0.], "WSAA_D": [0.]}
    upper = {"AD": [1/rp, 1/rr_ad, 3., 2.], "AM": [1/rr, 3.],
             "DRO_S": [1/rr], "WSAA_D": [1.]}
    return np.asarray(lower[model]), np.asarray(upper[model])


def anchors(nr, model):
    if model == "WSAA_D":
        return {"pooled_sample_weight": [15/(15+nr)]}
    return {"original": ORIGINAL[model]}


def score_value(record):
    return float(record["score"]) if record.get("score") is not None and not record.get("failures") else math.inf


def rank(records, limit=None):
    remaining = [record for record in records if math.isfinite(score_value(record))]
    ordered = []
    while remaining and (limit is None or len(ordered) < limit):
        minimum = min(score_value(record) for record in remaining)
        best = min((record for record in remaining if score_value(record) <= minimum+SCORE_TOL),
                   key=lambda record: key(record["params"]))
        ordered.append(best)
        remaining.remove(best)
    return ordered


def build_candidate_bank(nr, model):
    """Identical epsilon-domain candidates across sample sizes; then convert to multipliers."""
    bank = {}
    rp = core.radius_base(15, .025)
    rr_ad, rr = core.radius_base(nr, .025), core.radius_base(nr, .05)
    lower, upper = bounds(nr, model)

    def add(points, tag):
        for point in points:
            point = np.asarray(point)
            if point.shape != lower.shape or np.any(point < lower-1e-12) or np.any(point > upper+1e-12):
                raise ValueError(f"Candidate outside bounds: NR{nr}/{model}/{tag}")
            bank.setdefault(key(point), set()).add(tag)

    if model == "AD":
        epsilon_lower, epsilon_upper = np.array([0., 0., 1/3, 1.]), np.array([1., 1., 3., 2.])
        scale = np.array([rp, rr_ad, 1., 1.])
        points = epsilon_lower+qmc.Sobol(4, scramble=True, seed=20261111).random_base2(8)*(epsilon_upper-epsilon_lower)
        add(points/scale, "global_sobol")
        focus_lower, focus_upper = np.array([0., 0., .75, 1.]), np.array([.25, .25, 1.25, 1.2])
        points = focus_lower+qmc.Sobol(4, scramble=True, seed=20261113).random_base2(7)*(focus_upper-focus_lower)
        add(points/scale, "focused_sobol")
        add(([ep/rp, er/rr_ad, weight, kappa]
             for ep, er, weight, kappa in itertools.product((0., .025, .1), (0., .025, .1),
                                                           (.8, 1., 1.2), (1., 1.05, 1.1))), "structured_grid")
    elif model == "AM":
        add(qmc.Sobol(2, scramble=True, seed=20261114).random_base2(8)*np.array([1/rr, 3.]), "global_sobol")
        add(qmc.Sobol(2, scramble=True, seed=20261115).random_base2(6)*np.array([.25/rr, 1.]), "focused_sobol")
    elif model == "DRO_S":
        add(([epsilon/rr] for epsilon in np.linspace(0., 1., 129)), "global_grid")
        add(([epsilon/rr] for epsilon in np.linspace(0., .2, 41)), "focused_grid")
    elif model == "WSAA_D":
        add(([weight] for weight in np.linspace(0., 1., 101)), "full_weight_grid")
    if model in ("AD", "AM"):
        add((lower+np.asarray(point)*(upper-lower)
             for point in itertools.product((0., 1.), repeat=len(lower))), "domain_corner")
    for tag, params in anchors(nr, model).items():
        add([params], tag)
    result = [dict(params=list(point), tags=sorted(tags)) for point, tags in sorted(bank.items())]
    if model == "WSAA_D":
        for entry in result:
            if "pooled_sample_weight" in entry["tags"]:
                entry["params"] = [15/(15+nr)]
    return result


def groups():
    return [dict(group_id=f"NR{nr}", nr=int(nr), alpha=.6, full_n=400, coarse_n=160) for nr in core.SIZES]


def read_samples(root):
    rows = [json.loads(line) for line in (Path(root)/"data"/"calibration_instances.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    cells = {cell["cell_id"]: cell for cell in core.design_cells()}
    by_group = {group["group_id"]: [] for group in groups()}
    by_base, identities = {}, set()
    for row in rows:
        nr = int(row["nr"])
        if nr not in core.SIZES or row["group_id"] != f"NR{nr}" or row["cell_id"] not in cells:
            raise ValueError("Unexpected calibration sample group or cell")
        if len(row["platform"]) != 15 or len(row["retailer"]) != nr:
            raise ValueError("Unexpected calibration sample sizes")
        if not np.isfinite(row["platform"]+row["retailer"]).all():
            raise ValueError("Non-finite calibration observation")
        if row["instance_id"] in identities:
            raise ValueError("Duplicated calibration instance")
        identities.add(row["instance_id"])
        by_group[row["group_id"]].append(row)
        base = by_base.setdefault(row["base_id"], {})
        if nr in base:
            raise ValueError("Duplicated base instance/sample size")
        base[nr] = row
    for group in groups():
        samples = by_group[group["group_id"]]
        for cell_id, cell in cells.items():
            count = 100 if float(cell["theta"]) == 0. else 50
            trials = sorted(int(row["trial"]) for row in samples if row["cell_id"] == cell_id)
            if trials != list(range(count)):
                raise ValueError(f"Incorrect calibration count: {group['group_id']}/{cell_id}")
        samples.sort(key=lambda row: (row["cell_id"], row["trial"]))
        if len(samples) != group["full_n"] or len(group_samples(group, by_group, cells, "coarse")) != group["coarse_n"]:
            raise ValueError("Incorrect full/coarse calibration sizes")
    if len(by_base) != 400 or len(rows) != 400*len(core.SIZES):
        raise ValueError("Unexpected number of nested calibration instances")
    for base in by_base.values():
        if set(base) != set(core.SIZES):
            raise ValueError("Incomplete nested sample-size group")
        largest = base[max(core.SIZES)]
        for nr, row in base.items():
            if (row["cell_id"], row["trial"]) != (largest["cell_id"], largest["trial"]):
                raise ValueError("Nested observations do not share their information instance")
            if row["platform"] != largest["platform"] or row["retailer"] != largest["retailer"][:nr]:
                raise ValueError("Calibration observations are not nested across sample sizes")
    return by_group


def group_samples(group, data, cells, subset):
    samples = data[group["group_id"]]
    if subset == "full":
        return samples
    if subset != "coarse":
        raise ValueError(f"Unknown calibration subset: {subset}")
    return [row for row in samples if row["trial"] < (40 if float(cells[row["cell_id"]]["theta"]) == 0. else 20)]


def prepare(root=core.ROOT):
    root = Path(root)
    read_samples(root)
    banks = dict(schema_version=1, parameterization="epsilon=lambda*sqrt(log((N+1)/delta)/(2*N))",
                 shared_epsilon_domain_candidates=True,
                 seeds=dict(AD_global=20261111, AD_focused=20261113, AM_global=20261114, AM_focused=20261115),
                 groups={group["group_id"]: dict(
                     lower={model: bounds(group["nr"], model)[0].tolist() for model in MODELS},
                     upper={model: bounds(group["nr"], model)[1].tolist() for model in MODELS},
                     anchors={model: anchors(group["nr"], model) for model in MODELS},
                     models={model: build_candidate_bank(group["nr"], model) for model in MODELS}) for group in groups()})
    for name, value in (("groups.json", groups()), ("initial_candidate_banks.json", banks)):
        path = root/"calibration"/name
        if path.exists() and read_json(path) != value:
            raise RuntimeError(f"Prespecified calibration metadata changed: {name}")
        if not path.exists():
            core.save_json(path, value)
    return groups(), banks


def initialize_worker(root):
    global WORKER_DATA, WORKER_CELLS
    WORKER_DATA = read_samples(root)
    WORKER_CELLS = {cell["cell_id"]: cell for cell in core.design_cells()}


def score_candidate(group, model, params, subset, stage):
    started = time.perf_counter()
    if model == "WSAA_D" and key(params) == key([15/(15+group["nr"])]):
        params = [15/(15+group["nr"])]
    alpha = float(group["alpha"])
    h, s = 4*(1-alpha), 4*alpha
    samples = group_samples(group, WORKER_DATA, WORKER_CELLS, subset)
    errors, retries, messages, cells = [], [], [], []
    core.solver._skeleton.cache_clear()
    for cell_id in sorted(WORKER_CELLS):
        target = WORKER_CELLS[cell_id]["target"]
        oracle_q = float(target.ppf(alpha))
        oracle_cost = float(target.cost(oracle_q, h, s))
        rows = [row for row in samples if row["cell_id"] == cell_id]
        quantities, failed = [], 0
        try:
            for instance in rows:
                tag = dict(cell_id=cell_id, trial=instance["trial"], instance_id=instance["instance_id"])
                try:
                    result = core.solve_one(model, instance["platform"], instance["retailer"], alpha, list(params))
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
        finally:
            core.solver._skeleton.cache_clear()
    return dict(group_id=group["group_id"], nr=group["nr"], model=model, params=list(params), subset=subset,
                n=len(samples), score=sum(cell["regret_sum"] for cell in cells)/len(samples) if not errors else None,
                failures=len(errors), errors=errors, numerical_retries=retries, numerical_messages=messages,
                cells=cells, first_requested_stage=stage, elapsed_seconds=time.perf_counter()-started,
                completed_at_utc=core.now())


class Store:
    def __init__(self, root, group, model):
        self.group, self.model = group, model
        self.folder = Path(root)/"calibration"/group["group_id"]/model
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = {}
        for path in self.folder.glob("candidate_*.json"):
            record = read_json(path)
            if record["group_id"] != group["group_id"] or record["model"] != model or record["nr"] != group["nr"]:
                raise RuntimeError("Candidate checkpoint has the wrong sample size/model")
            if record["subset"] not in ("coarse", "full") or record["n"] != group[f"{record['subset']}_n"]:
                raise RuntimeError("Candidate checkpoint has the wrong calibration subset")
            identity = (record["subset"], key(record["params"]))
            if identity in self.records:
                raise RuntimeError("Duplicated candidate checkpoint")
            self.records[identity] = record

    def put(self, record):
        identity = (record["subset"], key(record["params"]))
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        core.save_json(self.folder/f"candidate_{digest}.json", record)
        self.records[identity] = record

    def export(self):
        columns = ["group_id", "nr", "model", "subset", "params", "n", "score", "failures",
                   "retry_instances", "elapsed_seconds", "first_requested_stage"]
        errors = []
        with (self.folder/"candidates.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for identity, record in sorted(self.records.items()):
                row = {name: record.get(name) for name in columns}
                row["params"] = json.dumps(record["params"])
                row["retry_instances"] = len(record["numerical_retries"])
                writer.writerow(row)
                errors.extend(dict(group_id=self.group["group_id"], model=self.model,
                                   subset=identity[0], params=list(identity[1]), **error) for error in record["errors"])
        core.save_json(self.folder/"failures.json", errors)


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
            print(f"R14 {stage}: {done}/{len(futures)} new candidates", flush=True)
    return {identity: [stores[identity].records[(subset, params)]
                      for params in sorted(set(key(point) for point in points))]
            for identity, points in requests.items()}


def local_candidates(nr, model, center, start_index, round_index):
    steps = np.asarray(LOCAL_STEPS[model][round_index])
    seed = LOCAL_SEED+100*start_index+round_index
    perturbations = (2*qmc.Sobol(len(steps), scramble=True, seed=seed).random_base2(5)-1)*steps
    axes = np.r_[np.diag(steps), -np.diag(steps)]
    lower, upper = bounds(nr, model)
    return sorted(set(key(np.clip(np.asarray(center)+direction, lower, upper))
                      for direction in np.r_[perturbations, axes]))


def search(root=core.ROOT, workers=8):
    root = Path(root)
    group_list, banks = prepare(root)
    fingerprint = dict(schema_version=1,
                       calibration_data_sha256=core.sha(root/"data"/"calibration_instances.jsonl"),
                       groups_sha256=core.sha(root/"calibration"/"groups.json"),
                       initial_banks_sha256=core.sha(root/"calibration"/"initial_candidate_banks.json"),
                       source_hashes={name: core.sha(HERE/name) for name in SOURCE_FILES},
                       algorithm=dict(reevaluate=16, local_starts=3, local_steps=LOCAL_STEPS, local_sobol=32,
                                      local_axes="2*parameter_dimension",
                                      local_seed_rule="20261121+100*zero_based_start+zero_based_round; shared across sample sizes",
                                      local_full_top=2, score_tolerance=SCORE_TOL,
                                      forced_full="original parameter anchors; WSAA_D complete 101-point grid plus exact pooled weight"))
    manifest = root/"calibration"/"search_manifest.json"
    if manifest.exists() and read_json(manifest) != fingerprint:
        raise RuntimeError("Search code, candidates or data changed; preserve old checkpoints before restarting")
    if not manifest.exists():
        if any((root/"calibration").glob("*/*/candidate_*.json")):
            raise RuntimeError("Candidate checkpoints lack their provenance manifest")
        core.save_json(manifest, fingerprint)
    frozen_path = root/"calibration"/"selected_parameters.json"
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        if frozen["search_manifest_sha256"] != core.sha(manifest):
            raise RuntimeError("Frozen parameter fingerprint differs from the current search")
        return frozen["parameters"]
    started = time.perf_counter()
    stores = {(group["group_id"], model): Store(root, group, model) for group in group_list for model in MODELS}
    search_ids = [identity for identity in stores if identity[1] != "WSAA_D"]
    traces = {identity: [] for identity in stores}
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=(root,)) as pool:
        requests = {identity: [entry["params"] for entry in banks["groups"][identity[0]]["models"][identity[1]]]
                    for identity in search_ids}
        coarse = evaluate_parallel(pool, stores, requests, "coarse", "initial_coarse")
        leaders = {identity: rank(records, 16) for identity, records in coarse.items()}
        if any(not records for records in leaders.values()):
            raise RuntimeError("A sample size/model has no successful coarse candidate")
        requests = {identity: [record["params"] for record in leaders[identity]]+
                    list(anchors(stores[identity].group["nr"], identity[1]).values()) for identity in search_ids}
        requests.update({identity: [entry["params"] for entry in banks["groups"][identity[0]]["models"]["WSAA_D"]]
                         for identity in stores if identity[1] == "WSAA_D"})
        full = evaluate_parallel(pool, stores, requests, "full", "initial_top16_original_and_weight_grid")
        starts = {identity: rank(full[identity], 3) for identity in search_ids}
        if any(len(records) < 3 for records in starts.values()):
            raise RuntimeError("A sample size/model has fewer than three successful full candidates")
        for round_index in range(3):
            neighbourhoods = {(identity, index): local_candidates(stores[identity].group["nr"], identity[1], record["params"], index, round_index)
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
                    competitors = [old]+[store.records[("full", key(record["params"]))] for record in chosen[(identity, index)]]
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
                core.save_json(store.folder/"search_trace.json", traces[identity])
                print(f"R14 round {round_index+1} {identity[0]}/{identity[1]}: "
                      f"best full score={min(score_value(record) for record in current):.9f}", flush=True)
    records, parameters = [], {group["group_id"]: {} for group in group_list}
    for (group_id, model), store in stores.items():
        store.export()
        core.save_json(store.folder/"search_trace.json", traces[(group_id, model)])
        selected = rank([record for (subset, _), record in store.records.items() if subset == "full"], 1)[0]
        model_anchors = anchors(store.group["nr"], model)
        baselines = {tag: store.records[("full", key(params))] for tag, params in model_anchors.items()}
        if any(score_value(selected) > score_value(baseline)+SCORE_TOL for baseline in baselines.values()):
            raise AssertionError("Selected score is worse than an original anchor")
        pooled_saa = stores[(group_id, "WSAA_D")].records[("full", key([15/(15+store.group["nr"])]))]
        record = dict(group_id=group_id, nr=store.group["nr"], model=model, params=selected["params"],
                      score=selected["score"], n=selected["n"], baseline_params=model_anchors,
                      baseline_scores={tag: item["score"] for tag, item in baselines.items()},
                      baseline_failures={tag: item["failures"] for tag, item in baselines.items()},
                      original_score=baselines.get("original", {}).get("score"), saa_score=pooled_saa["score"],
                      coarse_candidates=sum(subset == "coarse" for subset, _ in store.records),
                      full_candidates=sum(subset == "full" for subset, _ in store.records),
                      failed_candidates=sum(bool(item["failures"]) for item in store.records.values()))
        records.append(record)
        parameters[group_id][model] = selected["params"]
        core.save_json(store.folder/"selected.json", record)
    frozen = dict(schema_version=1, frozen_at_utc=core.now(), parameters=parameters, records=records,
                  objective="mean target-distribution regret within each 400-instance sample-size calibration group; two families and two shift magnitudes equally weighted",
                  selection_rule="minimum successful full-calibration score, 1e-10 lexicographic tie rule; no claim of global optimality",
                  calibration_data_sha256=fingerprint["calibration_data_sha256"],
                  groups_sha256=fingerprint["groups_sha256"], source_hashes=fingerprint["source_hashes"],
                  search_manifest_sha256=core.sha(manifest), elapsed_seconds=time.perf_counter()-started)
    core.save_json(frozen_path, frozen)
    return parameters



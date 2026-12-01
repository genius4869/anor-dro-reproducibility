"""Original deterministic Sobol/coarse/full/local radius calibration."""
from concurrent.futures import as_completed
from pathlib import Path
from datetime import datetime,timezone
import hashlib,itertools,json,math,threading,time
import numpy as np
import pandas as pd
from scipy.stats import qmc
import r12_core as core
SCORE_TOL=1e-10
LOG_LOCK=threading.Lock()
WORKER_DATA={}
def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f'.tmp-{threading.get_ident()}')
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def log(output, message):
    line = f'{now()} {message}'
    with LOG_LOCK:
        print(line, flush=True)
        with (Path(output) / 'calibration.log').open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def initialize_worker(calibration, test):
    global WORKER_DATA
    WORKER_DATA = dict(full=calibration, coarse=core.coarse_subset(calibration) if calibration else [], test=test)


def score_candidate(task):
    model, params, subset = task
    started = time.perf_counter()
    cells, errors, retries = {}, [], []
    for inst in WORKER_DATA[subset]:
        for capacity in core.CAPACITIES:
            key = (inst['scenario'], float(capacity))
            cell = cells.setdefault(key, dict(n=0, failures=0, cost_sum=0., regret_sum=0.))
            cell['n'] += 1
            try:
                result = core.solve_instance(model, inst, capacity, params)
                if result['status'] != 'optimal' or not np.isfinite(result['regret']):
                    raise RuntimeError(str(result))
                cell['cost_sum'] += result['cost']
                cell['regret_sum'] += result['regret']
                if result.get('numerical_retry_count',0):
                    retries.append(dict(instance_id=inst['instance_id'],capacity=capacity,
                                        retry_count=result['numerical_retry_count'],
                                        log=result.get('numerical_retry_log',[]),
                                        final_options=result.get('solver_options',{})))
            except Exception as exc:
                cell['failures'] += 1
                errors.append(dict(instance_id=inst['instance_id'], capacity=capacity,
                                   error=f'{type(exc).__name__}: {exc}'))
    table = [dict(scenario=k[0], capacity=k[1], **v,
                  mean_cost=v['cost_sum']/v['n'] if not v['failures'] else None,
                  mean_regret=v['regret_sum']/v['n'] if not v['failures'] else None)
             for k, v in sorted(cells.items())]
    score = float(np.mean([r['mean_regret'] for r in table])) if not errors else None
    return dict(model=model, params=list(params), subset=subset, score=score,
                failures=len(errors), errors=errors, numerical_retries=retries, cells=table,
                elapsed_seconds=time.perf_counter()-started, completed_at_utc=now())


def vector_key(params):
    return tuple(round(float(x), 12) for x in params)


def score_value(row):
    return float(row['score']) if row.get('score') is not None and not row.get('failures') else float('inf')


def rank(records, limit=None):
    remaining = [r for r in records if math.isfinite(score_value(r))]
    ordered = []
    while remaining and (limit is None or len(ordered) < limit):
        minimum = min(score_value(r) for r in remaining)
        tied = [r for r in remaining if score_value(r) <= minimum + SCORE_TOL]
        best = min(tied, key=lambda r: vector_key(r['params']))
        ordered.append(best)
        remaining.remove(best)
    return ordered


class CalibrationStore:
    def __init__(self, output, model, pool):
        self.output, self.model, self.pool = Path(output), model, pool
        self.folder = self.output / 'calibration' / model
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = {}
        for path in self.folder.glob('candidate_*.json'):
            record = json.loads(path.read_text(encoding='utf-8'))
            self.records[(record['subset'], vector_key(record['params']))] = record

    def evaluate(self, candidates, subset, stage):
        candidates = sorted(set(vector_key(p) for p in candidates))
        tasks = {self.pool.submit(score_candidate, (self.model, p, subset)): p
                 for p in candidates if (subset, p) not in self.records}
        done = 0
        for future in as_completed(tasks):
            params = tasks[future]
            result = future.result()
            result['first_requested_stage'] = stage
            key = (subset, params)
            self.records[key] = result
            digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
            save_json(self.folder / f'candidate_{digest}.json', result)
            done += 1
            if done == 1 or done % 10 == 0 or done == len(tasks):
                log(self.output, f'calibration {self.model} {stage}: {done}/{len(tasks)} new candidates; '
                    f'latest score={result["score"]}, failures={result["failures"]}')
        return [self.records[(subset, p)] for p in candidates]

    def export(self):
        flat, cells, errors = [], [], []
        for (subset, params), record in self.records.items():
            tag = dict(model=self.model, subset=subset, params=json.dumps(list(params)))
            flat.append(tag | {k: record.get(k) for k in ('score', 'failures', 'elapsed_seconds', 'first_requested_stage')})
            cells.extend(tag | c for c in record['cells'])
            errors.extend(tag | e for e in record['errors'])
        pd.DataFrame(flat).to_csv(self.folder/'candidates.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(cells).to_csv(self.folder/'candidate_cells.csv', index=False, encoding='utf-8-sig')
        save_json(self.folder/'failures.json', errors)


def initial_candidates(model):
    bounds = np.array(core.BOUNDS[model], dtype=float)
    seed = {'AD':20261111, 'AM':20261112, 'DRO_S':20261113}[model]
    sobol = qmc.Sobol(len(bounds), scramble=True, seed=seed).random_base2(7)*bounds
    corners = [np.array(p)*bounds for p in itertools.product((0.,1.), repeat=len(bounds))]
    return sorted(set(vector_key(p) for p in [*sobol, *corners, core.STARTS[model]]))


def calibrate_model(output, model, pool):
    store = CalibrationStore(output, model, pool)
    coarse = store.evaluate(initial_candidates(model), 'coarse', 'coarse')
    leaders = rank(coarse, 10)
    if not leaders:
        raise RuntimeError(f'No successful coarse candidate: {model}')
    full = store.evaluate([r['params'] for r in leaders], 'full', 'reevaluate_top10')
    starts = rank(full, 3)
    if not starts:
        raise RuntimeError(f'No successful full candidate: {model}')
    traces = []
    bounds = np.array(core.BOUNDS[model])
    for start_index, initial in enumerate(starts):
        current = initial
        for stage_index in range(2):
            steps = np.full(len(bounds), [.05,.01][stage_index])
            if model == 'AM':
                steps[1::2] = [.25,.05][stage_index]
            for sweep in range(2):
                changed = False
                for coordinate, step in enumerate(steps):
                    center = np.array(current['params'])
                    neighbours = [center.tolist()]
                    for direction in (-2,-1,1,2):
                        proposal = center.copy()
                        proposal[coordinate] = np.clip(proposal[coordinate] + direction*step, 0, bounds[coordinate])
                        neighbours.append(proposal.tolist())
                    stage = f'local_start{start_index+1}_scale{stage_index+1}_sweep{sweep+1}_coord{coordinate+1}'
                    evaluated = store.evaluate(neighbours, 'full', stage)
                    best = rank(evaluated, 1)[0]
                    changed |= vector_key(best['params']) != vector_key(current['params'])
                    current = best
                    traces.append(dict(stage=stage, params=current['params'], score=current['score']))
                log(output, f'calibration {model} local start={start_index+1} scale={stage_index+1} '
                    f'sweep={sweep+1}, score={current["score"]}, params={current["params"]}')
                if not changed:
                    break
    store.export()
    selected = rank([r for (subset,_),r in store.records.items() if subset == 'full'], 1)[0]
    save_json(store.folder/'search_trace.json', traces)
    save_json(store.folder/'selected.json', selected)
    log(output, f'CALIBRATION FINISHED {model}: score={selected["score"]}, params={selected["params"]}')
    return selected


def flatten_solution(instance, capacity, method, result, conflict, error=''):
    row = {k:instance[k] for k in ('instance_id','scenario','direction1','direction2','trial')}
    row.update(capacity=capacity, method=method, status='failed' if error else 'optimal',
               error=error, ad_conflict=conflict)
    if error:
        return row
    row.update(q1=result['q'][0], q2=result['q'][1], cost=result['cost'],
               cost1=result['product_costs'][0], cost2=result['product_costs'][1],
               regret=result['regret'], resource=result['resource'],
               robust_cost=result['robust_cost'], selected_robust_cost=result['selected_robust_cost'],
               elapsed_seconds=result['elapsed_seconds'],
               numerical_retry_count=result.get('numerical_retry_count',0),
               numerical_retry_log=json.dumps(result.get('numerical_retry_log',[]),ensure_ascii=False),
               solver_options=json.dumps(result.get('solver_options',{}),ensure_ascii=False))
    for j, diagnostic in enumerate(result['diagnostics'], 1):
        row[f'conflict{j}'] = diagnostic.get('repair_triggered', False)
        for field in ('repair_budget','eps_p','eps_r','width','gap'):
            row[f'{field}{j}'] = diagnostic.get(field, np.nan)
        for field in ('radius_p_final','radius_r_final','gamma_min','gap_plus','gap_minus'):
            if field in diagnostic:
                row[f'{field}{j}'] = diagnostic[field]
        for field in ('radius_p','radius_r','radius_increment_p','radius_increment_r'):
            if field in diagnostic:
                row[f'{field}{j}'] = diagnostic[field]
    return row


"""Run the manuscript experiment modules in separate Python processes."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent

def check_manifest():
    manifest=ROOT/'MANIFEST.sha256.json'
    if not manifest.exists():
        raise FileNotFoundError('MANIFEST.sha256.json is missing.')
    records=json.loads(manifest.read_text(encoding='utf-8'))
    failures=[]
    for row in records:
        path=ROOT/row['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            failures.append(row['path'])
    if failures:raise RuntimeError('Checksum mismatch: '+', '.join(failures))
    return len(records)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['list','report','verify','smoke','evaluate','calibrate','integrity'])
    parser.add_argument('--experiments',nargs='+',help='Two-digit identifiers, e.g. 01 03 05. Default: all.')
    args=parser.parse_args()
    modules=sorted((ROOT/'experiments').glob('[0-9][0-9]_*'))
    if args.experiments:
        wanted={x.zfill(2) for x in args.experiments}
        found={p.name[:2] for p in modules}
        if wanted-found:parser.error('Unknown experiment(s): '+', '.join(sorted(wanted-found)))
        modules=[p for p in modules if p.name[:2] in wanted]
    if args.stage=='list':
        print('\n'.join(p.name for p in modules));return
    if args.stage=='integrity':
        print(f'PASS: {check_manifest()} immutable package files match SHA-256.');return
    if args.stage=='verify':check_manifest()
    logs=ROOT/'outputs/run_logs';logs.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONHASHSEED']='0'
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:env[name]='1'
    statuses=[]
    for module in modules:
        cmd=[sys.executable,str(module/'run.py'),args.stage]
        # The common main radius search is run once; sensitivity modules reuse it.
        if args.stage=='calibrate' and module.name.startswith('01_'):cmd.append('--dro')
        print(f'[{module.name}] {args.stage}',flush=True);start=time.perf_counter()
        with (logs/f'{module.name}_{args.stage}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record=dict(experiment=module.name,stage=args.stage,exit_code=result.returncode,seconds=time.perf_counter()-start)
        statuses.append(record)
        (logs/f'{args.stage}_status.json').write_text(json.dumps(statuses,indent=2),encoding='utf-8')
        if result.returncode:
            print((logs/f'{module.name}_{args.stage}.log').read_text('utf-8')[-8000:]);raise SystemExit(result.returncode)
        print(f'  passed ({record["seconds"]:.1f}s)',flush=True)
    print(f'Completed {len(statuses)} module(s). Logs: {logs}',flush=True)

if __name__=='__main__':main()

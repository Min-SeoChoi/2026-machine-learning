r"""Rebuild original CSV inputs, fit source-only Ridge, then compare frozen models.

Windows CMD: .venv\Scripts\python.exe run_comparison.py --data-root "%USERPROFILE%\Downloads" --jobs 4
"""
from pathlib import Path
from datetime import datetime
import argparse
import json
import os
import shutil
import subprocess
import sys
from core import check,sha,write_json

ROOT=Path(__file__).resolve().parent
SOURCE_FILES=['protocol.json','reference/source_manifest.csv','reference/source_audit.csv','models/RF_baseline.joblib']
TEST_FILES=['reference/test_manifest.csv','reference/test_audit.csv','reference/expected_reproduction.json']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,action='append',required=True,help='Folder containing original CSV/JSON triplets or original ZIPs; repeat for separate roots')
    parser.add_argument('--out',type=Path,help='New output directory; default runs/<timestamp>')
    parser.add_argument('--jobs',type=int,default=4,help='RF prediction workers')
    args=parser.parse_args();check(args.jobs>=1,'--jobs must be at least 1')
    roots=[p.resolve() for p in args.data_root]
    for root in roots:check(root.is_dir(),'Data directory does not exist: '+str(root))
    out=args.out.resolve() if args.out else ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    check(not out.exists(),'Output already exists; choose a new --out or omit --out.')
    check(sys.version_info>=(3,11),'Python 3.11 or newer is required; Python 3.12 is recommended.')
    contract=json.loads((ROOT/'package_contract.json').read_text(encoding='utf-8'))
    # Only code, normal/single references and the already trained RF are staged.
    for name in [*contract['code_files'],*SOURCE_FILES]:
        check(sha(ROOT/name)==contract['sha256'][name],'Package checksum mismatch: '+name)
    out.mkdir(parents=True)
    for sub in ['data','reference','models','results']:(out/sub).mkdir()
    for name in [*contract['code_files'],*SOURCE_FILES]:shutil.copyfile(ROOT/name,out/name)
    env=os.environ.copy();env['PYTHONUTF8']='1';env['PYTHONUNBUFFERED']='1'
    env.setdefault('OPENBLAS_NUM_THREADS','2');env.setdefault('OMP_NUM_THREADS','2')
    def execute(name,extra=()):
        command=[sys.executable,str(out/name),*map(str,extra)]
        print('\nRUN:',name,flush=True)
        with (out/'run.log').open('a',encoding='utf-8') as log:
            log.write('\nRUN: '+repr(command)+'\n');log.flush()
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env)
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=process.wait()
        if code:raise RuntimeError(f'{name} failed (exit {code}); see {out / "run.log"}')
    root_args=[item for root in roots for item in ('--data-root',str(root))]
    print('1/6 Rebuilding normal/single inputs directly from original CSV/JSON',flush=True)
    execute('test_raw_io.py')
    execute('prepare.py',['--mode','source',*root_args])
    print('\n2/6 Training and selecting Ridge using normal/single data only',flush=True)
    execute('train.py')
    print('\n3/6 Verifying the frozen Ridge runtime',flush=True)
    execute('verify.py')
    check((out/'model_lock.json').exists(),'Ridge is not frozen')
    # Double/held-out payloads cannot be processed before model freezing.
    for name in TEST_FILES:
        check(sha(ROOT/name)==contract['sha256'][name],'Test reference checksum mismatch: '+name)
        shutil.copyfile(ROOT/name,out/name)
    print('\n4/6 Rebuilding held-out source and double test inputs from original CSV/JSON',flush=True)
    execute('prepare.py',['--mode','test',*root_args])
    print('\n5/6 Running both frozen models on identical regenerated endpoints',flush=True)
    execute('compare_frozen.py',['--run',out,'--jobs',args.jobs])
    print('\n6/6 Creating report and Matplotlib figures',flush=True)
    execute('make_comparison_report.py',['--run',out])
    write_json(out/'RUN_COMPLETE.json',{'completed':True,'raw_preprocessing_performed':True,'reused_preprocessed_arrays':False,
        'ridge_retrained':True,'rf_refitted':False,'rf_predictions_recomputed':True,'test_used_for_training_or_selection':False,
        'source_only_split':{'train':504,'validation':112},'test_trials':{'source':112,'double':720},
        'data_roots':[str(p) for p in roots],'package_contract_sha256':sha(ROOT/'package_contract.json'),'report':str(out/'report.html')})
    print('\nDONE\nReport:',out/'report.html','\nTable:',out/'results/comparison_percent.csv',flush=True)

if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,FileNotFoundError) as exc:
        print('\nERROR:',exc,file=sys.stderr);sys.exit(1)

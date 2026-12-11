"""Rebuild every feature, target, label and endpoint from original CSV/JSON."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
from core import INPUT_COLUMNS,check,sha,write_json
from raw_io import RawDatasetReader,preprocess_trial,validate_manifest

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',type=Path,action='append',required=True)
    parser.add_argument('--mode',choices=['source','test'],required=True);args=parser.parse_args();mode=args.mode
    for sub in ('data','results','models','reference'):(ROOT/sub).mkdir(exist_ok=True)
    check(not (ROOT/'data'/f'{mode}.npz').exists(),'Output cache exists; use a new run directory')
    source=pd.read_csv(ROOT/'reference/source_manifest.csv')
    if mode=='source':
        check(not (ROOT/'model_lock.json').exists(),'Source model is already frozen')
        validate_manifest(source);manifest=source[source.split.isin(['train','validation'])]
    else:
        lock=json.loads((ROOT/'model_lock.json').read_text())
        for name,value in lock['files'].items():check(sha(ROOT/name)==value,'Frozen model/code changed: '+name)
        manifest=pd.read_csv(ROOT/'reference/test_manifest.csv');validate_manifest(source,manifest)
    rows=manifest.to_dict('records');expected_audit=pd.read_csv(ROOT/'reference'/f'{mode}_audit.csv').set_index('run_id')
    reader=RawDatasetReader(args.data_root,rows,mode)
    start=time.time();all_rows=[];origins=[];arrays=[[],[],[]];rf_features=[];audits=[];locations=[]
    try:
        errors=reader.preflight(rows)
        pd.DataFrame(errors,columns=['run_id','error','expected_name','found']).to_csv(ROOT/'results'/f'{mode}_inventory_errors.csv',index=False,encoding='utf-8-sig')
        write_json(ROOT/'results'/f'{mode}_inventory.json',{'trials_requested':len(rows),'errors':len(errors),'warnings':reader.warnings,'data_roots':[str(p.resolve()) for p in args.data_root]})
        check(not errors,f'Missing/ambiguous original files ({len(errors)} trials). See results/{mode}_inventory_errors.csv')
        for n,row in enumerate(rows,1):
            try:
                raw,location=reader.read(row)
                md,origin,built,rf,history,audit=preprocess_trial(raw,row,expected_audit.loc[row['run_id']])
            except Exception as exc:
                write_json(ROOT/'results'/f'{mode}_raw_error.json',{'run_id':row['run_id'],'error':str(exc)})
                raise ValueError('Raw trial failed: '+row['run_id']+'; '+str(exc)) from exc
            all_rows.extend(md);origins.extend(origin);rf_features.append(rf);audits.append(audit)
            locations.append({'run_id':row['run_id'],'metadata_location':location})
            for dest,array in zip(arrays,built):dest.append(array)
            if mode=='source' and row['split']=='validation' and not (ROOT/'data/runtime_example.csv.gz').exists():
                history.to_csv(ROOT/'data/runtime_example.csv.gz',index=False,float_format='%.17g')
                write_json(ROOT/'data/runtime_example_identity.json',{'run_id':row['run_id'],'split':'validation','flight_sha256':audit['flight_sha256']})
                # This same raw validation flight also checks the RF runtime path.
                np.savez_compressed(ROOT/'data/rf_runtime_example.npz',endpoints=np.array([r['window_last_ns'] for r in md],dtype=np.int64),features=rf)
            if n%40==0 or n==len(rows):print(f'Raw {mode}: {n}/{len(rows)} trials; {len(all_rows)} windows; {time.time()-start:.1f}s',flush=True)
    finally:reader.close()
    md=pd.DataFrame(all_rows);check(not md.duplicated(['run_id','window_last_ns']).any(),'Duplicate rebuilt windows')
    if mode=='source':check(md[[f'y{i}' for i in range(1,7)]].sum(axis=1).max()==1,'Double label in source')
    md.to_csv(ROOT/'data'/f'{mode}_metadata.csv.gz',index=False,float_format='%.17g')
    np.savez_compressed(ROOT/'data'/f'{mode}.npz',**{name:np.concatenate(chunks) for name,chunks in zip(['common','motors','response'],arrays)})
    np.savez_compressed(ROOT/'data'/f'rf_{mode}_features.npz',base=np.concatenate(rf_features))
    pd.DataFrame(origins).to_csv(ROOT/'data'/f'{mode}_window_origins.csv.gz',index=False)
    pd.DataFrame(audits).to_csv(ROOT/'results'/f'{mode}_raw_audit.csv',index=False)
    pd.DataFrame(locations).to_csv(ROOT/'results'/f'{mode}_raw_locations.csv',index=False)
    required=[f'data/{mode}.npz',f'data/{mode}_metadata.csv.gz',f'data/rf_{mode}_features.npz',
              f'data/{mode}_window_origins.csv.gz',f'reference/{mode}_manifest.csv',f'reference/{mode}_audit.csv',f'results/{mode}_raw_audit.csv']
    if mode=='source':required+=['data/runtime_example.csv.gz','data/runtime_example_identity.json','data/rf_runtime_example.npz']
    write_json(ROOT/f'{mode}_data_lock.json',{'mode':mode,'trials':len(rows),'windows':len(md),'raw_hashes_verified':True,
        'origin':'fresh original CSV/JSON in this run','reused_preprocessed_arrays':False,'endpoints_and_labels_rebuilt_from_raw':True,
        'physical_parameter_files_used':False,'files':{name:sha(ROOT/name) for name in required}})
    print('Saved freshly rebuilt '+mode+' inputs.',flush=True)

if __name__=='__main__':main()

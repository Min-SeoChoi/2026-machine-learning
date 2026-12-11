"""Compute fresh predictions from the saved RF and source-selected Ridge."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from core import WINDOWS,YCOLS,PCOLS,infer,check,sha,write_json
from rf_runtime import predict_features,predict_recent,window_features

ROOT=Path(__file__).resolve().parent
OPPOSITE={'motors_1_2','motors_3_4','motors_5_6'}
RF_SHA='aa36398ea6b265502746a98a37a03a3bedd32d89d35741904f742f3e2f8a1c01'

def array_sha(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def reproduction_checks(run,flags,rf_x):
    """Hashes are reporting references only, read after both models predict."""
    reference=json.loads((run/'reference/expected_reproduction.json').read_text())
    checks={}
    for stage in ('source','test'):
        data=np.load(run/'data'/f'{stage}.npz');md=pd.read_csv(run/'data'/f'{stage}_metadata.csv.gz')
        expected=reference['arrays'][stage]
        checks[stage]={name:array_sha(data[name])==expected[name]['sha256'] for name in data.files}
        checks[stage]['endpoints']=array_sha(md.window_last_ns.to_numpy(np.int64))==expected['window_last_ns_sha256']
        checks[stage]['labels']=array_sha(md[YCOLS].to_numpy(np.int8))==expected['labels_sha256']
    checks['rf_features']=array_sha(rf_x)==reference['rf_test_features_sha256']
    checks['prediction_flags']={name:array_sha(ff.astype(np.int8))==reference['prediction_flags'][name] for name,ff in flags.items()}
    return checks

def metrics(name,scope,md,flags):
    y=md[YCOLS].to_numpy(np.int8);exact=(flags==y).all(axis=1);healthy=~y.any(axis=1)
    return {'model':name,'scope':scope,'trials':int(md.run_id.nunique()),'windows':len(md),
            'exact_correct_windows':int(exact.sum()),'exact_set_accuracy':float(exact.mean()),
            'motor_macro_f1':float(f1_score(y,flags,average='macro',zero_division=0)),
            'normal_windows':int(healthy.sum()),'false_positive_windows':int(flags[healthy].any(axis=1).sum()),
            'normal_any_fault_fpr':float(flags[healthy].any(axis=1).mean()) if healthy.any() else None}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args();run=args.run.resolve();result=run/'results'
    check(not (result/'comparison.csv').exists(),'Comparison already exists; choose a new run')
    lock=json.loads((run/'model_lock.json').read_text());dl=json.loads((run/'test_data_lock.json').read_text())
    check(not lock['double_data_used_for_training_validation_selection'],'Not source-only training')
    source_lock=json.loads((run/'source_data_lock.json').read_text())
    for group in (lock['files'],dl['files'],source_lock['files']):
        for name,digest in group.items():check(sha(run/name)==digest,'Frozen checksum changed: '+name)
    check(sha(run/'models/RF_baseline.joblib')==RF_SHA,'Original RF model changed')
    check(dl['reused_preprocessed_arrays'] is False and source_lock['reused_preprocessed_arrays'] is False,'Inputs were not rebuilt from raw files')
    check(sklearn.__version__=='1.7.2','Use scikit-learn 1.7.2 to load this existing RF model')
    md=pd.read_csv(run/'data/test_metadata.csv.gz');arrays=np.load(run/'data/test.npz')
    model=json.loads((run/'models/selected_model.json').read_text());wi=WINDOWS.index(model['window_samples'])
    ridge_flags,ridge_cost,_=infer(arrays['common'][:,wi],arrays['motors'][:,wi],arrays['response'][:,wi],model)
    bundle=joblib.load(run/'models/RF_baseline.joblib')
    check(bundle['trained_on']=='normal_and_single_fault_train_trials_only','RF training provenance mismatch')
    rf_x=np.load(run/'data/rf_test_features.npz')['base']
    check(len(rf_x)==len(md),'RF/Ridge regenerated window counts differ')
    rf_probability,rf_flags=predict_features(bundle,rf_x,args.jobs)
    raw=pd.read_csv(run/'data/runtime_example.csv.gz');example=np.load(run/'data/rf_runtime_example.npz')
    examples=[]
    for i in np.unique(np.linspace(0,len(example['endpoints'])-1,6,dtype=int)):
        endpoint=example['endpoints'][i]
        history=raw[raw.sim_time_ns<=endpoint]
        feature=window_features(history)
        np.testing.assert_allclose(feature,example['features'][i],rtol=1e-10,atol=1e-10)
        actual=predict_recent(bundle,history,args.jobs)
        expected,_=predict_features(bundle,example['features'][i:i+1],args.jobs)
        np.testing.assert_allclose(actual['probabilities'],expected[0],rtol=1e-10,atol=1e-10)
        examples.append({'endpoint_ns':int(endpoint),'max_feature_error':float(np.max(np.abs(feature-example['features'][i])))})
    flags={'RF':rf_flags,'Ridge':ridge_flags}
    for name,ff in flags.items():
        out=md.copy();out[PCOLS]=ff;out['exact_set_correct']=(ff==md[YCOLS].to_numpy()).all(axis=1)
        if name=='RF':
            for i in range(6):out[f'probability_m{i+1}']=rf_probability[:,i]
        else:
            out['selected_hypothesis']=ridge_cost.argmin(axis=1);out['minimum_cost']=ridge_cost.min(axis=1)
        out.to_csv(result/f'predictions_{name}.csv.gz',index=False,float_format='%.17g')
    post=md.time_s.between(0,2,inclusive='left').to_numpy();double=(md.dataset=='double').to_numpy();opposite=md.condition.isin(OPPOSITE).to_numpy()
    scopes={'normal_single':post&~double,'all_double':post&double,'opposite3':post&double&opposite,'other12':post&double&~opposite,
            'legacy_double480':post&double&(md.legacy_split=='test480').to_numpy(),'normal_all':~md[YCOLS].to_numpy().any(axis=1)}
    summaries=[];pairs=[];latencies=[];temporal=[]
    for name,ff in flags.items():
        for scope,mask in scopes.items():summaries.append(metrics(name,scope,md.loc[mask],ff[mask]))
        for condition in sorted(md.loc[double,'condition'].unique()):
            mask=post&double&(md.condition==condition).to_numpy();pairs.append(metrics(name,condition,md.loc[mask],ff[mask]))
        for i in range(20):
            lo,hi=i/10,(i+1)/10
            mask=double&(md.time_s>=lo).to_numpy()&(md.time_s<hi).to_numpy()
            temporal.append(metrics(name,'double',md.loc[mask],ff[mask])|{'time_start_s':lo})
        for run_id,g in md[post].groupby('run_id',sort=False):
            yy=g[YCOLS].to_numpy(np.int8)
            if not yy.any():continue
            exact=(ff[g.index]==yy).all(axis=1);time=g.time_s.to_numpy();success=bool(exact.any())
            latencies.append({'model':name,'run_id':run_id,'dataset':g.dataset.iloc[0],'maneuver':g.maneuver.iloc[0],
                              'condition':g.condition.iloc[0],'ever_exact':success,'first_exact_s':float(time[exact].min()) if success else None,
                              'exact_within_0_5s':bool(np.any(exact&(time<=.5)))})
    for name,rows in [('comparison',summaries),('pair_results',pairs),('latency_trials',latencies),('time_results',temporal)]:
        pd.DataFrame(rows).to_csv(result/(name+'.csv'),index=False)
    summary=pd.DataFrame(summaries)
    percent=summary[summary.scope.isin(['normal_single','all_double','opposite3','other12'])].pivot(index='scope',columns='model',values='exact_set_accuracy')*100
    percent=percent.reindex(['normal_single','all_double','opposite3','other12'])[['RF','Ridge']]
    percent.to_csv(result/'comparison_percent.csv',float_format='%.6f',encoding='utf-8-sig')
    reproduction=reproduction_checks(run,flags,rf_x)
    write_json(result/'raw_reproduction_checks.json',reproduction)
    write_json(result/'comparison_verification.json',{'rf_prediction_source':'fresh predict_proba from original saved model',
        'input_origin':'original CSV/JSON reprocessed in this run','reused_preprocessed_arrays':False,
        'raw_trials_verified':source_lock['trials']+dl['trials'],
        'rf_model_sha256':sha(run/'models/RF_baseline.joblib'),'rf_retrained':False,'rf_threshold':bundle['threshold'],
        'rf_flag_reproduction_exact':reproduction['prediction_flags']['RF'],
        'rf_raw_validation_checks':examples,'ridge_flags_match_original_run':reproduction['prediction_flags']['Ridge'],
        'ridge_model_sha256':sha(run/'models/selected_model.json'),'same_test_endpoints_and_labels':True,
        'test_used_for_fit_or_selection':False,'sklearn':sklearn.__version__,'numpy':np.__version__,'python':platform.python_version(),
        'feature_contracts_differ':True,'new_blind_test':False})
    print('\nExact motor-set accuracy (%)\n'+percent.to_string(float_format=lambda x:f'{x:.2f}'))
    print('\nOriginal-reference flag hashes match:',reproduction['prediction_flags'])

if __name__=='__main__':main()

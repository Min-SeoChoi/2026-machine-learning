"""Fit and select using normal/single only; does not open any test input."""
from pathlib import Path
from datetime import datetime, timezone
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from core import (WINDOWS, MASKS, YCOLS, PCOLS, COMMON_NAMES, MOTOR_NAMES, TARGETS,
                  design, infer, check, sha, write_json)

ROOT=Path(__file__).resolve().parent

def main():
    check(not (ROOT/'model_lock.json').exists(),'Model already frozen')
    check(not (ROOT/'data/test.npz').exists(),'Test cache present before source selection')
    protocol=json.loads((ROOT/'protocol.json').read_text())
    data_lock=json.loads((ROOT/'source_data_lock.json').read_text())
    for path,value in data_lock['files'].items():check(sha(ROOT/path)==value,'Source data changed: '+path)
    md=pd.read_csv(ROOT/'data/source_metadata.csv.gz')
    data=np.load(ROOT/'data/source.npz'); common=data['common'];motors=data['motors'];response=data['response']
    train=(md.split=='train').to_numpy() & ~md.crosses_onset.to_numpy(bool)
    val=(md.split=='validation').to_numpy(); stableval=~md.loc[val,'crosses_onset'].to_numpy(bool)
    y=md[YCOLS].to_numpy(np.int8);check(y.sum(axis=1).max()==1,'Not source-only')
    check(not set(md.loc[train,'run_id'])&set(md.loc[val,'run_id']),'Trial leakage')
    print(f'Fitting {train.sum()} stable train windows; validation {val.sum()} windows, including transitions',flush=True)
    records=[];models={};exact_checks=[]
    with threadpool_limits(limits=2):
        for family in protocol['families']:
            for wi,w in enumerate(WINDOWS):
                x=design(common[:,wi],motors[:,wi],y,family)
                scaler=StandardScaler().fit(x[train]);xs=scaler.transform(x[train])
                ys=np.maximum(response[train,wi].std(axis=0),1e-8)
                for lam in protocol['ridge_lambda']:
                    key=f'{family}_w{w}_lambda{lam:g}'
                    ridge=Ridge(alpha=float(lam*train.sum()),solver='cholesky').fit(xs,response[train,wi]/ys)
                    coef=ridge.coef_*ys[:,None]/scaler.scale_[None,:]
                    intercept=ridge.intercept_*ys-coef@scaler.mean_
                    predtrain=x[train]@coef.T+intercept
                    rms=np.sqrt(np.mean((response[train,wi]-predtrain)**2,axis=0))
                    scale=np.maximum(rms,np.maximum(.01*ys,1e-8))
                    difference=float(np.max(np.abs(predtrain-ridge.predict(xs)*ys)))
                    check(difference<1e-8,'Raw coefficient export mismatch');exact_checks.append(difference)
                    model={'family':family,'window_samples':w,'input_hz':100,'command_lags':[1,2,4,8],
                           'motor_terms':9 if family=='compact' else 14,'ridge_lambda':lam,'ridge_alpha':float(lam*train.sum()),
                           'coefficients':coef.tolist(),'intercept':intercept.tolist(),'residual_scale':scale.tolist(),
                           'target_train_std':ys.tolist(),'huber_delta':2.,'candidate_masks':MASKS.tolist(),
                           'targets':TARGETS,'fit_stable_windows':int(train.sum()),'uses_sdf_parameters':False,
                           'selection_id':key}
                    flags,cost,prediction=infer(common[val,wi],motors[val,wi],response[val,wi],model)
                    normal=~y[val].any(axis=1);fprs={}
                    for maneuver in ('hover','figure8'):
                        mm=normal&(md.loc[val,'maneuver'].to_numpy()==maneuver)
                        fprs[maneuver]=float(flags[mm].any(axis=1).mean())
                    correctprediction=x[val]@coef.T+intercept
                    normalized_rmse=float(np.sqrt(np.mean(((correctprediction[stableval]-response[val,wi][stableval])/ys)**2)))
                    rec={'candidate':key,'family':family,'window_samples':w,'lambda':lam,
                         'features':x.shape[1],'eligible':max(fprs.values())<=.01,
                         'validation_exact':float((flags==y[val]).all(axis=1).mean()),
                         'validation_correct':int((flags==y[val]).all(axis=1).sum()),
                         'validation_motor_macro_f1':float(f1_score(y[val],flags,average='macro',zero_division=0)),
                         'normal_fpr_hover':fprs['hover'],'normal_fpr_figure8':fprs['figure8'],
                         'worst_normal_fpr':max(fprs.values()),'stable_normalized_response_rmse':normalized_rmse}
                    records.append(rec);models[key]=model
                    print(f"{key}: val exact {rec['validation_exact']:.4%}, FPR hover={fprs['hover']:.3%}/figure8={fprs['figure8']:.3%}, eligible={rec['eligible']}",flush=True)
    table=pd.DataFrame(records);eligible=table[table.eligible]
    columns=['validation_exact','validation_motor_macro_f1','stable_normalized_response_rmse','features','window_samples','lambda']
    ascending=[False,False,True,True,True,False]
    if len(eligible):chosen=eligible.sort_values(columns,ascending=ascending).iloc[0];accepted=True
    else:chosen=table.sort_values(['worst_normal_fpr',*columns],ascending=[True,*ascending]).iloc[0];accepted=False
    model=models[chosen.candidate];model['accepted_by_validation_gate']=accepted
    model['selection_validation']=chosen.to_dict()
    write_json(ROOT/'models/selected_model.json',model)
    table['selected']=table.candidate==chosen.candidate;table.to_csv(ROOT/'results/validation_candidates.csv',index=False)
    wi=WINDOWS.index(model['window_samples']);flags,cost,pred=infer(common[val,wi],motors[val,wi],response[val,wi],model)
    valout=md.loc[val].copy();valout[PCOLS]=flags
    for i in range(22):valout[f'cost_{i:02d}']=cost[:,i]
    valout.to_csv(ROOT/'results/validation_predictions.csv.gz',index=False,float_format='%.17g')
    x=design(common[:,wi],motors[:,wi],y,model['family']);scaler=StandardScaler().fit(x[train])
    with threadpool_limits(limits=2):svals=np.linalg.svd(scaler.transform(x[train]),compute_uv=False)
    tol=svals[0]*max(x[train].shape)*np.finfo(float).eps
    rank=int((svals>tol).sum())
    correct=x@np.asarray(model['coefficients']).T+np.asarray(model['intercept'])
    diag=[]
    for split,mask in [('train_stable',train),('validation_stable',val&~md.crosses_onset.to_numpy(bool))]:
        for i,target in enumerate(TARGETS):
            err=correct[mask,i]-response[mask,wi,i]
            diag.append({'split':split,'target':target,'rmse':float(np.sqrt(np.mean(err**2))),
                         'mae':float(np.mean(np.abs(err))),'target_std':float(response[mask,wi,i].std()),
                         'r2':float(1-np.sum(err**2)/np.sum((response[mask,wi,i]-response[mask,wi,i].mean())**2))})
    pd.DataFrame(diag).to_csv(ROOT/'results/response_validation.csv',index=False)
    names=COMMON_NAMES+[f'motor{i}_{name}' for i in range(1,7) for name in MOTOR_NAMES[:model['motor_terms']]]
    coeff=pd.DataFrame(np.asarray(model['coefficients']).T,index=names,columns=TARGETS);coeff.loc['intercept']=model['intercept']
    coeff.to_csv(ROOT/'results/learned_coefficients.csv',index_label='term')
    write_json(ROOT/'results/training_diagnostics.json',{'standardized_design_rank':rank,'columns':x.shape[1],
        'condition_number':float(svals[0]/svals[-1]) if svals[-1]>tol else None,'singular_values':svals.tolist(),
        'raw_coefficient_export_max_error':max(exact_checks),'trial_split':{'train':504,'validation':112},
        'stable_training_windows':int(train.sum()),'validation_windows':int(val.sum()),'accepted':accepted,
        'numpy':np.__version__,'sklearn':sklearn.__version__,'python':platform.python_version()})
    locked=['core.py','raw_io.py','rf_runtime.py','prepare.py','train.py','protocol.json','source_data_lock.json','models/selected_model.json','models/RF_baseline.joblib','results/validation_candidates.csv']
    write_json(ROOT/'model_lock.json',{'frozen_utc':datetime.now(timezone.utc).isoformat(),
        'selected_candidate':chosen.candidate,'accepted_by_validation_gate':accepted,
        'double_data_used_for_training_validation_selection':False,'data_previously_examined':True,
        'files':{name:sha(ROOT/name) for name in locked}})
    print('FROZEN:',chosen.candidate,'accepted:',accepted,flush=True)

if __name__=='__main__':main()

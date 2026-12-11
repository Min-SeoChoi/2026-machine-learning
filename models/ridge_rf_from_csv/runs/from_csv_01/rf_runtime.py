"""Original 36-feature RF inference. No fitting or threshold adjustment."""
import numpy as np
from core import check

SIGNALS = ([f'motor_command_{i}' for i in range(1,7)]
           + [f'rate_body_rad_s_{a}' for a in 'xyz']
           + [f'acc_body_m_s2_{a}' for a in 'xyz'])
FEATURES = [f'{signal}__{stat}' for signal in SIGNALS for stat in ('mean','std','delta')]

def validate_bundle(bundle):
    check(bundle['model_kind']=='RF','Expected the original RF bundle')
    check(bundle['signals']==SIGNALS and bundle['features']==FEATURES,'RF feature contract mismatch')
    check(bundle['config']['window_samples']==50 and bundle['config']['input_hz']==100,'RF sampling contract changed')
    check(bundle['threshold']==.5 and len(bundle['estimators'])==6,'RF heads/threshold changed')
    check(bundle['scaler'] is None,'Unexpected RF scaler')

def predict_features(bundle,features,jobs=4):
    validate_bundle(bundle)
    x=np.asarray(features,dtype=float)
    check(x.ndim==2 and x.shape[1]==36 and np.isfinite(x).all(),'Invalid RF feature array')
    probabilities=[]
    for estimator in bundle['estimators']:
        estimator.n_jobs=jobs
        index=np.flatnonzero(estimator.classes_==1)
        check(len(index)==1,'RF positive class missing')
        probabilities.append(estimator.predict_proba(x)[:,index[0]])
    p=np.column_stack(probabilities)
    return p,(p>=bundle['threshold']).astype(np.int8)

def window_features(frame):
    check(len(frame)>=50,'RF needs at least 50 rows at 100 Hz')
    recent=frame.iloc[-50:]
    check(np.all(np.diff(recent.sim_time_ns.to_numpy(np.int64))==10_000_000),'RF requires uniform 100 Hz data')
    x=recent[SIGNALS].to_numpy(float)
    check(np.isfinite(x).all(),'Nonfinite RF input')
    return np.column_stack((x.mean(axis=0),x.std(axis=0,ddof=0),x[-1]-x[0])).ravel()

def predict_recent(bundle,frame,jobs=4):
    p,flags=predict_features(bundle,window_features(frame)[None],jobs)
    return {'probabilities':p[0],'fault_flags':flags[0]}

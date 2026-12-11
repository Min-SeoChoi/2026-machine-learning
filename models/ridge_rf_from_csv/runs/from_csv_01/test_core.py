import unittest
import numpy as np
import pandas as pd
from core import (MASKS, INPUT_COLUMNS, TARGETS, COMMANDS, features, aggregate,
                  candidate_responses, infer, design, predict_recent)

def frame():
    rng=np.random.default_rng(123)
    d=pd.DataFrame(rng.normal(size=(100,len(INPUT_COLUMNS))),columns=INPUT_COLUMNS)
    d['sim_time_ns']=np.arange(100,dtype=np.int64)*10_000_000
    d[['q_w','q_x','q_y','q_z']]=np.array([1.,0.,0.,0.])
    d[COMMANDS]=rng.uniform(.2,.9,size=(100,6))
    return d

def model():
    rng=np.random.default_rng(456)
    return {'motor_terms':9,'coefficients':rng.normal(size=(4,66)).tolist(),'intercept':[.1,.2,.3,.4],
            'residual_scale':[1.,1.,1.,1.],'huber_delta':2.,'window_samples':10}

class CoreTests(unittest.TestCase):
    def test_masks_and_direct_design_agree(self):
        d=frame();_,c,m,y=features(d);mod=model();pred,contrib=candidate_responses(c,m,mod)
        self.assertEqual(len(np.unique(MASKS,axis=0)),22)
        self.assertEqual(np.bincount(MASKS.sum(axis=1)).tolist(),[1,6,15])
        for i,h in enumerate(MASKS):
            direct=design(c,m,np.tile(h,(len(c),1)),'compact')@np.asarray(mod['coefficients']).T+mod['intercept']
            np.testing.assert_allclose(pred[:,i],direct,atol=1e-12)
        np.testing.assert_allclose(pred[:,0]-pred[:,1],contrib[:,0],atol=1e-12)

    def test_current_target_not_regressor(self):
        d=frame();a=features(d);d.loc[d.index[-1],TARGETS]=100000.;b=features(d)
        np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2])
        self.assertFalse(np.array_equal(a[3][-1],b[3][-1]))

    def test_past_only_and_no_future(self):
        d=frame();a=features(d);d.loc[60:,COMMANDS]=10000.;b=features(d)
        # At sample 60, its present command is still unavailable to regressors.
        np.testing.assert_array_equal(a[2][:53],b[2][:53])
        short=features(frame().iloc[:61]);full=features(frame())
        np.testing.assert_array_equal(short[1],full[1][:53]);np.testing.assert_array_equal(short[2],full[2][:53])

    def test_synthetic_hypothesis_recovery(self):
        _,c,m,y=features(frame());mod=model();pred,_=candidate_responses(c,m,mod)
        for i,h in enumerate(MASKS):
            found,_,_=infer(c,m,pred[:,i],mod)
            np.testing.assert_array_equal(found,np.tile(h,(len(c),1)))

    def test_recent_equals_batch_and_ignores_labels(self):
        d=frame();mod=model();c,m,y=aggregate(d,[int(d.sim_time_ns.iloc[-1])],windows=(10,))
        expected,cost,_=infer(c[:,0],m[:,0],y[:,0],mod)
        d['fault_count']=2;d['fault_m1']=1;d['fault_applied_ns']=0
        actual=predict_recent(d,mod)
        np.testing.assert_allclose(actual['candidate_costs'],cost[0],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(actual['fault_flags'],expected[0])

if __name__=='__main__':unittest.main()

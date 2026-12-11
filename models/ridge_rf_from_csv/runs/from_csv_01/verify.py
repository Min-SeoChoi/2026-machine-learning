"""Verify frozen hashes and the public recent-history inference path."""
from pathlib import Path
import io
import json
import time
import unittest
import numpy as np
import pandas as pd
from core import WINDOWS, YCOLS, infer, predict_recent, check, sha, write_json

ROOT=Path(__file__).resolve().parent

def main():
    lock=json.loads((ROOT/'model_lock.json').read_text())
    for path,value in lock['files'].items():check(sha(ROOT/path)==value,'Frozen model/code changed '+path)
    model=json.loads((ROOT/'models/selected_model.json').read_text());wi=WINDOWS.index(model['window_samples'])
    example=pd.read_csv(ROOT/'data/runtime_example.csv.gz')
    ident=json.loads((ROOT/'data/runtime_example_identity.json').read_text())
    md=pd.read_csv(ROOT/'data/source_metadata.csv.gz');data=np.load(ROOT/'data/source.npz')
    rows=md.index[md.run_id==ident['run_id']].to_numpy();check((md.loc[rows,'split']=='validation').all(),'Runtime example is not validation')
    expected,cost,pred=infer(data['common'][rows,wi],data['motors'][rows,wi],data['response'][rows,wi],model)
    checks=[];times=[]
    for j,idx in enumerate(rows):
        recent=example[example.sim_time_ns<=md.loc[idx,'window_last_ns']].copy()
        start=time.perf_counter();actual=predict_recent(recent,model);times.append(time.perf_counter()-start)
        difference=float(np.max(np.abs(actual['candidate_costs']-cost[j])))
        np.testing.assert_allclose(actual['candidate_costs'],cost[j],rtol=1e-10,atol=1e-8)
        np.testing.assert_array_equal(actual['fault_flags'],expected[j])
        recent['fault_count']=99;recent['fault_applied_ns']=10**18;recent['fault_m1']=1
        again=predict_recent(recent,model)
        np.testing.assert_array_equal(again['candidate_costs'],actual['candidate_costs'])
        checks.append({'window_last_ns':int(md.loc[idx,'window_last_ns']),'max_cost_difference':difference})
    suite=unittest.defaultTestLoader.discover(str(ROOT),pattern='test_core.py')
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    check(result.wasSuccessful(),stream.getvalue())
    # Small CPU-only timing check, not a real-time guarantee for a flight computer.
    recent=example.iloc[-(model['window_samples']+8):]
    timing=[]
    for _ in range(100):
        start=time.perf_counter();predict_recent(recent,model);timing.append(time.perf_counter()-start)
    write_json(ROOT/'results/verification.json',{'unit_tests':result.testsRun,'unit_tests_passed':result.wasSuccessful(),
        'raw_validation_history_checks':len(checks),'maximum_runtime_cost_difference':max(c['max_cost_difference'] for c in checks),
        'runtime_fault_metadata_ignored':True,'runtime_flags_match_batch':True,'frozen_hashes_verified':True,
        'runtime_example':ident,'checks':checks,'cpu_inference_median_ms':float(np.median(timing)*1000),
        'cpu_inference_p95_ms':float(np.quantile(timing,.95)*1000),'timing_is_not_flight_hardware_guarantee':True})
    (ROOT/'results/unit_test_log.txt').write_text(stream.getvalue())
    print(stream.getvalue());print('Raw validation parity:',len(checks),'windows; max difference',max(c['max_cost_difference'] for c in checks));print('Median inference ms:',np.median(timing)*1000)

if __name__=='__main__':main()

"""Small synthetic fixtures test ingestion guards; never used for model fitting."""
from pathlib import Path
import io
import json
import tempfile
import unittest
import zipfile
import numpy as np
import pandas as pd
from raw_io import (FLIGHT_COLUMNS,TOPICS,LABELS,RawDatasetReader,
                    preprocess_trial,basenames,digest)

def fixture(hz=100):
    t=np.arange(4*hz,dtype=np.int64)*(1_000_000_000//hz);reference=1_500_000_000
    d=pd.DataFrame({c:np.zeros(len(t)) for c in FLIGHT_COLUMNS})
    d['sim_time_ns']=t;d['q_w']=1;d['height_relative_m']=3
    for i in range(1,7):d[f'motor_command_{i}']=.4+.001*i*np.sin(t/1e9)
    for topic in TOPICS:
        d[f'{topic}_received']=1;d[f'{topic}_fresh']=1
        d[f'{topic}_timestamp_us']=t//1000;d[f'{topic}_received_sim_ns']=t
    labels=pd.DataFrame({'sim_time_ns':t,'label_valid':1,'fault_count':(t>=reference).astype(int)})
    for i,col in enumerate(LABELS):labels[col]=(t>=reference).astype(int) if i==0 else 0
    meta={'run_id':'unit_trial','condition':'motor_1','parameters':{'maneuver':'hover','trial_index':0,'csv_rate_hz':hz},
          'dataset_valid':True,'label_valid':True,'writer_error':None,'dropped_records':0,
          'motor_health_requested':[0,1,1,1,1,1],'actual_phase_matches_requested':True,
          'fault_applied_ns':reference,'actual_phase':1,'analysis_end_ns':reference+2_000_000_000}
    row={'run_id':'unit_trial','condition':'motor_1','maneuver':'hover','trial_index':0,'phase':1,
         'reference_ns':reference,'declared_csv_hz':hz,'split':'train',
         'metadata_path':'old/root/unit__metadata.json','flight_path':'old/root/unit__flight_data.csv','labels_path':'old/root/unit__labels.csv'}
    raw={'metadata_path':json.dumps(meta).encode(),'flight_path':d.to_csv(index=False).encode(),'labels_path':labels.to_csv(index=False).encode()}
    row['metadata_sha256']=digest(raw['metadata_path'])
    audit={'windows':26,'flight_sha256':digest(raw['flight_path']),'labels_sha256':digest(raw['labels_path'])}
    return raw,row,audit

class RawIngestionTests(unittest.TestCase):
    def test_100_and_200_hz_endpoints_are_rebuilt_consistently(self):
        outputs=[preprocess_trial(*fixture(hz)) for hz in (100,200)]
        a,b=outputs
        self.assertEqual([x['window_last_ns'] for x in a[0]],[x['window_last_ns'] for x in b[0]])
        self.assertEqual(a[0][0]['window_last_ns'],990_000_000)
        self.assertEqual(a[0][-1]['window_last_ns'],3_490_000_000)
        self.assertEqual(sum(x['crosses_onset'] for x in a[0]),4)
        for aa,bb in zip(a[2],b[2]):np.testing.assert_array_equal(aa,bb)
        np.testing.assert_array_equal(a[3],b[3])

    def test_corruption_clock_labels_and_staleness_are_rejected(self):
        raw,row,audit=fixture();raw['flight_path']+=b'\n'
        with self.assertRaisesRegex(ValueError,'SHA|sha256'):preprocess_trial(raw,row,audit)
        for case,error in [('clock','clock mismatch'),('label','fault labels'),('stale','stale topic')]:
            raw,row,audit=fixture();key='flight_path' if case=='stale' else 'labels_path'
            d=pd.read_csv(io.BytesIO(raw[key]))
            if case=='clock':d.loc[180,'sim_time_ns']+=1
            elif case=='label':d.loc[180,'fault_m2']=1
            else:d.loc[180,'rates_fresh']=0
            raw[key]=d.to_csv(index=False).encode();audit['flight_sha256' if case=='stale' else 'labels_sha256']=digest(raw[key])
            with self.assertRaisesRegex(ValueError,error):preprocess_trial(raw,row,audit)

    def test_zip_and_extracted_triplets_and_ambiguity(self):
        raw,row,_=fixture();names=basenames(row)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with zipfile.ZipFile(root/'raw.zip','w') as z:
                for key,name in names.items():z.writestr('trial/'+name,raw[key])
            reader=RawDatasetReader([root],[row],'source')
            try:
                self.assertEqual(reader.preflight([row]),[]);self.assertEqual(reader.read(row)[0],raw)
            finally:reader.close()
            for folder in ('copy1','copy2'):
                (root/folder).mkdir()
                for key,name in names.items():(root/folder/name).write_bytes(raw[key])
            reader=RawDatasetReader([root],[row],'source')
            try:self.assertEqual(reader.preflight([row])[0]['error'],'Ambiguous extracted metadata')
            finally:reader.close()

    def test_source_reader_refuses_test_and_double_payloads(self):
        _,row,_=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            reader=RawDatasetReader([Path(tmp)],[row],'source')
            try:
                for update in ({'split':'source_test_reserved'},{'dataset':'double','condition':'motors_1_2'}):
                    with self.assertRaisesRegex(ValueError,'cannot read'):reader.read(row|update)
                with self.assertRaisesRegex(ValueError,'not allowed'):reader.read(row|{'run_id':'unknown'})
            finally:reader.close()

if __name__=='__main__':unittest.main(verbosity=2)

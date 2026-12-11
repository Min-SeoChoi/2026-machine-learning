"""Read original CSV/JSON triplets from folders or ZIPs without extracting them."""
from pathlib import Path, PureWindowsPath, PurePosixPath
import hashlib
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd
from core import INPUT_COLUMNS,YCOLS,aggregate,check
from rf_runtime import SIGNALS,window_features

LABELS=[f'fault_m{i}' for i in range(1,7)]
TOPICS=('motors','rates','acc','position','attitude')
QUALITY=[f'{t}_{s}' for t in TOPICS for s in ('received','fresh','age_s','timestamp_us','received_sim_ns')]
FLIGHT_COLUMNS=list(dict.fromkeys([*INPUT_COLUMNS,*SIGNALS,'height_relative_m',*QUALITY]))
PATH_KEYS=('metadata_path','flight_path','labels_path')

def digest(data):return hashlib.sha256(data).hexdigest()

def native_path(path):
    value=str(Path(path).absolute())
    if os.name!='nt' or value.startswith('\\\\?\\'):return Path(value)
    if value.startswith('\\\\'):return Path('\\\\?\\UNC\\'+value[2:])
    return Path('\\\\?\\'+value)

def basenames(row):return {k:PureWindowsPath(str(row[k])).name for k in PATH_KEYS}

class RawDatasetReader:
    """Index names only. Source mode refuses every double/held-out payload."""
    def __init__(self,roots,rows,mode):
        self.mode=mode;self.allowed={r['run_id'] for r in rows};self.disk={};self.zip_hits={};self.archives={};self.warnings=[]
        wanted={basenames(r)['metadata_path'] for r in rows}
        archives=set();seen=set()
        for root in roots:
            root=native_path(root);check(root.is_dir(),'Data directory does not exist: '+str(root))
            for parent,dirs,files in os.walk(root):
                dirs[:]=[d for d in dirs if d.lower() not in {'.venv','venv','__pycache__','.git','node_modules'}]
                for filename in files:
                    path=Path(parent)/filename
                    if path in seen:continue
                    seen.add(path)
                    if filename in wanted:self.disk.setdefault(filename,[]).append(path)
                    elif filename.lower().endswith('.zip'):archives.add(path)
        missing=wanted-set(self.disk)
        # Only ZIP central-directory names are inspected here; no CSV/JSON
        # payload is opened until read() authorizes its manifest row.
        if missing:
            for path in sorted(archives):
                try:
                    z=zipfile.ZipFile(path);index={}
                    for name in z.namelist():
                        index.setdefault(name.replace('\\','/'),[]).append(name)
                    hits=[key for key in index if PurePosixPath(key).name in missing]
                    if not hits:z.close();continue
                    self.archives[path]=(z,index)
                    for key in hits:self.zip_hits.setdefault(PurePosixPath(key).name,[]).append((path,key))
                except zipfile.BadZipFile:
                    self.warnings.append('Skipped unrelated/unreadable ZIP: '+str(path))

    def preflight(self,rows):
        errors=[]
        for row in rows:
            names=basenames(row);name=names['metadata_path'];disk=self.disk.get(name,[])
            if disk:
                if len(disk)!=1:
                    errors.append({'run_id':row['run_id'],'error':'Ambiguous extracted metadata','expected_name':name,'found':' | '.join(map(str,disk))});continue
                absent=[n for n in names.values() if not (disk[0].parent/n).is_file()]
                if absent:errors.append({'run_id':row['run_id'],'error':'Missing sibling file','expected_name':' | '.join(absent),'found':str(disk[0].parent)})
            else:
                hits=self.zip_hits.get(name,[])
                if len(hits)!=1:
                    errors.append({'run_id':row['run_id'],'error':'Missing raw triplet' if not hits else 'Ambiguous archive copies','expected_name':name,'found':' | '.join(str(h[0]) for h in hits)});continue
                path,key=hits[0];_,index=self.archives[path];parent=PurePosixPath(key).parent
                absent=[n for n in names.values() if len(index.get(str(parent/n),[]))!=1]
                if absent:errors.append({'run_id':row['run_id'],'error':'Missing/duplicate ZIP sibling','expected_name':' | '.join(absent),'found':str(path)})
        return errors

    def read(self,row):
        check(row['run_id'] in self.allowed,'Trial not allowed in current stage')
        if self.mode=='source':
            check(row['split'] in ('train','validation') and row['condition'] in ['healthy']+[f'motor_{i}' for i in range(1,7)] and row.get('dataset')!='double','Source stage cannot read test/double data')
        names=basenames(row);disk=self.disk.get(names['metadata_path'],[])
        if disk:
            check(len(disk)==1,'Ambiguous extracted raw trial')
            return {k:(disk[0].parent/n).read_bytes() for k,n in names.items()},str(disk[0])
        hits=self.zip_hits.get(names['metadata_path'],[]);check(len(hits)==1,'Missing/ambiguous raw archive trial')
        path,key=hits[0];z,index=self.archives[path];parent=PurePosixPath(key).parent
        return {k:z.read(index[str(parent/n)][0]) for k,n in names.items()},str(path)+'::'+key

    def close(self):
        for z,_ in self.archives.values():z.close()

def validate_manifest(source,test=None):
    check(source.split.value_counts().to_dict()=={'train':504,'validation':112,'source_test_reserved':112},'Source split population changed')
    check(not source.run_id.duplicated().any(),'Duplicate source run_id')
    check(not source.duplicated(['maneuver','condition','trial_index']).any(),'Duplicate source trial')
    check(set(source.condition)==set(['healthy']+[f'motor_{i}' for i in range(1,7)]),'Source contains unsupported fault classes')
    check(set(source.maneuver)=={'hover','figure8'},'Source maneuvers changed')
    for key,g in source.groupby(['maneuver','condition','phase'],sort=True):
        check(len(g)==13,'Expected 13 trials per source phase')
        ranked=sorted(g.index,key=lambda idx:digest(f"42|{'|'.join(map(str,key))}|{int(g.loc[idx,'trial_index'])}".encode()))
        actual=source.loc[ranked,'split'].tolist()
        check(actual==['train']*9+['validation']*2+['source_test_reserved']*2,'Deterministic seed-42 split mismatch')
    if test is not None:
        check(test.dataset.value_counts().to_dict()=={'double':720,'source':112},'Test population changed')
        check(not test.run_id.duplicated().any(),'Duplicate test run_id')
        check(not set(test.run_id)&set(source.loc[source.split.isin(['train','validation']),'run_id']),'Train/test trial leakage')
        check(set(test.loc[test.dataset=='source','run_id'])==set(source.loc[source.split=='source_test_reserved','run_id']),'Reserved source trials changed')
        check(test.loc[test.dataset=='double'].groupby(['maneuver','condition']).size().eq(24).all(),'Double trial count changed')

def validate_metadata(meta,row):
    check(meta['run_id']==row['run_id'] and meta['condition']==row['condition'],'Raw metadata identity mismatch')
    p=meta['parameters'];check(p['maneuver']==row['maneuver'],'Raw maneuver mismatch')
    check(int(p['trial_index'])==int(row['trial_index']),'Trial index mismatch')
    check(meta.get('dataset_valid') is True and meta.get('label_valid') is True,'Invalid trial metadata')
    check(not meta.get('writer_error') and int(meta.get('dropped_records',0))==0,'Writer error or dropped records')
    motors=[] if row['condition']=='healthy' else [int(v) for v in row['condition'].split('_')[1:]]
    expected=np.array([int(i in motors) for i in range(1,7)],dtype=np.int8)
    required=2 if row.get('dataset')=='double' else int(row['condition']!='healthy')
    check(len(motors)==required and len(set(motors))==len(motors) and all(1<=i<=6 for i in motors),'Unexpected fault condition')
    check(meta.get('motor_health_requested')==(1-expected).tolist(),'Requested motor mask mismatch')
    if motors:
        check(meta.get('actual_phase_matches_requested') is True,'Fault phase mismatch')
        reference=int(meta['fault_applied_ns']);phase=int(meta['actual_phase'])
    else:
        check(meta.get('fault_applied_ns') is None,'Normal trial contains applied fault')
        reference=int(meta['fault_requested_ns']);phase=int(meta['requested_phase'])
    check(reference==int(row['reference_ns']) and phase==int(row['phase']) and phase in (1,2,3,4),'Reference time/phase mismatch')
    check(int(meta['analysis_end_ns'])>=reference+2_000_000_000,'Incomplete 2-second observation')
    check(abs(float(p['csv_rate_hz'])-float(row['declared_csv_hz']))<1e-8,'Metadata frequency mismatch')
    return expected,reference

def quality_check(d):
    check(len(d)>0 and np.isfinite(d[[*INPUT_COLUMNS,*SIGNALS,'height_relative_m']].to_numpy(float)).all(),'Nonfinite or empty flight interval')
    check((d.height_relative_m>=.5).all(),'Height below 0.5 m in analysis interval')
    t=d.sim_time_ns.to_numpy(np.int64)
    for topic in TOPICS:
        check(((d[f'{topic}_received']==1)&(d[f'{topic}_fresh']==1)).all(),'Unreceived/stale topic: '+topic)
        age=d[f'{topic}_age_s'].to_numpy(float)
        check((np.isfinite(age)&(age>=0)&(age<=.2+1e-9)).all(),'Invalid age: '+topic)
        published=d[f'{topic}_timestamp_us'].to_numpy(float);received=d[f'{topic}_received_sim_ns'].to_numpy(float)
        check(np.isfinite(published).all() and np.isfinite(received).all(),'Invalid sensor timestamp: '+topic)
        check(((published*1000<=t)&(received<=t)).all(),'Future sensor measurement: '+topic)

def preprocess_trial(raw,row,expected_audit):
    hashes={key:digest(raw[key]) for key in PATH_KEYS}
    check(hashes['metadata_path']==row['metadata_sha256'],'Metadata SHA256 mismatch: '+row['run_id'])
    for key,name in [('flight_path','flight_sha256'),('labels_path','labels_sha256')]:
        check(hashes[key]==expected_audit[name],'Raw '+name+' mismatch: '+row['run_id'])
    expected,reference=validate_metadata(json.loads(raw['metadata_path']),row)
    d=pd.read_csv(io.BytesIO(raw['flight_path']),usecols=FLIGHT_COLUMNS)
    labels=pd.read_csv(io.BytesIO(raw['labels_path']),usecols=['sim_time_ns','label_valid','fault_count',*LABELS])
    t=d.sim_time_ns.to_numpy(np.int64);check(len(t)>=58,'Insufficient raw samples')
    check(np.array_equal(t,labels.sim_time_ns.to_numpy(np.int64)),'Flight/labels clock mismatch')
    dt=int(t[1]-t[0]);check(dt in (5_000_000,10_000_000) and np.all(np.diff(t)==dt),'Nonuniform/duplicate/backward sample clock')
    check(abs(1e9/dt-float(row['declared_csv_hz']))<1e-8,'Raw sample frequency mismatch')
    low,high=reference-1_000_000_000,reference+2_000_000_000
    mask=(t>=low)&(t<high);check(mask.sum()==(high-low)//dt,'Incomplete [-1,2) second raw interval')
    quality_check(d.loc[mask])
    truth=(t[mask]>=reference)[:,None]*expected[None,:]
    check(np.array_equal(labels.loc[mask,LABELS].to_numpy(float),truth),'Raw fault labels disagree with metadata/onset')
    check((labels.loc[mask,'label_valid']==1).all(),'Invalid raw label rows')
    check(np.array_equal(labels.loc[mask,'fault_count'].to_numpy(),truth.sum(axis=1)),'Raw fault_count mismatch')
    factor=10_000_000//dt
    d=d.iloc[::factor].reset_index(drop=True);labels=labels.iloc[::factor].reset_index(drop=True)
    t=d.sim_time_ns.to_numpy(np.int64)
    # Rebuild evaluation endpoints from the raw sample grid, never from a cache.
    ends=np.arange(49,len(d),10)
    ends=ends[(t[ends-49]>=low)&(t[ends]<high)]
    check(len(ends)>=25 and len(ends)==int(expected_audit['windows']),'Rebuilt window count mismatch')
    endpoints=t[ends]
    first=int(endpoints[0])-57*10_000_000;last=int(endpoints[-1])
    history=d[(d.sim_time_ns>=first)&(d.sim_time_ns<=last)].copy()
    quality_check(history)
    common,motors,response=aggregate(history,endpoints)
    rf=np.stack([window_features(d.iloc[e-49:e+1]) for e in ends])
    records=[];origins=[]
    for e in ends:
        cross=bool(t[e-49]<reference<=t[e] and expected.any())
        if row.get('dataset') in ('source','double'):
            r={k:row[k] for k in ('dataset','run_id','maneuver','condition','legacy_split')}
        else:r={k:row[k] for k in ('run_id','split','maneuver','condition')}
        r.update(window_last_ns=int(t[e]),time_s=float((t[e]-reference)/1e9))
        if 'dataset' not in r:r['crosses_onset']=cross
        r.update(zip(YCOLS,labels.loc[e,LABELS].to_numpy(np.int8).tolist()))
        records.append(r);origins.append({'run_id':row['run_id'],'window_first_ns':int(t[e-49]),'window_last_ns':int(t[e]),'crosses_onset':cross,'reference_ns':reference})
    audit={'run_id':row['run_id'],'windows':len(ends),'metadata_sha256':hashes['metadata_path'],
           'flight_sha256':hashes['flight_path'],'labels_sha256':hashes['labels_path'],
           'native_csv_hz':1e9/dt,'output_hz':100,'transition_windows':sum(x['crosses_onset'] for x in origins),
           'minimum_height_m':float(history.height_relative_m.min())}
    if 'transition_windows' in expected_audit:
        check(audit['transition_windows']==int(expected_audit['transition_windows']),'Transition window count changed')
    return records,origins,(common,motors,response),rf,history,audit

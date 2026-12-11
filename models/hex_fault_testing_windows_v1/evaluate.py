"""Locked evaluation: source holdout + all double faults, no fitting or tuning.

The accompanying training_core.py is the byte-identical preprocessing/model
implementation used by the supplied Windows training package.
"""
from __future__ import annotations
import argparse
import copy
import html
import io
import json
import os
import platform
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PureWindowsPath

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits
import training_core as core

ROOT = Path(__file__).resolve().parent
KINDS = ['LR', 'RBF_SVM', 'RF']
PAIRS = [f'motors_{i}_{j}' for i in range(1, 7) for j in range(i + 1, 7)]
PCOLS = [f'pred_m{i}' for i in range(1, 7)]
PROTOCOL = {
    'version': 'locked_test_v1', 'window_samples': 50, 'input_hz': 100,
    'stride_samples': 10, 'segment_start_s': -1.0, 'segment_end_s': 2.0,
    'stable_duration_s': 0.2, 'bootstrap_repetitions': 2000, 'seed': 42,
    'primary_accuracy': 'equal-trial mean of exact-set window accuracy at 0 <= endpoint < 2 s',
    'macro_f1': 'six motor-positive F1 values, trial-balanced window weights',
    'stable_identification': 'first completion of >=0.2 s uninterrupted correct outputs; no retrospective backdating',
    'normal_fpr': 'any predicted fault / normal-state windows, equal-trial weights',
    'quality_failures': 'abort entire evaluation; never silently omit trials',
    'clock': 'causal windows; stride anchored to first CSV row, not fault onset',
    'legacy_data': 'previously examined data; existing test/dev partition retained, not a new blind test',
    'fit_or_threshold_selection_on_test': False,
    'latency_scope': 'recorded simulation timestamps, not deployed end-to-end latency',
}


def bits(condition):
    allowed = core.CONDITIONS + PAIRS
    core.require(condition in allowed, f'Unknown condition: {condition}')
    motors = [] if condition == 'healthy' else [int(x) for x in condition.split('_')[1:]]
    return np.array([int(i in motors) for i in range(1, 7)], dtype=np.int8)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', lineterminator='\n')


def locate_training_run(explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
    else:
        training = ROOT.parent / 'hex_fault_training_windows_v1'
        latest = training / 'latest_run.txt'
        core.require(latest.is_file(), '학습 결과를 찾지 못했습니다. --train-run 으로 runs 아래 결과 폴더를 지정하세요.')
        path = Path(latest.read_text(encoding='utf-8-sig').strip())
        if not path.is_absolute():
            path = training / path
        path = path.resolve()
    core.require((path / 'model_lock.json').is_file(), f'model_lock.json 없음: {path}')
    return path


def load_locked(run, jobs):
    lock = read_json(run / 'model_lock.json')
    identity = read_json(run / 'run_identity.json')
    prepared = read_json(run / 'prepared.json')
    core.require(core.hash_file(ROOT / 'training_core.py') == identity['script_sha256'], '학습 코드 버전이 다릅니다. 현재 패키지와 호환되는 결과가 필요합니다.')
    core.require(core.hash_file(run / 'split_manifest.csv') == lock['source_trial_splits_sha256'], '학습 분할 파일 해시 불일치')
    core.require(identity['config'] == lock['config'], '학습 설정 불일치')
    core.require(identity['sklearn'] == sklearn.__version__, 'scikit-learn 버전 불일치. 기존 학습 .venv를 사용하세요.')
    core.require(prepared['source_test_csv_read'] is False and prepared['double_data_read'] is False, '학습/검증 결과의 데이터 사용 선언 불일치')
    manifest = pd.read_csv(run / 'split_manifest.csv')
    core.require(manifest.split.value_counts().to_dict() == {'train': 504, 'validation': 112, 'source_test_reserved': 112}, '학습 분할 수 불일치')
    core.require(manifest.run_id.nunique() == 728 and not manifest.duplicated(['maneuver', 'condition', 'trial_index']).any(), '학습 manifest 중복')
    models = {}
    for kind in KINDS:
        spec = lock['models'][kind]
        file = (run / spec['file']).resolve()
        core.require(file.is_relative_to(run.resolve()), '모델 경로가 학습 결과 밖입니다')
        core.require(core.hash_file(file) == spec['sha256'], f'{kind} 모델 해시 불일치')
        model = joblib.load(file)  # User-generated local models only.
        core.require(model['model_kind'] == kind and model['features'] == core.FEATURES and model['signals'] == core.SIGNALS, '모델 특징 계약 불일치')
        core.require(model['config'] == lock['config'] and model['threshold'] == lock['config']['thresholds'][kind], '모델 설정 또는 임계값 불일치')
        core.require(model['fingerprint'] == prepared['fingerprint'], '모델 학습 fingerprint 불일치')
        core.require(model['trained_on'] == 'normal_and_single_fault_train_trials_only', '학습 데이터 선언 불일치')
        if kind == 'RF':
            for estimator in model['estimators']:
                estimator.n_jobs = jobs  # Scheduling only, not a learned setting.
        models[kind] = model
    return models, manifest, lock, identity


def metadata_row(path, maneuver, dataset):
    raw = path.read_bytes()
    m = json.loads(raw)
    if dataset == 'source':
        expected, phase, ref = core.validate_metadata(m, maneuver)
    else:
        core.require(m['condition'] in PAIRS, f'이중고장 condition 오류: {m["condition"]}')
        expected = bits(m['condition'])
        core.require(m['parameters']['maneuver'] == maneuver, '기동 불일치')
        core.require(m.get('dataset_valid') is True and m.get('label_valid') is True, '무효 이중고장 trial')
        core.require(not m.get('writer_error') and int(m.get('dropped_records', 0)) == 0, '기록 오류/누락')
        core.require(m.get('actual_phase_matches_requested') is True, '실제 고장 구간 불일치')
        core.require(m.get('fault_applied_ns') is not None, '실제 고장 적용 시각 없음')
        core.require(m.get('motor_health_requested') == (1 - expected).tolist(), '모터 조합 불일치')
        phase, ref = int(m['actual_phase']), int(m['fault_applied_ns'])
        core.require(phase in (1, 2, 3, 4), 'phase 오류')
        core.require(int(m['analysis_end_ns']) >= ref + 2_000_000_000, '고장 후 2초 관측 미완료')
    return {'dataset': dataset, 'maneuver': maneuver, 'condition': m['condition'],
            'trial_index': int(m['parameters']['trial_index']), 'phase': phase, 'run_id': str(m['run_id']),
            'reference_ns': ref, 'declared_csv_hz': float(m['parameters']['csv_rate_hz']),
            'metadata_path': str(path), 'metadata_sha256': core.digest(raw),
            'flight_path': str(core.sibling_file(path, m, 'flight_data.csv')),
            'labels_path': str(core.sibling_file(path, m, 'labels.csv')),
            'split': 'source_test_reserved' if dataset == 'source' else 'double_test_all',
            'legacy_split': 'not_applicable'}


def relocate(old_path, root, maneuver):
    # Preserve the full relative path, including long Windows trial names.
    parts = list(PureWindowsPath(str(old_path)).parts)
    indices = [i for i, p in enumerate(parts) if p == maneuver]
    core.require(len(indices) == 1, f'manifest 경로를 재배치할 수 없습니다: {old_path}')
    return core.source_path(root.joinpath(*parts[indices[0]:]))


def inventory(root, original, out):
    rows, errors = [], []
    for r in original[original.split == 'source_test_reserved'].to_dict('records'):
        try:
            path = relocate(r['metadata_path'], root, r['maneuver'])
            found = metadata_row(path, r['maneuver'], 'source')
            for key in ['run_id', 'condition', 'phase', 'trial_index', 'reference_ns', 'metadata_sha256']:
                core.require(found[key] == r[key], f'학습 때 보류한 시험 데이터와 다릅니다: {key}')
            folder = core.source_path(root / r['maneuver']).resolve()
            core.require(all(Path(found[k]).resolve().is_relative_to(folder) for k in ['flight_path', 'labels_path']), '데이터 폴더 밖 참조')
            rows.append(found)
        except (core.DataError, KeyError, ValueError, TypeError, OSError) as exc:
            errors.append({'path': r['metadata_path'], 'error': str(exc)})
    for maneuver in ['hover', 'figure8']:
        folder = core.source_path(root / f'{maneuver}_double')
        known = set()
        paths = sorted(folder.rglob('*__metadata.json')) if folder.is_dir() else []
        if not paths:
            errors.append({'path': str(folder), 'error': '이중고장 metadata 없음'})
        for path in paths:
            try:
                r = metadata_row(path, maneuver, 'double')
                core.require(all(Path(r[k]).resolve().is_relative_to(folder.resolve()) for k in ['flight_path', 'labels_path']), '이중고장 폴더 밖 참조')
                known.add(Path(r['flight_path']).resolve())
                rows.append(r)
            except (core.DataError, KeyError, ValueError, TypeError, OSError) as exc:
                errors.append({'path': str(path), 'error': str(exc)})
        for path in folder.rglob('*__flight_data.csv'):
            if path.resolve() not in known:
                errors.append({'path': str(path), 'error': '유효한 metadata 없는 CSV. 실패/백업/중복 trial 확인'})
    frame = pd.DataFrame(rows)
    if len(frame):
        for keys in [['run_id'], ['dataset', 'maneuver', 'condition', 'trial_index'], ['flight_path']]:
            if frame.duplicated(keys).any():
                errors.append({'path': 'manifest', 'error': f'중복: {keys}'})
        trained_ids = set(original.loc[original.split.isin(['train', 'validation']), 'run_id'])
        core.require(not set(frame.run_id) & trained_ids, '학습/검증 trial이 시험에 포함됨')
        for maneuver in ['hover', 'figure8']:
            for condition in PAIRS:
                g = frame[(frame.dataset == 'double') & (frame.maneuver == maneuver) & (frame.condition == condition)]
                if sorted(g.trial_index.tolist()) != list(range(24)) or g.phase.value_counts().to_dict() != {p: 6 for p in range(1, 5)}:
                    errors.append({'path': f'{maneuver}_double/{condition}', 'error': '0~23 각각 1회, phase별 6회 필요'})
        # Recover the exact old 480-test / 240-dev grouping, not a new split.
        legacy = pd.read_csv(ROOT / 'legacy_test_reference.csv')
        for r in legacy.to_dict('records'):
            found = frame[(frame.dataset == 'double') & (frame.maneuver == r['maneuver']) &
                          (frame.condition == r['condition']) & (frame.trial_index == r['trial_index'])]
            if len(found) != 1 or found.iloc[0].run_id != r['run_id'] or found.iloc[0].phase != r['phase']:
                errors.append({'path': str(r), 'error': '이전 시험 480회 목록과 다릅니다. 재수집/누락 여부 확인'})
        double_mask = frame.dataset == 'double'
        frame.loc[double_mask, 'legacy_split'] = np.where(frame.loc[double_mask, 'run_id'].isin(legacy.run_id), 'test480', 'dev240')
    write_csv(pd.DataFrame(errors, columns=['path', 'error']), out / 'inventory_errors.csv')
    core.require(not errors, f'목록 검사 실패 {len(errors)}건. inventory_errors.csv 확인')
    core.require(len(frame) == 832 and frame.dataset.value_counts().to_dict() == {'double': 720, 'source': 112}, '시험 횟수 불일치')
    frame = frame.sort_values(['dataset', 'maneuver', 'condition', 'trial_index']).reset_index(drop=True)
    write_csv(frame, out / 'test_manifest.csv')
    return frame


def read_trial(row, cfg):
    flight_bytes = Path(row['flight_path']).read_bytes()
    label_bytes = Path(row['labels_path']).read_bytes()
    d = pd.read_csv(io.BytesIO(flight_bytes), usecols=core.FLIGHT_COLS)
    labels = pd.read_csv(io.BytesIO(label_bytes), usecols=['sim_time_ns', 'label_valid', 'fault_count', *core.LABELS])
    t = d.sim_time_ns.to_numpy(np.int64)
    core.require(len(t) >= 50 and np.all(np.diff(t) > 0), 'CSV 시간 역행/중복/부족')
    core.require(np.array_equal(t, labels.sim_time_ns.to_numpy(np.int64)), 'flight/labels 시간축 불일치')
    dt = int(t[1] - t[0])
    core.require(dt in (5_000_000, 10_000_000) and np.all(np.diff(t) == dt), 'CSV는 균일한 100/200 Hz여야 합니다')
    core.require(abs(1e9 / dt - row['declared_csv_hz']) < 1e-6, 'metadata/CSV 주기 불일치')
    ref = int(row['reference_ns'])
    low, high = ref - 1_000_000_000, ref + 2_000_000_000
    mask = (t >= low) & (t < high)
    core.require(mask.sum() == (high - low) // dt, '[-1,2)초 데이터 불완전')
    core.quality_check(d.loc[mask], cfg)
    expected = bits(row['condition'])
    truth = labels.loc[mask, core.LABELS].to_numpy(float)
    core.require(np.isfinite(truth).all() and np.isin(truth, [0, 1]).all(), 'label 값 오류')
    expected_truth = (t[mask] >= ref)[:, None] * expected[None, :]
    core.require(np.array_equal(truth, expected_truth), '실제 고장 시각/모터와 label 불일치')
    core.require((labels.loc[mask, 'label_valid'] == 1).all(), '무효 label 포함')
    core.require(np.array_equal(labels.loc[mask, 'fault_count'], expected_truth.sum(axis=1)), 'fault_count 불일치')
    factor = 10_000_000 // dt
    d, labels = d.iloc[::factor].reset_index(drop=True), labels.iloc[::factor].reset_index(drop=True)
    t = d.sim_time_ns.to_numpy(np.int64)
    x = d[core.SIGNALS].to_numpy(float)
    y = labels[core.LABELS].to_numpy(np.int8)
    ends = np.arange(49, len(t), PROTOCOL['stride_samples'])
    ends = ends[(t[ends - 49] >= low) & (t[ends] < high)]
    core.require(len(ends) >= 25, '윈도우 부족')
    records = []
    keys = ['dataset', 'maneuver', 'condition', 'trial_index', 'phase', 'run_id', 'legacy_split']
    for end in ends:
        r = {k: row[k] for k in keys}
        r.update(window_first_ns=int(t[end - 49]), window_last_ns=int(t[end]),
                 relative_ns=int(t[end] - ref), time_s=float((t[end] - ref) / 1e9),
                 crosses_onset=bool(t[end - 49] < ref <= t[end] and expected.any()))
        r.update(zip(core.FEATURES, core.calculate_features(x[end - 49:end + 1])))
        r.update(zip(core.YCOLS, y[end].astype(int)))
        records.append(r)
    audit = {'run_id': row['run_id'], 'dataset': row['dataset'], 'native_csv_hz': 1e9 / dt,
             'output_hz': 100, 'windows': len(records), 'flight_sha256': core.digest(flight_bytes),
             'labels_sha256': core.digest(label_bytes),
             'min_height_m': float(d.loc[(t >= low) & (t < high), 'height_relative_m'].min())}
    return records, audit


def prepare(manifest, cfg, run, out, jobs, log):
    features, audits, errors = [], [], []
    def work(row):
        try:
            return row, read_trial(row, cfg), None
        except Exception as exc:
            return row, None, str(exc)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for number, (row, result, error) in enumerate(pool.map(work, manifest.to_dict('records')), 1):
            if error:
                errors.append({'run_id': row['run_id'], 'path': row['flight_path'], 'error': error})
            else:
                f, audit = result
                features.extend(f)
                audits.append(audit)
            if number % 40 == 0 or number == len(manifest):
                log(f'시험 전처리 {number}/{len(manifest)} | 오류={len(errors)}')
    ad = pd.DataFrame(audits)
    if len(ad):
        old = pd.read_csv(run / 'input_audit.csv')
        if ad.flight_sha256.duplicated().any() or set(ad.flight_sha256) & set(old.flight_sha256):
            errors.append({'run_id': 'duplicate', 'path': '', 'error': '다른 시험 또는 학습/검증 trial과 동일한 flight CSV'})
    write_csv(ad, out / 'input_audit.csv')
    write_csv(pd.DataFrame(errors, columns=['run_id', 'path', 'error']), out / 'preprocessing_errors.csv')
    core.require(not errors, f'전처리 오류 {len(errors)}건. preprocessing_errors.csv 확인. 자동 제외 없음.')
    f = pd.DataFrame(features)
    core.require(f.run_id.nunique() == len(manifest), '시험 trial 누락')
    core.require(np.isfinite(f[core.FEATURES].to_numpy()).all(), '특징 NaN/Inf')
    return f


def first_time(t, good):
    indices = np.flatnonzero(good)
    return float(t[indices[0]] / 1e9) if len(indices) else np.nan


def stable_time(t, good):
    start = None
    for i, okay in enumerate(good):
        if not okay:
            start = None
            continue
        if start is None or (i > 0 and t[i] - t[i - 1] != 100_000_000):
            start = i
        if t[i] - t[start] >= 200_000_000:
            return float(t[i] / 1e9)
    return np.nan


def trial_metrics(predictions):
    rows = []
    for run_id, g in predictions.groupby('run_id', sort=True):
        g = g.sort_values('relative_ns')
        post = g[g.relative_ns >= 0]
        y, p = post[core.YCOLS].to_numpy(int), post[PCOLS].to_numpy(int)
        exact = np.all(y == p, axis=1)
        t = post.relative_ns.to_numpy(np.int64)
        fault = g.iloc[0].condition != 'healthy'
        normal = g[core.YCOLS].sum(axis=1).to_numpy() == 0
        normal_pred = g[PCOLS].to_numpy(int)[normal].any(axis=1)
        r = {k: g.iloc[0][k] for k in ['model', 'dataset', 'maneuver', 'condition', 'trial_index', 'phase', 'legacy_split']}
        r.update(run_id=run_id, post_windows=len(post), exact_accuracy=float(exact.mean()),
                 late_exact_accuracy=float(exact[t >= 500_000_000].mean()),
                 normal_windows=int(normal.sum()), normal_any_fault_fpr=float(normal_pred.mean()) if normal.any() else np.nan,
                 pre_onset_alarm=bool(g.loc[g.relative_ns < 0, PCOLS].to_numpy(int).any()),
                 true_fault=fault, detection_latency_s=first_time(t, p.any(axis=1)) if fault else np.nan,
                 identification_latency_s=first_time(t, exact) if fault else np.nan,
                 stable_identification_latency_s=stable_time(t, exact) if fault else np.nan)
        r['detected'] = bool(fault and np.isfinite(r['detection_latency_s']))
        r['identified'] = bool(fault and np.isfinite(r['identification_latency_s']))
        r['stable_identified'] = bool(fault and np.isfinite(r['stable_identification_latency_s']))
        rows.append(r)
    return pd.DataFrame(rows)


def bootstrap_mean(trials, column):
    # Resample whole trials within maneuver x condition; overlapping windows
    # never become independent sampling units.
    rng = np.random.default_rng(PROTOCOL['seed'])
    draws = np.zeros(PROTOCOL['bootstrap_repetitions'])
    n = 0
    for _, g in trials.groupby(['maneuver', 'condition'], sort=True):
        values = g[column].dropna().to_numpy(float)
        if len(values):
            draws += values[rng.integers(len(values), size=(len(draws), len(values)))].sum(axis=1)
            n += len(values)
    return np.quantile(draws / n, [.025, .975]).tolist() if n else [np.nan, np.nan]


def scopes(frame):
    yield 'source_test112', frame[frame.dataset == 'source']
    yield 'double_all720', frame[frame.dataset == 'double']
    yield 'double_legacy_test480', frame[(frame.dataset == 'double') & (frame.legacy_split == 'test480')]
    yield 'double_legacy_dev240', frame[(frame.dataset == 'double') & (frame.legacy_split == 'dev240')]


def summarize(predictions, trials):
    summary, motors = [], []
    for scope, scoped in scopes(predictions):
        for maneuver in ['all', 'hover', 'figure8']:
            p = scoped if maneuver == 'all' else scoped[scoped.maneuver == maneuver]
            if not len(p):
                continue
            tr = trials[trials.run_id.isin(p.run_id)]
            post = p[p.relative_ns >= 0]
            weights = 1 / post.groupby('run_id').run_id.transform('size').to_numpy()
            y, pr = post[core.YCOLS].to_numpy(int), post[PCOLS].to_numpy(int)
            precision, recall, f1, support = precision_recall_fscore_support(y, pr, average=None, sample_weight=weights, zero_division=0)
            ci = bootstrap_mean(tr, 'exact_accuracy')
            fault = tr[tr.true_fault]
            r = {'model': p.iloc[0].model, 'scope': scope, 'maneuver': maneuver, 'trials': len(tr),
                 'post_windows': len(post), 'exact_accuracy': float(tr.exact_accuracy.mean()),
                 'exact_ci_low': ci[0], 'exact_ci_high': ci[1], 'pooled_window_exact_accuracy': float(np.all(y == pr, axis=1).mean()),
                 'late_exact_accuracy': float(tr.late_exact_accuracy.mean()), 'motor_macro_f1': float(f1.mean()),
                 'normal_windows': int(tr.normal_windows.sum()), 'normal_any_fault_fpr': float(tr.normal_any_fault_fpr.mean()),
                 'pre_onset_alarm_trial_rate': float(tr.pre_onset_alarm.mean()), 'fault_trials': len(fault)}
            for stem, flag, delay in [('detection', 'detected', 'detection_latency_s'),
                                      ('identification', 'identified', 'identification_latency_s'),
                                      ('stable_identification', 'stable_identified', 'stable_identification_latency_s')]:
                values = fault[delay].dropna()
                r[f'{stem}_successes'] = int(fault[flag].sum())
                r[f'{stem}_success_rate'] = float(fault[flag].mean()) if len(fault) else np.nan
                r[f'{stem}_median_s'] = float(values.median()) if len(values) else np.nan
                r[f'{stem}_p90_s'] = float(values.quantile(.9)) if len(values) else np.nan
            summary.append(r)
            for i in range(6):
                motors.append({'model': r['model'], 'scope': scope, 'maneuver': maneuver, 'motor': i + 1,
                               'precision': precision[i], 'recall': recall[i], 'f1': f1[i],
                               'positive_windows': int(y[:, i].sum()),
                               'tn': int(((y[:, i] == 0) & (pr[:, i] == 0)).sum()),
                               'fp': int(((y[:, i] == 0) & (pr[:, i] == 1)).sum()),
                               'fn': int(((y[:, i] == 1) & (pr[:, i] == 0)).sum()),
                               'tp': int(((y[:, i] == 1) & (pr[:, i] == 1)).sum())})
    return pd.DataFrame(summary), pd.DataFrame(motors)


def pair_summary(trials):
    rows = []
    for scope, scoped in scopes(trials):
        if not scope.startswith('double'):
            continue
        for (model, maneuver, condition), g in scoped.groupby(['model', 'maneuver', 'condition']):
            ci = bootstrap_mean(g, 'exact_accuracy')
            successful_delays = g.stable_identification_latency_s.dropna()
            rows.append({'model': model, 'scope': scope, 'maneuver': maneuver, 'condition': condition,
                         'trials': len(g), 'exact_accuracy': float(g.exact_accuracy.mean()),
                         'exact_ci_low': ci[0], 'exact_ci_high': ci[1],
                         'stable_identification_success_rate': float(g.stable_identified.mean()),
                         'stable_identification_median_s': float(successful_delays.median()) if len(successful_delays) else np.nan})
    return pd.DataFrame(rows)


def benchmark(models, features, raw_window, jobs):
    rows = []
    # One window at a time on this machine; no batch-throughput timing claim.
    idx = np.linspace(0, len(features) - 1, 30, dtype=int)
    x = features[core.FEATURES].to_numpy(float)
    durations = []
    for _ in range(40):
        start = time.perf_counter_ns()
        core.calculate_features(raw_window)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    for kind, original in models.items():
        model = copy.deepcopy(original)
        if kind == 'RF':
            for est in model['estimators']:
                est.n_jobs = 1  # Explicit deployment benchmark policy.
        for _ in range(3):
            core.predict_bundle(model, x[:1])
        inference, combined = [], []
        with threadpool_limits(limits=1):
            for i in idx:
                start = time.perf_counter_ns()
                core.predict_bundle(model, x[i:i + 1])
                inference.append((time.perf_counter_ns() - start) / 1e6)
                start = time.perf_counter_ns()
                vector = core.calculate_features(raw_window)[None, :]
                core.predict_bundle(model, vector)
                combined.append((time.perf_counter_ns() - start) / 1e6)
        rows.append({'model': kind, 'single_window_repetitions': len(idx), 'inference_threads': 1,
                     'feature_median_ms': float(np.median(durations)),
                     'inference_median_ms': float(np.median(inference)), 'inference_p95_ms': float(np.percentile(inference, 95)),
                     'feature_plus_inference_median_ms': float(np.median(combined)),
                     'feature_plus_inference_p95_ms': float(np.percentile(combined, 95)),
                     'fraction_over_100ms': float(np.mean(np.array(combined) > 100)),
                     'excludes': 'sensor/ROS transport, CSV loading, quality checks, scheduling; not an end-to-end guarantee'})
    return pd.DataFrame(rows)


def report(out, summary, pairs, runtime, lock):
    columns = ['model', 'scope', 'maneuver', 'trials', 'exact_accuracy', 'motor_macro_f1',
               'normal_any_fault_fpr', 'stable_identification_success_rate',
               'stable_identification_median_s', 'stable_identification_p90_s']
    table = summary[(summary.scope.isin(['source_test112', 'double_all720']))][columns]
    pics = ['double_pair_heatmap_hover.png', 'double_pair_heatmap_figure8.png',
            'double_pair_stable_success.png', 'time_accuracy_double.png',
            'time_accuracy_source.png', 'motor_recall_double.png', 'source_confusion.png',
            'double_confusion_hover.png', 'double_confusion_figure8.png', 'latency_summary.png']
    figures = ''.join(f'<figure><img src="figures/{name}" alt="{html.escape(name)}"></figure>' for name in pics)
    doc = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Locked fault diagnosis evaluation</title>
<style>body{{font-family:Arial,"Malgun Gothic",sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;line-height:1.65;color:#222}}table{{border-collapse:collapse;font-size:13px;width:100%}}th,td{{padding:7px;border-bottom:1px solid #ddd;text-align:right}}th{{background:#f3f4f5}}img{{max-width:100%}}.scroll{{overflow:auto}}figure{{margin:35px 0}}code{{background:#f1f1f1}}</style>
<h1>고정 모델 시험 결과</h1><p>정상·단일고장 시험 112회 + 이중고장 720회. LR / RBF SVM / RF 모두 동일한 시험 비행 사용.</p>
<p>추가 학습, 스케일러 재학습, 임계값 조정, top-2 강제 선택 없음. 이전 480회·240회 구분도 CSV에 보존합니다. 이중고장 자료는 이전에 분석한 이력이 있으므로 새로운 블라인드 시험으로 표현하지 않습니다.</p>
<h2>평가 기준</h2><p>100 Hz, 최근 50샘플(명목상 0.5초), 0.1초 갱신. 모든 모델에 같은 CSV 시작 시계 적용.
고장 후 [0,2)초의 각 출력에서 6비트가 모두 맞아야 정답입니다. 먼저 비행별 정답 비율을 구한 뒤 비행에 같은 가중치를 주어 평균합니다.
<code>pooled_window_exact_accuracy</code>에는 전체 윈도우를 합친 기존 방식도 기록합니다. Macro-F1은 모터별 고장 F1 6개 평균이며 비행별 총 가중치를 같게 줍니다.</p>
<p>오경보율은 고장 전 정상 윈도우와 healthy trial의 정상 윈도우에서 계산합니다. 정상 비행의 기준시각은 고장 주입 없이 예약된 기준시각입니다.
최초 감지: 고장 후 처음 non-empty 출력. 최초 식별: 처음 정확한 집합. 지속 식별: 정답 출력이 0.2초 연속 유지된 마지막 확인 시각(0.1초 간격이면 3회 연속).
지속 식별도 이후 영구적인 수렴을 보장하지 않으며 시간별 정확도 곡선으로 재오류를 확인합니다.</p>
<p>지연은 성공한 비행만의 중앙값·90백분위수이며 성공률을 함께 봐야 합니다. 실패는 2초로 치환하지 않고 NaN과 실패 플래그로 남깁니다.
정답 유지 조건은 모델 출력을 수정하는 필터가 아니라 평가 규칙입니다. 고장 전 오경보는 별도 기록하며 첫 감지 시간은 고장 이후만 셉니다.</p>
<p>신뢰구간: 기동×조합 내 비행 단위 bootstrap 2,000회. 겹치는 윈도우를 독립 표본으로 간주하지 않습니다. 같은 시뮬레이션 조건에 대한 반복이며 다른 기체·현실 환경 일반화를 보장하지 않습니다.</p>
<h2>주 결과</h2><div class="scroll">{table.to_html(index=False,float_format=lambda x:f'{x:.4f}',na_rep='—')}</div>
{figures}<h2>계산 시간: 현재 PC, 단일 윈도우, 단일 스레드</h2><div class="scroll">{runtime.to_html(index=False,float_format=lambda x:f'{x:.3f}',na_rep='—')}</div>
<p>위 계산 시간은 CSV 로딩·통신·스케줄링·품질검사를 제외한 특징 계산/추론 시간입니다. 진단 지연은 기록된 시뮬레이션 시간 기준이며 실제 장치 전체 지연과 구분합니다.</p>
<p>CSV: test_summary.csv, trial_metrics.csv, pair_metrics.csv, motor_metrics.csv, time_accuracy.csv, predictions_*.csv.gz.
히트맵 색상은 모두 0~100%로 고정. PNG 300 dpi와 PDF/SVG를 figures 폴더에 저장합니다.</p></html>'''
    (out / 'report.html').write_text(doc, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path.home() / 'Downloads')
    parser.add_argument('--train-run', help='Folder containing model_lock.json and models/')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / 'test_runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = out.resolve()
    core.require(not out.exists() or not any(out.iterdir()), '결과 폴더가 비어 있지 않습니다. 다른 --out을 사용하세요.')
    out.mkdir(parents=True, exist_ok=True)
    log = core.Log(out / 'run.log')
    try:
        core.require(1 <= args.jobs <= 16, '--jobs는 1~16')
        run = locate_training_run(args.train_run)
        log(f'모델: {run} | 시험 데이터: {args.data_root.resolve()} | 결과: {out}')
        models, original, lock, identity = load_locked(run, args.jobs)
        cfg = lock['config']
        # Previous config reserved 0.01 s replay; the accepted primary protocol
        # now fixes 0.1 s. The model/training config remains byte-for-byte intact.
        core.write_json(out / 'evaluation_protocol.json', {**PROTOCOL,
            'training_future_replay_stride_samples': cfg.get('future_replay_stride_samples'),
            'actual_evaluation_stride_samples': 10, 'training_model_lock': lock,
            'evaluation_code_sha256': core.hash_file(Path(__file__)),
            'plot_code_sha256': core.hash_file(ROOT / 'evaluation_plots.py'),
            'legacy_reference_sha256': core.hash_file(ROOT / 'legacy_test_reference.csv'),
            'python': platform.python_version(), 'sklearn': sklearn.__version__, 'platform': platform.platform()})
        manifest = inventory(args.data_root.resolve(), original, out)
        log('목록 통과: 정상·단일 시험 112회 / 이중고장 720회. 모델 고정, 추가 학습 없음.')
        features = prepare(manifest, cfg, run, out, args.jobs, log)
        summaries, motors, trials, predictions = [], [], [], []
        x = features[core.FEATURES].to_numpy(float)
        for kind in KINDS:
            log(f'{kind}: 시험 추론 및 지표 계산')
            with threadpool_limits(limits=1):
                score, pred = core.predict_bundle(models[kind], x)
            p = features.drop(columns=core.FEATURES).copy()
            p.insert(0, 'model', kind)
            for j in range(6):
                p[f'score_m{j + 1}'] = score[:, j]
                p[f'pred_m{j + 1}'] = pred[:, j]
            p['exact_correct'] = np.all(p[core.YCOLS].to_numpy(int) == pred, axis=1)
            p.to_csv(out / f'predictions_{kind}.csv.gz', index=False, compression='gzip')
            tr = trial_metrics(p)
            s, m = summarize(p, tr)
            predictions.append(p); trials.append(tr); summaries.append(s); motors.append(m)
        summary, motor, trial = pd.concat(summaries, ignore_index=True), pd.concat(motors, ignore_index=True), pd.concat(trials, ignore_index=True)
        prediction = pd.concat(predictions, ignore_index=True)
        pair = pair_summary(trial)
        for name, frame in [('test_summary', summary), ('motor_metrics', motor), ('trial_metrics', trial), ('pair_metrics', pair)]:
            write_csv(frame, out / f'{name}.csv')
        log('단일 윈도우 계산 시간 측정 및 그림 작성')
        first = features.iloc[0]
        source = manifest[manifest.run_id == first.run_id].iloc[0]
        raw = pd.read_csv(source.flight_path, usecols=['sim_time_ns', *core.SIGNALS])
        raw = raw[(raw.sim_time_ns >= first.window_first_ns) & (raw.sim_time_ns <= first.window_last_ns)]
        factor = int(round(float(source.declared_csv_hz) / 100))
        raw_window = raw.iloc[::factor][core.SIGNALS].to_numpy(float)
        runtime = benchmark(models, features, raw_window, args.jobs)
        write_csv(runtime, out / 'runtime_benchmark.csv')
        from evaluation_plots import make_plots
        make_plots(prediction, trial, summary, pair, motor, out)
        report(out, summary, pair, runtime, lock)
        for spec in lock['models'].values():
            core.require(core.hash_file(run / spec['file']) == spec['sha256'], '시험 중 모델 파일 변경 발견')
        core.write_json(out / 'completion.json', {'completed': True, 'source_trials': 112, 'double_trials': 720,
            'models_unchanged': True, 'models_refitted': False, 'thresholds_retuned': False,
            'evaluated_at': datetime.now().astimezone().isoformat()})
        (ROOT / 'latest_test_run.txt').write_text(str(out), encoding='utf-8')
        log(f'완료. 보고서: {out / "report.html"}')
        log(f'공유 파일: {out / "test_review_results.zip"}')
        with zipfile.ZipFile(out / 'test_review_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.rglob('*')):
                if path.is_file() and path.suffix not in ['.zip', '.pdf', '.svg']:
                    z.write(path, str(path.relative_to(out)))
        return 0
    except Exception as exc:
        (out / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        log(f'중단: {exc}\n상세: {out / "error.txt"}')
        return 1
    finally:
        log.file.close()


if __name__ == '__main__':
    raise SystemExit(main())

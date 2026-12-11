#!/usr/bin/env python3
"""Source-only, trial-disjoint training and validation. Never opens double data.

No PX4/ROS dependencies. The 36-feature contract is shared with inference.py.
All source-test flight/label CSVs are reserved and are not read by this program.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import html
import io
import itertools
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SIGNALS = ([f"motor_command_{i}" for i in range(1, 7)]
           + [f"rate_body_rad_s_{a}" for a in "xyz"]
           + [f"acc_body_m_s2_{a}" for a in "xyz"])
FEATURES = [f"{s}__{stat}" for s in SIGNALS for stat in ("mean", "std", "delta")]
LABELS = [f"fault_m{i}" for i in range(1, 7)]
YCOLS = [f"y{i}" for i in range(1, 7)]
TOPICS = ("motors", "rates", "acc", "position")
QUALITY_COLS = [f"{t}_{v}" for t in TOPICS for v in
                ("received", "fresh", "age_s", "timestamp_us", "received_sim_ns")]
FLIGHT_COLS = ["sim_time_ns", "height_relative_m", *SIGNALS, *QUALITY_COLS]
CONDITIONS = ["healthy"] + [f"motor_{i}" for i in range(1, 7)]


class DataError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise DataError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_model(path, value):
    temp = Path(path).with_name(Path(path).name + ".tmp")
    joblib.dump(value, temp, compress=3)
    temp.replace(path)


class Log:
    def __init__(self, path):
        self.file = Path(path).open("a", encoding="utf-8", buffering=1)

    def __call__(self, message):
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        self.file.write(line + "\n")


def find_data_root(explicit=None):
    if explicit:
        candidates = [Path(explicit).expanduser().resolve()]
    else:
        candidates = [ROOT.parent, Path.home() / "Downloads", Path.home() / "download",
                      Path.home() / "downloads", Path.home() / "다운로드"]
        try:
            xdg = subprocess.run(["xdg-user-dir", "DOWNLOAD"], capture_output=True,
                                 text=True, timeout=3, check=True).stdout.strip()
            if xdg:
                candidates.append(Path(xdg))
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
    matches = sorted({p.resolve() for p in candidates
                      if (p / "hover").is_dir() and (p / "figure8").is_dir()})
    require(len(matches) == 1,
            "hover와 figure8을 포함한 폴더를 하나로 확인할 수 없습니다. "
            "--data-root /home/minseo/Downloads 처럼 실제 경로를 지정하세요. "
            f"발견한 경로: {[str(p) for p in matches]}")
    return matches[0]


def windows_extended_path(value):
    """Enable long source paths without changing the user's registry."""
    if value.startswith("\\\\?\\"):
        return value
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def source_path(path):
    absolute = Path(path).absolute()
    return Path(windows_extended_path(str(absolute))) if os.name == "nt" else absolute


def write_or_verify_manifest(path, frame):
    # Stable LF bytes and UTF-8 are required for resume on Windows too.
    text = frame.to_csv(index=False, lineterminator="\n")
    if path.exists():
        require(path.read_text(encoding="utf-8") == text, "기존 실행과 원본 metadata/분할이 다릅니다")
    else:
        path.write_text(text, encoding="utf-8", newline="")
    return text


def sibling_file(meta_path, metadata, kind):
    # Metadata filenames can be basenames or old absolute paths. Read only siblings.
    name = metadata.get("files", {}).get(kind)
    if name:
        candidate = meta_path.parent / Path(name).name
    else:
        candidate = meta_path.with_name(meta_path.name.removesuffix("__metadata.json") + "__" + kind)
    require(candidate.is_file(), f"필수 파일 없음: {candidate}")
    return candidate.resolve()


def validate_metadata(m, expected_maneuver):
    p = m["parameters"]
    c = m["condition"]
    require(c in CONDITIONS, f"정상/단일 고장만 허용됩니다: {c}")
    require(p["maneuver"] == expected_maneuver, f"폴더와 기동 불일치: {p['maneuver']}")
    require(m.get("dataset_valid") is True and m.get("label_valid") is True,
            f"유효하지 않은 trial: dataset_valid={m.get('dataset_valid')}, label_valid={m.get('label_valid')}")
    require(not m.get("writer_error") and int(m.get("dropped_records", 0)) == 0,
            "수집 중 기록 오류 또는 누락 기록이 있습니다")
    expected = np.zeros(6, dtype=np.int8)
    if c != "healthy":
        expected[int(c.split("_")[1]) - 1] = 1
        require(m.get("actual_phase_matches_requested") is True, "실제 고장 구간 불일치")
        require(m.get("fault_applied_ns") is not None, "실제 고장 적용 시각 없음")
        phase = int(m["actual_phase"])
        reference = int(m["fault_applied_ns"])
    else:
        require(m.get("fault_applied_ns") is None, "정상 trial에 실제 고장 적용 기록이 있습니다")
        phase = int(m["requested_phase"])
        reference = int(m["fault_requested_ns"])
    require(m.get("motor_health_requested") == (1 - expected).tolist(), "요청한 고장 모터와 condition 불일치")
    require(phase in (1, 2, 3, 4), "phase는 1~4여야 합니다")
    require(int(m["analysis_end_ns"]) >= reference + 2_000_000_000, "고장 후 2초 관측이 완료되지 않았습니다")
    return expected, phase, reference


def inventory(data_root, cfg, out):
    records, errors = [], []
    # Deliberately never recurse into data_root itself or any *_double directory.
    for maneuver in cfg["source_maneuvers"]:
        folder = source_path(data_root / maneuver)
        require(folder.is_dir(), f"폴더 없음: {folder}")
        known_flight = set()
        metas = sorted(folder.rglob("*__metadata.json"))
        if not metas:
            errors.append({"path": str(folder), "error": "__metadata.json 파일 없음. CSV와 같은 trial의 metadata가 필요합니다."})
        for path in metas:
            try:
                b = path.read_bytes()
                m = json.loads(b)
                expected, phase, reference = validate_metadata(m, maneuver)
                flight = sibling_file(path, m, "flight_data.csv")
                labels = sibling_file(path, m, "labels.csv")
                require(flight.is_relative_to(folder.resolve()) and labels.is_relative_to(folder.resolve()),
                        "source 폴더 밖으로 연결된 파일은 허용되지 않습니다")
                known_flight.add(flight)
                records.append({"maneuver": maneuver, "condition": m["condition"],
                    "trial_index": int(m["parameters"]["trial_index"]), "phase": phase,
                    "run_id": str(m["run_id"]), "reference_ns": reference,
                    "metadata_path": str(path.resolve()), "metadata_sha256": digest(b),
                    "flight_path": str(flight), "labels_path": str(labels),
                    "declared_csv_hz": float(m["parameters"]["csv_rate_hz"])})
            except (DataError, KeyError, ValueError, TypeError, OSError) as exc:
                errors.append({"path": str(path), "error": str(exc)})
        for path in folder.rglob("*__flight_data.csv"):
            if path.resolve() not in known_flight:
                errors.append({"path": str(path), "error": "유효한 metadata와 연결되지 않은 CSV (백업/실패 trial/metadata 누락 확인)"})
    frame = pd.DataFrame(records)
    if len(frame):
        for key in (["maneuver", "condition", "trial_index"], ["run_id"], ["flight_path"]):
            bad = frame[frame.duplicated(key, keep=False)]
            if len(bad):
                errors.append({"path": "; ".join(bad.metadata_path.tolist()), "error": f"중복 trial: {key}"})
        for maneuver in cfg["source_maneuvers"]:
            for condition in CONDITIONS:
                g = frame[(frame.maneuver == maneuver) & (frame.condition == condition)]
                if sorted(g.trial_index.tolist()) != list(range(cfg["trials_per_condition"])):
                    errors.append({"path": f"{maneuver}/{condition}",
                                   "error": f"trial_index 0~51이 각각 1회 필요합니다. 발견={sorted(g.trial_index.tolist())}"})
                expected_count = sum(cfg["split_per_phase"].values())
                if g.phase.value_counts().to_dict() != {p: expected_count for p in range(1, 5)}:
                    errors.append({"path": f"{maneuver}/{condition}", "error": f"구간별 {expected_count}회 필요: {g.phase.value_counts().to_dict()}"})
    pd.DataFrame(errors, columns=["path", "error"]).to_csv(out / "inventory_errors.csv", index=False)
    require(not errors, f"데이터 목록 검사 실패 {len(errors)}건. {out / 'inventory_errors.csv'} 확인")
    return assign_splits(frame, cfg)


def assign_splits(frame, cfg):
    result = frame.copy()
    result["split"] = ""
    counts = cfg["split_per_phase"]
    for key, g in result.groupby(["maneuver", "condition", "phase"], sort=True):
        ranked = sorted(g.index, key=lambda idx: digest(
            f"{cfg['seed']}|{'|'.join(map(str, key))}|{int(g.loc[idx, 'trial_index'])}".encode()))
        require(len(ranked) == sum(counts.values()), f"분할할 구간 trial 수 오류: {key}")
        offset = 0
        for split in ("train", "validation", "source_test_reserved"):
            result.loc[ranked[offset:offset + counts[split]], "split"] = split
            offset += counts[split]
    return result.sort_values(["maneuver", "condition", "trial_index"]).reset_index(drop=True)


def calculate_features(window):
    x = np.asarray(window, dtype=float)
    require(x.ndim == 2 and x.shape[1] == 12 and len(x) == 50, "특징 계산은 50×12 입력이 필요합니다")
    require(np.isfinite(x).all(), "특징 입력에 NaN/Inf가 있습니다")
    return np.column_stack((x.mean(axis=0), x.std(axis=0, ddof=0), x[-1] - x[0])).reshape(-1)


def quality_check(frame, cfg):
    require(np.isfinite(frame[[*SIGNALS, "height_relative_m"]].to_numpy(float)).all(), "NaN/Inf in input or height")
    require((frame.height_relative_m >= cfg["minimum_height_m"]).all(), "분석 구간에 0.5 m 미만 고도 포함")
    for topic in TOPICS:
        require(((frame[f"{topic}_received"] == 1) & (frame[f"{topic}_fresh"] == 1)).all(), f"stale/missing topic: {topic}")
        ages = frame[f"{topic}_age_s"].to_numpy(float)
        require((np.isfinite(ages) & (ages >= 0) & (ages <= cfg["max_topic_age_s"] + 1e-9)).all(), f"invalid topic age: {topic}")
        pub = frame[f"{topic}_timestamp_us"].to_numpy(float)
        receipt = frame[f"{topic}_received_sim_ns"].to_numpy(float)
        t = frame.sim_time_ns.to_numpy(np.int64)
        require(np.isfinite(pub).all() and np.isfinite(receipt).all(), f"missing timestamps: {topic}")
        require(((pub * 1000 <= t) & (receipt <= t)).all(), f"future information in CSV: {topic}")


def read_windows(row, cfg):
    flight_bytes = Path(row["flight_path"]).read_bytes()
    label_bytes = Path(row["labels_path"]).read_bytes()
    d = pd.read_csv(io.BytesIO(flight_bytes), usecols=FLIGHT_COLS)
    labels = pd.read_csv(io.BytesIO(label_bytes), usecols=["sim_time_ns", "label_valid", "fault_count", *LABELS])
    t = d.sim_time_ns.to_numpy(np.int64)
    require(len(t) >= 50 and np.all(np.diff(t) > 0), "시간 역행/중복 또는 부족한 CSV")
    require(np.array_equal(t, labels.sim_time_ns.to_numpy(np.int64)), "flight/labels 시간축 불일치")
    steps = np.diff(t)
    dt = int(steps[0])
    require(np.all(steps == dt) and dt in (5_000_000, 10_000_000), "CSV가 균일한 100/200 Hz가 아닙니다")
    require(abs(1e9 / dt - row["declared_csv_hz"]) < 1e-6, "metadata와 실제 CSV 주기 불일치")
    ref = int(row["reference_ns"])
    low = ref + round(cfg["segment_start_s"] * 1e9)
    high = ref + round(cfg["segment_end_s"] * 1e9)
    # Check the full native-rate segment before any decimation.
    mask = (t >= low) & (t < high)
    require(mask.sum() == round((high - low) / dt), "[-1,2)초 분석 구간 불완전")
    quality_check(d.loc[mask], cfg)
    truth = labels.loc[mask, LABELS].to_numpy(float)
    require(np.isfinite(truth).all() and np.isin(truth, [0, 1]).all(), "잘못된 label 값")
    expected = np.zeros(6, dtype=int)
    if row["condition"] != "healthy":
        expected[int(row["condition"].split("_")[1]) - 1] = 1
    expected_truth = (t[mask] >= ref)[:, None] * expected[None, :]
    require(np.array_equal(truth, expected_truth), "CSV label과 metadata 실제 고장 적용 시각/모터 불일치")
    require((labels.loc[mask, "label_valid"] == 1).all(), "분석 구간에 무효 label 포함")
    require(np.array_equal(labels.loc[mask, "fault_count"].to_numpy(), expected_truth.sum(axis=1)), "fault_count 불일치")
    factor = 10_000_000 // dt
    d = d.iloc[::factor].reset_index(drop=True)
    labels = labels.iloc[::factor].reset_index(drop=True)
    t = d.sim_time_ns.to_numpy(np.int64)
    x = d[SIGNALS].to_numpy(float)
    y = labels[LABELS].to_numpy(np.int8)
    # Clock is anchored to the first CSV row, never reset at fault onset.
    w = cfg["window_samples"]
    ends = np.arange(w - 1, len(t), cfg["train_stride_samples"])
    ends = ends[(t[ends - w + 1] >= low) & (t[ends] < high)]
    require(len(ends) >= 25, "완전한 0.5초 윈도우가 부족합니다")
    result = []
    for end in ends:
        start = end - w + 1
        info = {k: row[k] for k in ("maneuver", "condition", "trial_index", "phase", "run_id", "split")}
        info.update(window_first_ns=int(t[start]), window_last_ns=int(t[end]),
                    window_end_relative_s=float((t[end] - ref) / 1e9),
                    crosses_onset=bool(t[start] < ref <= t[end] and expected.any()))
        info.update(dict(zip(FEATURES, calculate_features(x[start:end + 1]).tolist())))
        info.update(dict(zip(YCOLS, y[end].astype(int).tolist())))
        result.append(info)
    audit = {"run_id": row["run_id"], "split": row["split"], "native_csv_hz": 1e9 / dt,
             "output_hz": 100, "windows": len(result),
             "transition_windows": sum(r["crosses_onset"] for r in result),
             "flight_sha256": digest(flight_bytes), "labels_sha256": digest(label_bytes),
             "min_height_m": float(d.loc[(t >= low) & (t < high), "height_relative_m"].min())}
    return result, audit


def prepare_features(manifest, cfg, out, log):
    active = manifest[manifest.split.isin(["train", "validation"])]
    all_features, audits, errors = [], [], []
    for number, row in enumerate(active.to_dict("records"), 1):
        try:
            features, audit = read_windows(row, cfg)
            all_features.extend(features)
            audits.append(audit)
        except (DataError, KeyError, ValueError, TypeError, OSError) as exc:
            errors.append({"run_id": row["run_id"], "path": row["flight_path"], "error": str(exc)})
        if number % 20 == 0 or number == len(active):
            log(f"전처리 {number}/{len(active)} trials | windows={len(all_features)} | 오류={len(errors)}")
    ad = pd.DataFrame(audits)
    if len(ad) and ad.flight_sha256.duplicated().any():
        errors.append({"run_id": "duplicate", "path": "", "error": "서로 다른 trial의 flight CSV 내용이 동일합니다"})
    ad.to_csv(out / "input_audit.csv", index=False)
    pd.DataFrame(errors, columns=["run_id", "path", "error"]).to_csv(out / "preprocessing_errors.csv", index=False)
    require(not errors, f"전처리 검사 실패 {len(errors)}건. {out / 'preprocessing_errors.csv'} 확인. 데이터는 자동 제외하지 않았습니다.")
    features = pd.DataFrame(all_features)
    require(features.run_id.nunique() == len(active), "특징이 없는 trial이 있습니다")
    require(not set(features[features.split == "train"].run_id) & set(features[features.split == "validation"].run_id), "trial leakage")
    require(np.isfinite(features[FEATURES].to_numpy()).all(), "nonfinite feature")
    return features, ad


def candidate_grid(kind, cfg):
    keys = list(cfg["search"][kind])
    values = [cfg["search"][kind][k] for k in keys]
    result = []
    for point in itertools.product(*values):
        for cw in cfg["class_weights"]:
            result.append({**dict(zip(keys, point)), "class_weight": cw})
    return result


def fit_head(kind, params, cfg, x, y, jobs):
    spec = {**cfg["fixed"][kind], **params}
    if kind == "LR":
        estimator = LogisticRegression(**spec)
    elif kind == "RBF_SVM":
        estimator = SVC(**spec)
    else:
        estimator = RandomForestClassifier(**spec, random_state=cfg["seed"], n_jobs=jobs)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, y)
    bad = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    return estimator, bad


def fit_candidate(kind, params, cfg, x, y, jobs):
    scaler = StandardScaler().fit(x) if kind in ("LR", "RBF_SVM") else None
    scaled = scaler.transform(x) if scaler is not None else x
    for j in range(6):
        require(set(np.unique(y[:, j])) == {0, 1}, f"motor {j + 1} 학습 label에 두 클래스가 모두 필요합니다")
    if kind == "RF":
        fitted = [fit_head(kind, params, cfg, scaled, y[:, j], jobs) for j in range(6)]
    else:
        with parallel_config(backend="loky", n_jobs=jobs, inner_max_num_threads=1):
            fitted = Parallel()(delayed(fit_head)(kind, params, cfg, scaled, y[:, j], 1) for j in range(6))
    messages = [s for _, ws in fitted for s in ws]
    bundle = {"model_kind": kind, "params": params, "fixed_params": cfg["fixed"][kind],
              "scaler": scaler, "estimators": [item[0] for item in fitted],
              "signals": SIGNALS, "features": FEATURES, "threshold": cfg["thresholds"][kind],
              "config": cfg, "sklearn_version": sklearn.__version__,
              "trained_on": "normal_and_single_fault_train_trials_only"}
    return bundle, messages


def predict_bundle(bundle, x):
    x = np.asarray(x, dtype=float)
    require(x.ndim == 2 and x.shape[1] == 36 and np.isfinite(x).all(), "예측 특징은 유한한 N×36 배열이어야 합니다")
    z = bundle["scaler"].transform(x) if bundle["scaler"] is not None else x
    scores = []
    for model in bundle["estimators"]:
        if bundle["model_kind"] == "RBF_SVM":
            scores.append(model.decision_function(z))
        else:
            positive = list(model.classes_).index(1)
            scores.append(model.predict_proba(z)[:, positive])
    scores = np.column_stack(scores)
    return scores, (scores >= bundle["threshold"]).astype(np.int8)


def metrics(y, pred, maneuvers):
    result = {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
              "exact_set_accuracy": float(np.mean(np.all(y == pred, axis=1)))}
    healthy = y.sum(axis=1) == 0
    result["normal_windows"] = int(healthy.sum())
    result["healthy_any_fault_fpr"] = float(np.mean(pred[healthy].any(axis=1))) if healthy.any() else None
    for maneuver in ("hover", "figure8"):
        mask = healthy & (np.asarray(maneuvers) == maneuver)
        require(mask.any(), f"{maneuver} 검증 정상 윈도우가 없습니다")
        result[f"fpr_{maneuver}"] = float(pred[mask].any(axis=1).mean())
    result["worst_maneuver_fpr"] = max(result["fpr_hover"], result["fpr_figure8"])
    return result


def candidate_rank(record):
    m = record["metrics"]
    if record["meets_fpr_target"]:
        return (0, -m["macro_f1"], -m["exact_set_accuracy"], m["worst_maneuver_fpr"], record["candidate_index"])
    # If none qualifies, retain the lowest-FPR diagnostic model, visibly marked unqualified.
    return (1, m["worst_maneuver_fpr"], -m["macro_f1"], -m["exact_set_accuracy"], record["candidate_index"])


def train_models(features, cfg, out, fingerprint, jobs, log):
    train = features[features.split == "train"]
    val = features[features.split == "validation"]
    x, y = train[FEATURES].to_numpy(float), train[YCOLS].to_numpy(np.int8)
    xv, yv = val[FEATURES].to_numpy(float), val[YCOLS].to_numpy(np.int8)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    records, selected, fitted_models = [], {}, {}
    total = sum(len(candidate_grid(k, cfg)) for k in cfg["search"])
    global_index = 0
    for kind in cfg["search"]:
        good = []
        best_path = checkpoints / f"best_{kind}.joblib"
        for index, params in enumerate(candidate_grid(kind, cfg)):
            global_index += 1
            record_path = checkpoints / f"{kind}_{index:03d}.json"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                require(record["fingerprint"] == fingerprint and record["params"] == params, "재개 체크포인트 설정 불일치")
                records.append(record)
                if record["status"] == "ok":
                    good.append(record)
                log(f"[{global_index}/{total}] {kind} 후보 {index + 1}: 완료된 체크포인트 사용")
                continue
            log(f"[{global_index}/{total}] {kind} 후보 {index + 1} 학습: {params}")
            start = time.perf_counter()
            bundle, messages = fit_candidate(kind, params, cfg, x, y, jobs)
            fit_seconds = time.perf_counter() - start
            record = {"model": kind, "candidate_index": index, "params": params,
                      "fingerprint": fingerprint, "fit_seconds": fit_seconds,
                      "status": "convergence_failed" if messages else "ok", "warnings": messages}
            if not messages:
                _, pred = predict_bundle(bundle, xv)
                score = metrics(yv, pred, val.maneuver.to_numpy())
                record.update(metrics=score, meets_fpr_target=score["worst_maneuver_fpr"] <= cfg["validation_fpr_limit_per_maneuver"])
                if not good or candidate_rank(record) < min(map(candidate_rank, good)):
                    bundle.update(fingerprint=fingerprint, candidate_index=index,
                                  meets_fpr_target=record["meets_fpr_target"])
                    save_model(best_path, bundle)
                good.append(record)
                log(f"  검증 macro-F1={score['macro_f1']:.4f}, exact={score['exact_set_accuracy']:.2%}, "
                    f"FPR hover/figure8={score['fpr_hover']:.2%}/{score['fpr_figure8']:.2%}, 학습 {fit_seconds:.1f}s")
            else:
                log(f"  수렴 실패: 선택에서 제외 ({'; '.join(messages)})")
            write_json(record_path, record)
            records.append(record)
            pd.DataFrame([flatten_record(r) for r in records]).to_csv(out / "search_results.csv", index=False)
        require(good, f"{kind}의 모든 후보가 수렴하지 않았습니다. 로그 확인")
        winner = min(good, key=candidate_rank)
        require(best_path.exists(), f"{kind} 체크포인트 모델 누락")
        bundle = joblib.load(best_path)
        require(bundle["fingerprint"] == fingerprint and bundle["candidate_index"] == winner["candidate_index"], "최종 선택과 모델 체크포인트 불일치")
        # Keep the actual train-only model. No fit on validation or reserved test.
        save_model(model_dir / f"{kind}.joblib", bundle)
        selected[kind] = winner
        fitted_models[kind] = bundle
        log(f"{kind} 최종 선택: {winner['params']} | FPR 목표 충족={winner['meets_fpr_target']}")
    pd.DataFrame([flatten_record(r) for r in records]).to_csv(out / "search_results.csv", index=False)
    write_json(out / "selected_parameters.json", selected)
    return selected, fitted_models


def flatten_record(record):
    return {k: v for k, v in record.items() if k not in ("metrics", "params", "warnings")} | {
        "params": canonical(record["params"]), "warnings": "; ".join(record["warnings"]), **record.get("metrics", {})}


def export_results(features, selected, models, manifest, audits, cfg, out):
    val = features[features.split == "validation"].reset_index(drop=True)
    train = features[features.split == "train"]
    yv = val[YCOLS].to_numpy(np.int8)
    rows, per_motor, weight_info = [], [], []
    for kind, bundle in models.items():
        scores, pred = predict_bundle(bundle, val[FEATURES].to_numpy(float))
        p = val[["run_id", "maneuver", "condition", "trial_index", "phase", "window_end_relative_s", "crosses_onset", *YCOLS]].copy()
        for i in range(6):
            p[f"score_m{i + 1}"] = scores[:, i]
            p[f"pred_m{i + 1}"] = pred[:, i]
        p["exact_set_correct"] = np.all(yv == pred, axis=1)
        p.to_csv(out / f"validation_predictions_{kind}.csv", index=False)
        for scope in ("all", "hover", "figure8"):
            mask = np.ones(len(val), bool) if scope == "all" else val.maneuver.to_numpy() == scope
            y, pr = yv[mask], pred[mask]
            normal = y.sum(axis=1) == 0
            rows.append({"model": kind, "maneuver": scope, "trials": val.loc[mask, "run_id"].nunique(),
                         "windows": int(mask.sum()), "macro_f1": float(f1_score(y, pr, average="macro", zero_division=0)),
                         "exact_set_accuracy": float(np.all(y == pr, axis=1).mean()),
                         "normal_windows": int(normal.sum()), "healthy_any_fault_fpr": float(pr[normal].any(axis=1).mean()),
                         "meets_fpr_target_both_maneuvers": selected[kind]["meets_fpr_target"]})
            precision, recall, f1, support = precision_recall_fscore_support(y, pr, average=None, zero_division=0)
            for i in range(6):
                tn, fp, fn, tp = confusion_matrix(y[:, i], pr[:, i], labels=[0, 1]).ravel()
                per_motor.append({"model": kind, "maneuver": scope, "motor": i + 1,
                    "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                    "support": int(support[i]), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
        for i, estimator in enumerate(bundle["estimators"]):
            counts = np.bincount(train[f"y{i + 1}"].to_numpy(int), minlength=2)
            cw = [1.0, 1.0] if bundle["params"]["class_weight"] is None else (counts.sum() / (2.0 * counts)).tolist()
            entry = {"model": kind, "motor": i + 1, "normal_train_windows": int(counts[0]),
                     "fault_train_windows": int(counts[1]), "weight_normal": cw[0], "weight_fault": cw[1]}
            if kind == "RBF_SVM":
                entry["support_vectors"] = int(estimator.n_support_.sum())
                entry["effective_gamma"] = float(estimator._gamma)
            weight_info.append(entry)
        if kind == "LR":
            coef = [{"motor": i + 1, "feature": name, "standardized_coefficient": float(value)}
                    for i, model in enumerate(bundle["estimators"])
                    for name, value in zip(FEATURES, model.coef_[0])]
            pd.DataFrame(coef).to_csv(out / "LR_coefficients.csv", index=False)
            write_json(out / "LR_intercepts.json", [float(m.intercept_[0]) for m in bundle["estimators"]])
        if kind == "RF":
            importance = [{"motor": i + 1, "feature": name, "impurity_importance": float(value)}
                          for i, model in enumerate(bundle["estimators"])
                          for name, value in zip(FEATURES, model.feature_importances_)]
            pd.DataFrame(importance).to_csv(out / "RF_feature_importances.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "validation_summary.csv", index=False)
    pd.DataFrame(per_motor).to_csv(out / "validation_motor_metrics.csv", index=False)
    pd.DataFrame(weight_info).to_csv(out / "effective_class_weights.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    all_rows = summary[summary.maneuver == "all"]
    for ax, metric, title in zip(axes, ("exact_set_accuracy", "macro_f1"), ("Exact-set accuracy", "Motor macro-F1")):
        ax.bar(all_rows.model, all_rows[metric], color=["#257ea0", "#e59536", "#60a56d"])
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        for i, value in enumerate(all_rows[metric]):
            ax.text(i, value + .015, f"{value:.3f}", ha="center")
    fig.suptitle("Source validation only — used for model selection")
    fig.tight_layout()
    fig.savefig(out / "validation_summary.png", dpi=160)
    plt.close(fig)
    split_counts = manifest.groupby(["maneuver", "split"]).size().rename("trials").reset_index()
    window_counts = features.groupby(["maneuver", "split"]).size().rename("windows").reset_index()
    selection_table = pd.DataFrame([{"model": k, "params": canonical(v["params"]),
                                     "FPR target met": v["meets_fpr_target"]} for k, v in selected.items()])
    failed = [k for k, v in selected.items() if not v["meets_fpr_target"]]
    warning = "" if not failed else f"<p class='warning'>FPR 목표 미달: {html.escape(', '.join(failed))}. 최소 FPR 후보를 진단용으로 저장했으며 목표를 통과한 모델로 간주하지 않습니다.</p>"
    doc = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>Source-only training and validation</title>
<style>body{{font-family:Arial,sans-serif;max-width:1150px;margin:32px auto;padding:0 20px;line-height:1.6;color:#153045}}table{{border-collapse:collapse;font-size:14px;width:100%;margin:15px 0}}th,td{{border:1px solid #cbd6dd;padding:7px;text-align:left}}th{{background:#eaf2f7}}img{{max-width:100%}}.warning{{background:#fff0da;padding:16px}}code{{background:#f1f4f6}}</style>
<h1>LR · RBF SVM · RF: 학습 및 검증</h1><p>정상·단일 고장만 사용. 이중 고장 데이터 읽기/학습/튜닝 없음.</p>
<p><strong>아래 수치는 하이퍼파라미터 선택에 사용한 검증 성능입니다. 독립 시험 성능이나 이중 고장 성능이 아닙니다.</strong></p>
{warning}<h2>Trial 분할</h2>{split_counts.to_html(index=False)}<h2>실제 학습·검증 윈도우 수</h2>{window_counts.to_html(index=False)}
<p>12개 신호 × 평균/표준편차(ddof=0)/마지막−첫 값 = 36개 특징. 100 Hz, 50샘플 윈도우, 10샘플 이동.
고장 전 1초~후 2초의 모든 입력 샘플을 범위 안에 둡니다. 전환 윈도우의 정답은 마지막 샘플 시점입니다.
윈도우 이동 시계는 CSV 시작 행 기준이며 고장 시점에 재설정하지 않습니다.</p>
<h2>선택된 설정</h2>{selection_table.to_html(index=False)}
<p>선택: 두 기동 모두 정상 윈도우의 any-fault FPR ≤ 1%인 후보 중 macro-F1 최대.
동률은 exact-set 정확도, 낮은 최대 기동 FPR, 후보 순서로 결정합니다. 임계값 LR/RF=0.5, SVM=0.</p>
<h2>검증 결과</h2>{summary.to_html(index=False, float_format=lambda v:f'{v:.5f}')}<img src="validation_summary.png" alt="Validation metrics">
<p>완전 식별 정확도는 각 윈도우에서 6개 출력이 모두 정답인 비율입니다. 일정 구간 중 한 번 맞으면 성공으로 세지 않습니다.
정상 오경보율은 정답 6개가 모두 0인 윈도우 중 하나 이상을 고장으로 출력한 비율이며, 고장 trial의 고장 전 윈도우도 포함합니다.</p>
<p>원본 파일은 변경하지 않았습니다. 보류된 정상·단일 시험 112회의 flight/labels CSV와 두 이중 고장 폴더는 읽지 않았습니다.
이번 실행은 학습·검증 단계이며 실제 하드웨어 실시간 지연 또는 연속 감지·식별 지연은 측정하지 않았습니다.</p></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")
    write_json(out / "model_lock.json", {"models": {k: {"file": f"models/{k}.joblib", "sha256": hash_file(out / "models" / f"{k}.joblib")} for k in models},
        "source_trial_splits_sha256": hash_file(out / "split_manifest.csv"),
        "features_sha256": hash_file(out / "features_train_validation.csv"),
        "config": cfg, "test_evaluated": False, "double_data_read": False})


def create_review_zip(out):
    names = [p for p in out.iterdir() if p.is_file() and p.name not in
             ("features_train_validation.csv", "review_results.zip") and not p.name.endswith(".tmp")]
    with zipfile.ZipFile(out / "review_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in names:
            z.write(path, path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="hover, figure8 폴더를 포함한 경로; 생략하면 다운로드 폴더 탐색")
    parser.add_argument("--out", type=Path, help="새 결과 폴더")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--audit-only", action="store_true", help="목록·분할·특징 검사까지만 실행")
    parser.add_argument("--resume", action="store_true", help="동일 --out의 완료된 후보부터 이어 실행")
    args = parser.parse_args()
    require(args.jobs >= 1, "--jobs는 1 이상이어야 합니다")
    require(not args.resume or args.out is not None, "--resume에는 --out이 필요합니다")
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    data_root = find_data_root(args.data_root)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    out = (args.out or ROOT / "runs" / stamp).expanduser().resolve()
    require(not any(out.is_relative_to((data_root / name).resolve()) for name in ("hover", "figure8", "hover_double", "figure8_double")),
            "결과 폴더를 원본 데이터 폴더 안에 둘 수 없습니다")
    if out.exists() and any(out.iterdir()):
        require(args.resume, "결과 폴더가 비어 있지 않습니다. 새 --out 또는 동일 실행의 --resume을 사용하세요")
        require((out / "run_identity.json").exists(), "재개 식별 정보가 없습니다. 새 결과 폴더로 실행하세요")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "run.log")
    log(f"데이터: {data_root} | 결과: {out}")
    log("모드: source-only TRAIN/VALIDATION. double 데이터와 source test CSV는 읽지 않습니다.")
    identity = {"data_root": str(data_root), "config": cfg, "script_sha256": hash_file(__file__),
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "sklearn": sklearn.__version__, "joblib": joblib.__version__}
    if (out / "run_identity.json").exists():
        require(json.loads((out / "run_identity.json").read_text(encoding="utf-8")) == identity, "이전 실행과 코드·설정·데이터 경로·패키지 버전이 다릅니다. 새 결과 폴더를 사용하세요")
    else:
        write_json(out / "run_identity.json", identity)
    (ROOT / "latest_run.txt").write_text(str(out) + "\n", encoding="utf-8")
    try:
        manifest = inventory(data_root, cfg, out)
        manifest_path = out / "split_manifest.csv"
        manifest_text = write_or_verify_manifest(manifest_path, manifest)
        log(f"목록 검사 통과: {len(manifest)} trials | {manifest.split.value_counts().to_dict()}")
        features, audits = prepare_features(manifest, cfg, out, log)
        fingerprint = digest(canonical({"identity": identity, "manifest_sha": digest(manifest_text.encode()),
                                       "input_audit": audits.to_dict("records")}).encode())
        prepared_path = out / "prepared.json"
        if prepared_path.exists():
            require(json.loads(prepared_path.read_text(encoding="utf-8"))["fingerprint"] == fingerprint, "원본 CSV 내용이 바뀌어 이전 모델을 재사용할 수 없습니다")
        feature_path = out / "features_train_validation.csv"
        features.to_csv(feature_path, index=False, float_format="%.17g")
        write_json(prepared_path, {"fingerprint": fingerprint, "feature_columns": FEATURES,
                                  "source_test_csv_read": False, "double_data_read": False})
        log(f"전처리 완료: 학습 {int((features.split == 'train').sum())} / 검증 {int((features.split == 'validation').sum())} windows")
        if args.audit_only:
            log(f'검사만 완료. 학습 시작: run_training.bat --data-root "{data_root}" --out "{out}" --resume')
            create_review_zip(out)
            return
        selected, models = train_models(features, cfg, out, fingerprint, args.jobs, log)
        export_results(features, selected, models, manifest, audits, cfg, out)
        log(f"완료. 보고서: {out / 'report.html'}")
        log(f"결과 공유 파일: {out / 'review_results.zip'}")
        create_review_zip(out)
    except Exception:
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        log(f"중단: {out / 'error.txt'} 및 오류 CSV를 확인하세요")
        create_review_zip(out)
        raise


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(2)

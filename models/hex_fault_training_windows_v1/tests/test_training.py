import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as t


def config():
    return json.loads((t.ROOT / "config.json").read_text(encoding="utf-8"))


def fixture(path, hz=100, condition="motor_1"):
    step = int(1e9 / hz)
    times = np.arange(0, 4_000_000_000, step, dtype=np.int64)
    ref = 1_204_000_000
    d = pd.DataFrame({"sim_time_ns": times, "height_relative_m": 20.0})
    for i, signal in enumerate(t.SIGNALS):
        d[signal] = i + times / 1e9
    for topic in t.TOPICS:
        d[f"{topic}_received"] = 1
        d[f"{topic}_fresh"] = 1
        d[f"{topic}_age_s"] = 0.001
        d[f"{topic}_timestamp_us"] = times // 1000 - 1000
        d[f"{topic}_received_sim_ns"] = times - 500_000
    labels = pd.DataFrame({"sim_time_ns": times, "label_valid": 1})
    for i, key in enumerate(t.LABELS):
        labels[key] = ((times >= ref) & (i == 0) & (condition != "healthy")).astype(int)
    labels["fault_count"] = labels[t.LABELS].sum(axis=1)
    d.to_csv(path / "flight.csv", index=False)
    labels.to_csv(path / "labels.csv", index=False)
    row = {"maneuver": "hover", "condition": condition, "trial_index": 0, "phase": 1,
           "run_id": "test", "reference_ns": ref, "declared_csv_hz": hz,
           "flight_path": str(path / "flight.csv"), "labels_path": str(path / "labels.csv"), "split": "train"}
    return row, d, labels


class ProtocolTests(unittest.TestCase):
    def test_unicode_manifest_and_windows_long_paths(self):
        frame = pd.DataFrame({"path": ["C:\\Users\\david\\Downloads\\정상\\trial.csv"], "split": ["train"]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            first = t.write_or_verify_manifest(path, frame)
            self.assertEqual(first, t.write_or_verify_manifest(path, frame))
            self.assertNotIn(b"\r", path.read_bytes())
            self.assertEqual(path.read_bytes().decode("utf-8"), first)
            # Also accept a normally CRLF-encoded file when resuming.
            path.write_bytes(first.replace("\n", "\r\n").encode("utf-8"))
            self.assertEqual(first, t.write_or_verify_manifest(path, frame))
        drive = "C:\\Users\\david\\Downloads\\hover"
        self.assertEqual(t.windows_extended_path(drive), "\\\\?\\" + drive)
        self.assertEqual(t.windows_extended_path("\\\\server\\share"), "\\\\?\\UNC\\server\\share")
        self.assertEqual(t.windows_extended_path("\\\\?\\C:\\data"), "\\\\?\\C:\\data")

    def test_trial_split_exact_disjoint_and_deterministic(self):
        rows = [{"maneuver": maneuver, "condition": condition, "phase": i % 4 + 1,
                 "trial_index": i, "run_id": f"{maneuver}_{condition}_{i}"}
                for maneuver in ["hover", "figure8"] for condition in t.CONDITIONS for i in range(52)]
        frame = pd.DataFrame(rows)
        split = t.assign_splits(frame, config())
        self.assertEqual(split.split.value_counts().to_dict(), {"train": 504, "validation": 112, "source_test_reserved": 112})
        for _, g in split.groupby(["maneuver", "condition"]):
            self.assertEqual(g.split.value_counts().to_dict(), {"train": 36, "validation": 8, "source_test_reserved": 8})
        pd.testing.assert_frame_equal(split, t.assign_splits(frame.sample(frac=1, random_state=9), config()))
        self.assertEqual(split.run_id.nunique(), 728)

    def test_transition_labels_and_no_future_data(self):
        with tempfile.TemporaryDirectory() as folder:
            row, d, _ = fixture(Path(folder))
            features, _ = t.read_windows(row, config())
            cross = [r for r in features if r["crosses_onset"]]
            self.assertEqual(len(cross), 5)
            self.assertTrue(all(r["y1"] == 1 for r in cross))
            self.assertTrue(all(r["y1"] == 0 for r in features if r["window_end_relative_s"] < 0))
            first = cross[0]
            before = np.array([first[f] for f in t.FEATURES])
            d.loc[d.sim_time_ns > first["window_last_ns"], t.SIGNALS] += 10000
            d.to_csv(row["flight_path"], index=False)
            after, _ = t.read_windows(row, config())
            match = next(r for r in after if r["window_last_ns"] == first["window_last_ns"])
            np.testing.assert_array_equal(before, [match[f] for f in t.FEATURES])

    def test_200hz_decimation_equals_100hz(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            r1, _, _ = fixture(Path(one), 100)
            r2, _, _ = fixture(Path(two), 200)
            f1, _ = t.read_windows(r1, config())
            f2, _ = t.read_windows(r2, config())
            pd.testing.assert_frame_equal(pd.DataFrame(f1), pd.DataFrame(f2))

    def test_stale_future_and_label_disagreement_fail(self):
        for corruption in ("stale", "future", "label", "duplicate", "gap"):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as folder:
                row, d, labels = fixture(Path(folder))
                idx = 150
                if corruption == "stale":
                    d.loc[idx, "acc_fresh"] = 0
                if corruption == "future":
                    d.loc[idx, "motors_received_sim_ns"] = d.loc[idx, "sim_time_ns"] + 1
                if corruption == "label":
                    labels.loc[idx, "fault_m2"] = 1
                if corruption == "duplicate":
                    d.loc[idx, "sim_time_ns"] = d.loc[idx - 1, "sim_time_ns"]
                    labels.loc[idx, "sim_time_ns"] = labels.loc[idx - 1, "sim_time_ns"]
                if corruption == "gap":
                    d = d.drop(idx)
                    labels = labels.drop(idx)
                d.to_csv(row["flight_path"], index=False)
                labels.to_csv(row["labels_path"], index=False)
                with self.assertRaises(t.DataError):
                    t.read_windows(row, config())

    def test_source_test_not_read_during_preparation(self):
        rows = [{"run_id": "train", "split": "train", "flight_path": "train"},
                {"run_id": "validation", "split": "validation", "flight_path": "validation"},
                {"run_id": "reserved", "split": "source_test_reserved", "flight_path": "must_not_read"}]
        seen = []
        def fake_read(row, cfg):
            seen.append(row["run_id"])
            return [{"run_id": row["run_id"], "split": row["split"], **{f: 0.0 for f in t.FEATURES}}], {
                "run_id": row["run_id"], "flight_sha256": row["run_id"]}
        with tempfile.TemporaryDirectory() as folder, patch.object(t, "read_windows", side_effect=fake_read):
            t.prepare_features(pd.DataFrame(rows), config(), Path(folder), lambda s: None)
        self.assertEqual(seen, ["train", "validation"])

    def test_feature_contract(self):
        x = np.arange(600).reshape(50, 12)
        features = t.calculate_features(x)
        self.assertEqual(features.shape, (36,))
        self.assertAlmostEqual(features[0], x[:, 0].mean())
        self.assertAlmostEqual(features[1], x[:, 0].std(ddof=0))
        self.assertAlmostEqual(features[2], x[-1, 0] - x[0, 0])

    def test_selection_prioritizes_fpr_and_fallback(self):
        def record(fpr, f1, index):
            return {"meets_fpr_target": fpr <= .01, "candidate_index": index,
                    "metrics": {"macro_f1": f1, "exact_set_accuracy": .7, "worst_maneuver_fpr": fpr}}
        a, b = record(.02, .99, 0), record(0, .9, 1)
        self.assertEqual(min([a, b], key=t.candidate_rank), b)
        c = record(.03, 1, 2)
        self.assertEqual(min([a, c], key=t.candidate_rank), a)

    def test_three_estimators_scaler_and_reload(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 36))
        y = (x[:, :6] > 0).astype(np.int8)
        cfg = config()
        cfg["fixed"]["RF"]["n_estimators"] = 5  # test-only speed reduction
        for kind in cfg["search"]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                params = t.candidate_grid(kind, cfg)[0]
                model, messages = t.fit_candidate(kind, params, cfg, x, y, 1)
                self.assertFalse(messages)
                if model["scaler"] is not None:
                    np.testing.assert_allclose(model["scaler"].mean_, x.mean(axis=0))
                before_mean = None if model["scaler"] is None else model["scaler"].mean_.copy()
                scores, predictions = t.predict_bundle(model, x[:3] + 1000)
                self.assertEqual(scores.shape, (3, 6))
                if before_mean is not None:
                    np.testing.assert_array_equal(before_mean, model["scaler"].mean_)
                p = Path(folder) / "model.joblib"
                t.save_model(p, model)
                loaded = t.joblib.load(p)
                np.testing.assert_array_equal(t.predict_bundle(loaded, x[:3] + 1000)[1], predictions)

    def test_inventory_ignores_double_folders(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as output:
            root = Path(folder)
            for maneuver in ("hover", "figure8"):
                for condition in t.CONDITIONS:
                    for index in range(52):
                        stem = f"{maneuver}_{condition}_{index}"
                        parent = root / maneuver / condition / stem
                        parent.mkdir(parents=True)
                        expected = [int(condition == f"motor_{i}") for i in range(1, 7)]
                        m = {"condition": condition, "parameters": {"maneuver": maneuver, "trial_index": index, "csv_rate_hz": 100},
                             "dataset_valid": True, "label_valid": True, "requested_phase": index % 4 + 1,
                             "actual_phase": index % 4 + 1, "actual_phase_matches_requested": True,
                             "fault_requested_ns": 2_000_000_000,
                             "fault_applied_ns": None if condition == "healthy" else 2_000_000_000,
                             "analysis_end_ns": 4_000_000_000, "run_id": stem,
                             "motor_health_requested": [1 - v for v in expected]}
                        (parent / f"{stem}__metadata.json").write_text(json.dumps(m))
                        (parent / f"{stem}__flight_data.csv").write_text("not_read_during_inventory")
                        (parent / f"{stem}__labels.csv").write_text("not_read_during_inventory")
            for name in ("hover_double", "figure8_double"):
                (root / name).mkdir()
                (root / name / "trap__metadata.json").write_text("this must never be opened")
            manifest = t.inventory(root, cfg, Path(output))
            self.assertEqual(len(manifest), 728)
            self.assertEqual(manifest.split.value_counts().to_dict(), {"train": 504, "validation": 112, "source_test_reserved": 112})

    def test_full_search_export_and_resume(self):
        cfg = config()
        cfg["fixed"]["RF"]["n_estimators"] = 5
        rng = np.random.default_rng(123)
        rows = []
        for split in ("train", "validation"):
            for maneuver in ("hover", "figure8"):
                for cls in range(7):
                    for n in range(5):
                        x = rng.normal(scale=.1, size=36)
                        y = np.zeros(6, int)
                        if cls:
                            x[cls - 1] += 4
                            y[cls - 1] = 1
                        rows.append({"split": split, "maneuver": maneuver, "condition": "healthy" if not cls else f"motor_{cls}",
                                     "trial_index": n, "phase": n % 4 + 1, "run_id": f"{split}_{maneuver}_{cls}_{n}",
                                     "window_end_relative_s": .5, "crosses_onset": False,
                                     **dict(zip(t.FEATURES, x)), **dict(zip(t.YCOLS, y))})
        features = pd.DataFrame(rows)
        manifest = features[["split", "maneuver", "condition", "run_id"]].copy()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            manifest.to_csv(out / "split_manifest.csv", index=False)
            features.to_csv(out / "features_train_validation.csv", index=False)
            selected, models = t.train_models(features, cfg, out, "fixture", 2, lambda s: None)
            self.assertEqual(len(pd.read_csv(out / "search_results.csv")), 38)
            t.export_results(features, selected, models, manifest, pd.DataFrame(), cfg, out)
            self.assertTrue((out / "report.html").is_file())
            self.assertEqual(len(pd.read_csv(out / "validation_summary.csv")), 9)
            self.assertEqual(len(pd.read_csv(out / "effective_class_weights.csv")), 18)
            with patch.object(t, "fit_candidate", side_effect=RuntimeError("must not refit completed candidates")):
                resumed, _ = t.train_models(features, cfg, out, "fixture", 2, lambda s: None)
            self.assertEqual(selected, resumed)
            t.create_review_zip(out)
            self.assertTrue((out / "review_results.zip").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)

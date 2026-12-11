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
import evaluate as e
import training_core as c


def cfg():
    return {'minimum_height_m': .5, 'max_topic_age_s': .2, 'segment_start_s': -1.,
            'segment_end_s': 2., 'window_samples': 50, 'train_stride_samples': 10}


def fixture(path, condition='motors_1_3', hz=100):
    t = np.arange(0, 4_000_000_000, int(1e9 / hz), dtype=np.int64)
    ref = 1_204_000_000
    d = pd.DataFrame({'sim_time_ns': t, 'height_relative_m': 20.})
    for i, signal in enumerate(c.SIGNALS):
        d[signal] = i + t / 1e9
    for topic in c.TOPICS:
        d[f'{topic}_received'] = 1
        d[f'{topic}_fresh'] = 1
        d[f'{topic}_age_s'] = .001
        d[f'{topic}_timestamp_us'] = t // 1000 - 1000
        d[f'{topic}_received_sim_ns'] = t - 500_000
    labels = pd.DataFrame({'sim_time_ns': t, 'label_valid': 1})
    truth = (t >= ref)[:, None] * e.bits(condition)[None, :]
    for i, column in enumerate(c.LABELS):
        labels[column] = truth[:, i]
    labels['fault_count'] = truth.sum(axis=1)
    d.to_csv(path / 'flight.csv', index=False)
    labels.to_csv(path / 'labels.csv', index=False)
    row = {'dataset': 'double' if condition.startswith('motors_') else 'source',
           'maneuver': 'hover', 'condition': condition, 'trial_index': 0, 'phase': 1,
           'run_id': 'fixture', 'reference_ns': ref, 'declared_csv_hz': hz,
           'flight_path': str(path / 'flight.csv'), 'labels_path': str(path / 'labels.csv'),
           'legacy_split': 'dev240', 'split': 'source_test_reserved'}
    return row, d, labels


def prediction_frame(condition='motors_1_3'):
    t = np.arange(-1, 20, dtype=np.int64) * 100_000_000 + 6_000_000
    d = pd.DataFrame({'run_id': 'one', 'model': 'LR', 'dataset': 'double', 'maneuver': 'hover',
        'condition': condition, 'trial_index': 0, 'phase': 1, 'legacy_split': 'test480',
        'relative_ns': t, 'time_s': t / 1e9})
    y = (t >= 0)[:, None] * e.bits(condition)[None, :]
    for i in range(6):
        d[f'y{i+1}'] = y[:, i]
        d[f'pred_m{i+1}'] = 0
    return d


class EvaluationTests(unittest.TestCase):
    def test_single_matches_training_preprocessing_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            row, _, _ = fixture(Path(tmp), 'motor_1')
            a, _ = c.read_windows(row, cfg())
            b, _ = e.read_trial(row, cfg())
            np.testing.assert_array_equal(pd.DataFrame(a)[c.FEATURES + c.YCOLS], pd.DataFrame(b)[c.FEATURES + c.YCOLS])
            np.testing.assert_array_equal([r['window_last_ns'] for r in a], [r['window_last_ns'] for r in b])

    def test_double_labels_and_future_samples_do_not_change_previous_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            row, d, labels = fixture(Path(tmp))
            a, _ = e.read_trial(row, cfg())
            first = next(r for r in a if r['relative_ns'] >= 0)
            self.assertEqual([first[y] for y in c.YCOLS], [1, 0, 1, 0, 0, 0])
            self.assertTrue(first['crosses_onset'])
            d.loc[d.sim_time_ns > first['window_last_ns'], c.SIGNALS] += 1000
            d.to_csv(row['flight_path'], index=False)
            b, _ = e.read_trial(row, cfg())
            bfirst = next(r for r in b if r['relative_ns'] >= 0)
            np.testing.assert_array_equal([first[k] for k in c.FEATURES], [bfirst[k] for k in c.FEATURES])

    def test_200hz_same_causal_100hz_windows(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            r1, _, _ = fixture(Path(one), hz=100)
            r2, _, _ = fixture(Path(two), hz=200)
            f1, _ = e.read_trial(r1, cfg()); f2, _ = e.read_trial(r2, cfg())
            pd.testing.assert_frame_equal(pd.DataFrame(f1), pd.DataFrame(f2))

    def test_invalid_quality_or_wrong_double_motor_stops(self):
        for corruption in ['stale', 'future', 'ground', 'label', 'gap']:
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as tmp:
                row, d, labels = fixture(Path(tmp))
                if corruption == 'stale': d.loc[150, 'acc_fresh'] = 0
                if corruption == 'future': d.loc[150, 'motors_received_sim_ns'] = d.loc[150, 'sim_time_ns'] + 1
                if corruption == 'ground': d.loc[150, 'height_relative_m'] = .49
                if corruption == 'label': labels.loc[150, 'fault_m2'] = 1
                if corruption == 'gap': d = d.drop(150); labels = labels.drop(150)
                d.to_csv(row['flight_path'], index=False); labels.to_csv(row['labels_path'], index=False)
                with self.assertRaises(c.DataError): e.read_trial(row, cfg())

    def test_latency_is_confirmation_not_run_start_and_resets_on_error(self):
        t = np.arange(6, dtype=np.int64) * 100_000_000 + 6_000_000
        self.assertAlmostEqual(e.stable_time(t, [True, True, True, False, False, False]), .206)
        self.assertTrue(np.isnan(e.stable_time(t, [True, True, False, True, True, False])))
        self.assertAlmostEqual(e.stable_time(t, [True, False, False, True, True, True]), .506)
        self.assertTrue(np.isnan(e.stable_time(np.array([0, 100_000_000, 300_000_000]), [True]*3)))

    def test_first_hit_does_not_imply_high_accuracy_or_stable_success(self):
        p = prediction_frame()
        idx = p.index[p.relative_ns >= 0][2]
        p.loc[idx, e.PCOLS] = e.bits('motors_1_3')
        r = e.trial_metrics(p).iloc[0]
        self.assertAlmostEqual(r.exact_accuracy, 1 / 20)
        self.assertAlmostEqual(r.identification_latency_s, .206)
        self.assertTrue(r.identified)
        self.assertFalse(r.stable_identified)
        self.assertTrue(np.isnan(r.stable_identification_latency_s))

    def test_success_denominator_keeps_failures_and_counts_extra_motor_wrong(self):
        a = prediction_frame(); b = prediction_frame(); b['run_id'] = 'two'
        post = a.relative_ns >= 0
        a.loc[post, e.PCOLS] = e.bits('motors_1_3')
        a.loc[a.index[1], 'pred_m5'] = 1
        p = pd.concat([a, b], ignore_index=True)
        tr = e.trial_metrics(p)
        summary, _ = e.summarize(p, tr)
        s = summary[(summary.scope == 'double_all720') & (summary.maneuver == 'all')].iloc[0]
        self.assertEqual(s.fault_trials, 2)
        self.assertEqual(s.stable_identification_successes, 1)
        self.assertEqual(s.stable_identification_success_rate, .5)
        self.assertAlmostEqual(s.exact_accuracy, .475)

    def test_healthy_false_alarm_and_no_fault_latency(self):
        p = prediction_frame('healthy'); p['dataset'] = 'source'; p['legacy_split'] = 'not_applicable'
        p.loc[p.index[0], 'pred_m2'] = 1
        r = e.trial_metrics(p).iloc[0]
        self.assertEqual(r.normal_windows, 21)
        self.assertAlmostEqual(r.normal_any_fault_fpr, 1 / 21)
        self.assertFalse(r.true_fault)
        self.assertTrue(np.isnan(r.detection_latency_s))
        self.assertTrue(r.pre_onset_alarm)

    def test_windows_path_relocation(self):
        p = e.relocate(r'\\?\C:\Users\david\Downloads\hover\healthy\trial\m.json', Path('/tmp/new'), 'hover')
        self.assertEqual(p, Path('/tmp/new/hover/healthy/trial/m.json'))

    def test_source_test_inventory_never_opens_train_or_validation_csv(self):
        # The source manifest filtering is applied before metadata/CSV reads.
        original = pd.DataFrame([{'split': 'train', 'metadata_path': 'TRAP'},
                                 {'split': 'validation', 'metadata_path': 'TRAP'}])
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, 'metadata_row', side_effect=AssertionError('must not read')):
            with self.assertRaises(c.DataError): e.inventory(Path(tmp), original, Path(tmp))


if __name__ == '__main__':
    unittest.main()

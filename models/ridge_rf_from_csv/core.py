"""Additive motor-response regression; no airframe numerical parameters.

Runtime inputs: 100 Hz commands, rates, attitude, NED velocity and measured
body-z specific force / angular acceleration. No label, onset or fault count.
"""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

LAGS = (1, 2, 4, 8)
WINDOWS = (10, 20, 50)
COMMANDS = [f'motor_command_{i}' for i in range(1, 7)]
RATES = [f'rate_body_rad_s_{a}' for a in 'xyz']
TARGETS = ['acc_body_m_s2_z'] + [f'angular_acc_body_rad_s2_{a}' for a in 'xyz']
STATE = ['q_w', 'q_x', 'q_y', 'q_z', 'vx', 'vy', 'vz']
INPUT_COLUMNS = ['sim_time_ns', *COMMANDS, *RATES, *TARGETS, *STATE]
COMMON_NAMES = ['p', 'q', 'r', 'p2', 'q2', 'r2', 'pq', 'pr', 'qr', 'vbx', 'vby', 'vbz']
MOTOR_NAMES = ['constant'] + [f'u_lag{lag}{suffix}' for lag in LAGS for suffix in ('', '_squared')] + ['u_p', 'u_q', 'u_r', 'u_vbx', 'u_vby']
YCOLS = [f'y{i}' for i in range(1, 7)]
PCOLS = [f'pred_m{i}' for i in range(1, 7)]
MASKS = np.zeros((22, 6), dtype=np.int8)
for _j, _pair in enumerate([p for k in (1, 2) for p in combinations(range(6), k)], 1):
    MASKS[_j, list(_pair)] = 1

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')

def check(ok, text):
    if not ok:
        raise ValueError(text)

def features(frame):
    """Past-only regressors and current measured responses, for rows 8..end."""
    t = frame.sim_time_ns.to_numpy(np.int64)
    check(len(t) >= 9 and np.all(np.diff(t) == 10_000_000), 'Need uniform 100 Hz input')
    check(np.isfinite(frame[INPUT_COLUMNS].to_numpy(float)).all(), 'Nonfinite runtime input')
    u = frame[COMMANDS].to_numpy(float)
    rate = frame[RATES].to_numpy(float)
    q = frame[['q_x', 'q_y', 'q_z', 'q_w']].to_numpy(float)
    check(np.max(np.abs(np.linalg.norm(q, axis=1) - 1)) < .01, 'Invalid attitude quaternion')
    velocity = Rotation.from_quat(q).inv().apply(frame[['vx', 'vy', 'vz']].to_numpy(float))
    idx = np.arange(8, len(frame)); prev = idx - 1
    p, qrate, r = rate[prev].T
    common = np.column_stack((rate[prev], rate[prev] ** 2, p*qrate, p*r, qrate*r, velocity[prev]))
    terms = [np.ones((len(idx), 6))]
    for lag in LAGS:
        terms += [u[idx-lag], u[idx-lag] ** 2]
    for state in (p, qrate, r, velocity[prev, 0], velocity[prev, 1]):
        terms.append(u[prev] * state[:, None])
    motors = np.stack(terms, axis=-1)
    return t[idx], common, motors, frame[TARGETS].to_numpy(float)[idx]

def aggregate(frame, endpoints, windows=WINDOWS):
    times, common, motors, response = features(frame)
    ends = np.searchsorted(times, np.asarray(endpoints, dtype=np.int64))
    check(np.all(ends < len(times)) and np.array_equal(times[ends], endpoints), 'Endpoint clock mismatch')
    check(np.all(ends >= max(windows)-1), 'Insufficient causal history')
    results = []
    for arr in (common, motors, response):
        # Direct short-window means avoid subtracting large cumulative totals.
        results.append(np.stack([np.stack([arr[e-w+1:e+1].mean(axis=0) for w in windows]) for e in ends]))
    return tuple(results)

def design(common, motors, labels, family):
    nterms = 9 if family == 'compact' else 14
    active = 1 - np.asarray(labels)
    return np.concatenate((common, (motors[:, :, :nterms] * active[:, :, None]).reshape(len(common), -1)), axis=1)

def candidate_responses(common, motors, model):
    nterms = model['motor_terms']
    coef = np.asarray(model['coefficients'])
    base = np.asarray(common) @ coef[:, :12].T + np.asarray(model['intercept'])
    contrib = np.einsum('nip,kip->nik', np.asarray(motors)[:, :, :nterms], coef[:, 12:].reshape(4, 6, nterms))
    predictions = base[:, None, :] + np.einsum('nik,hi->nhk', contrib, 1-MASKS)
    return predictions, contrib

def infer(common, motors, response, model):
    predictions, _ = candidate_responses(common, motors, model)
    residual = (np.asarray(response)[:, None, :] - predictions) / np.asarray(model['residual_scale'])
    a = np.abs(residual); delta = model['huber_delta']
    loss = np.where(a <= delta, .5*residual**2, delta*(a-.5*delta)).mean(axis=2)
    best = np.argmin(loss, axis=1)  # Ties favor fewer faults through fixed mask order.
    return MASKS[best], loss, predictions

def predict_recent(frame, model):
    """Latest decision. Supply at least window_samples + 8 rows at 100 Hz."""
    w = int(model['window_samples'])
    recent = frame.iloc[-(w+8):]
    c, m, y = aggregate(recent, [int(recent.sim_time_ns.iloc[-1])], windows=(w,))
    flags, loss, response = infer(c[:, 0], m[:, 0], y[:, 0], model)
    return {'fault_flags': flags[0], 'candidate_costs': loss[0], 'candidate_responses': response[0]}

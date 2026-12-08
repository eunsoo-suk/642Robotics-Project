"""Example traces for Figs. 1b, 4 and 7a (seed-1 DQN and firmware PID): tilt start, 1000 deg/s kick, 0.5 x tau_ref push.
Run from this folder with the .venv-sim python:  python export_example_traces.py   (writes data/)
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, '..')
sys.path.insert(0, SIM); os.chdir(SIM)
from attitude_env import AttitudeEnv, load_env_config
from stable_baselines3 import DQN
import torch

MODEL = os.path.join(SIM, 'results', 'dqn_25a_sw0.05_prop_s1_20261107_174517', 'best_model.zip')
cfg = load_env_config(MODEL)
m = DQN.load(MODEL)
OUT = os.path.join(HERE, 'data'); os.makedirs(OUT, exist_ok=True)

def qvals(obs):
    with torch.no_grad():
        t = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None])
        return m.q_net(t).numpy()[0].tolist()

def run(ctrl, case, seed=1000, mag=1000.0, frac=0.5, dur=0.5, t_dist=1.0, sec=3.0):
    env = AttitudeEnv(**cfg, episode_sec=sec)
    rpm_log = []
    orig = env.aviary.step
    def step_hook(a):
        rpm_log.append(np.asarray(a, dtype=float).ravel().copy()); return orig(a)
    env.aviary.step = step_hook
    if case == 'tilt':
        obs, info = env.reset(seed=seed)
    else:
        obs, info = env.reset(seed=0, options={'tilt_deg': [0.0, 0.0], 'rate_deg': [0.0, 0.0]})
    hz = env.CTRL_HZ; kd = int(round(t_dist * hz)); koff = kd + int(round(dur * hz))
    rows, qs, k, done = [], [], 0, False
    rows.append(dict(t=0.0, roll=info['roll'], pitch=info['pitch'], p=info['roll_rate'], q=info['pitch_rate'],
                     cmd_r=0.0, cmd_p=0.0, torque=0.0, m1=np.nan, m2=np.nan, m3=np.nan, m4=np.nan))
    while not done:
        tq = 0.0
        if case == 'kick' and k == kd:
            env.apply_rate_kick(mag, 0.0); obs = env._obs()
        if case == 'push':
            if k == kd:
                env.set_external_torque(frac * env.torque_reference(), 0.0)
            if k == koff:
                env.set_external_torque(0.0, 0.0)
            tq = frac if kd <= k < koff else 0.0
        if ctrl == 'PID':
            obs_before = obs
            obs, r, term, trunc, info = env.step_angle_pid(); a = None; cmd = (np.nan, np.nan)
        else:
            q = qvals(obs); a = int(np.argmax(q)); cmd = env.ACTIONS[a]
            qs.append(dict(k=k, obs=[float(x) for x in obs], q=q, a=a))
            obs, r, term, trunc, info = env.step(a)
        rr = rpm_log[-1] if rpm_log else [np.nan] * 4
        rows.append(dict(t=(k + 1) / hz, roll=info['roll'], pitch=info['pitch'], p=info['roll_rate'], q=info['pitch_rate'],
                         cmd_r=float(cmd[0]), cmd_p=float(cmd[1]), torque=tq, m1=rr[0], m2=rr[1], m3=rr[2], m4=rr[3]))
        k += 1; done = term or trunc
    env.close()
    return rows, qs

import csv
res = {}
for case, kw in [('tilt', dict(seed=1003, sec=2.0)), ('kick', dict(sec=3.0)), ('push', dict(sec=3.0))]:
    for ctrl in ('PID', 'DQN'):
        rows, qs = run(ctrl, case, **kw)
        fn = os.path.join(OUT, f'{case}_{ctrl}.csv')
        with open(fn, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        if qs: res[case] = qs
        print('saved', fn, len(rows))
json.dump(res, open(os.path.join(OUT, 'qvalues.json'), 'w'))
# initial conditions of the 50 tilt-test starts (seeds 1000-1049)
env = AttitudeEnv(**cfg)
starts = []
for s in range(1000, 1050):
    _, info = env.reset(seed=s); starts.append([info['roll'], info['pitch'], info['roll_rate'], info['pitch_rate']])
env.close()
json.dump(dict(starts=starts, actions=env.ACTIONS.tolist(), tref=float(AttitudeEnv(**cfg).torque_reference())), open(os.path.join(OUT, 'meta.json'), 'w'))
print('done')

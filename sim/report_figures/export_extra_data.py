"""Extra data for Figs. 3 and 9: scores on 20 fixed starts (PID, zero rate, 3 DQN seeds) and DQN flights in the 5 closest tuned simulators.
Run from this folder with the .venv-sim python:  python export_extra_data.py   (writes data/)
"""
import os, sys, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, '..'); sys.path.insert(0, SIM); os.chdir(SIM)
DATA = os.path.join(HERE, 'data'); os.makedirs(DATA, exist_ok=True)
from attitude_env import AttitudeEnv, load_env_config
from stable_baselines3 import DQN
R = os.path.join(SIM, 'results')
FINAL = ['dqn_25a_sw0.05_prop_s0_20261107_142302', 'dqn_25a_sw0.05_prop_s1_20261107_174517', 'dqn_25a_sw0.05_prop_s2_20261107_174607']
cfg = load_env_config(os.path.join(R, FINAL[1], 'best_model.zip'))

# 1) episode return on 20 fixed random starts (same task as training): PID, zero rate, 3 DQN models
def ep_return(policy, seed):
    env = AttitudeEnv(**cfg)
    obs, info = env.reset(seed=seed); tot, done = 0.0, False
    while not done:
        if policy == 'PID': obs, r, term, trunc, info = env.step_angle_pid()
        elif policy == 'ZERO': obs, r, term, trunc, info = env.step(env.ZERO_ACTION)
        else: obs, r, term, trunc, info = env.step(int(policy.predict(obs, deterministic=True)[0]))
        tot += r; done = term or trunc
    env.close(); return tot
seeds = list(range(12345, 12365))
res = {'seeds': seeds}
res['PID'] = [ep_return('PID', s) for s in seeds]
res['ZERO'] = [ep_return('ZERO', s) for s in seeds]
for i, f in enumerate(FINAL):
    m = DQN.load(os.path.join(R, f, 'best_model.zip'))
    res[f'DQN_s{i}'] = [ep_return(m, s) for s in seeds]
json.dump(res, open(os.path.join(DATA, 'returns20.json'), 'w'))
print({k: round(float(np.mean(v)), 2) for k, v in res.items() if k != 'seeds'})

# 2) DQN flights in the five closest tuned simulators (same as sysid_from_logs.py validation), with traces
best = json.load(open(os.path.join(R, 'sysid_20261118_1607', 'best.json')))['best']
m = DQN.load(os.path.join(R, FINAL[1], 'best_model.zip'))
HZ = 50.0
summary = []
for bi, g in enumerate(best):
    for s in range(5):
        env = AttitudeEnv(**cfg, motor_delay_ms=g['motor_delay_ms'], motor_tau_ms=g['motor_tau_ms'], gyro_noise_dps=g['gyro_noise_dps'],
                          episode_sec=20.0, dist_torque=g['dist_torque'], thrust_limit=g['thrust_limit'],
                          motor_mismatch=g['motor_mismatch'], dist_tau_s=g['dist_tau_s'])
        obs, info = env.reset(seed=s, options={'tilt_deg': [0.0, 0.0], 'rate_deg': [0.0, 0.0]})
        rows, k, term = [], 0, False
        while True:
            a = int(m.predict(obs, deterministic=True)[0]); cmd = env.ACTIONS[a]
            obs, r, term, trunc, info = env.step(a)
            gf = env.ctrl.gyro_f
            rows.append(dict(t=(k + 1) / HZ, roll=info['roll'], pitch=info['pitch'], p=gf[0], q=gf[1], cmd_r=cmd[0], cmd_p=cmd[1]))
            k += 1
            if term or trunc: break
        env.close()
        summary.append(dict(sim=bi, seed=s, flipped=int(term), seconds=k / HZ, **{kk: g[kk] for kk in ('motor_delay_ms', 'gyro_noise_dps', 'thrust_limit', 'motor_mismatch')}))
        if bi == 1 or (bi == 0 and s == 0):
            with open(os.path.join(DATA, f'val_sim{bi}_seed{s}.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
json.dump(summary, open(os.path.join(DATA, 'validation.json'), 'w'), indent=1)
print('validation', [(d['sim'], d['seed'], d['flipped'], d['seconds']) for d in summary])

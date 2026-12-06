r"""
Export the example trajectories (tilt vs time, PID and DQN) as CSV for make_figures.py.
Needs the simulator environment (same as kick_compare.py). Run inside sim/:
    python export_traces.py
Output: results\traces\kick1000.csv, sustained05.csv, sustained05_real.csv   (columns: t, PID, DQN)
"""
import os
import numpy as np
import pandas as pd
from attitude_env import AttitudeEnv, load_env_config
from stable_baselines3 import DQN

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'results', 'dqn_25a_sw0.05_prop_s1_20261107_174517', 'best_model.zip')
OUT = os.path.join(HERE, 'results', 'traces')
REAL = dict(motor_delay_ms=10.0, gyro_noise_dps=10.0, dist_torque=0.07, dist_tau_s=0.05, motor_mismatch=0.1)
KICK_T = 1.0


def run(model, disturbance, mag=1000.0, frac=0.5, dur=0.5, theta=0.0, cond=None, window=1.5):
    env = AttitudeEnv(**load_env_config(MODEL), **(cond or {}), episode_sec=KICK_T + window + 0.2)
    u = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
    ks = int(round(KICK_T * env.CTRL_HZ))
    obs, info = env.reset(seed=0, options={'tilt_deg': [0.0, 0.0], 'rate_deg': [0.0, 0.0]})
    hist, done, k = [], False, 0
    while not done:
        if disturbance == 'kick' and k == ks:
            env.apply_rate_kick(mag * u[0], mag * u[1]); obs = env._obs()
        if disturbance == 'sustained':
            if k == ks:
                tq = frac * env.torque_reference(); env.set_external_torque(tq * u[0], tq * u[1])
            if k == ks + int(round(dur * env.CTRL_HZ)):
                env.set_external_torque(0.0, 0.0)
        if model is None:
            obs, r, term, trunc, info = env.step_angle_pid()
        else:
            obs, r, term, trunc, info = env.step(int(model.predict(obs, deterministic=True)[0]))
        hist.append([(k + 1) / env.CTRL_HZ - KICK_T, max(abs(info['roll']), abs(info['pitch']))])
        k += 1
        done = term or trunc
    env.close()
    return np.array(hist)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    m = DQN.load(MODEL)
    cases = {'kick1000': dict(disturbance='kick', mag=1000.0, window=0.9),
             'sustained05': dict(disturbance='sustained', frac=0.5, dur=0.5),
             'sustained05_real': dict(disturbance='sustained', frac=0.5, dur=0.5, cond=REAL)}
    for name, kw in cases.items():
        p, d = run(None, **kw), run(m, **kw)
        n = min(len(p), len(d))
        pd.DataFrame({'t': p[:n, 0], 'PID': p[:n, 1], 'DQN': d[:n, 1]}).to_csv(os.path.join(OUT, name + '.csv'), index=False)
        print('saved', name)

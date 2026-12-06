# Learning to Stay Level: DQN-Based Attitude Recovery for the Crazyflie 2.1

MSML642 Robotics course project. Team: Eunsoo Suk, Fnu Hardik, Abigail Basener.

When a small drone is pushed or bumped, it tilts and can flip over. This project trains a
**deep Q-network (DQN)** that brings a Crazyflie 2.1 back to level (roll = pitch = 0) as fast as
possible, using only the onboard IMU, and compares it with the default PID controller in the
Crazyflie firmware. The policy is trained in simulation, compared with the PID under identical
disturbances, and the simulator is calibrated with a real flight log to study the sim-to-real gap.

- Final report: `MSML642_Final_Report.pdf` (IEEE format)
- Version for grading: release tag **`v1.0-final`**

## How it works

The DQN does not drive the motors directly. Every 0.02 s (50 Hz) it picks a target rotation speed
for roll and pitch. The Crazyflie's own rate controller (500 Hz) turns that target into motor
commands. This keeps the learned part small and keeps the firmware's safety checks active, so the
same policy runs in simulation and on the real drone.

```
IMU -> state (6 numbers) -> DQN policy (50 Hz, learned) -> rate PID (500 Hz, firmware) -> mixer -> 4 motors
 ^                                                                                                   |
 +---------------------------------------- new attitude --------------------------------------------+
```

| RL element | Design |
|---|---|
| State (6) | roll, pitch, roll rate, pitch rate, previous command (roll, pitch), all normalized |
| Action (25) | target rate per axis from {-90, -30, 0, +30, +90} deg/s, for roll x pitch |
| Reward (per step, in [-1, 0]) | minus tilt, minus 0.1 x rotation speed, minus 0.05 x command change |
| Failure | the firmware's tumble rule: tilted over 60 deg for 1 s, or upside down for 0.1 s |
| Training | random initial tilt (+/-30 deg) and rate (+/-100 deg/s), 3 s episodes, 500k steps, seeds 0, 1, 2 |

To make the simulator behave like the real drone, the firmware angle and rate PID are rewritten in
Python (`cf_controller.py`) with the gains read from our drone (rate PID kp 250, ki 500, kd 2.5),
and the firmware's 80 Hz gyro low-pass filter is added. The simulator itself
(`gym-pybullet-drones`, upstream commit `7ebad1e`, version 2.2.0) is included **unmodified**.

## Recovery definition and tests

Recovery = tilt <= 5 deg **and** angular rate <= 30 deg/s, held for 0.3 s, within 2 s and without a
tumble. Recovery time runs from the disturbance (t = 0) to the start of that 0.3 s window. A strict
version uses a 2 deg band.

| Test | Disturbance |
|---|---|
| Initial tilt | 50 random starting tilts and rates (seeds 1000-1049) |
| Kick (impulse) | sudden 100, 250, 500, 750, 1000 deg/s spin after 1 s of hover, 24 directions (every 15 deg) |
| Sustained push | constant torque of 0.1-0.5 x reference (~7.4 mN m, all hover thrust on one side) for 0.5 s, 24 directions |

## Results (clean simulator, mean of 3 DQN seeds)

| Test | Metric | Firmware PID | DQN |
|---|---|---|---|
| All tests | Success / flips | 100% / 0% | 100% / 0% |
| Initial tilt | Recovery time | **0.23 s** | 0.26 s |
| | Overshoot | 1.5 deg | **0.2 deg** |
| | Leftover tilt | **0.3 deg** | 0.9 deg |
| Kick 1000 deg/s | Recovery time (5 deg) | 0.47 s | **0.44 s** |
| | Strict recovery (2 deg) | 1.06 s | **0.63 s** |
| | Overshoot | 5.1 deg | **2.3 deg** |
| Kick 250 deg/s | Recovery time | **0.01 s** | 0.09 s |
| Sustained 0.5 x ref. | Recovery time | 0.61 s | **0.40 s** |
| | Max tilt while pushed | 9.5 deg | **4.8 deg** |

The DQN is better for large disturbances (about half the overshoot); the PID is faster for small ones
and more precise near level. With 20% more mass both stay at 100%; with a 20 ms motor delay both
keep oscillating (the real delay is only 5-10 ms).

## Sim-to-real: calibrating the simulator with flight logs

The real DQN flight flipped 4.6 s after the switch from the PID. Following the reality-gap lecture
(base set, envelope of noise), `sysid_from_logs.py` searches 972 simulator settings (motor delay,
motor response time, gyro noise, turbulence strength and speed, battery headroom, motor-to-motor
thrust difference) and keeps those whose PID hover matches the real log (gyro-rate RMS, tilt RMS,
main vibration frequency).

- Best matches: motor delay 5-10 ms, no extra motor lag, gyro noise 10-20 deg/s, turbulence 0.07 x
  ref. with a 0.05 s correlation time, headroom 70% (weak battery), motor mismatch 5-25%. Real
  41 deg/s / 2.8 deg / 4.3 Hz vs top-5 sims 32-53 deg/s / 2.3-2.7 deg / 4.3-5.9 Hz.
- Validation: the original DQN was flown 5 times (20 s each) in each of the 5 closest simulators.
  It flipped only in the one with a 25% motor mismatch (3 of 5 runs), with the same shaking
  (54 vs 56 deg/s) and command switching (22.8 vs 23 per s) as the real flight. In earlier hover
  attempts on the same day one motor was often at its maximum command, which also points to uneven
  motors.
- Healthy battery (calibrated sim): the DQN keeps the drone about 2x more level (mean tilt 1.8-2.9
  vs 4.0-6.7 deg) and tumbles less under a 0.5 push (4.2% vs 12.5%). Weak battery: both tumble
  17-46%.

Retraining with domain randomization (two attempts) did not beat the original model, so the Nov 7
models remain final.

Side-by-side video (DQN vs PID, 10x slow motion): `sim/results/MSML642_Phase2_video.mp4`

## Setup

Python 3.12.10 on Windows 11 was used. Exact package versions are in `requirements.txt`.
From the repository root:

```powershell
python -m venv .venv-sim
.\.venv-sim\Scripts\Activate.ps1          # Linux/macOS: source .venv-sim/bin/activate
pip install -r requirements.txt
pip install -e gym-pybullet-drones --no-deps
cd sim
python test_env.py                        # environment check
```

`--no-deps` keeps the pinned versions (the simulator's pyproject asks for numpy >= 2.5, but the
results were produced with numpy 2.4.6).

Nothing has to be downloaded separately: the trained models, the real flight logs and every
evaluation result used in the report are in `sim/results/`. Only the real-drone scripts need
hardware (Crazyflie 2.1, Crazyradio PA, default address `radio://0/80/2M/E7E7E7E7E7`).

## Reproducing the report (run inside `sim/`)

All runs are deterministic for a given seed. Evaluation scripts write a new folder under
`sim/results/`; the folders used in the report are listed on the right.

Final models (trained Nov 7, 2026; `best_model.zip` = checkpoint with the best evaluation return):

```
results\dqn_25a_sw0.05_prop_s0_20261107_142302\best_model.zip   (seed 0)
results\dqn_25a_sw0.05_prop_s1_20261107_174517\best_model.zip   (seed 1, default for the real-drone scripts)
results\dqn_25a_sw0.05_prop_s2_20261107_174607\best_model.zip   (seed 2)
```

| Report item | Command | Saved result |
|---|---|---|
| Train one final model (seed 0, 1, 2), Fig. 2 | `python train_dqn.py --levels=-90,-30,0,30,90 --switch-mode prop --w-switch 0.05 --steps 500000 --seed 0` | `dqn_25a_sw0.05_prop_s*_20261107_*` |
| Table V, Figs. 3-4 (clean simulator) | `python eval_v2.py` | `eval_v2_20261118_1524` |
| Table VI (mass +20%) | `python eval_v2.py --mass-scale 1.2` | `eval_v2_20261118_1538` |
| Table VI (motor delay 20 ms) | `python eval_v2.py --motor-delay-ms 20` | `eval_v2_20261118_1532` |
| Tables III and VII, Fig. 6 (calibration, 972 settings) | `python sysid_from_logs.py --delays 0,5,10 --taus 0,10 --noises 10,20 --dists 0.03,0.05,0.07 --limits 1.0,0.8,0.7 --mismatches 0.05,0.15,0.25 --dist-taus 0.05,0.1,0.3 --val-sec 20` | `sysid_20261118_1607` |
| Fig. 7 (healthy battery) | `python eval_v2.py --motor-delay-ms 10 --gyro-noise 10 --dist-torque 0.07 --dist-tau 0.05 --motor-mismatch 0.1` | `eval_v2_20261118_1819` |
| Fig. 7b (weak battery) | `python eval_v2.py --real-like` | `eval_v2_20261118_1804` |
| Retrain 1 (wide DR), 3 seeds | `python train_dqn.py --levels=-90,-30,0,30,90 --switch-mode prop --w-switch 0.1 --motor-delay-ms 0,20 --motor-tau-ms 0,30 --cmd-delay-ms 0,30 --gyro-noise 0,30 --att-noise 0,1 --steps 500000 --seed 0` | `dqn_25a_sw0.1_prop_dr_s*_20261118_*` |
| Retrain 2 (tuned DR), 3 seeds | `python train_dqn.py --levels=-90,-30,0,30,90 --switch-mode prop --w-switch 0.05 --motor-delay-ms 0,15 --motor-tau-ms 0,10 --cmd-delay-ms 0,20 --gyro-noise 5,25 --att-noise 0,0.5 --att-bias 1 --motor-mismatch 0,0.25 --thrust-limit 0.65,1.0 --dist-torque 0,0.09 --dist-tau 0.05 --obs-history 2 --tilt-integral --w-cmd 0.02 --w-precise 0.05 --tag cal --steps 800000 --seed 0` | `dqn_25a_sw0.05_prop_dr_cal_s*_20261118_*` |
| Fig. 8 (retrain 2, clean / weak battery) | `python eval_v2.py --models <3 retrain-2 best_model.zip>` and the same with `--real-like` | `eval_v2_20261118_1758`, `eval_v2_20261118_1808` |
| Motor delay 20 ms, tilt-only criterion: final models / retrain 1 | `python robustness_test.py --models <3 final best_model.zip>` / `python robustness_test.py --models <3 retrain-1 best_model.zip> --delays-ms 10,20,30 --cmd-delays-ms 20,40` | `robustness_20261108_0329` / `robustness_20261118_1453` |
| Fig. 5 (real flight) | data: `hw_step4_20261109_031721.csv`, figure: `python make_figures.py` | `results\figures\fig_realflight.png` |
| Example traces and video | `python kick_compare.py`, `python kick_compare.py --disturbance sustained --frac 0.5 [--realistic]` | `kick_compare_*_20261118_*` |
| All figures (no simulation) | `python make_figures.py` (and `python schematics.py` for the diagrams) | `results\figures\` |

Note: `--levels` needs the `=` sign because the value starts with a minus. On Linux/macOS use `/`
instead of `\` in paths. `eval_v2.py` takes 3-10 minutes per condition on a laptop CPU; one
training run takes about 1-2 hours.

## Real drone (in this order; steps 1-3 run without propellers)

```powershell
python read_gains.py                 # once: save the drone's PID gains to cf_gains.json
python hw_step1_sensor_check.py      # sensor signs -> hw_signs.json
python hw_step2_dry_run.py           # live DQN loop, nothing sent (timing check)
python hw_step3_cmd_check.py         # command signs -> hw_signs.json
python hw_step4_tether_flight.py --no-auto-stop --h-thrust 34000 --thrust-max 50000
```

Step 4 keys (Windows console): Space = emergency stop, W/S = thrust up/down, H = jump to take-off
thrust, T = take-off mode (rate mode, zero rate command), D = DQN, P = PID, Q = land.
The drone streams attitude and gyro at 100 Hz; each flight is written to
`results\hw_step4_<date_time>.csv` once per 50 Hz control step (attitude, rates, commands, motors,
battery). The flight analysed in the report is `results\hw_step4_20261109_031721.csv`
(PID hover 5-11.7 s, DQN 11.82-16.4 s).

Sign conventions found on our drone: the logged pitch angle (`stabilizer.pitch`) is inverted
compared with the simulator; roll, both gyro rates, and the rate commands match.

## Repository layout

```
requirements.txt            exact package versions
sim/
  attitude_env.py           Gymnasium environment (DQN -> firmware rate PID -> PyBullet CF2X), disturbances, randomization
  cf_controller.py          Python copy of the firmware PID (angle + rate), mixer, gyro filter
  cf_gains.json             PID gains read from the real drone (read_gains.py)
  train_dqn.py              DQN training (stable-baselines3)
  eval_v2.py                final evaluation: recovery definition, kicks, sustained pushes, realistic conditions
  sysid_from_logs.py        calibrate the simulator with a real flight log (972-setting search) + validation
  kick_compare.py           one kick or sustained push, DQN vs PID: figure + side-by-side video
  make_figures.py           all report/presentation figures from saved results (no simulation)
  schematics.py             architecture, evaluation-protocol and sim-to-real diagrams
  export_traces.py          export example tilt traces (CSV) for make_figures.py
  figstyle.py               shared figure style
  robustness_test.py        earlier robustness check (tilt-only criterion), used for the motor-delay comparison
  watch.py                  watch a policy in the PyBullet 3D view
  test_env.py               environment sanity check
  read_gains.py             read PID gains from the real drone
  hw_step1..4_*.py          real drone bring-up and flight (see above)
  hw_signs.json             sign conventions found in steps 1 and 3
  results/                  trained models, evaluation results, flight logs, figures
gym-pybullet-drones/        simulator (utiasDSL/gym-pybullet-drones @ 7ebad1e, unmodified)
```

## Status

- Simulation: complete. Final comparison under the recovery definition above, plus robustness and
  realistic (calibrated) conditions.
- Real drone: sensor, timing and command checks pass and the drone flies under the firmware PID. The
  DQN flight flipped after 4.6 s; calibration traced this mainly to the hardware (weak battery,
  uneven motors). Hardware testing was stopped after a frame part broke.
- Known limits: DQN command jitter (7-15 changes/s clean, ~40/s under turbulence) and ~1 deg leftover
  tilt. Possible next steps: a smoothness-focused reward or output filter, and a hybrid controller
  (DQN for large tilts, PID near level).

## References

- W. Koch, R. Mancuso, R. West, A. Bestavros, "Reinforcement Learning for UAV Attitude Control,"
  ACM Transactions on Cyber-Physical Systems, 2019.
- J. Panerati et al., "Learning to Fly: a Gym Environment with PyBullet Physics for Reinforcement
  Learning of Multi-agent Quadcopter Control," IROS 2021.
- V. Mnih et al., "Human-level control through deep reinforcement learning," Nature, 2015.
- A. Javeed, V. Lopez Jimenez, "Reinforcement Learning-Based Control of CrazyFlie 2.X Quadrotor,"
  arXiv:2306.03951, 2023.
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," JMLR, 2021.
- Bitcraze, crazyflie-firmware: https://github.com/bitcraze/crazyflie-firmware

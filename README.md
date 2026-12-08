# Learning to Stay Level: A DQN That Chooses Target Rotation Rates for Crazyflie Attitude Recovery

MSML642 Robotics final project. Team: Eunsoo Suk, Fnu Hardik, Abigail Basener.

A small drone that gets hit tilts within milliseconds. We trained a deep Q-network (DQN) to bring a
Crazyflie 2.1 back to level and compared it with the firmware PID under the same disturbances.

- Final report: [`MSML642_Final_Report.pdf`](MSML642_Final_Report.pdf) (IEEE format)
- Version for grading: tag **`v1.0-final`**

## Architecture

![Control architecture](docs/architecture.png)

- Every 20 ms the DQN reads six numbers (roll and pitch angle, roll and pitch rate, its last command)
  and picks a target rotation rate for roll and pitch from {−90, −30, 0, +30, +90} °/s (25 actions).
- The Crazyflie's own rate PID (500 Hz) and mixer turn that target into motor commands.
- Because the firmware still drives the motors, the same DQN runs in simulation and on the real drone.
- Baseline: the firmware PID in its normal angle mode. Only the part that picks the target rate differs.

## Main results

| | Firmware PID | DQN |
|---|---|---|
| Overshoot after a 1000 °/s kick | 5.1° | **2.3°** |
| Peak tilt during the strongest push | 9.5° | **4.8°** |
| Recovery time after a 250 °/s kick | **0.01 s** | 0.09 s |
| Leftover tilt near level | **0.3°** | 0.9° |

Clean simulator, mean of three DQN seeds. Full results are in Table V of the report.

- **Large disturbances:** the DQN swings past level about half as much as the PID.
- **Small disturbances:** the PID is faster and more precise, because the DQN's smallest step is 30 °/s.
- **Real drone:** the DQN flipped 4.6 s after the switch from the PID. Tuning the simulator to the
  flight log showed the cause was a weak battery and uneven motors.
- **Tuned simulator, healthy battery:** the DQN's average tilt was about half of the PID's.

## Setup

Python 3.12.10 on Windows 11. Exact package versions are in `requirements.txt`.

```powershell
python -m venv .venv-sim
.\.venv-sim\Scripts\Activate.ps1          # Linux/macOS: source .venv-sim/bin/activate
pip install -r requirements.txt
pip install -e gym-pybullet-drones --no-deps
cd sim
python test_env.py                        # quick environment check
```

`--no-deps` keeps the pinned versions. Nothing else needs to be downloaded: the trained models, the
flight logs and every result used in the report are already in `sim/results/`.

## Reproducing the report (run inside `sim/`)

Final models (one per seed): `results/dqn_25a_sw0.05_prop_s{0,1,2}_20261107_*/best_model.zip`

| Report item | Command | Saved result (in `sim/`) |
|---|---|---|
| Training (Fig. 3) | `python train_dqn.py --levels=-90,-30,0,30,90 --switch-mode prop --w-switch 0.05 --steps 500000 --seed 0` | `results/dqn_25a_sw0.05_prop_s*_20261107_*` |
| Clean simulator (Table V, Figs. 5–6) | `python eval_v2.py` | `results/eval_v2_20261118_1524` |
| Tilt-only recovery rule (Fig. 7b) | `python eval_v2.py --tests kick --rate-band 100000` | `results/eval_v2_tiltonly` |
| Side-by-side kick and push video | `python kick_compare.py` and `python kick_compare.py --disturbance sustained --frac 0.5` | `results/kick_compare_*` |
| Heavier drone (Table VI) | `python eval_v2.py --mass-scale 1.2` | `results/eval_v2_20261118_1538` |
| Slower motor (Table VI) | `python eval_v2.py --motor-delay-ms 20` | `results/eval_v2_20261118_1532` |
| Real flight (Fig. 8) | flight log | `results/hw_step4_20261109_031721.csv` |
| Simulator tuning (Tables III, VII, Fig. 9) | `python sysid_from_logs.py --delays 0,5,10 --taus 0,10 --noises 10,20 --dists 0.03,0.05,0.07 --limits 1.0,0.8,0.7 --mismatches 0.05,0.15,0.25 --dist-taus 0.05,0.1,0.3 --val-sec 20` | `results/sysid_20261118_1607` |
| Healthy battery (Fig. 10) | `python eval_v2.py --motor-delay-ms 10 --gyro-noise 10 --dist-torque 0.07 --dist-tau 0.05 --motor-mismatch 0.1` | `results/eval_v2_20261118_1819` |
| Weak battery (Fig. 10b) | `python eval_v2.py --real-like` | `results/eval_v2_20261118_1804` |
| Retrain 1 (Fig. 11) | `python train_dqn.py --levels=-90,-30,0,30,90 --switch-mode prop --w-switch 0.1 --motor-delay-ms 0,20 --motor-tau-ms 0,30 --cmd-delay-ms 0,30 --gyro-noise 0,30 --att-noise 0,1 --steps 500000 --seed 0` | `results/dqn_25a_sw0.1_prop_dr_s*_20261118_*` |
| Retrain 2 (Fig. 11) | `python train_dqn.py --levels=-90,-30,0,30,90 --switch-mode prop --w-switch 0.05 --motor-delay-ms 0,15 --motor-tau-ms 0,10 --cmd-delay-ms 0,20 --gyro-noise 5,25 --att-noise 0,0.5 --att-bias 1 --motor-mismatch 0,0.25 --thrust-limit 0.65,1.0 --dist-torque 0,0.09 --dist-tau 0.05 --obs-history 2 --tilt-integral --w-cmd 0.02 --w-precise 0.05 --tag cal --steps 800000 --seed 0` | `results/dqn_25a_sw0.05_prop_dr_cal_s*_20261118_*` |
| Retrain 2 evaluation (Fig. 11) | `python eval_v2.py --models <3 retrain-2 best_model.zip>`, and again with `--real-like` | `results/eval_v2_20261118_1758`, `results/eval_v2_20261118_1808` |
| Data behind Figs. 3, 4, 7a and 9 | in `report_figures/`: `python export_example_traces.py` and `python export_extra_data.py` | `report_figures/data/` |
| All report figures (Figs. 2–11, no simulation) | in `report_figures/`: `python report_figs.py` | `report_figures/out/` |

Notes: `--levels` needs the `=` sign because the value starts with a minus. One evaluation takes
3–10 minutes on a laptop CPU; one training run takes 1–2 hours. All runs are deterministic for a
given seed.

## Real drone (steps 1–3 without propellers)

Needs a Crazyflie 2.1 and a Crazyradio PA (default address `radio://0/80/2M/E7E7E7E7E7`).

```powershell
python read_gains.py                 # save the drone's PID gains to cf_gains.json
python hw_step1_sensor_check.py      # check sensor signs
python hw_step2_dry_run.py           # run the DQN on live data, send nothing (timing check)
python hw_step3_cmd_check.py         # check command signs
python hw_step4_tether_flight.py --no-auto-stop --h-thrust 34000 --thrust-max 50000
```

Keys in step 4: Space = emergency stop, W/S = thrust up/down, T = take-off, P = PID, D = DQN,
Q = land. Each flight is saved as `results/hw_step4_<date_time>.csv`.

## Repository layout

```
MSML642_Final_Report.pdf   final report
requirements.txt           exact package versions
docs/architecture.png      figure above
sim/
  attitude_env.py          task: state, actions, reward, disturbances, realistic effects
  cf_controller.py         Python copy of the firmware controller (angle PID, rate PID, mixer, gyro filter)
  train_dqn.py             DQN training (Stable-Baselines3)
  eval_v2.py               DQN vs PID evaluation
  sysid_from_logs.py       tunes the simulator to the flight log
  kick_compare.py          one kick or push, DQN vs PID, with video
  make_figures.py          earlier figure script (presentation)
  report_figures/          scripts, data and output for every figure in the report (Fig. 1 source: .pptx)
  read_gains.py, hw_step1-4_*.py   real-drone scripts
  results/                 trained models, evaluation results, flight logs
gym-pybullet-drones/       simulator (utiasDSL/gym-pybullet-drones v2.2.0, commit 7ebad1e, unmodified)
```

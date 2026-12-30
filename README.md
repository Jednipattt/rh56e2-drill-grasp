# Grasping a power tool with the RH56E2 dexterous hand — recording code and data

The Inspire-Robots RH56E2 hand holds a hand-held power tool with different finger
combinations (M = middle, R = ring, L = little; the thumb and the index finger, which
presses the trigger, are used in every grasp). Three experiments are included:

| Experiment | What happens | Grasps |
|---|---|---|
| **1. Tool retention** | The hand grasps a cordless screwdriver resting on a jig, then moves away so that only the hand supports it. Three commanded force settings (1000, 2000 and 3000 gf). | M, R, L, M+R, M+L, R+L, M+R+L |
| **2. Axial loading** | The hand, mounted on a linear guide, pushes the screwdriver bit against a fixed load cell, so the tool is pushed back into the hand along its axis. | M, M+R, M+L, M+R+L |
| **3. Powered screwdriving** | The hand drives an M4 screw with an electric screwdriver: the guide moves toward the work piece, the index finger presses the trigger, then releases and the guide retracts. | M, M+R+L |

## Overview

[![Synchronized playback of one screw-driving run](media/videos/session_playback_preview.gif)](media/videos/dashboard_demo.mp4)

*Playback of one screw-driving run with the M+R+L grasp: webcam (top left), raw tactile map
(bottom left), finger position and force (bar charts), and the time series of every stream
on the same clock, including the two AE channels and the microphone. Click the image for the
full-resolution video.*

<p align="center">
  <img src="media/photos/Hand_Named_draft1.jpg" width="85%" alt="Tactile sensor regions of the RH56E2 hand">
</p>

*Tactile sensor regions of the RH56E2 hand: 17 pads with their names and taxel counts
(palm 8 × 14).*

## Repository layout

```
acquisition/        PC-side recording program (Python 3.10)
  Fingers_web_h5.py           main program: web dashboard + synchronized logging
  Finghers_control_h5_v2.py   hand control and HDF5 logging
  H1.py                       RH56E2 driver (Modbus TCP / serial)
  ae_board2.py, ae_ram_sampler.py   acoustic-emission board (screw test only)
  rig_boards.json             USB serial numbers of the two microcontroller boards
firmware/
  linear_guide_pico/          MicroPython for the board driving the linear guide and the load cell
data/
  retention/F1000, F2000, F3000/   Experiment 1: <grasp>/1 to 5 in each force setting (105 trials)
  loadcell/M, MR, ML, MRL/         Experiment 2: 1 to 5 in each grasp (20 trials)
  screw/M, MRL/                    Experiment 3: 10 runs per grasp
  derived/                         per-trial and per-run values behind the paper's figures (CSV)
media/
  photos/, videos/            set-up photos and example clips
```

## Hardware

- Inspire-Robots **RH56E2** hand, Modbus TCP (default `192.168.11.210:6000`)
- Linear guide driven by a stepper motor from a **Cytron Motion 2350 Pro** (RP2350, MicroPython),
  running `firmware/linear_guide_pico/snapmarker_linear_module.py`
- Load cell with an **HX711** on the same board (DT = GP17, SCK = GP16)
- USB webcam (640 × 480, 30 fps)
- Screw test only: two **AE-ENV24A10** acoustic-emission modules on a second Motion 2350 Pro
  (GP26, GP27). Not used in the paper.

The boards are found by USB serial number (`acquisition/rig_boards.json`), not by COM port.
Change the serial numbers there to match your own boards.

## Install

```bash
pip install -r requirements.txt
```

`opencv-python` (webcam) and `sounddevice` (microphone) are optional; the recorder turns those
features off when they are missing.

## Run the recorder

```bash
cd acquisition
python Fingers_web_h5.py                          # use all hardware that is connected
python Fingers_web_h5.py --demo                   # no hardware: simulated hand
python Fingers_web_h5.py --robot-ip 192.168.11.210 --camera 1
python Fingers_web_h5.py --help                   # all options
```

The dashboard opens in the browser. `log start` / `log stop` record one session: the hand,
guide, load cell (and AE) go into `hand.h5`, and the webcam into `video.mp4` in the same
session folder.

## Data format

Each session folder of Experiments 2 and 3 holds the files below. Experiment 1 sessions hold `hand.h5` only.

| File | Content |
|---|---|
| `hand.h5` | all sensor streams (below) |
| `video.mp4` | webcam, 640 × 480, 30 fps |
| `video.frames.csv` | `frame, timestamp, elapsed_s` for every video frame |
| `video.json` | video settings and clock description |

All timestamps are on one clock (`time.time()` of the recording PC, Unix seconds), so video frame
*k* matches the HDF5 sample whose `timestamp` is closest to `video.frames.csv` row *k*.

`hand.h5` groups:

| Group | Datasets | Notes |
|---|---|---|
| `/time` | `timestamp`, `elapsed_s`, `datetime`, `tactile_timestamp`, … | hand samples ≈ 16–19 Hz, tactile ≈ 4 Hz |
| `/index`, `/middle`, `/ring`, `/little` | `angle`, `pos`, `force_g`, `speed`, `current_mA`, `temp_C`, `status`, `error`, `tactile` | `angle`: position register, 1000 = open, 0 = closed; `force_g`: grams |
| `/thumb` | `bend`, `rot`, `tactile` | |
| `/palm` | `tactile` | raw taxel counts (uncalibrated) |
| `/guide` | `position_mm`, `position_steps`, `homed`, `timestamp`, `elapsed_s` | 50 Hz, open-loop commanded position (400 steps/mm) |
| `/loadcell` | `force_g`, `raw`, `timestamp`, `elapsed_s` | ≈ 11 Hz; `force_g = (raw − offset_counts) / counts_per_g`, both stored as attributes |
| `/ae` | `data`, frame timing | screw test only; 20 kHz per channel, 12-bit counts of the 0–2 kHz AE **envelope**. Conversion and clock are in the group attributes |
| `/marks` | | manual event marks (empty in most sessions) |

File-level attributes record the start/end time, the number of samples and the finger order
(`little, ring, middle, index, thumb_bend, thumb_rot`).

AE channel mounting (the HDF5 attributes still say `UNSPECIFIED`): **ch0 (GP26) = base of the
screw plate, ch1 (GP27) = on the hand.**

## Sessions

These are the trials analyzed in the paper.

Folder names use M, R, L, MR, ML, RL and MRL for the grasps M, R, L, M+R, M+L, R+L and M+R+L.

**Experiment 1, tool retention** (`data/retention/F<setting>/<grasp>/<trial>/`): 105 trials, five per
grasp and force setting. The trial numbers match `data/derived/exp1_retention.csv`.

**Experiment 2, axial loading** (`data/loadcell/<grasp>/<trial>/`): 20 trials, five per grasp. The trial
numbers match `data/derived/exp2_per_trial_values.csv`. The guide advances at about 1 mm/s and stops at
25 mm (26 mm in `M/1`).

- In `MRL/5` the finger readings (force, position, current, temperature) are frozen for the whole
  file. The load cell, guide, video and palm tactile data are valid.
- The camera position was not the same in all trials. Image scale: 1.44 px/mm in `M/1`; 1.54 px/mm in
  `M/2`, `MR/1`-`MR/3`, `ML/1`, `ML/2`, `MRL/1` and `MRL/2`; 1.37 px/mm in the others.

**Experiment 3, powered screwdriving** (`data/screw/`): 10 runs per grasp.

## Derived values

| File | Content | Paper |
|---|---|---|
| `exp1_retention.csv` | force of each supporting finger, their sum, and the outcome of each trial | Fig. 5, Table 2 |
| `exp2_per_trial_values.csv` | inclination at 10 N, slope, fit quality, peak force, finger-force changes and palm CoP shift of each trial | Figs. 6 and 7, Table 3 |
| `exp3_per_run_values.csv` | values of each run (columns below) | Figs. 9-12, Table 4 |

Columns of `exp3_per_run_values.csv`:

| Column | Meaning |
|---|---|
| `summed_supporting_force_N`, `middle_pre_N`, `ring_pre_N`, `little_pre_N` | supporting-finger readings before trigger actuation |
| `trigger_force_mean_N` | mean index-finger force while the trigger was held |
| `thumb_bend_*`, `thumb_rot_*` | thumb bending and rotation channels, before actuation (`pre`) and during screwdriving; the rotation channel is signed |
| `head_displacement_mm`, `handle_base_displacement_mm`, `base_minus_head_mm` | tool displacement relative to the hand, 0.3-0.5 s after full trigger depression (video); negative = toward the palm |
| `palm_change_counts_per_taxel`, `palm_change_percent` | palm response from 0.3 s after full trigger depression to trigger release, relative to the pre-actuation level |
| `middle_variation_rms_*` | low-frequency sampled variation of the middle finger before actuation, during screwdriving and after the guide stopped; empty when the window was not available |
| `screwdriving_completed` | screw head seated and tightened |
| `bit_sticking` | bit tip still in the screw head 0.3 s before the end of withdrawal; empty for runs that were not completed |
| `middle_change_withdrawal_N` | middle-finger force change at the end of withdrawal; empty for runs that were not completed |

## Contact

Jetnipat Thongprasith, Chulalongkorn University

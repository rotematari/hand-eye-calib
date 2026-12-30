---
title: hand-eye-calib real-robot run sheet
tags: [hand-eye-calib, operations, real-robot]
---

# Real-robot run sheet: hand-eye calibration

The operator, the person standing at the robot with the stop in hand, runs this; each pass/fail goes in
a dated acceptance note (step 9). Passing the offline and mock tests is not acceptance.

Since 8 Nov 2026 the FRI driver runs on the robot PC `robot-rt` (PREEMPT_RT, holds 192.170.10.1;
[lbr-med-stack 06](https://github.com/rotematari/lbr_med_stack/blob/HEAD/docs/06_robot_pc_rt_setup.md)), started over SSH:

```bash
ssh -t robot-rt '~/lbr_med_stack/overlays/launch_stationary.sh'
```

Everything else runs on the workstation (in the lab 192.170.10.4). `~/lab` below is the lab folder (the folder that holds
the packages). Every live workstation terminal starts with
`source lbr-med-stack/live_env.sh` there (ROS domain 85, SUBNET discovery so it finds the driver on robot-rt):

```bash
cd ~/lab && source lbr-med-stack/live_env.sh
```

and runs the package's commands as (this alias is assumed below):

```bash
alias hec='PYTHONNOUSERSITE=1 ~/lab/hand-eye-calib/hand-eye-calib/.venv/bin/hand-eye-calib'
```

The search and wrist-tilt moves of `calibrate` and `startup` (short and checked) are shown in RViz and run **without
asking**, so the operator holds the stop from the start. Every other
motion is shown in RViz and needs `yes`, typed by the operator ([the rule](https://github.com/rotematari/robot-lab/blob/HEAD/tasks/move-the-arm.md)). Ctrl+C cancels a moving goal.

## 1. Physical prerequisites

The preset `configs/real.yaml` (the commands below pass it) already holds the printed
and modelled values; check them:

| Value | Where it comes from | Config key | Value |
|---|---|---|---|
| ChArUco square / marker | the board PDF (6 x 6) printed at 100 %: its 100 mm scale bar must read 100 mm with a ruler | `board.square_m`, `board.marker_m` | 0.020 / 0.015 |
| Drift tag black square edge | the tag PDF printed at 100 % | `drift.tag_size_m` | 0.06 |
| Tool bounding radius from the flange axis | STEP model: the board plate corners reach 0.084 m; the Hand-E (75 mm diameter) is inside | `motion.tool_radius` | 0.09 |
| Board on the flange | STEP distances; orientation solved from 21 live views (4 Nov): pad faces flange +y | `sweep.nominal_T_flange_board` | unchanged |

If a print came out scaled, set the measured square (calipers over 5 squares, / 5) and marker = 0.75 x it.

- Board glued flat on the plate, plate bolted to the SensONE side pad.
- Drift tag (`hardware/drift-tag/tag36h11_id0.pdf`, printed at 100 %) glued flat on the table, in the camera's
  view at the arm's start pose and away from where the sweep goes.
- Camera on its stand, about 1 m from the base, seeing the tag and the space in front of the robot.

## 2. Search pose

Drive the arm (pendant or `lbr-motion goto`) to a pose where the board faces the camera at 0.8-1.4 m, fully in
the image. The sweep samples joint configurations around this pose, so it should leave room in every joint.
Record it and add it to the preset:

```bash
~/lab/lbr-motion/lbr-motion/.venv/bin/lbr-motion where
```

```yaml
search:
  poses_deg:
  - [a1, a2, a3, a4, a5, a6, a7]   # from lbr-motion where
```

## 3. Resolution check (arm still, board in view, driver not needed)

```bash
hec check-resolution --config ~/lab/hand-eye-calib/hand-eye-calib/configs/real.yaml
```

Pass: `PASS` (2K and 720p board poses within 1 mm and 0.1 deg).

## 4. First calibration, recorded

Automated flow (decided 4 Nov): ask an assistant to calibrate the camera and the arm, and it follows robot-lab's
[calibration page](https://github.com/rotematari/robot-lab/blob/HEAD/tasks/calibrate-the-camera.md): driver, live
feed, MoveIt and the pose frames (`configs/sweep.rviz`), then the calibration in the operator's own terminal. The
search and wrist-tilt moves run without a prompt; the sweep is the one approval, and the operator types it. The recording steps below are not part of that flow; they keep
the joint data of the sweep and can be left out.

Terminal 1, the recording driver on robot-rt (pendant: AUT, LBRServer; wait for
`COMMANDING_ACTIVE`):

```bash
ssh -t robot-rt '~/lbr_med_stack/overlays/launch_stationary.sh --record hand-eye'
```

It prints `LBR_RECORDING_ROOT=~/lbr_recordings/<date>-hand-eye-<HHMMSS>` (on robot-rt;
[lbr-med-stack 06](https://github.com/rotematari/lbr_med_stack/blob/HEAD/docs/06_robot_pc_rt_setup.md#driver-scripts-and-recordings)).

Terminal 2, MoveIt, with the table and gripper in the planning scene, the gripper driver and its RViz panel
([lbr-motion](https://github.com/rotematari/lbr-motion/blob/HEAD/README.md#use)):

```bash
bash ~/lab/lbr-motion/lbr-motion/tools/moveit_up.sh
```

Terminal 4, the calibration:

```bash
hec calibrate --config ~/lab/hand-eye-calib/hand-eye-calib/configs/real.yaml
```

When it asks `Execute the 40-pose sweep shown in RViz?`, do not answer yet. In terminal 3, turn recording on
(the driver caps one recording at 300 s, enough for the sweep: about 140 s of motion plus 40 captures):

```bash
ros2 service call /lbr/lbr_system_interface/recording/prepare lbr_recording_interfaces/srv/PrepareRecording "{run_id: 1, max_duration_s: 300.0, first_sample_timeout_s: 0.0, label: 'hand-eye sweep 1'}"
ros2 service call /lbr/lbr_system_interface/recording/start lbr_recording_interfaces/srv/RecordingCommand "{run_id: 1}"
```

then type `yes` in terminal 4. After `saved runs/...` (before Ctrl+C there), stop the recording in terminal 3:

```bash
ros2 service call /lbr/lbr_system_interface/recording/stop lbr_recording_interfaces/srv/RecordingCommand "{run_id: 1}"
```

Pass: the `solve:` line reports RMS <= 1.5 px (decided 4 Nov; the robot's kinematic error leaves ~1.1 px). `configs/real.yaml` sets `solve.accept_rms_px: 1.5`, so a run
above it stops with `solution rejected`, is kept with `accepted: false`, and is not published or reused.

## 5. Second calibration

Same as step 4's terminal 4, without recording. Compare the two `runs/<stamp>/calibration.yaml` `T_base_cam`.
Pass: within 1 mm and 0.1 deg.

## 6. Touch test (right after a driver restart)

Restart LBRServer and the driver (Ctrl+C in the robot-rt tab, then the `ssh -t robot-rt ...` line again), then:

```bash
hec touch-test --config ~/lab/hand-eye-calib/hand-eye-calib/configs/real.yaml
```

For each of three tag corners the fingertip (Hand-E pad centre) stops 0.12 m above it. Measure the horizontal
offset (square and ruler) and the height above the corner (calipers), then press Enter. Pass: every error
<= 3 mm.

## 7. Drift check

```bash
hec startup --config ~/lab/hand-eye-calib/hand-eye-calib/configs/real.yaml
```

- Camera untouched: prints `startup: reuse: camera still ...` and `publishing ...`. Pass. Ctrl+C.
- Nudge the camera stand a few mm. Restart LBRServer and the driver (the arm moved in step 6; the calibration
  asks for this), then run it again: prints `startup: recalibrate: camera moved ...` and starts the calibration.
  Pass. Let it finish: the new calibration is the one later projects use.

## 8. Timing

With nothing else heavy running on the PC (note anything that was), stopwatch:

- reuse: from Enter to the `publishing ...` line (startup keeps publishing until Ctrl+C, so `time` would
  include your reaction) — < 10 s;
- full calibration: from typing `yes` for the sweep to `saved runs/...` — < 3 min.

## 9. Record

The dated acceptance note holds each step's printed result, the two calibration run
directories, the touch-test measurements, the timings and the concurrent load.

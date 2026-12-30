# hand-eye-calib

Eye-to-hand calibration of a static camera (the ZED 2i) against the KUKA LBR
Med 7. A ChArUco board is fixed on the robot; the robot moves it through a set
of poses, and OpenCV solves for `T_base_cam` (the ZED left-camera frame in
`lbr_link_0`) and the board's pose on the flange. The result is saved and
published as a static tf for any project that uses the ZED with the Med 7.

It expects these beside it in the lab folder (the folder that holds the
packages): `lbr-motion` (checked motion), `zed2i-stack` (the camera),
`robot-lab` (the lab's scene file) and `lbr-med-stack` (the arm's driver and
MoveIt).

The camera can move between sessions, so calibration runs at startup. A fixed
AprilTag on the table tells whether the camera moved since the last
calibration; if not, the last result is reused.

## Layout

| Path | Contents |
|---|---|
| `src/hand_eye_calib/board.py` | The ChArUco board definition, shared by the print and the detector |
| `src/hand_eye_calib/detect.py` | ChArUco and drift-tag detection (frame averaging, PnP) |
| `src/hand_eye_calib/sweep.py` | Camera seed, joint-space sweep targets around the search pose |
| `src/hand_eye_calib/solve.py` | Closed forms (OpenCV) and least-squares refinement of `T_cam_base` and `T_flange_board` |
| `src/hand_eye_calib/store.py` | Run directories, `runs/latest`, and `load()` (no ROS needed) |
| `src/hand_eye_calib/drift.py` | Reuse-or-recalibrate decision from the drift tag |
| `src/hand_eye_calib/calibrate.py` | The calibrate flow, `startup`, `check_resolution` |
| `src/hand_eye_calib/touch.py` | Touch test targets and flow |
| `src/hand_eye_calib/cli.py`, `ros_io.py` | Commands; TF, static TF and ZED I/O |
| `configs/real.yaml` | Real-robot preset: the measured values and the search pose |
| `tools/make_board.py`, `tools/make_tag.py` | Printable board and drift tag (PDF at 1:1, and a PNG) |
| `hardware/charuco-board/`, `hardware/drift-tag/` | The generated prints |
| `docs/` | [Real-robot run sheet](docs/real-robot-runsheet.md) |
| `tests/` | CPU tests; `zed` and `robot` tests are deselected by default |
| `runs/` | Calibration results (git-ignored) |

## Commands

ROS and the lbr-med-stack overlay sourced, the driver and MoveIt running (see the run sheet), from this folder:

```bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONNOUSERSITE=1
hand-eye-calib startup          --config configs/real.yaml  # reuse if the drift tag has not moved, else calibrate
hand-eye-calib calibrate        --config configs/real.yaml  # search, sweep (40 poses), solve, save, publish
hand-eye-calib publish                                      # broadcast runs/latest as lbr_link_0 -> zed_left_optical
hand-eye-calib touch-test       --config configs/real.yaml  # fingertip 0.12 m above three drift-tag corners
hand-eye-calib check-resolution --config configs/real.yaml  # 2K vs 720p board pose, arm still
```

The search and wrist-tilt moves of `calibrate` and `startup` (short and checked) are shown in RViz and run **without
asking**, so the operator holds the stop from the start. Every other
move is shown in RViz and needs `yes`, typed by the operator themself. `--approve-file <file>` takes the `yes <code>` that the
prompt prints from a file; **it is not for the real arm** ([the rule and its one exception](https://github.com/rotematari/robot-lab/blob/HEAD/tasks/move-the-arm.md)). Other projects read the result without ROS:
`from hand_eye_calib import load; load().T_base_cam`.

Mock dry run (domain 86, `bash ../../lbr-motion/lbr-motion/tools/mock_up.sh` running):
`PYTHONNOUSERSITE=1 uv run --inexact pytest -m robot`. It fails at present (30 December 2026): the test's start pose is older
than the walls in the scene file, and the path to it now meets one.

## Setup

Tested on Ubuntu 24.04 with ROS 2 Jazzy and ZED SDK 5.4.1. The venv uses the
system Python (3.12, the one ROS is built for) with system site packages, so
`rclpy`, `tf2_ros` and `MoveItPy` come from `/opt/ros/jazzy` and their apt
dependencies. Locked packages (numpy, OpenCV) are installed in the venv and
take precedence. `PYTHONNOUSERSITE=1` keeps `~/.local` (which may hold another
`pyzed` and numpy) out of the path.

```bash
cd hand-eye-calib/hand-eye-calib      # from the lab folder
uv venv --system-site-packages --python /usr/bin/python3
uv sync --inexact --extra camera --extra board
uv pip install pip
PYTHONNOUSERSITE=1 .venv/bin/python /usr/local/zed/get_python_api.py   # downloads pyzed-*.whl here and installs it, pulling numpy 2
uv sync --inexact --extra camera --extra board                          # back to the locked numpy 1.26
uv pip install --no-deps --reinstall pyzed-*.whl                        # pyzed declares numpy>=2 but runs on 1.26
```

numpy stays below 2 because ROS Jazzy, MoveIt and the system scipy are built
for numpy 1.26. pyzed 5.4 runs on it: zed2i-stack's SVO tests pass in this venv.
`lbr-motion` (`../../lbr-motion/lbr-motion`) is installed editable. `--inexact` keeps `pyzed`,
which is installed outside `uv.lock`.

Check:

```bash
source /opt/ros/jazzy/setup.bash
PYTHONNOUSERSITE=1 .venv/bin/python -c "import rclpy, cv2, numpy, lbr_motion, pyzed.sl as sl; from moveit.planning import MoveItPy; print(numpy.__version__, cv2.__version__, sl.Camera.get_sdk_version())"
PYTHONNOUSERSITE=1 uv run --inexact pytest
```

## Board

ChArUco 6x6, DICT_4X4_50, 20 mm squares, 15 mm markers, OpenCV 4.11
(non-legacy pattern; `opencv-python` is pinned for this reason). Print
`hardware/charuco-board/charuco_board.pdf` at actual size, glue it onto a
flat, stiff plate (at least 140 x 140 mm), then set `BoardConfig.square_m` to the square size
measured with calipers. To regenerate:

```bash
uv run --extra board tools/make_board.py
```

## Drift tag

AprilTag 36h11 id 0, 60 mm black square. Print `hardware/drift-tag/tag36h11_id0.pdf` at actual size, glue it
flat on the table where the camera sees it, and set `drift.tag_size_m` to the measured edge. To regenerate:

```bash
uv run --extra board tools/make_tag.py
```

## Licence

Apache-2.0 (see [LICENSE](LICENSE)). Copyright 2026 Rotem Atari.

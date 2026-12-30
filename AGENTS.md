# hand-eye-calib

Eye-to-hand calibration of the static ZED 2i against the KUKA LBR Med 7 with a ChArUco board on the robot, published as the static tf `lbr_link_0 -> zed_left_optical`. The first live calibration was accepted on 8 Nov 2026.

## Environment and tests

Set up the venv with the steps in README.md "Setup" (system Python with system site packages, then pyzed installed with `--no-deps` so numpy stays below 2). Always use `--inexact`, or uv removes pyzed.

```bash
PYTHONNOUSERSITE=1 uv run --inexact pytest      # CPU tests; `zed` and `robot` tests are deselected
```

Mock dry run: with `bash ../../lbr-motion/lbr-motion/tools/mock_up.sh` running (domain 86), `PYTHONNOUSERSITE=1 uv run --inexact pytest -m robot`. It fails at present: its start pose is older than the walls (README).

## Real robot and camera

- The operator is the person standing at the robot with the stop in hand.
- `calibrate`, `startup` (when it recalibrates) and `touch-test` move the real arm and open the ZED 2i. A live calibration follows robot-lab's [calibration page](https://github.com/rotematari/robot-lab/blob/HEAD/tasks/calibrate-the-camera.md), the rule for the operator's yes on its [move-the-arm page](https://github.com/rotematari/robot-lab/blob/HEAD/tasks/move-the-arm.md), and `docs/real-robot-runsheet.md`.
- The real arm moves only when the operator asks. The sweep and each move of `touch-test` need the operator's own yes, and the operator types it themself: an assistant or script never gives that yes and never uses `--approve-file` or `--yes` on the real arm. The one exception is the workstation of the lab's owner, whose private instructions set its own rule. The short search and wrist-tilt moves of `calibrate` and `startup` run **without a question**, so the operator's hand is on the stop from the start. The CLI refuses `--yes` without `--mock`.

## Results

- Each run is saved to `runs/<stamp>/` (`calibration.yaml`, `samples.npz`, images, `config.yaml`); `runs/latest` points to the last accepted run. `runs/` is git-ignored.
- A rejected run is saved with `accepted: false` and leaves `runs/latest` unchanged.
- Other projects read the result without ROS: `from hand_eye_calib import load; load().T_base_cam`.
- The real-robot settings, including the acceptance gate `solve.accept_rms_px`, are in `configs/real.yaml`.

"""The sweep plans and executes on the mock Med 7 from a given camera pose (marked robot).

Needs `bash ../../lbr-motion/lbr-motion/tools/mock_up.sh` running, and the same ROS_DOMAIN_ID (not 85) and
ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST in this shell, with ROS and the overlay sourced. Fails since the walls entered
the scene file (15 Nov 2026): the path to PRESENT_DEG meets wall_neg_y.
"""
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib.config import SweepConfig

pytestmark = pytest.mark.robot
# presents the board to the camera below; found by sampling 40000 configurations on the mock (2 Nov)
PRESENT_DEG = (88.8, 81.8, 86.0, 100.6, -35.0, -40.3, 21.0)


def look_at(cam, target):
    z = np.subtract(target, cam) / np.linalg.norm(np.subtract(target, cam))
    down = np.array([0.0, 0.0, -1.0])
    y = down - down @ z * z
    y /= np.linalg.norm(y)
    return g.make_T(np.column_stack([np.cross(y, z), y, z]), cam)


def test_dry_run_sweep_on_mock(tmp_path):
    if os.environ.get("ROS_DOMAIN_ID", "0") == "85":
        pytest.fail("ROS_DOMAIN_ID 85 is the live robot; run the mock tests on another domain")
    config = tmp_path / "search.yaml"  # the dry run moves to search pose 1 and samples the sweep around it
    config.write_text(f"search:\n  poses_deg:\n  - {list(PRESENT_DEG)}\n")
    T = look_at([1.0, 0.3, 0.6], [0.0, 0.0, 0.35])  # facing the base from about 1 m
    cam = " ".join(f"{v:.6f}" for v in (*T[:3, 3], *g.to_rvec(T)[0]))
    cmd = [sys.executable, "-m", "hand_eye_calib.cli", "calibrate", "--config", str(config), "--mock", "--yes",
           "--dry-run-cam", cam]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    log = out.stdout + out.stderr
    assert out.returncode == 0, log[-4000:]
    moves = len(re.findall(r"^arrived:", log, flags=re.M))
    assert moves >= SweepConfig().min_poses, log[-4000:]
    assert "EXIT: OK" in log

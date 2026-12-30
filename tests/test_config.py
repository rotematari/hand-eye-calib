"""CalibConfig and its parts: defaults, validation, YAML round trip (no ROS, no camera)."""
import math
from pathlib import Path

import draccus
import numpy as np
import pytest

from hand_eye_calib.config import (CalibConfig, CameraConfig, DriftConfig, SearchConfig, SolveConfig,
                                   SweepConfig)


def test_defaults_valid():
    c = CalibConfig()
    assert c.camera.resolution == "HD2K" and c.camera.serial == 36986215
    # decided 2 Nov: 40 poses. Decided 4 Nov: the camera at the table edge sees the board 0.8-1.4 m away, and the
    # arm only has to stay above the table (envelope 1.2 m: the table footprint check bounds the reach)
    assert c.sweep.n_poses == 40 and c.sweep.min_poses == 20
    assert c.sweep.dist_min_m == 0.8 and c.sweep.dist_max_m == 1.4
    assert c.drift.max_shift_px == 1.0 and c.motion.envelope == 1.2 and c.motion.scaling == 0.10
    # board plate on the SensONE side pad, extending toward the gripper, facing flange +y (solved from 21 live views, 4 Nov)
    assert c.sweep.nominal_T_flange_board == (-0.06, 0.047, 0.0415, 1.5708, 0.0, 0.0)
    assert c.sweep.n_candidates == 3000 and c.sweep.joint_spread_deg == (25.0, 20.0, 25.0, 20.0, 35.0, 30.0, 45.0)
    assert c.board.squares_x == 6


@pytest.mark.parametrize("make", [
    lambda: SweepConfig(n_poses=10, min_poses=12),
    lambda: SweepConfig(dist_min_m=0.9, dist_max_m=0.6),
    lambda: SweepConfig(tilt_max_deg=95.0),
    lambda: SweepConfig(settle_s=-1.0),
    lambda: SweepConfig(nominal_T_flange_board=(0.0, 0.0, 0.1)),
    lambda: SweepConfig(joint_spread_deg=(25.0,) * 6),
    lambda: SweepConfig(joint_spread_deg=(25.0,) * 6 + (0.0,)),
    lambda: CameraConfig(resolution="VGA"),
    lambda: CameraConfig(frames_per_pose=0),
    lambda: DriftConfig(max_shift_px=-1.0),
    lambda: DriftConfig(tag_size_m=math.nan),
    lambda: DriftConfig(dictionary="DICT_UNKNOWN"),
    lambda: SolveConfig(min_corners=3),
    lambda: SolveConfig(max_flip_ratio=1.5),
    lambda: SolveConfig(loss="cubic"),
    lambda: SearchConfig(poses_deg=((0.0,) * 6,)),
    lambda: SearchConfig(poses_deg=((math.nan,) * 7,)),
])
def test_rejects(make):
    with pytest.raises(ValueError):
        make()


def test_yaml_round_trip(tmp_path):
    c = CalibConfig(search=SearchConfig(poses_deg=((0.0, 10.0, 0.0, -60.0, 0.0, 40.0, 0.0),)),
                    sweep=SweepConfig(n_poses=16, min_poses=10))
    path = tmp_path / "c.yaml"
    with open(path, "w") as f:
        draccus.dump(c, f)
    with open(path) as f:
        back = draccus.load(CalibConfig, f)
    assert back == c


def _plate_radius():
    """Largest distance of the board plate from the flange axis: the 140 mm square (10 mm white border round the
    120 mm board, 7 mm thick behind the face) and its 27 x 28 mm mounting tab, at the nominal mount."""
    from hand_eye_calib import geometry as g

    v = CalibConfig().sweep.nominal_T_flange_board
    T = g.from_rvec(v[3:], v[:3])
    xy = [(x, y) for x in (-0.01, 0.13) for y in (-0.01, 0.13)] + [(x, y) for x in (0.0465, 0.0735) for y in (-0.038, -0.01)]
    pts = np.array([[x, y, z] for x, y in xy for z in (0.0, 0.007)])
    p = pts @ T[:3, :3].T + T[:3, 3]
    return float(np.hypot(p[:, 0], p[:, 1]).max())


def test_nominal_board_faces_flange_y():
    """4 Nov live views: the board centre is 47 mm along flange +y and 101.5 mm along the flange axis, facing +y."""
    from hand_eye_calib import geometry as g

    v = CalibConfig().sweep.nominal_T_flange_board
    T = g.from_rvec(v[3:], v[:3])
    np.testing.assert_allclose(T[:3, :3] @ [0.06, 0.06, 0.0] + T[:3, 3], [0.0, 0.047, 0.1015], atol=1e-4)
    np.testing.assert_allclose(-T[:3, 2], [0.0, 1.0, 0.0], atol=1e-4)  # the board face looks along -board z


def test_tool_radius_encloses_the_plate():
    assert CalibConfig().motion.tool_radius >= _plate_radius() + 0.003, _plate_radius()


def test_real_preset():
    import draccus

    c = draccus.parse(CalibConfig, config_path=Path(__file__).resolve().parents[1] / "configs" / "real.yaml", args=[])
    # decided 4 Nov: 1.5 px; the 4 Nov views fit to 1.1 px, the rest is the robot's kinematic error
    assert c.solve.accept_rms_px == 1.5
    assert c.motion.tool_radius >= _plate_radius() + 0.003 and c.motion.envelope == 1.2

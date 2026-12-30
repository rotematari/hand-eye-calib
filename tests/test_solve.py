"""Robot-world/hand-eye solver on synthetic corners (no rendering)."""
import math

import numpy as np
import pytest

from scipy.optimize import least_squares

from hand_eye_calib import geometry as g
from hand_eye_calib import solve as S
from hand_eye_calib.board import BoardConfig
from hand_eye_calib.config import SolveConfig
from hand_eye_calib.solve import METHODS, Sample, solve
from hand_eye_calib.synth import make_samples

K = np.array([[1912.746, 0, 1175.594], [0, 1912.746, 603.166], [0, 0, 1]])  # ZED 2i S/N 36986215, HD2K
SIZE = (2208, 1242)
BOARD = BoardConfig()
SOLVE = SolveConfig()


def truth(rng):
    T_base_cam = g.make_T(g.Rotation.random(random_state=rng).as_matrix(), rng.uniform(-1.0, 1.0, 3))
    R_fb = g.Rotation.from_rotvec(rng.uniform(-1, 1, 3) * math.radians(20)).as_matrix()
    T_flange_board = g.make_T(R_fb, np.array([0.0, 0.0, 0.1]) + rng.uniform(-0.02, 0.02, 3))
    return T_base_cam, T_flange_board


def flange_poses(T_base_cam, T_flange_board, rng, n=24):
    """Board facing the camera at 0.6-0.9 m, tilted up to +-40 deg about x and y, rolled +-30 deg."""
    c = np.array([BOARD.squares_x * BOARD.square_m / 2, BOARD.squares_y * BOARD.square_m / 2, 0.0])
    out = []
    for _ in range(n):
        ax, ay = rng.uniform(-40, 40, 2)
        R = g.Rotation.from_euler("zyx", [rng.uniform(-30, 30), ay, ax], degrees=True).as_matrix()
        centre = np.array([rng.uniform(-0.12, 0.12), rng.uniform(-0.06, 0.06), rng.uniform(0.6, 0.9)])
        T_cam_board = g.make_T(R, centre - R @ c)
        out.append(T_base_cam @ T_cam_board @ g.inv(T_flange_board))
    return out


def err(Ta, Tb):
    return 1000 * float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), g.angle_deg(Ta[:3, :3].T @ Tb[:3, :3])


def samples_for(seed, noise_px=0.3, fk_m=1e-4, fk_rad=math.radians(0.01)):
    rng = np.random.default_rng(seed)
    Tbc, Tfb = truth(rng)
    s = make_samples(Tbc, Tfb, flange_poses(Tbc, Tfb, rng), BOARD, K, SIZE, noise_px, fk_m, fk_rad, rng)
    assert len(s) >= 20  # near fronto-parallel candidates fail the flip-ambiguity check; keep 20 accepted
    return Tbc, Tfb, s[:20]


@pytest.mark.parametrize("seed", range(5))
def test_synthetic_recovers_truth(seed):
    """The solver must reach the optimum the data allows (the refinement started from the
    truth); the absolute bound is the measured p95 over 40 seeds (0.72 mm, 0.071 deg) with margin. A target of
    0.5 mm / 0.05 deg holds in 57 % of seeds with this 12 cm board and 20 poses (95 % with 40 poses)."""
    Tbc, Tfb, s = samples_for(seed)
    sol = solve(s, BOARD, K, SOLVE)
    prob = S._Problem(s, BOARD, K)
    x = least_squares(prob.residuals, S._pack(Tbc, Tfb), loss=SOLVE.loss, f_scale=SOLVE.f_scale_px).x
    oracle = S._unpack(x)
    for est, best, ref in ((sol.T_base_cam, oracle[0], Tbc), (sol.T_flange_board, oracle[1], Tfb)):
        mm, deg = err(est, best)
        assert mm <= 0.01 and deg <= 0.001, ("not the data optimum", mm, deg)
        mm, deg = err(est, ref)
        assert mm <= 1.0 and deg <= 0.1, (mm, deg)


def test_frame_mapping_per_method():
    Tbc, Tfb, s = samples_for(10, noise_px=0.0, fk_m=0.0, fk_rad=0.0)
    sol = solve(s, BOARD, K, SOLVE)
    assert set(sol.methods) == set(METHODS)
    for name, (T_base_cam, T_flange_board) in sol.methods.items():
        assert np.abs(T_base_cam[:3, 3] - Tbc[:3, 3]).max() <= 1e-6, name
        assert np.abs(T_flange_board[:3, 3] - Tfb[:3, 3]).max() <= 1e-6, name


def test_report_fields():
    _, _, s = samples_for(11, fk_m=0.0, fk_rad=0.0)  # pixel noise only, so the RMS is 0.3 px per axis
    sol = solve(s, BOARD, K, SOLVE)
    assert abs(sol.rms_px - 0.3 * math.sqrt(2)) <= 0.3 * 0.3 * math.sqrt(2), sol.rms_px
    assert sol.per_pose_rms_px.shape == (len(s),)
    assert math.isfinite(sol.loo_mm) and math.isfinite(sol.loo_deg)
    assert math.isfinite(sol.spread_mm) and math.isfinite(sol.spread_deg)


def test_too_few_samples_raises():
    _, _, s = samples_for(12)
    with pytest.raises(ValueError):
        solve(s[:2], BOARD, K, SOLVE)


def test_outlier_pose_down_weighted():
    Tbc, Tfb, s = samples_for(13)
    bad = s[7].T_base_flange.copy()
    bad[:3, 3] += np.array([0.005, 0.0, 0.0])
    s[7] = Sample(bad, s[7].view)
    sol = solve(s, BOARD, K, SOLVE)
    mm, _ = err(sol.T_base_cam, Tbc)
    assert mm <= 1.0, mm
    assert int(np.argmax(sol.per_pose_rms_px)) == 7

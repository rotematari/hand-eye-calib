"""Eye-to-hand solve: camera in the robot base and board on the flange, from (flange pose, board view) samples.

The chain is T_cam_board = T_cam_base · T_base_flange · T_flange_board. Four closed forms start it (OpenCV
robot-world/hand-eye Shah and Li, hand-eye Tsai and Park in the eye-to-hand form); the one with the lowest
reprojection RMS seeds a robust least-squares refinement over both transforms on the corner pixels.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import geometry as g
from .board import BoardConfig, make_board
from .config import SolveConfig
from .detect import BoardView

RWHE = {"shah": cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH, "li": cv2.CALIB_ROBOT_WORLD_HAND_EYE_LI}
HE = {"tsai": cv2.CALIB_HAND_EYE_TSAI, "park": cv2.CALIB_HAND_EYE_PARK}
METHODS = (*RWHE, *HE)


@dataclass
class Sample:
    T_base_flange: np.ndarray  # (4, 4) from TF at capture
    view: BoardView


@dataclass
class Solution:
    T_base_cam: np.ndarray
    T_flange_board: np.ndarray
    rms_px: float  # corner reprojection RMS (2D distance) over all samples
    per_pose_rms_px: np.ndarray  # (n_samples,)
    methods: dict = field(default_factory=dict)  # name -> (T_base_cam, T_flange_board) from each closed form
    spread_mm: float = 0.0  # largest T_base_cam difference between the closed forms
    spread_deg: float = 0.0
    loo_mm: float = 0.0  # largest leave-one-out T_base_cam deviation from the full refined result
    loo_deg: float = 0.0


def _split(Ts):
    return [T[:3, :3] for T in Ts], [T[:3, 3].reshape(3, 1) for T in Ts]


def _closed_forms(samples):
    """name -> (T_base_cam, T_flange_board)."""
    T_bf = [s.T_base_flange for s in samples]
    T_cb = [s.view.T_cam_board for s in samples]
    out = {}
    # Robot-world/hand-eye with OpenCV's roles mapped: its "camera" is the board, its "world" is the camera,
    # its "gripper" is the flange. world2cam = T_board_cam, base2gripper = T_flange_base.
    Rw, tw = _split([g.inv(T) for T in T_cb])
    Rb, tb = _split([g.inv(T) for T in T_bf])
    for name, method in RWHE.items():
        R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(Rw, tw, Rb, tb, method=method)
        T_cam_base, T_board_flange = g.make_T(R_b2w, t_b2w), g.make_T(R_g2c, t_g2c)
        out[name] = (g.inv(T_cam_base), g.inv(T_board_flange))
    # Hand-eye, eye-to-hand form: base2gripper in place of gripper2base; the output is T_base_cam.
    Rt, tt = _split(T_cb)
    for name, method in HE.items():
        R, t = cv2.calibrateHandEye(Rb, tb, Rt, tt, method=method)
        T_base_cam = g.make_T(R, t)
        out[name] = (T_base_cam, _flange_board(T_base_cam, T_bf, T_cb))
    return out


def _flange_board(T_base_cam, T_bf, T_cb):
    """Mean of T_flange_board = T_flange_base · T_base_cam · T_cam_board over the samples."""
    Ts = [g.inv(a) @ T_base_cam @ b for a, b in zip(T_bf, T_cb)]
    R = g.Rotation.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix()
    return g.make_T(R, np.mean([T[:3, 3] for T in Ts], axis=0))


class _Problem:
    """Corner residuals for all samples, vectorised over corners."""

    def __init__(self, samples, board: BoardConfig, K):
        obj = make_board(board).getChessboardCorners()
        self.K = K
        self.idx = np.concatenate([np.full(len(s.view.ids), i) for i, s in enumerate(samples)])
        self.P = np.concatenate([obj[s.view.ids] for s in samples])  # (M, 3) in the board frame
        self.uv = np.concatenate([s.view.corners_px for s in samples])  # (M, 2)
        self.T_bf = np.stack([s.T_base_flange for s in samples])
        self.n = len(samples)

    def residuals(self, x, keep=None):
        T_cam_base = g.from_rvec(x[0:3], x[3:6])
        T_fb = g.from_rvec(x[6:9], x[9:12])
        T_cf = T_cam_base @ self.T_bf  # (S, 4, 4)
        p_f = self.P @ T_fb[:3, :3].T + T_fb[:3, 3]
        p_c = np.einsum("mij,mj->mi", T_cf[self.idx, :3, :3], p_f) + T_cf[self.idx, :3, 3]
        q = p_c @ self.K.T
        r = q[:, :2] / q[:, 2:3] - self.uv
        return (r if keep is None else r[keep]).ravel()

    def per_pose_rms(self, x):
        d2 = (self.residuals(x).reshape(-1, 2) ** 2).sum(axis=1)
        return np.sqrt(np.bincount(self.idx, d2, self.n) / np.bincount(self.idx, minlength=self.n))


def _pack(T_base_cam, T_flange_board):
    return np.concatenate([*g.to_rvec(g.inv(T_base_cam)), *g.to_rvec(T_flange_board)])


def _unpack(x):
    return g.inv(g.from_rvec(x[0:3], x[3:6])), g.from_rvec(x[6:9], x[9:12])


def _rms(prob, x, keep=None):
    r = prob.residuals(x, keep).reshape(-1, 2)
    return float(math.sqrt((r**2).sum(axis=1).mean()))


def _diff(Ta, Tb):
    return 1000 * float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), g.angle_deg(Ta[:3, :3].T @ Tb[:3, :3])


def solve(samples: list[Sample], board: BoardConfig, K, cfg: SolveConfig) -> Solution:
    if len(samples) < 3:
        raise ValueError(f"need at least 3 samples, got {len(samples)}")
    methods = _closed_forms(samples)
    prob = _Problem(samples, board, K)
    starts = {name: _pack(*Ts) for name, Ts in methods.items()}
    x0 = min(starts.values(), key=lambda x: _rms(prob, x))

    def refine(x_start, keep=None):
        return least_squares(prob.residuals, x_start, args=(keep,), loss=cfg.loss, f_scale=cfg.f_scale_px).x

    x = refine(x0)
    T_base_cam, T_flange_board = _unpack(x)

    spread = [_diff(methods[a][0], methods[b][0]) for i, a in enumerate(METHODS) for b in METHODS[i + 1 :]]
    loo = []
    for i in range(prob.n):
        xi = refine(x, keep=prob.idx != i)  # warm start from the full result
        loo.append(_diff(_unpack(xi)[0], T_base_cam))
    return Solution(
        T_base_cam=T_base_cam,
        T_flange_board=T_flange_board,
        rms_px=_rms(prob, x),
        per_pose_rms_px=prob.per_pose_rms(x),
        methods=methods,
        spread_mm=max(s[0] for s in spread),
        spread_deg=max(s[1] for s in spread),
        loo_mm=max(d[0] for d in loo),
        loo_deg=max(d[1] for d in loo),
    )

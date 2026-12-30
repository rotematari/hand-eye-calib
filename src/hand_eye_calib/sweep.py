"""Sweep planning, geometry only: where to put the board so the camera sees it from many directions.

From a seed camera pose and a configuration that presents the board: random joint-space configurations around
it that keep the board in view, pass the body checks and keep the arm above the table, and a spread-out subset by
farthest-point sampling.
Planning and execution are the caller's (lbr_motion.Mover).
"""
import lbr_motion.checks as mc
import numpy as np
from lbr_motion.config import MotionLimits

from . import geometry as g
from .board import BoardConfig, make_board
from .config import SweepConfig

def seed_cam_base(T_cam_board, T_base_flange, T_flange_board):
    """T_cam_base from one board view, its flange pose and a (nominal) board-in-flange transform."""
    return T_cam_board @ g.inv(T_flange_board) @ g.inv(T_base_flange)


def outside_table(Q, chain, motion: MotionLimits) -> np.ndarray:
    """Per configuration, how far (m) the arm and tool capsules reach past the table footprint in XY (<= 0: the
    whole arm is above the table). Decided 4 Nov: the arm may go anywhere above the table and nowhere else."""
    centre, half = np.array(mc.TABLE_CENTRE_XY), np.array(mc.TABLE_SIZE[:2]) / 2
    out = []
    for frames in mc.fk_batch(chain, np.atleast_2d(np.asarray(Q, float))):
        caps = mc.body_capsules(frames, motion.link_radius, motion.tool_radius)
        out.append(max(float(np.max(np.abs(p[:2] - centre) - half)) + r for _, p0, p1, r in caps for p in (p0, p1)))
    return np.array(out)


def _board_centre(board: BoardConfig):
    return np.array([board.squares_x * board.square_m / 2, board.squares_y * board.square_m / 2, 0.0])


def joint_targets(q_centre, T_cam_base, T_flange_board, board: BoardConfig, K, size_wh, cfg: SweepConfig,
                  motion: MotionLimits, rng) -> list[np.ndarray]:
    """Candidate sweep configurations: q_centre (a pose where the camera sees the board) plus uniform joint
    perturbations of up to joint_spread_deg. Kept only if all joints stay margin_deg inside their limits, every
    corner projects inside the image margin, the board centre is dist_min_m..dist_max_m from the camera and
    tilted at most tilt_max_deg from facing it, lbr-motion's body checks pass at the configuration and the arm is
    above the table (outside_table).

    Sampled in joint space because Cartesian board targets with IK left the arm folded near its limits and
    the planner refused the paths between them (mock, 2 Nov)."""
    w, h = size_wh
    m = cfg.image_margin_px
    chain, limits = mc.load_chain(), mc.load_limits()
    margin = np.radians(motion.margin_deg)
    lower = np.array([lim["lower"] for lim in limits]) + margin
    upper = np.array([lim["upper"] for lim in limits]) - margin
    Q = np.asarray(q_centre, float) + np.radians(cfg.joint_spread_deg) * rng.uniform(-1.0, 1.0, (cfg.n_candidates, 7))
    Q = Q[np.all((Q >= lower) & (Q <= upper), axis=1)]
    if not len(Q):
        return []
    T_cb = T_cam_base @ mc.fk_batch(chain, Q)[:, 7] @ T_flange_board  # (N, 4, 4)
    R, t = T_cb[:, :3, :3], T_cb[:, :3, 3]
    p = np.einsum("nij,kj->nki", R, make_board(board).getChessboardCorners()) + t[:, None]  # (N, corners, 3)
    z = np.maximum(p[..., 2], 1e-9)
    u = (K[0, 0] * p[..., 0] + K[0, 2] * z) / z
    v = (K[1, 1] * p[..., 1] + K[1, 2] * z) / z
    c = R @ _board_centre(board) + t
    dist = np.linalg.norm(c, axis=1)
    cos_tilt = np.einsum("ni,ni->n", R[:, :, 2], c) / dist  # board z points away from the camera when facing it
    ok = ((p[..., 2] > 0).all(1) & (u >= m).all(1) & (u <= w - m).all(1) & (v >= m).all(1) & (v <= h - m).all(1)
          & (dist >= cfg.dist_min_m) & (dist <= cfg.dist_max_m) & (cos_tilt >= np.cos(np.radians(cfg.tilt_max_deg))))
    out = []
    for q in Q[ok]:
        body = mc.check_body(q[None], chain, envelope=motion.envelope, base_height=motion.base_height,
                             table_clearance_min=motion.table_clearance, self_clearance_min=motion.self_clearance,
                             link_radius=motion.link_radius, tool_radius=motion.tool_radius)
        if body["ok"] and outside_table(q, chain, motion)[0] <= 0.0:
            out.append(q)
    return out


def pick_spread(T_list, n) -> list[int]:
    """n indices by farthest-point sampling on angle_deg(R_i^T R_j) + 100 * |t_i - t_j| (m), starting from the
    candidate nearest the median position."""
    if not T_list:
        return []
    Ts = np.stack(T_list)
    R, t = Ts[:, :3, :3], Ts[:, :3, 3]
    cos = np.clip((np.einsum("aij,bij->ab", R, R) - 1.0) / 2.0, -1.0, 1.0)
    D = np.degrees(np.arccos(cos)) + 100.0 * np.linalg.norm(t[:, None] - t[None], axis=2)
    picked = [int(np.argmin(np.linalg.norm(t - np.median(t, axis=0), axis=1)))]
    nearest = D[picked[0]].copy()
    while len(picked) < min(n, len(T_list)):
        i = int(np.argmax(nearest))
        picked.append(i)
        nearest = np.minimum(nearest, D[i])
    return picked


def require_poses(n_ok: int, cfg: SweepConfig) -> None:
    if n_ok < cfg.min_poses:
        raise RuntimeError(f"only {n_ok} sweep poses usable; sweep.min_poses is {cfg.min_poses}. "
                           "Move the camera closer to the robot or check the seed.")

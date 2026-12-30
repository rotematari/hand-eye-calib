"""Touch test: the camera locates the drift tag's corners on the table; the fingertip goes above three of them.

The operator (the person standing at the robot with the stop in hand) measures the fingertip's horizontal offset
from each corner (square and ruler) and its height (calipers). Pass: within 3 mm. The fingertip is lbr-motion's TCP, the stock Hand-E pad
centre 0.19005 m from the flange.
"""
import lbr_motion.checks as mc
import numpy as np

from . import geometry as g
from .calibrate import RESTART_PROMPT, _confirm
from .detect import detect_tag, tag_pose

# 0.12 m: the tool capsule (motion.tool_radius 0.09 m past the TCP) plus the 0.02 m table clearance plus plan
# validation's joint-step inflation (~2 mm) need >= 0.112 m over the tabletop; 0.10 m was refused.
HOVER_M = 0.12
MIN_UP_COS = np.cos(np.radians(45))  # the tag normal must be within 45 deg of base +z: a tag lying on the table


def touch_targets(tag_corners_px, calib, K, cfg, hover_m: float = HOVER_M, tcp_m: float = mc.TCP_FROM_EE):
    """T_base_flange for the first three tag corners: the fingertip hover_m above each along the tag normal,
    the gripper z-axis along -normal and its x-axis along the tag's x. ValueError if the tag is not on the table."""
    T_base_tag = calib.T_base_cam @ tag_pose(tag_corners_px, cfg, K)
    n = T_base_tag[:3, 2]
    if n[2] < MIN_UP_COS:
        raise ValueError(f"tag normal {np.round(n, 3).tolist()} is not within 45 deg of up: the touch test needs "
                         "the tag lying on the table")
    s = cfg.tag_size_m / 2
    corners = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0]]) @ T_base_tag[:3, :3].T + T_base_tag[:3, 3]
    z = -n
    x = T_base_tag[:3, 0]
    R = np.column_stack([x, np.cross(z, x), z])
    return [g.make_T(R, p + (hover_m + tcp_m) * n) for p in corners]


def run_touch_test(cfg, mover, camera, calib, confirm, wait, log=print):
    """Show, confirm and execute a move above each of three tag corners, printing the predicted corner and
    waiting (wait(prompt)) while the operator measures. RuntimeError on a refusal; nothing more moves."""
    if calib.resolution != cfg.camera.resolution:
        raise RuntimeError(f"calibration is at {calib.resolution}, the camera at {cfg.camera.resolution}: "
                           "the tag pixels need the calibration's resolution")
    if not cfg.mock:
        _confirm(confirm, RESTART_PROMPT)
    mover.setup_scene()
    tag = detect_tag(camera.grab(cfg.drift.frames), cfg.drift)
    if tag is None:
        raise RuntimeError("drift tag not seen in every frame; nothing moved")
    targets = touch_targets(tag, calib, camera.K, cfg.drift)
    q = mover.current_q()
    for i, T in enumerate(targets, 1):
        goal = mover.ik(T, q)
        if goal is None:
            raise RuntimeError(f"no IK for the hover above tag corner {i}/3")
        a = mover.plan(goal)
        mover.display([a])
        _confirm(confirm, f"Move the fingertip {HOVER_M:.2f} m above tag corner {i}/3, shown in RViz?")
        mover.execute(a)
        q = a.Q[-1]
        tip = T[:3, 3] + T[:3, 2] * mc.TCP_FROM_EE
        corner = tip + T[:3, 2] * HOVER_M
        log(f"corner {i}/3: predicted corner {np.round(1000 * corner, 1).tolist()} mm in lbr_link_0; the fingertip "
            f"should be {1000 * HOVER_M:.0f} mm straight above it")
        wait(f"Measure corner {i}/3 (horizontal: square and ruler; height: calipers), then press Enter")

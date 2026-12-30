"""run_calibration end to end with a fake robot, a rendering fake camera and fake TF (no ROS, no hardware)."""
import dataclasses
from types import SimpleNamespace

import lbr_motion.checks as mc
import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib import load
from hand_eye_calib.calibrate import run_calibration
from hand_eye_calib.config import CalibConfig, CameraConfig, SearchConfig, SolveConfig, SweepConfig
from render import render_board

K = np.array([[956.373, 0, 587.797], [0, 956.373, 301.583], [0, 0, 1]])  # HD2K intrinsics at half resolution
SIZE = (1104, 621)


def look_at(cam, target):
    z = np.subtract(target, cam) / np.linalg.norm(np.subtract(target, cam))
    down = np.array([0.0, 0.0, -1.0])
    y = down - down @ z * z
    y /= np.linalg.norm(y)
    return g.make_T(np.column_stack([np.cross(y, z), y, z]), cam)


T_BASE_CAM = g.from_rvec([-0.1117, 2.3754, -2.0148], [-0.565, 1.488, 0.567])  # the real layout, seeded 4 Nov
NOMINAL = SweepConfig().nominal_T_flange_board
T_FB = g.from_rvec(NOMINAL[3:], NOMINAL[:3]) @ g.from_rvec(np.radians([3.0, -2.0, 4.0]), [0.004, -0.006, 0.005])  # truth: nominal, off
SEARCH_Q = np.radians([-56.4, -44.09, -4.46, 90.71, -66.47, 72.44, 42.99])  # presents the board to this camera (view2, 4 Nov)
CHAIN = mc.load_chain()
LOWER = np.array([lim["lower"] for lim in mc.load_limits()])
UPPER = np.array([lim["upper"] for lim in mc.load_limits()])


START_INSIDE_MARGINS = np.radians([132.53, 52.75, 13.34, -63.8, 167.15, -59.22, -32.28])  # live, 4 Nov


class FakeMover:
    """Joint-space robot: the flange pose is the kinematic model's FK. refuse_every=n refuses every n-th plan;
    detour_every=n routes every n-th plan through detour_q (a configuration off the table). arrive_off: like the live
    arm, every move stops this far (rad, each joint) short of the plan's end; execute checks, like lbr_motion.Mover,
    that a plan starts where the arm is and that it arrived within m.lin_tol."""

    def __init__(self, refuse_every=0, detour_every=0, detour_q=None, arrive_off=0.0):
        self.q = SEARCH_Q.copy()
        self.arrive_off = arrive_off
        self.executed, self.boxes, self.planned, self.limits_used = [], [], 0, []
        self.refuse_every, self.detour_every, self.detour_q = refuse_every, detour_every, detour_q
        self.m = CalibConfig().motion  # like lbr_motion.Mover: the plan checks use self.m

    def setup_scene(self):
        pass

    def add_box(self, name, size, T):
        self.boxes.append(name)

    def current_q(self):
        return self.q.copy()

    def plan(self, goal_q, start_q=None):
        self.planned += 1
        if self.refuse_every and self.planned % self.refuse_every == 0:
            raise RuntimeError("plan refused by the offline checks: test")
        goal_q = np.asarray(goal_q, float)
        start = self.q if start_q is None else start_q
        self.limits_used.append(self.m)
        # like lbr-motion's validate_plan: body and joint-margin checks along the whole (joint-linear) path
        path = start + np.linspace(0.0, 1.0, 40)[:, None] * (goal_q - start)
        b = mc.check_body(path, CHAIN, envelope=self.m.envelope, table_clearance_min=self.m.table_clearance,
                          self_clearance_min=self.m.self_clearance, link_radius=self.m.link_radius,
                          tool_radius=self.m.tool_radius)
        margin = np.radians(self.m.margin_deg)
        inside = np.all((path >= LOWER + margin - 1e-12) & (path <= UPPER - margin + 1e-12))
        if not b["ok"] or not inside:
            raise RuntimeError("plan refused by the offline checks: " + "; ".join(b["problems"] + ["joint margin"] * (not inside)))
        if self.detour_every and self.planned % self.detour_every == 0:
            return SimpleNamespace(Q=np.stack([start, self.detour_q, goal_q]), planner="PTP")
        return SimpleNamespace(Q=np.stack([start, goal_q]), planner="PTP")

    def display(self, approved):
        pass

    def execute(self, a):
        if np.abs(a.Q[0] - self.q).max() > 1e-5:
            raise RuntimeError("start state: the plan does not start where the arm is")
        if self.arrive_off > self.m.lin_tol:
            raise RuntimeError(f"arrived {self.arrive_off:.2e} rad from the plan's end (allowed {self.m.lin_tol:g})")
        self.q = a.Q[-1] - self.arrive_off
        self.executed.append(self.q.copy())

    def T(self):
        return mc.fk(CHAIN, self.q)[7]


class FakeCamera:
    """blank: never shows the board; blank_at: shows no board while the arm is at that configuration."""

    def __init__(self, mover, blank=False, blank_at=None):
        self.mover, self.blank, self.blank_at = mover, blank, blank_at
        self.K, self.size_wh = K, SIZE
        self.intrinsics = {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "width": SIZE[0], "height": SIZE[1]}

    def grab(self, n):
        if self.blank or (self.blank_at is not None and np.allclose(self.mover.q, self.blank_at)):
            return [np.full((SIZE[1], SIZE[0], 3), 110, np.uint8)] * n
        T_cam_board = g.inv(T_BASE_CAM) @ self.mover.T() @ T_FB
        return [render_board(CFG.board, K, T_cam_board, SIZE)] * n  # noise-free: render bias alone tests the flow


class FakeTf:
    def __init__(self, mover, stale_at=None):
        self.mover, self.stale_at, self.calls, self.t = mover, stale_at, 0, 0

    def now_ns(self):
        self.t += 1
        return self.t

    def pose(self, after_ns, max_age_s):
        self.calls += 1
        if self.calls == self.stale_at:
            raise RuntimeError("stale TF: lbr_link_ee stamp before the settle time")
        return self.mover.T().copy()


CFG = CalibConfig(
    camera=CameraConfig(frames_per_pose=1),
    search=SearchConfig(poses_deg=(tuple(np.degrees(SEARCH_Q)),)),
    # dist_max_m 1.1: at the half-resolution render a board farther away is too small to detect every time
    sweep=SweepConfig(n_poses=12, min_poses=8, settle_s=0.0, n_candidates=1500, dist_max_m=1.1),
    solve=SolveConfig(min_corners=12),
    mock=True,
)


def run(tmp_path, mover=None, camera=None, tf=None, confirm=lambda p: True, cfg=None, logs=None, show=None):
    mover = mover or FakeMover()
    cfg = dataclasses.replace(cfg or CFG, runs_dir=tmp_path / "runs")
    out = run_calibration(cfg, mover, camera or FakeCamera(mover), tf or FakeTf(mover), confirm, show=show,
                          log=(logs.append if logs is not None else lambda *a: None), rng=np.random.default_rng(1))
    return out, mover


def err(Ta, Tb):
    return 1000 * float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), g.angle_deg(Ta[:3, :3].T @ Tb[:3, :3])


def test_full_run_recovers_truth_and_saves(tmp_path):
    run_dir, mover = run(tmp_path)
    c = load(tmp_path / "runs")
    assert c.run_dir == run_dir.resolve()
    mm, deg = err(c.T_base_cam, T_BASE_CAM)
    assert mm <= 1.0 and deg <= 0.1, (mm, deg)
    assert mover.boxes == []  # decided 4 Nov: no camera keep-out boxes in the planning scene
    assert len(mover.executed) == CFG.sweep.n_poses  # the board was seen at the start pose: no search move


def test_declined_confirmation_moves_nothing(tmp_path):
    mover = FakeMover()
    with pytest.raises(RuntimeError, match="declined"):
        run(tmp_path, mover=mover, confirm=lambda p: "sweep" not in p)
    assert mover.executed == []
    with pytest.raises(RuntimeError, match="declined"):
        run(tmp_path, mover=mover, confirm=lambda p: False, cfg=dataclasses.replace(CFG, mock=False))
    assert mover.executed == []


def test_stale_tf_refused(tmp_path):
    mover, logs = FakeMover(), []
    tf = FakeTf(mover, stale_at=4)  # call 1 is the start-pose seed; 4 is the third sweep pose
    run(tmp_path, mover=mover, tf=tf, logs=logs)
    npz = np.load(load(tmp_path / "runs").run_dir / "samples.npz")
    assert len(npz["T_base_flange"]) == CFG.sweep.n_poses - 1
    assert any("pose 3" in line and "stale TF" in line for line in logs), logs


def test_rejected_solution_keeps_latest(tmp_path):
    first, _ = run(tmp_path)
    strict = dataclasses.replace(CFG, solve=SolveConfig(min_corners=12, accept_rms_px=1e-3))
    with pytest.raises(RuntimeError, match="accept_rms_px"):
        run(tmp_path, cfg=strict)
    assert load(tmp_path / "runs").run_dir == first.resolve()
    rejected = [d for d in (tmp_path / "runs").iterdir() if d.is_dir() and not d.is_symlink() and d != first]
    assert len(rejected) == 1 and "accepted: false" in (rejected[0] / "calibration.yaml").read_text()
    with pytest.raises(ValueError, match="accepted"):
        load(rejected[0])


def test_board_never_found_raises(tmp_path):
    mover = FakeMover()
    with pytest.raises(RuntimeError, match="board not seen"):
        run(tmp_path, mover=mover, camera=FakeCamera(mover, blank=True))
    assert len(mover.executed) == 2  # the wrist tilt, then the one search pose; no sweep


def test_sweep_moves_start_where_the_arm_stopped(tmp_path):
    # live, 4 Nov: the JTC (no goal tolerance) holds the arm ~1.2 mrad short of each plan's end
    cfg = dataclasses.replace(CFG, motion=dataclasses.replace(CFG.motion, lin_tol=3e-3))
    mover = FakeMover(arrive_off=1.2e-3)
    mover.m = cfg.motion  # the CLI builds the Mover with cfg.motion
    run(tmp_path, mover=mover, cfg=cfg)
    assert len(mover.executed) == CFG.sweep.n_poses
    load(tmp_path / "runs")


def test_board_unreadable_at_the_start_tilts_the_wrist_first(tmp_path):
    mover, prompts = FakeMover(), []
    _, mover = run(tmp_path, mover=mover, camera=FakeCamera(mover, blank_at=SEARCH_Q),
                     confirm=lambda p: prompts.append(p) or True, cfg=dataclasses.replace(CFG, mock=False))
    step = np.degrees(mover.executed[0] - SEARCH_Q)
    moved = np.flatnonzero(np.abs(step) > 1e-9)
    assert set(moved) <= {4, 5} and np.abs(step).max() == pytest.approx(CFG.search.tilt_deg)  # A5 or A6 only
    assert len(prompts) == 1 and "sweep" in prompts[0]  # decided 4 Nov: the sweep is the one approval
    load(tmp_path / "runs")  # raises unless the run was accepted


def test_refused_plans_are_dropped(tmp_path):
    mover, logs = FakeMover(refuse_every=5), []
    run(tmp_path, mover=mover, logs=logs)
    assert any("refused" in line for line in logs)
    assert len(mover.executed) >= CFG.sweep.min_poses


def test_sweep_poses_shown_before_the_one_confirmation(tmp_path):
    """Decided 4 Nov: every sweep board frame is shown in RViz, then one typed yes runs the whole calibration."""
    events = []
    mover = FakeMover()
    run(tmp_path, mover=mover, cfg=dataclasses.replace(CFG, mock=False),
        confirm=lambda p: events.append(("confirm", p)) or True,
        show=lambda T_base_board, T_base_cam: events.append(("show", T_base_board, T_base_cam)))
    assert [e[0] for e in events] == ["show", "confirm"], events
    _, boards, T_cam = events[0]
    assert len(boards) == len(mover.executed) == CFG.sweep.n_poses
    for T_bb, q in zip(boards, mover.executed):  # each frame is the board where the sweep puts it
        assert np.allclose(T_bb, mc.fk(CHAIN, q)[7] @ g.from_rvec(NOMINAL[3:], NOMINAL[:3]), atol=1e-9)
    mm, deg = err(T_cam, T_BASE_CAM)
    assert mm < 100.0 and deg < 6.0  # the one-view seed: the truth mount is ~5 deg off nominal, ~6 cm at 1 m


def test_start_inside_the_margins_escapes_first(tmp_path):
    """The arm may start where the board is seen but the body checks fail (tool 6 mm from the table, A5 2 deg
    from its limit: the live start of 4 Nov, where every direct path to a sweep pose first dips toward the table).
    One short escape move goes first, along which the table clearance and the joint-limit room only grow, and it
    ends inside the normal margins; every sweep move uses the normal margins. Nothing is captured at the escape."""
    mover = FakeMover()
    mover.q = START_INSIDE_MARGINS.copy()
    run_dir, _ = run(tmp_path, mover=mover)
    m = CFG.motion
    first, rest = mover.limits_used[0], mover.limits_used[1:]
    assert first.table_clearance < m.table_clearance and first.margin_deg < m.margin_deg
    assert all(r == m for r in rest)
    escape = mover.executed[0]
    assert np.degrees(np.abs(escape - START_INSIDE_MARGINS)).max() <= 15.0
    assert len(mover.executed) == 1 + CFG.sweep.n_poses
    assert len(np.load(run_dir / "samples.npz")["T_base_flange"]) == CFG.sweep.n_poses


def test_start_inside_the_margins_shown_and_confirmed_once(tmp_path):
    events, mover = [], FakeMover()
    mover.q = START_INSIDE_MARGINS.copy()
    run(tmp_path, mover=mover, cfg=dataclasses.replace(CFG, mock=False), confirm=lambda p: events.append("confirm") or True,
        show=lambda boards, cam: events.append(("show", len(boards))))
    assert events == [("show", CFG.sweep.n_poses), "confirm"]


def test_plans_leaving_the_table_are_dropped(tmp_path):
    """Decided 4 Nov: the arm stays above the table along every path, not only at the sweep poses."""
    off = np.radians([0.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # arm laid out along +x, past the table's edge
    mover, logs = FakeMover(detour_every=4, detour_q=off), []
    run(tmp_path, mover=mover, logs=logs)
    assert any("table" in line and "refused" in line for line in logs), logs
    assert len(mover.executed) >= CFG.sweep.min_poses
    assert not any(np.allclose(q, off) for q in mover.executed)


def test_dry_run_moves_without_camera(tmp_path):
    mover, prompts = FakeMover(), []
    mover.q = np.zeros(7)  # starts away from the presenting pose: the dry run goes to search pose 1 first
    cfg = dataclasses.replace(CFG, runs_dir=tmp_path / "runs")
    out = run_calibration(cfg, mover, None, None, lambda p: prompts.append(p) or True, dry_run_T_base_cam=T_BASE_CAM,
                          log=lambda *a: None, rng=np.random.default_rng(1))
    assert out is None and len(mover.executed) == 1 + CFG.sweep.n_poses
    assert np.allclose(mover.executed[0], SEARCH_Q) and len(prompts) == 1 and "sweep" in prompts[0]
    spread = np.radians(CFG.sweep.joint_spread_deg)
    assert all(np.all(np.abs(q - SEARCH_Q) <= spread + 1e-12) for q in mover.executed[1:])
    assert not (tmp_path / "runs").exists()
    assert mover.boxes == []  # decided 4 Nov: no camera keep-out boxes in the planning scene


def test_dry_run_without_search_pose_sweeps_from_here(tmp_path):
    mover = FakeMover()
    cfg = dataclasses.replace(CFG, runs_dir=tmp_path / "runs", search=SearchConfig())
    run_calibration(cfg, mover, None, None, lambda p: True, dry_run_T_base_cam=T_BASE_CAM, log=lambda *a: None,
                    rng=np.random.default_rng(1))
    assert len(mover.executed) == CFG.sweep.n_poses


def test_sweep_stays_around_the_presenting_pose(tmp_path):
    _, mover = run(tmp_path)
    spread = np.radians(CFG.sweep.joint_spread_deg)
    assert all(np.all(np.abs(q - SEARCH_Q) <= spread + 1e-12) for q in mover.executed)
    assert len({q.tobytes() for q in mover.executed}) == CFG.sweep.n_poses

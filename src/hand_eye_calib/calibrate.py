"""The calibrate flow: find the board, seed the camera, plan the sweep, capture, solve, save.

Robot, camera and TF come in as objects (lbr_motion.Mover, ros_io.Camera, ros_io.FlangeTf), so the flow runs
with fakes in the tests. Every motion is shown in RViz first. The search and wrist-tilt moves (short, checked) run
without a prompt; the sweep is the one confirmation (decided 4 Nov). A refusal anywhere moves nothing more.
"""
import contextlib
import dataclasses
import math
import time

import lbr_motion.checks as mc
import numpy as np

from . import geometry as g
from .detect import detect_charuco, detect_tag
from .drift import decide
from .solve import Sample, solve
from .store import load, save_run
from .sweep import joint_targets, outside_table, pick_spread, require_poses, seed_cam_base

RESTART_PROMPT = "LBRServer and the driver were restarted since the robot last moved?"  # touch test
RESOLUTION_TOL = (1.0, 0.1)  # mm, deg: the 2K and 720p board poses must agree this well
# ZED 2i S/N 36986215 rectified HD2K intrinsics: the dry run plans with these when no camera is open
DRY_RUN_K = np.array([[1912.746, 0.0, 1175.594], [0.0, 1912.746, 603.166], [0.0, 0.0, 1.0]])
DRY_RUN_SIZE = (2208, 1242)


def _confirm(confirm, prompt):
    if not confirm(prompt):
        raise RuntimeError(f"operator declined ({prompt!r}); nothing executed")


def nominal_flange_board(cfg):
    v = cfg.sweep.nominal_T_flange_board
    return g.from_rvec(v[3:], v[:3])


def _look(cfg, camera, flange_tf, log, where):
    """(T_cam_board, T_base_flange) at the current pose, or None if the board is not seen."""
    time.sleep(cfg.sweep.settle_s)
    after = flange_tf.now_ns()
    view = detect_charuco(camera.grab(cfg.camera.frames_per_pose), cfg.board, camera.K, cfg.solve, log)
    if view is None:
        log(f"search: board not seen at {where}")
        return None
    log(f"search: board seen at {where} ({len(view.ids)} corners)")
    return view.T_cam_board, flange_tf.pose(after, cfg.sweep.max_tf_age_s)


def _plan(cfg, mover, goal_q, start_q=None):
    """mover.plan, refused (RuntimeError) if any configuration along the path leaves the table footprint."""
    a = mover.plan(goal_q, start_q=start_q)
    past = outside_table(a.Q, mc.load_chain(), cfg.motion).max()
    if past > 0.0:
        raise RuntimeError(f"path leaves the table footprint by {past:.3f} m")
    return a


def _profile(cfg, Q):
    """Along configurations Q (N, 7): (table clearance, self clearance, joint-limit room in deg, past the table
    edge), each the worst over the capsules or joints, per configuration."""
    m, chain = cfg.motion, mc.load_chain()
    limits = mc.load_limits()
    lo, hi = np.array([lim["lower"] for lim in limits]), np.array([lim["upper"] for lim in limits])
    table, self_ = [], []
    for q in Q:
        b = mc.check_body(q[None], chain, envelope=math.inf, base_height=m.base_height,
                          table_clearance_min=-math.inf, self_clearance_min=-math.inf, link_radius=m.link_radius,
                          tool_radius=m.tool_radius)
        table.append(min(b["table_clearance"], b["floor_clearance"]))
        self_.append(b["self_clearance"])
    room = np.degrees(np.min(np.minimum(Q - lo, hi - Q), axis=1))
    return np.array(table), np.array(self_), room, outside_table(Q, chain, m)


def _segment(q0, q1, n=40):
    """The joint-linear path q0 -> q1 (Pilz PTP's geometry), n configurations."""
    return q0 + np.linspace(0.0, 1.0, n)[:, None] * (np.asarray(q1, float) - q0)


def _path_ok(cfg, q0, q1):
    """The joint-linear path keeps the normal margins and stays above the table (a cheap offline check before
    asking the planner, whose own checks use the same body model)."""
    m = cfg.motion
    table, self_, room, past = _profile(cfg, _segment(q0, q1))
    return bool(table.min() >= m.table_clearance and self_.min() >= m.self_clearance and room.min() >= m.margin_deg
                and past.max() <= 0.0)


def _escape_q(cfg, q, rng, n=400, reach_deg=15.0):
    """None if q is inside the normal margins and above the table. Otherwise a nearby configuration (each joint
    within reach_deg) inside them, reached by a joint-linear path along which the table clearance, self clearance
    and joint-limit room never drop below their values at q: the smallest such step of n random tries.
    RuntimeError if none is found."""
    m = cfg.motion
    t0, s0, r0, p0 = (v[0] for v in _profile(cfg, q[None]))
    if t0 >= m.table_clearance and s0 >= m.self_clearance and r0 >= m.margin_deg and p0 <= 0.0:
        return None
    best = None
    for d in np.radians(reach_deg) * rng.uniform(-1.0, 1.0, (n, 7)):
        if best is not None and np.abs(d).max() >= np.abs(best - q).max():
            continue
        table, self_, room, past = _profile(cfg, _segment(q, q + d, 20))
        never_closer = table.min() >= t0 - 1e-9 and self_.min() >= min(s0, m.self_clearance) - 1e-9 and \
            room.min() >= min(r0, m.margin_deg) - 1e-9 and past.max() <= max(p0, 0.0) + 1e-9
        inside_at_end = table[-1] >= m.table_clearance and self_[-1] >= m.self_clearance and \
            room[-1] >= m.margin_deg and past[-1] <= 0.0
        if never_closer and inside_at_end:
            best = q + d
    if best is None:
        raise RuntimeError("the arm starts inside the safety margins (table, self-collision or joint limits) and no "
                           f"short move within {reach_deg:g} deg per joint leaves them without getting closer first; "
                           "move it clear by hand")
    return best


def _start_limits(cfg, q):
    """cfg.motion, with the table, self-clearance and joint-limit margins lowered to what configuration q already
    has where q is inside them (the escape move's own limits). The planner's checks inflate each path sample by the
    motion to the next, so the clearances get 5 mm of slack (never below 0); _escape_q's exact samples are what
    keep the escape from getting closer."""
    m = cfg.motion
    t0, s0, r0, _ = (v[0] for v in _profile(cfg, np.asarray(q, float)[None]))
    slack = 0.005
    return dataclasses.replace(m, table_clearance=min(m.table_clearance, max(t0 - slack, 0.0)),
                               self_clearance=min(m.self_clearance, max(s0 - slack, 0.0)),
                               margin_deg=min(m.margin_deg, r0 - 0.05))


@contextlib.contextmanager
def _limits(mover, m):
    """mover's plan checks use m inside the block (lbr_motion.Mover validates every plan with mover.m)."""
    kept, mover.m = mover.m, m
    try:
        yield
    finally:
        mover.m = kept


def _goto_search(cfg, mover, i, log):
    """Plan, show and execute the move to search pose i (1-based)."""
    a = _plan(cfg, mover, np.radians(cfg.search.poses_deg[i - 1]))
    mover.display([a])
    log(f"search: moving to search pose {i}/{len(cfg.search.poses_deg)} (shown in RViz)")
    mover.execute(a)


def _tilt_goals(cfg, q):
    """Wrist turns from q by search.tilt_deg (A6 then A5, each way) whose joint-linear path keeps the normal
    margins and stays above the table."""
    goals = []
    for j in (5, 4):
        for sign in (1.0, -1.0):
            d = np.zeros(7)
            d[j] = sign * np.radians(cfg.search.tilt_deg)
            if _path_ok(cfg, q, q + d):
                goals.append(q + d)
    return goals


def _tilt_look(cfg, mover, camera, flange_tf, log):
    """Turn the wrist (shown in RViz) and look again, or None. A board seen nearly face-on has two poses that
    fit equally well (rejected as ambiguous); tilting it separates them."""
    for goal in _tilt_goals(cfg, mover.current_q()):
        try:
            a = _plan(cfg, mover, goal)
        except RuntimeError as e:
            log(f"search: wrist tilt refused, trying the next ({e})")
            continue
        mover.display([a])
        log(f"search: board not readable from here; tilting the wrist {cfg.search.tilt_deg:g} deg (shown in RViz)")
        mover.execute(a)
        return _look(cfg, camera, flange_tf, log, "the tilted wrist")
    log("search: no wrist tilt passes the checks")
    return None


def _find_board(cfg, mover, camera, flange_tf, log):
    found = _look(cfg, camera, flange_tf, log, "the start pose")
    if found is None:
        found = _tilt_look(cfg, mover, camera, flange_tf, log)
    n = len(cfg.search.poses_deg)
    for i in range(1, n + 1):
        if found is not None:
            break
        _goto_search(cfg, mover, i, log)
        found = _look(cfg, camera, flange_tf, log, f"search pose {i}/{n}")
    if found is None:
        raise RuntimeError("board not seen from the start pose or any search pose (config search.poses_deg)")
    return found


def _plan_sweep(cfg, mover, T_cam_base, K, size_wh, log, rng):
    """(escape plan or None, [(T_base_flange target, approved plan)]) chained from the current state, in visiting
    order. The targets are sampled in joint space around the current configuration, where the camera sees the
    board. If the arm starts inside the safety margins, a short escape move (_escape_q) goes first."""
    q_now = mover.current_q()
    qs = joint_targets(q_now, T_cam_base, nominal_flange_board(cfg), cfg.board, K, size_wh, cfg.sweep, cfg.motion,
                       rng)
    log(f"sweep: {len(qs)} of {cfg.sweep.n_candidates} joint-space samples keep the board in view and pass the "
        "body checks")
    escape, prev, here = None, None, q_now
    q_escape = _escape_q(cfg, q_now, rng)
    if q_escape is not None:
        with _limits(mover, _start_limits(cfg, q_now)):
            escape = _plan(cfg, mover, q_escape)
        prev = here = escape.Q[-1]
        log(f"sweep: the arm starts inside the safety margins; escape move of at most "
            f"{np.degrees(np.abs(q_escape - q_now)).max():.1f} deg per joint first")
    Ts = list(mc.fk_batch(mc.load_chain(), np.array(qs))[:, 7]) if qs else []
    picked = pick_spread(Ts, cfg.sweep.n_poses)
    left = [(Ts[i], qs[i]) for i in picked]
    spare = [(Ts[i], qs[i]) for i in range(len(qs)) if i not in set(picked)]
    plans = []
    while len(plans) < cfg.sweep.n_poses and (left or spare):
        # greedy: from where the last plan ends, the nearest picked goal whose joint path passes the offline checks
        # and plans; when no picked goal is reachable, the nearest reachable spare candidate instead
        for pool in (left, spare):
            pool.sort(key=lambda tq: np.linalg.norm(tq[1] - here))
            for i, (T, q) in enumerate(pool):
                if not _path_ok(cfg, here, q):
                    continue
                try:
                    a = _plan(cfg, mover, q, start_q=prev)
                except RuntimeError as e:
                    log(f"sweep: goal refused from the current end, trying the next ({e})")
                    continue
                plans.append((T, a))
                prev = here = a.Q[-1]  # the next plan starts where this one ends (the JTC holds the last point)
                del pool[i]
                break
            else:
                continue
            break
        else:
            log(f"sweep: no goal reachable from the last pose; stopping at {len(plans)} poses")
            break
    require_poses(len(plans), cfg.sweep)
    return escape, plans


def run_calibration(cfg, mover, camera, flange_tf, confirm, *, dry_run_T_base_cam=None, publish=None, show=None,
                    log=print, rng=None):
    """Run directory of the accepted calibration, or None for a dry run (dry_run_T_base_cam given: no camera,
    no TF, no solve; the sweep is planned from that camera pose around search pose 1, or the current
    configuration without one, which must present the board to it, and executed). RuntimeError on any refusal; a
    solution over solve.accept_rms_px is saved with `accepted: false` and runs/latest is left unchanged.
    show(T_base_board list, T_base_cam seed), if given, draws the planned sweep before its one confirmation. The
    driver needs no restart check: Mover.execute refuses to move when the commanded and measured joints differ."""
    rng = rng if rng is not None else np.random.default_rng()
    dry = dry_run_T_base_cam is not None
    mover.setup_scene()

    if dry:  # no camera to search with: search pose 1, if configured, stands in for where the board was seen
        T_cam_base, K, size_wh, tag = g.inv(dry_run_T_base_cam), DRY_RUN_K, DRY_RUN_SIZE, None
        if cfg.search.poses_deg:
            _goto_search(cfg, mover, 1, log)
    else:
        K, size_wh = camera.K, camera.size_wh
        tag = detect_tag(camera.grab(cfg.drift.frames), cfg.drift)  # drift reference, arm at its start pose
        log("drift tag: " + ("seen" if tag is not None else "NOT seen; the next startup will recalibrate"))
        T_cam_board, T_base_flange = _find_board(cfg, mover, camera, flange_tf, log)
        T_cam_base = seed_cam_base(T_cam_board, T_base_flange, nominal_flange_board(cfg))
    T_base_cam_seed = g.inv(T_cam_base)
    log(f"seed camera position in lbr_link_0: {np.round(T_base_cam_seed[:3, 3], 3).tolist()} m")

    escape, plans = _plan_sweep(cfg, mover, T_cam_base, K, size_wh, log, rng)
    mover.display(([escape] if escape is not None else []) + [a for _, a in plans])
    if show is not None:
        T_fb = nominal_flange_board(cfg)
        show([T @ T_fb for T, _ in plans], T_base_cam_seed)
    _confirm(confirm, f"Execute the {len(plans)}-pose sweep shown in RViz"
             + (" (after a short escape move from the start)?" if escape is not None else "?"))
    if escape is not None:
        mover.execute(escape)

    samples, images, joints = [], [], []
    for i, (_, a) in enumerate(plans, 1):
        # re-planned to the same goal from where the arm really is: the live JTC (no goal tolerance) stops each move
        # ~1 mrad short of the plan's end, and a plan must start at the current state (lbr_motion start check)
        try:
            a = _plan(cfg, mover, a.Q[-1])
        except RuntimeError as e:
            log(f"pose {i}/{len(plans)}: dropped, re-plan refused ({e})")
            continue
        mover.execute(a)
        if dry:
            log(f"pose {i}/{len(plans)}: reached (dry run)")
            continue
        time.sleep(cfg.sweep.settle_s)
        try:
            T_bf = flange_tf.pose(flange_tf.now_ns(), cfg.sweep.max_tf_age_s)
        except RuntimeError as e:
            log(f"pose {i}/{len(plans)}: dropped, {e}")
            continue
        frames = camera.grab(cfg.camera.frames_per_pose)
        view = detect_charuco(frames, cfg.board, K, cfg.solve, log)
        if view is None:
            log(f"pose {i}/{len(plans)}: dropped, board not detected")
            continue
        samples.append(Sample(T_bf, view))
        images.append(frames[0])
        joints.append(a.Q[-1])
        log(f"pose {i}/{len(plans)}: {len(view.ids)} corners, PnP {view.rms_px:.2f} px")
    if dry:
        log(f"dry run: {len(plans)} sweep moves executed; nothing captured or saved")
        return None

    require_poses(len(samples), cfg.sweep)
    sol = solve(samples, cfg.board, K, cfg.solve)
    log(f"solve: {len(samples)} poses, RMS {sol.rms_px:.3f} px (worst pose {sol.per_pose_rms_px.max():.3f}), "
        f"closed-form spread {sol.spread_mm:.2f} mm / {sol.spread_deg:.3f} deg, "
        f"leave-one-out {sol.loo_mm:.2f} mm / {sol.loo_deg:.3f} deg")
    meta = {"serial": cfg.camera.serial, "resolution": cfg.camera.resolution, "intrinsics": camera.intrinsics,
            "tag_corners_px": tag, "joints": np.array(joints)}
    accepted = sol.rms_px <= cfg.solve.accept_rms_px
    run = save_run(cfg.runs_dir, sol, meta, samples, images, cfg, accepted=accepted)
    if not accepted:
        raise RuntimeError(f"solution rejected: RMS {sol.rms_px:.3f} px > solve.accept_rms_px "
                           f"{cfg.solve.accept_rms_px} px; kept in {run} with accepted: false, runs/latest unchanged")
    log(f"saved {run}")
    if publish is not None:
        publish(sol.T_base_cam)
    return run


def startup(cfg, open_camera, calibrate, publish, log=print):
    """Reuse or recalibrate at startup. Opens the camera, reads the drift tag and compares it with the latest
    accepted calibration (drift.decide). Reuse: publish its T_base_cam and return its run directory. Otherwise:
    return calibrate(camera). A camera that does not open raises before anything moves. Closes the camera."""
    try:
        camera = open_camera()
    except Exception as e:  # any SDK failure: refuse before the robot is touched
        raise RuntimeError(f"camera did not open ({e}); nothing moved") from e
    try:
        try:
            calib = load(cfg.runs_dir)
        except (FileNotFoundError, ValueError) as e:
            log(f"startup: no usable saved calibration ({e})")
            calib = None
        tag = detect_tag(camera.grab(cfg.drift.frames), cfg.drift)
        reuse, reason = decide(calib, camera.serial, cfg.camera.resolution, tag, cfg.drift)
        log(f"startup: {'reuse' if reuse else 'recalibrate'}: {reason}")
        if reuse:
            publish(calib.T_base_cam)
            return calib.run_dir
        return calibrate(camera)
    finally:
        camera.close()


def check_resolution(cfg, open_camera, log=print):
    """(mm, deg) between the board poses seen at the calibration resolution and at HD720, the arm still; each
    view uses its own rectified intrinsics. open_camera(resolution) opens the camera; each is closed after its
    frames. RuntimeError if the board is not seen at either resolution."""
    poses = {}
    for res in (cfg.camera.resolution, "HD720"):
        camera = open_camera(res)
        try:
            view = detect_charuco(camera.grab(cfg.camera.frames_per_pose), cfg.board, camera.K, cfg.solve, log)
        finally:
            camera.close()
        if view is None:
            raise RuntimeError(f"board not seen at {res}; keep the arm still with the board in view")
        poses[res] = view.T_cam_board
        log(f"{res}: {len(view.ids)} corners, PnP {view.rms_px:.2f} px")
    Ta, Tb = poses.values()
    mm = 1000 * float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    deg = g.angle_deg(Ta[:3, :3].T @ Tb[:3, :3])
    ok = mm <= RESOLUTION_TOL[0] and deg <= RESOLUTION_TOL[1]
    log(f"check-resolution: {mm:.2f} mm / {deg:.3f} deg between {cfg.camera.resolution} and HD720: "
        f"{'PASS' if ok else 'FAIL'} (<= {RESOLUTION_TOL[0]} mm and {RESOLUTION_TOL[1]} deg)")
    return mm, deg

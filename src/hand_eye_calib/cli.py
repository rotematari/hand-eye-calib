"""hand-eye-calib command line. Any other --flag goes to the configuration (Draccus), e.g. --sweep.n_poses 30.

    hand-eye-calib startup          [--config c.yaml]
    hand-eye-calib calibrate        [--config c.yaml] [--mock --yes] [--dry-run-cam "x y z rx ry rz"]
    hand-eye-calib publish          [--config c.yaml]
    hand-eye-calib touch-test       [--config c.yaml]
    hand-eye-calib check-resolution [--config c.yaml]

startup: read the drift tag; reuse and publish the latest calibration if the camera has not moved, otherwise
calibrate. The camera must open before anything moves.
calibrate: find the board, plan and confirm the sweep, capture, solve, save, publish (Ctrl+C ends publishing).
--dry-run-cam: plan and execute the sweep from this camera pose in lbr_link_0 (metres, rotation vector in
radians) with no camera, TF or solve (on mock hardware).
publish: broadcast the latest accepted calibration as lbr_link_0 -> camera.frame_id until Ctrl+C.
touch-test: the fingertip goes 0.12 m above three drift-tag corners, one confirmed move at a time; measure each.
check-resolution: arm still, board in view: compare the board pose at the calibration resolution and at HD720.
"""
import argparse
import dataclasses
import math
import sys
from pathlib import Path

import draccus
from lbr_motion.confirm import confirmer

from . import geometry as g
from .config import CalibConfig

COMMANDS = ("startup", "calibrate", "publish", "touch-test", "check-resolution")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="hand-eye-calib", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--config", type=Path, help="YAML preset (CalibConfig)")
    ap.add_argument("--mock", action="store_true", help="mock hardware ONLY (skips the restart and lbr_state checks)")
    ap.add_argument("--yes", action="store_true", help="skip typed confirmations (mock only)")
    ap.add_argument("--approve-file", type=Path,
                    help="answer each confirmation by writing its printed 'yes <code>', or 'no', into this file; "
                         "on the real arm the operator types the yes (robot-lab, tasks/move-the-arm.md)")
    ap.add_argument("--dry-run-cam", help='"x y z rx ry rz": camera pose for a dry run (no camera)')
    a, rest = ap.parse_known_args(argv)
    cfg = draccus.parse(CalibConfig, config_path=a.config, args=rest)
    cfg = dataclasses.replace(cfg, mock=cfg.mock or a.mock, yes=cfg.yes or a.yes)
    a.T_base_cam = None
    if a.dry_run_cam is not None:
        if a.command != "calibrate":
            raise ValueError(f"--dry-run-cam is for calibrate only, not {a.command}")
        v = a.dry_run_cam.split()
        try:
            v = [float(x) for x in v]
        except ValueError:
            v = []
        if len(v) != 6 or not all(math.isfinite(x) for x in v):
            raise ValueError(f"--dry-run-cam needs 6 finite numbers 'x y z rx ry rz', got {a.dry_run_cam!r}")
        a.T_base_cam = g.from_rvec(v[3:], v[:3])
    return a, cfg


def _check(cfg):
    from lbr_motion.plan import live_domain

    if cfg.mock and live_domain():
        raise ValueError("--mock on ROS_DOMAIN_ID 85 (the live robot's domain)")
    if cfg.yes and not cfg.mock:
        raise ValueError("--yes skips confirmations and is for mock dry runs only")


def _serve(node, what):
    import rclpy

    print(f"publishing {what}; Ctrl+C to stop")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass


def main(argv=None) -> int:
    try:
        a, cfg = parse_args(argv)
        _check(cfg)
        confirm = confirmer(a.approve_file, skip=cfg.yes)  # before ROS and the camera: a bad path stops here
    except (ValueError, draccus.utils.ParsingError) as error:  # ParsingError wraps a config's ValueError
        print("STOPPED:", error, f"({error.__cause__})" if error.__cause__ else "")
        print("EXIT: FAILED")
        return 1

    if a.command == "publish":
        from .store import load

        try:
            calib = load(cfg.runs_dir)  # before ROS: a missing calibration needs no node
        except (FileNotFoundError, ValueError) as error:
            print("STOPPED:", error)
            print("EXIT: FAILED")
            return 1

    import rclpy
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("hand_eye_calib")
    camera = flange_tf = None
    failed = True
    try:
        from .ros_io import publish_static

        if a.command == "publish":
            publish_static(node, calib.T_base_cam, cfg.camera.frame_id)
            failed = False
            _serve(node, f"lbr_link_0 -> {cfg.camera.frame_id} from {calib.run_dir}")
            return 0

        from .ros_io import Camera

        if a.command == "check-resolution":
            from .calibrate import check_resolution

            check_resolution(cfg, lambda res: Camera(dataclasses.replace(cfg.camera, resolution=res)))
            failed = False
            return 0

        from lbr_motion.mover import Mover

        from .calibrate import run_calibration, startup

        mover = Mover(node, cfg.motion, mock=cfg.mock)
        publish = lambda T: publish_static(node, T, cfg.camera.frame_id)  # noqa: E731
        if a.command == "touch-test":
            from .store import load
            from .touch import run_touch_test

            camera = Camera(cfg.camera)
            run_touch_test(cfg, mover, camera, load(cfg.runs_dir), confirm,
                           lambda p: input(p + " "))
            failed = False
            return 0
        from .ros_io import FlangeTf

        if a.command == "startup":
            def calibrate(cam):
                nonlocal flange_tf
                flange_tf = FlangeTf()
                from .ros_io import sweep_markers

                return run_calibration(cfg, mover, cam, flange_tf, confirm, publish=publish,
                                       show=sweep_markers(node))

            startup(cfg, lambda: Camera(cfg.camera), calibrate, publish)
            failed = False
            _serve(node, f"lbr_link_0 -> {cfg.camera.frame_id}")
            return 0
        if a.T_base_cam is not None:
            from .ros_io import sweep_markers

            run_calibration(cfg, mover, None, None, confirm, dry_run_T_base_cam=a.T_base_cam,
                            show=sweep_markers(node))
            failed = False
            return 0
        from .ros_io import sweep_markers

        camera, flange_tf = Camera(cfg.camera), FlangeTf()
        run_calibration(cfg, mover, camera, flange_tf, confirm, publish=publish,
                        show=sweep_markers(node))
        failed = False
        _serve(node, f"lbr_link_0 -> {cfg.camera.frame_id}")
        return 0
    except (RuntimeError, ValueError, TimeoutError, FileNotFoundError, KeyboardInterrupt) as error:
        print("STOPPED:", error)
        return 1
    finally:
        for closable in (camera, flange_tf):
            if closable is not None:
                closable.close()
        node.destroy_node()
        rclpy.try_shutdown()
        print("EXIT:", "FAILED" if failed else "OK")


if __name__ == "__main__":
    sys.exit(main())


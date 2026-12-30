"""ROS and camera I/O for the commands: flange pose from TF, the static camera transform, the ZED camera.

Imports ROS and pyzed inside the classes so that load() and the offline code never need them.
"""
import time

import numpy as np

from . import geometry as g
from .config import CameraConfig

BASE_FRAME = "lbr_link_0"
FLANGE_FRAME = "lbr_link_ee"  # lbr-motion's IK link: the flange pose the sweep targets


def tf_problem(stamp_ns: int, after_ns: int, now_ns: int, max_age_s: float) -> str | None:
    """Why a flange transform stamped stamp_ns is unusable for a sample taken after after_ns, or None if fresh."""
    if stamp_ns < after_ns:
        return f"newest stamp {(after_ns - stamp_ns) / 1e9:.3f} s before the settle time"
    age = (now_ns - stamp_ns) / 1e9
    if age > max_age_s:
        return f"{age:.3f} s old (> {max_age_s} s)"
    return None


class FlangeTf:
    """Latest lbr_link_0 -> lbr_link_ee from /tf. Uses its own node, spun by the listener's thread, so the
    Mover's node keeps its single-threaded spin_once."""

    def __init__(self):
        import rclpy
        from tf2_ros import Buffer, TransformListener

        self.node = rclpy.create_node("hand_eye_calib_tf")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.node, spin_thread=True)

    def now_ns(self) -> int:
        return self.node.get_clock().now().nanoseconds

    def pose(self, after_ns: int, max_age_s: float, wait_s: float = 1.0) -> np.ndarray:
        """T_base_flange stamped at or after after_ns and at most max_age_s old; RuntimeError("stale TF ...")."""
        from rclpy.time import Time
        from tf2_ros import TransformException

        deadline, tf, why = time.monotonic() + wait_s, None, "no transform"
        while time.monotonic() < deadline:
            try:
                tf = self.buffer.lookup_transform(BASE_FRAME, FLANGE_FRAME, Time())
                stamp = Time.from_msg(tf.header.stamp).nanoseconds
                why = tf_problem(stamp, after_ns, stamp, max_age_s)  # only the settle-time test while waiting
                if why is None:
                    break
            except TransformException as e:
                why = str(e)
            time.sleep(0.01)
        else:
            raise RuntimeError(f"stale TF {BASE_FRAME}->{FLANGE_FRAME}: {why}")
        why = tf_problem(stamp, after_ns, self.now_ns(), max_age_s)
        if why is not None:
            raise RuntimeError(f"stale TF {BASE_FRAME}->{FLANGE_FRAME}: {why}")
        t, q = tf.transform.translation, tf.transform.rotation
        return g.make_T(g.Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [t.x, t.y, t.z])

    def close(self):
        self.node.destroy_node()


def publish_static(node, T_base_cam, frame_id) -> None:
    """Latched lbr_link_0 -> frame_id on /tf_static (lives as long as node)."""
    from geometry_msgs.msg import TransformStamped
    from tf2_ros import StaticTransformBroadcaster

    msg = TransformStamped()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id, msg.child_frame_id = BASE_FRAME, frame_id
    xyzw = g.Rotation.from_matrix(T_base_cam[:3, :3]).as_quat()
    t = msg.transform
    t.translation.x, t.translation.y, t.translation.z = (float(v) for v in T_base_cam[:3, 3])
    t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w = (float(v) for v in xyzw)
    node._hand_eye_static = StaticTransformBroadcaster(node)  # keep the publisher alive with the node
    node._hand_eye_static.sendTransform(msg)


def axis_segments(T_list, length):
    """[(index, "x"|"y"|"z", origin, tip)] for each frame's three axes, length metres long."""
    return [(i, name, T[:3, 3], T[:3, 3] + length * T[:3, k]) for i, T in enumerate(T_list)
            for k, name in enumerate("xyz")]


def sweep_markers(node):
    """show(T_base_board list, T_base_cam) for run_calibration: latched MarkerArray on /hand_eye_calib/sweep_poses
    in lbr_link_0, each planned board frame (6 cm axes, x red, y green, z blue, numbered in visiting order) and
    the seed camera (15 cm axes)."""
    from geometry_msgs.msg import Point
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from visualization_msgs.msg import Marker, MarkerArray

    pub = node.create_publisher(MarkerArray, "/hand_eye_calib/sweep_poses",
                                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node._hand_eye_sweep_markers = pub  # keep the publisher alive with the node
    rgb = {"x": (1.0, 0.1, 0.1), "y": (0.1, 0.9, 0.1), "z": (0.2, 0.4, 1.0)}

    def marker(ns, mid, kind):
        m = Marker()
        m.header.frame_id, m.header.stamp = BASE_FRAME, node.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def show(T_base_board, T_base_cam):
        out = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        out.markers.append(clear)
        for ns, Ts, length, width in (("board", T_base_board, 0.06, 0.006), ("camera", [T_base_cam], 0.15, 0.012)):
            for j, (i, axis, p0, p1) in enumerate(axis_segments(Ts, length)):
                m = marker(ns, j, Marker.ARROW)
                m.points = [Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2])),
                            Point(x=float(p1[0]), y=float(p1[1]), z=float(p1[2]))]
                m.scale.x, m.scale.y, m.scale.z = width, 2 * width, 2 * width
                m.color.r, m.color.g, m.color.b = rgb[axis]
                m.color.a = 1.0
                out.markers.append(m)
        for i, T in enumerate(T_base_board):
            m = marker("board_number", i, Marker.TEXT_VIEW_FACING)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in T[:3, 3] + [0, 0, 0.04])
            m.scale.z, m.text = 0.03, str(i + 1)
            m.color.r = m.color.g = m.color.b = m.color.a = 1.0
            out.markers.append(m)
        pub.publish(out)

    return show


class Camera:
    """ZedCamera (zed2i-stack) at the calibration resolution: rectified left images and their intrinsics."""

    def __init__(self, cfg: CameraConfig):
        from zed2i import ZedCamera

        self.serial = cfg.serial
        self._cam = ZedCamera(resolution=cfg.resolution, fps=cfg.fps, serial=cfg.serial)
        c = self._cam.calibration()
        self.K = g.K_from(c)
        self.size_wh = (int(c.width), int(c.height))
        self.intrinsics = {"fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy, "width": int(c.width),
                           "height": int(c.height)}

    def grab(self, n: int) -> list[np.ndarray]:
        """n fresh left images (RGB). The first newest frame is dropped: it may predate the call."""
        self._cam.latest(timeout=1.0)
        return [self._cam.latest(timeout=1.0).left for _ in range(n)]

    def close(self):
        self._cam.close()

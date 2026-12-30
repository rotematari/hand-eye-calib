"""The stale-TF decision of FlangeTf.pose, without ROS."""
from hand_eye_calib.ros_io import tf_problem

S = 1_000_000_000


def test_fresh_tf_accepted():
    assert tf_problem(stamp_ns=10 * S, after_ns=10 * S, now_ns=10 * S + S // 10, max_age_s=0.5) is None


def test_tf_stamped_before_the_settle_time_refused():
    why = tf_problem(stamp_ns=10 * S - 1, after_ns=10 * S, now_ns=10 * S, max_age_s=0.5)
    assert why is not None and "before the settle time" in why


def test_old_tf_refused():
    why = tf_problem(stamp_ns=10 * S, after_ns=10 * S, now_ns=11 * S, max_age_s=0.5)
    assert why is not None and "old" in why


def test_axis_segments_follow_each_frame():
    """The sweep frames drawn in RViz (sweep_markers): per frame its x, y and z axes from its origin."""
    import numpy as np

    from hand_eye_calib import geometry as g
    from hand_eye_calib.ros_io import axis_segments

    T = g.from_rvec([0.0, 0.0, np.pi / 2], [1.0, 2.0, 3.0])  # x along base y, y along base -x
    segs = axis_segments([np.eye(4), T], 0.1)
    assert len(segs) == 6
    ends = {(i, axis): (p0, p1) for i, axis, p0, p1 in segs}
    assert np.allclose(ends[(0, "z")][1], [0, 0, 0.1])
    assert np.allclose(ends[(1, "x")][0], [1, 2, 3]) and np.allclose(ends[(1, "x")][1], [1, 2.1, 3])
    assert np.allclose(ends[(1, "y")][1], [0.9, 2, 3])

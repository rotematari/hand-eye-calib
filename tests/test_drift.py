"""Startup drift decision: reuse the saved calibration or recalibrate."""
import numpy as np
import pytest

from hand_eye_calib import Calibration
from hand_eye_calib.config import DriftConfig
from hand_eye_calib.drift import decide, mean_shift_px

REF = np.array([[100.0, 100.0], [160.0, 100.0], [160.0, 160.0], [100.0, 160.0]])
CFG = DriftConfig()


def calib(**kw):
    base = dict(
        T_base_cam=np.eye(4), T_flange_board=np.eye(4), rms_px=0.4, spread_mm=0.1, spread_deg=0.01, loo_mm=0.1,
        loo_deg=0.01, serial=36986215, resolution="HD2K",
        intrinsics={"fx": 1.0, "fy": 1.0, "cx": 0.0, "cy": 0.0, "width": 2208, "height": 1242},
        tag_corners_px=REF, board={"square_m": 0.02}, opencv_version="4.11.0", git_hash="x", created="t",
        run_dir=None,
    )
    base.update(kw)
    return Calibration(**base)


def test_mean_shift_px():
    assert mean_shift_px(REF, REF + [3.0, 4.0]) == pytest.approx(5.0)


def test_decide_reuses_when_still():
    reuse, reason = decide(calib(), 36986215, "HD2K", REF + 0.3, CFG)
    assert reuse, reason


@pytest.mark.parametrize("serial, res", [(1, "HD2K"), (36986215, "HD720")])
def test_decide_recalibrates_on_serial_or_resolution_change(serial, res):
    reuse, reason = decide(calib(), serial, res, REF, CFG)
    assert not reuse and ("serial" in reason or "resolution" in reason)


def test_decide_recalibrates_on_shift():
    reuse, reason = decide(calib(), 36986215, "HD2K", REF + [1.5, 0.0], CFG)
    assert not reuse and "1.5" in reason


def test_decide_recalibrates_when_tag_missing_or_no_calibration():
    assert not decide(calib(), 36986215, "HD2K", None, CFG)[0]
    assert not decide(None, 36986215, "HD2K", REF, CFG)[0]
    assert not decide(calib(tag_corners_px=None), 36986215, "HD2K", REF, CFG)[0]

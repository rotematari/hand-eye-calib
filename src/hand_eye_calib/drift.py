"""Startup drift decision from the fixed AprilTag: reuse the saved calibration when the camera has not moved."""
import numpy as np

from .config import DriftConfig


def mean_shift_px(ref, now) -> float:
    """Mean distance between corresponding tag corners, in pixels."""
    return float(np.linalg.norm(np.asarray(now, float) - np.asarray(ref, float), axis=1).mean())


def decide(calib, serial: int, resolution: str, tag_px, cfg: DriftConfig) -> tuple[bool, str]:
    """(reuse, reason). Reuse only with a saved calibration for this camera and resolution whose tag is seen now
    within max_shift_px of where it was at calibration time."""
    if calib is None:
        return False, "no saved calibration"
    if calib.serial != serial:
        return False, f"camera serial changed ({calib.serial} -> {serial})"
    if calib.resolution != resolution:
        return False, f"resolution changed ({calib.resolution} -> {resolution})"
    if calib.tag_corners_px is None:
        return False, "saved calibration has no drift tag reference"
    if tag_px is None:
        return False, "drift tag not seen in every frame"
    shift = mean_shift_px(calib.tag_corners_px, tag_px)
    if shift > cfg.max_shift_px:
        return False, f"camera moved: tag shift {shift:.2f} px > {cfg.max_shift_px} px"
    return True, f"camera still: tag shift {shift:.2f} px <= {cfg.max_shift_px} px"

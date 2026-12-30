"""Eye-to-hand calibration of a static camera (ZED 2i) against the KUKA LBR Med 7."""

from .store import Calibration, load

__all__ = ["Calibration", "load"]

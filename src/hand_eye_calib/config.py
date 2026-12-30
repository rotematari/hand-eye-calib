"""Calibration configuration: frozen dataclasses with SI defaults, validated on construction (Draccus for CLI/YAML).

Values marked (measure) must be measured before the first real run; see docs/real-robot-runsheet.md.
"""
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
from lbr_motion.config import MotionLimits

from .board import BoardConfig

RESOLUTIONS = ("HD720", "HD1080", "HD2K")
LOSSES = ("linear", "soft_l1", "huber", "cauchy", "arctan")  # scipy.optimize.least_squares
PACKAGE_DIR = Path(__file__).resolve().parents[2]


def _finite_positive(obj, *names):
    for name in names:
        v = getattr(obj, name)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{type(obj).__name__}.{name} must be finite and > 0 (got {v!r})")


@dataclass(frozen=True)
class CameraConfig:
    serial: int = 36986215
    resolution: str = "HD2K"  # calibration resolution; consumers may run at HD720 (check-resolution)
    fps: int = 15
    frames_per_pose: int = 5  # frames averaged per pose
    frame_id: str = "zed_left_optical"  # published tf frame: ZED left rectified optical frame

    def __post_init__(self):
        if self.resolution not in RESOLUTIONS:
            raise ValueError(f"resolution {self.resolution!r} not in {RESOLUTIONS}")
        _finite_positive(self, "fps", "frames_per_pose")


@dataclass(frozen=True)
class DriftConfig:
    dictionary: str = "DICT_APRILTAG_36h11"
    tag_id: int = 0
    tag_size_m: float = 0.06  # black square edge (measure: the printed tag)
    max_shift_px: float = 1.0  # mean corner shift at HD2K allowed for reuse (~0.5 mm / 0.03 deg at 1 m)
    frames: int = 5

    def __post_init__(self):
        if not hasattr(cv2.aruco, self.dictionary):
            raise ValueError(f"unknown OpenCV aruco dictionary {self.dictionary!r}")
        _finite_positive(self, "tag_size_m", "max_shift_px", "frames")
        if self.tag_id < 0:
            raise ValueError("tag_id must be >= 0")


@dataclass(frozen=True)
class SearchConfig:
    poses_deg: tuple[tuple[float, ...], ...] = ()  # joint poses A1..A7 tried until the board is seen (lbr-motion where)
    tilt_deg: float = 20.0  # wrist turn (A6, else A5) tried first when the board is unreadable at the start (decided 4 Nov)

    def __post_init__(self):
        if not (0 < self.tilt_deg <= 45):
            raise ValueError("search.tilt_deg must be in (0, 45]")
        for pose in self.poses_deg:
            if len(pose) != 7 or not all(math.isfinite(v) for v in pose):
                raise ValueError(f"search pose {pose} must have 7 finite values (degrees)")


@dataclass(frozen=True)
class SweepConfig:
    n_poses: int = 40  # decided 2 Nov: 20 poses met 0.5 mm / 0.05 deg in 57 % of synthetic trials, 40 in 95 %
    min_poses: int = 20  # fewer feasible poses (or kept samples) stops the run
    dist_min_m: float = 0.8  # board distance from the camera; decided 4 Nov: the camera at the table edge sees the
    dist_max_m: float = 1.4  # board 0.7-1.4 m away, and the 4 Nov views at those distances fit to ~1 mm
    tilt_max_deg: float = 40.0  # board tilt from facing the camera, about two axes
    image_margin_px: int = 40
    n_candidates: int = 3000  # joint-space samples around the presenting pose; about 9 % pass (mock, 2 Nov)
    joint_spread_deg: tuple[float, ...] = (25.0, 20.0, 25.0, 20.0, 35.0, 30.0, 45.0)  # A1..A7 sample half-range
    settle_s: float = 1.0
    max_tf_age_s: float = 0.2
    # board in the flange frame for the first seed: x y z (m) + rotation vector (rad). From the board mount's STEP model
    # (2 Nov): the plate bolts to the SensONE side pad (17.5 mm along the flange, 40 mm out), lies in the pad's
    # plane and extends 14-154 mm toward the gripper; board face outward. The pad faces flange +y and the board origin
    # is the corner nearest the flange: 21 live views (4 Nov) put it within 1.4 deg and 9 mm of this value, which is the
    # 3 Nov value turned 90 deg about the flange axis with the printed board turned 180 deg in its plane.
    nominal_T_flange_board: tuple[float, ...] = (-0.06, 0.047, 0.0415, 1.5708, 0.0, 0.0)

    def __post_init__(self):
        _finite_positive(self, "n_poses", "min_poses", "dist_min_m", "dist_max_m", "tilt_max_deg", "n_candidates",
                         "max_tf_age_s")
        if self.min_poses > self.n_poses or self.min_poses < 3:
            raise ValueError("need 3 <= min_poses <= n_poses")
        if self.dist_min_m >= self.dist_max_m:
            raise ValueError("need dist_min_m < dist_max_m")
        if self.tilt_max_deg >= 90:
            raise ValueError("tilt_max_deg must be < 90")
        if not (math.isfinite(self.settle_s) and self.settle_s >= 0) or self.image_margin_px < 0:
            raise ValueError("settle_s and image_margin_px must be >= 0")
        if len(self.nominal_T_flange_board) != 6 or not all(math.isfinite(v) for v in self.nominal_T_flange_board):
            raise ValueError("nominal_T_flange_board needs 6 finite values (x y z m, rotation vector rad)")
        if len(self.joint_spread_deg) != 7 or not all(math.isfinite(v) and v > 0 for v in self.joint_spread_deg):
            raise ValueError("joint_spread_deg needs 7 finite positive values (A1..A7, deg)")


@dataclass(frozen=True)
class SolveConfig:
    min_corners: int = 12
    max_pnp_rms_px: float = 1.0
    max_flip_ratio: float = 0.7  # best/second-best IPPE reprojection error above this = ambiguous pose, rejected
    loss: str = "soft_l1"
    f_scale_px: float = 1.0
    accept_rms_px: float = 1.0  # automatic accept (configs/real.yaml sets the real robot's value)

    def __post_init__(self):
        if self.min_corners < 4:
            raise ValueError("min_corners must be >= 4 (PnP)")
        _finite_positive(self, "max_pnp_rms_px", "f_scale_px", "accept_rms_px")
        if not (0 < self.max_flip_ratio < 1):
            raise ValueError("max_flip_ratio must be in (0, 1)")
        if self.loss not in LOSSES:
            raise ValueError(f"loss {self.loss!r} not in {LOSSES}")


@dataclass(frozen=True)
class CalibConfig:
    board: BoardConfig = field(default_factory=BoardConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    solve: SolveConfig = field(default_factory=SolveConfig)
    # Decided 4 Nov: the arm may go anywhere above the table (sweep.outside_table bounds the reach); the 1.2 m
    # envelope only keeps lbr-motion's own cylinder check finite.
    # tool_radius 0.09 m: the board plate's corners reach 0.084 m from the flange axis at the nominal mount;
    # lbr-motion's 0.08 m default does not enclose them.
    motion: MotionLimits = field(default_factory=lambda: MotionLimits(envelope=1.2, tool_radius=0.09))
    runs_dir: Path = PACKAGE_DIR / "runs"
    mock: bool = False  # mock hardware only: skips the restart confirmation and lbr_state checks
    yes: bool = False  # skip typed confirmations (mock dry runs)

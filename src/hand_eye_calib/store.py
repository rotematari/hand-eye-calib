"""Calibration runs on disk and the ROS-free load() that consumers call.

runs/<YYYY-MM-DD_HHMMSS>/ holds calibration.yaml (written last, atomically), samples.npz, pose_XX.png and the
resolved config.yaml. runs/latest is a symlink switched atomically after calibration.yaml exists, so a crash
mid-run leaves the previous calibration in place.
"""
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import draccus
import numpy as np
import yaml

from .config import PACKAGE_DIR

DEFAULT_RUNS = PACKAGE_DIR / "runs"
NO_CALIBRATION = "no calibration: run `hand-eye-calib startup`"
INTRINSIC_KEYS = ("fx", "fy", "cx", "cy", "width", "height")
FLOAT_KEYS = ("rms_px", "spread_mm", "spread_deg", "loo_mm", "loo_deg")


@dataclass(frozen=True, eq=False)
class Calibration:
    T_base_cam: np.ndarray  # (4, 4) camera (left rectified optical frame) in lbr_link_0
    T_flange_board: np.ndarray  # (4, 4)
    rms_px: float
    spread_mm: float
    spread_deg: float
    loo_mm: float
    loo_deg: float
    serial: int
    resolution: str
    intrinsics: dict  # fx, fy, cx, cy, width, height of the rectified left image
    tag_corners_px: np.ndarray | None  # (4, 2) drift tag corners at calibration time
    board: dict  # BoardConfig fields, with the measured square_m
    opencv_version: str
    git_hash: str
    created: str
    run_dir: Path | None


def _git_hash():
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], cwd=PACKAGE_DIR,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _new_run_dir(runs_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run, n = runs_dir / stamp, 1
    while run.exists():
        run, n = runs_dir / f"{stamp}_{n}", n + 1
    run.mkdir(parents=True)
    return run


def _replace_atomic(path: Path, text: str):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_run(runs_dir, solution, meta: dict, samples, images, config, accepted: bool = True) -> Path:
    """Write one run; an accepted run becomes runs/latest. meta: serial, resolution, intrinsics, tag_corners_px
    ((4, 2) or None) and optionally joints ((n, 7) radians at each sample). A rejected run is kept for inspection
    with `accepted: false`; load() refuses it and runs/latest is left unchanged."""
    runs_dir = Path(runs_dir)
    run = _new_run_dir(runs_dir)
    for i, img in enumerate(images):
        cv2.imwrite(str(run / f"pose_{i:02d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])  # lossless; level 1 is several times faster than the default
    npz = {
        "T_base_flange": np.stack([s.T_base_flange for s in samples]),
        "T_cam_board": np.stack([s.view.T_cam_board for s in samples]),
        "pnp_rms_px": np.array([s.view.rms_px for s in samples]),
        "sample": np.concatenate([np.full(len(s.view.ids), i) for i, s in enumerate(samples)]),
        "ids": np.concatenate([s.view.ids for s in samples]),
        "corners_px": np.concatenate([s.view.corners_px for s in samples]),
        "per_pose_rms_px": np.asarray(solution.per_pose_rms_px),
    }
    if meta.get("joints") is not None:
        npz["joints"] = np.asarray(meta["joints"], float)
    np.savez(run / "samples.npz", **npz)
    with open(run / "config.yaml", "w") as f:
        draccus.dump(config, f)

    tag = meta.get("tag_corners_px")
    record = {
        "accepted": bool(accepted),
        "T_base_cam": np.asarray(solution.T_base_cam, float).tolist(),
        "T_flange_board": np.asarray(solution.T_flange_board, float).tolist(),
        **{k: float(getattr(solution, k)) for k in FLOAT_KEYS},
        "serial": int(meta["serial"]),
        "resolution": str(meta["resolution"]),
        "intrinsics": {k: (int(meta["intrinsics"][k]) if k in ("width", "height") else float(meta["intrinsics"][k]))
                       for k in INTRINSIC_KEYS},
        "tag_corners_px": None if tag is None else np.asarray(tag, float).tolist(),
        "board": {k: (str(v) if isinstance(v, str) else v) for k, v in asdict(config.board).items()},
        "opencv_version": cv2.__version__,
        "git_hash": _git_hash(),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    _replace_atomic(run / "calibration.yaml", yaml.safe_dump(record, sort_keys=False))
    if not accepted:
        return run
    tmp = runs_dir / ".latest.tmp"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(run.name, tmp)
    os.replace(tmp, runs_dir / "latest")
    return run


def _resolve(path) -> Path:
    path = Path(path) if path is not None else DEFAULT_RUNS
    for candidate in (path, path / "calibration.yaml", path / "latest" / "calibration.yaml"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{NO_CALIBRATION} (nothing at {path})")


def _matrix(d, key):
    try:
        T = np.array(d[key], dtype=float)
    except KeyError:
        raise ValueError(f"calibration: missing {key}") from None
    except (TypeError, ValueError):
        raise ValueError(f"calibration: {key} is not a numeric matrix") from None
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"calibration: {key} must be a finite 4x4 matrix (shape {T.shape})")
    if not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6):
        raise ValueError(f"calibration: {key} is not a rigid transform")
    T.setflags(write=False)
    return T


def _number(d, key, kind=float):
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"calibration: {key} must be a finite number (got {v!r})")
    return kind(v)


def _text(d, key):
    v = d.get(key)
    if not isinstance(v, str) or not v:
        raise ValueError(f"calibration: {key} must be a non-empty string (got {v!r})")
    return v


def load(path: Path | None = None) -> Calibration:
    """The calibration at path (a calibration.yaml, a run directory, or a runs directory with `latest`); by
    default the package's runs/latest. FileNotFoundError if none; ValueError naming the key if malformed."""
    file = _resolve(path)
    try:
        d = yaml.safe_load(file.read_text())
    except yaml.YAMLError as e:
        raise ValueError(f"calibration: {file} is not valid YAML ({e})") from None
    if not isinstance(d, dict):
        raise ValueError(f"calibration: {file} is not a mapping")
    if d.get("accepted", True) is not True:
        raise ValueError(f"calibration: {file} was not accepted (accepted: {d.get('accepted')!r})")
    intr = d.get("intrinsics")
    if not isinstance(intr, dict):
        raise ValueError("calibration: intrinsics must be a mapping")
    intrinsics = {k: _number(intr, k, int if k in ("width", "height") else float) for k in INTRINSIC_KEYS}
    tag = d.get("tag_corners_px")
    if tag is not None:
        try:
            tag = np.array(tag, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("calibration: tag_corners_px is not numeric") from None
        if tag.shape != (4, 2) or not np.isfinite(tag).all():
            raise ValueError(f"calibration: tag_corners_px must be a finite 4x2 array (shape {tag.shape})")
        tag.setflags(write=False)
    board = d.get("board")
    if not isinstance(board, dict) or "square_m" not in board:
        raise ValueError("calibration: board must be a mapping with square_m")
    return Calibration(
        T_base_cam=_matrix(d, "T_base_cam"),
        T_flange_board=_matrix(d, "T_flange_board"),
        **{k: _number(d, k) for k in FLOAT_KEYS},
        serial=_number(d, "serial", int),
        resolution=_text(d, "resolution"),
        intrinsics=intrinsics,
        tag_corners_px=tag,
        board=board,
        opencv_version=_text(d, "opencv_version"),
        git_hash=_text(d, "git_hash"),
        created=_text(d, "created"),
        run_dir=file.resolve().parent,
    )

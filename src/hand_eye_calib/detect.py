"""ChArUco board and AprilTag detection on rectified ZED images, with averaging over frames.

Images are RGB uint8 (zed2i ZedCamera). Distortion is zero: the images are rectified.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry as g
from .board import BoardConfig, make_board
from .config import DriftConfig, SolveConfig


@dataclass
class BoardView:
    ids: np.ndarray  # (N,) ChArUco corner ids
    corners_px: np.ndarray  # (N, 2) averaged corner pixels
    T_cam_board: np.ndarray  # (4, 4) board in the camera (left rectified optical frame)
    rms_px: float  # PnP reprojection RMS


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def _average(per_frame, n_frames):
    """{id: mean pixel} over the ids seen in at least half of the frames."""
    need = math.ceil(n_frames / 2)
    seen = {}
    for frame in per_frame:
        for i, p in frame.items():
            seen.setdefault(i, []).append(p)
    return {i: np.mean(ps, axis=0) for i, ps in seen.items() if len(ps) >= need}


def pose_from_corners(ids, corners_px, board: BoardConfig, K, cfg: SolveConfig, log=print):
    """BoardView from corner ids and pixels, or None (logged) if too few, ambiguous, or a poor fit."""
    ids = np.asarray(ids, int).ravel()
    px = np.asarray(corners_px, float).reshape(-1, 2)
    if len(ids) < cfg.min_corners:
        log(f"board rejected: {len(ids)} corners (< {cfg.min_corners})")
        return None
    obj = make_board(board).getChessboardCorners()[ids].astype(np.float64)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, px, K, None, flags=cv2.SOLVEPNP_IPPE)
    if n < 1:
        log("board rejected: PnP failed")
        return None
    errs = np.asarray(errs, float).ravel()
    if n >= 2 and errs[1] > 0 and errs[0] / errs[1] > cfg.max_flip_ratio:
        log(f"board rejected: ambiguous pose (IPPE error ratio {errs[0] / errs[1]:.2f} > {cfg.max_flip_ratio})")
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, px, K, None, rvecs[0].copy(), tvecs[0].copy())
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - px) ** 2, axis=1))))
    if rms > cfg.max_pnp_rms_px:
        log(f"board rejected: PnP RMS {rms:.2f} px (> {cfg.max_pnp_rms_px})")
        return None
    return BoardView(ids, px, g.from_rvec(rvec, tvec), rms)


def detect_charuco(images_rgb, board: BoardConfig, K, cfg: SolveConfig, log=print):
    """Board pose from several frames of a still scene: corners averaged per id, then PnP; None (logged) if unusable."""
    params = cv2.aruco.CharucoParameters()
    params.cameraMatrix = np.asarray(K, float)
    params.distCoeffs = np.zeros(5)
    detector = cv2.aruco.CharucoDetector(make_board(board), params)
    per_frame = []
    for img in images_rgb:
        cc, ci, _, _ = detector.detectBoard(_gray(img))
        per_frame.append({} if ci is None else {int(i): c for i, c in zip(ci.ravel(), cc.reshape(-1, 2))})
    avg = _average(per_frame, len(images_rgb))
    if len(avg) < cfg.min_corners:
        log(f"board rejected: {len(avg)} corners seen in at least half of {len(images_rgb)} frames (< {cfg.min_corners})")
        return None
    ids = np.array(sorted(avg))
    return pose_from_corners(ids, np.array([avg[i] for i in ids]), board, K, cfg, log=log)


def detect_tag(images_rgb, cfg: DriftConfig):
    """The tag's 4 corners (OpenCV order), averaged over the frames; None unless it is seen in every frame."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.dictionary)), params)
    found = []
    for img in images_rgb:
        corners, ids, _ = detector.detectMarkers(_gray(img))
        hits = [] if ids is None else [c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if i == cfg.tag_id]
        if len(hits) != 1:
            return None
        found.append(hits[0])
    return np.mean(found, axis=0)


def tag_pose(corners_px, cfg: DriftConfig, K):
    """T_cam_tag (tag centre, x right, y up, z out of the tag) from its 4 corners."""
    s = cfg.tag_size_m / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_px, float).reshape(4, 2), K, None,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise RuntimeError("tag PnP failed")
    return g.from_rvec(rvec, tvec)

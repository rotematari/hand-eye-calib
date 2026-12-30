"""Test helper: render the ChArUco board or one AprilTag into a pinhole camera image (rectified, no distortion).

A pattern image of P px per metre maps a pattern point (x, y) to pixel (x*P - 0.5, y*P - 0.5) (pixel centres at
integers, the pattern edge on the outer pixel boundary). warpPerspective then applies K [r1 r2 t] for the pose.
"""
import cv2
import numpy as np

from hand_eye_calib.board import make_board

PX_PER_M = 8000.0
MARGIN_M = 0.01  # white border around the board, like the trimmed print


def _render(pattern, M_pix_to_plane, K, T_cam_plane, size_wh, background=110, noise=0.0, rng=None):
    """Warp the pattern into the image, supersampled 2x then area-downscaled to limit aliasing."""
    K2 = np.asarray(K, float).copy()
    K2[:2] *= 2
    K2[:2, 2] += 0.5  # big-pixel centre 2u + 0.5 is small-pixel centre u
    H = K2 @ np.column_stack([T_cam_plane[:3, 0], T_cam_plane[:3, 1], T_cam_plane[:3, 3]]) @ M_pix_to_plane
    big = cv2.warpPerspective(pattern, H, (size_wh[0] * 2, size_wh[1] * 2), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=background)
    img = cv2.resize(big, size_wh, interpolation=cv2.INTER_AREA)
    if noise:
        rng = rng or np.random.default_rng(0)
        img = np.clip(img.astype(float) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def render_board(board_cfg, K, T_cam_board, size_wh, noise=0.0, rng=None):
    """RGB image of the board (with a white margin) at T_cam_board."""
    w_m, h_m = board_cfg.squares_x * board_cfg.square_m, board_cfg.squares_y * board_cfg.square_m
    m = int(round(MARGIN_M * PX_PER_M))
    W, H = int(round(w_m * PX_PER_M)), int(round(h_m * PX_PER_M))
    pattern = make_board(board_cfg).generateImage((W + 2 * m, H + 2 * m), marginSize=m, borderBits=1)
    # pattern pixel (u, v) -> board point ((u - m + 0.5) / P, (v - m + 0.5) / P)
    M = np.array([[1 / PX_PER_M, 0, (0.5 - m) / PX_PER_M], [0, 1 / PX_PER_M, (0.5 - m) / PX_PER_M], [0, 0, 1]])
    return _render(pattern, M, K, T_cam_board, size_wh, noise=noise, rng=rng)


def render_tag(dictionary, tag_id, tag_size_m, K, T_cam_tag, size_wh, noise=0.0, rng=None):
    """RGB image of one tag (black square of edge tag_size_m, centred on T_cam_tag, y up) with a white margin."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    n = int(round(tag_size_m * PX_PER_M))
    m = n // 2
    marker = cv2.aruco.generateImageMarker(d, tag_id, n, borderBits=1)
    pattern = cv2.copyMakeBorder(marker, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    c = m + n / 2 - 0.5  # pixel coordinate of the tag centre
    M = np.array([[1 / PX_PER_M, 0, -c / PX_PER_M], [0, -1 / PX_PER_M, c / PX_PER_M], [0, 0, 1]])
    return _render(pattern, M, K, T_cam_tag, size_wh, noise=noise, rng=rng)


def project(K, T_cam_plane, pts):
    """Pixels of 3D points (N,3) given in the plane frame."""
    P = pts @ T_cam_plane[:3, :3].T + T_cam_plane[:3, 3]
    uv = P @ K.T
    return uv[:, :2] / uv[:, 2:]

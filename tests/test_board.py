from pathlib import Path

import cv2
import numpy as np
import pytest

from hand_eye_calib.board import BoardConfig, make_board

PRINTED = Path(__file__).resolve().parents[1] / "hardware" / "charuco-board" / "charuco_board.png"


def test_printed_board_matches_config():
    """The committed print is the board the detector expects: every marker and corner found."""
    cfg = BoardConfig()
    img = cv2.imread(str(PRINTED), cv2.IMREAD_GRAYSCALE)
    img = cv2.copyMakeBorder(img, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255)
    corners, ids, _, marker_ids = cv2.aruco.CharucoDetector(make_board(cfg)).detectBoard(img)
    assert len(marker_ids) == cfg.squares_x * cfg.squares_y // 2
    assert ids is not None and len(ids) == cfg.n_corners
    assert np.all(np.isfinite(corners))


@pytest.mark.parametrize(
    "kwargs",
    [{"squares_x": 2}, {"marker_m": 0.02}, {"marker_m": 0.0}, {"dictionary": "DICT_6X6_250"}],
)
def test_invalid_board_rejected(kwargs):
    with pytest.raises(ValueError):
        BoardConfig(**kwargs)

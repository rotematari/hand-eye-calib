"""The ChArUco calibration board: one definition for the printed board and the detector."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

DICTIONARIES = {"DICT_4X4_50": cv2.aruco.DICT_4X4_50}


@dataclass(frozen=True)
class BoardConfig:
    squares_x: int = 6
    squares_y: int = 6
    # Nominal sizes of hardware/charuco-board/charuco_board.pdf. Set square_m to the size
    # measured with calipers on the printed board; marker_m scales with it.
    square_m: float = 0.020
    marker_m: float = 0.015
    dictionary: str = "DICT_4X4_50"

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError(f"board needs at least 3x3 squares, got {self.squares_x}x{self.squares_y}")
        if not 0 < self.marker_m < self.square_m:
            raise ValueError(f"need 0 < marker_m < square_m, got {self.marker_m} and {self.square_m}")
        if self.dictionary not in DICTIONARIES:
            raise ValueError(f"unknown dictionary {self.dictionary!r}; known: {sorted(DICTIONARIES)}")

    @property
    def n_corners(self) -> int:
        return (self.squares_x - 1) * (self.squares_y - 1)


def make_board(cfg: BoardConfig) -> cv2.aruco.CharucoBoard:
    """OpenCV's board (non-legacy pattern, as printed with OpenCV 4.11)."""
    d = cv2.aruco.getPredefinedDictionary(DICTIONARIES[cfg.dictionary])
    return cv2.aruco.CharucoBoard((cfg.squares_x, cfg.squares_y), cfg.square_m, cfg.marker_m, d)

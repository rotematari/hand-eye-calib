"""Printable ChArUco board (PDF at 1:1, with trim marks for a 140 x 140 mm backing plate).

    uv run --extra board tools/make_board.py   # writes hardware/charuco-board/
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hand_eye_calib.board import BoardConfig, make_board

OUT = Path(__file__).resolve().parents[1] / "hardware" / "charuco-board"

BOARD = BoardConfig()
PX_PER_MM = 20  # raster resolution embedded in the PDF (508 dpi)

PLATE = 140.0  # trim size (mm): a 10 mm white border around the 120 mm pattern

A4_MM = (210.0, 297.0)
MM_PER_IN = 25.4


def board_image() -> np.ndarray:
    w = int(round(BOARD.squares_x * BOARD.square_m * 1000 * PX_PER_MM))
    h = int(round(BOARD.squares_y * BOARD.square_m * 1000 * PX_PER_MM))
    return make_board(BOARD).generateImage((w, h), marginSize=0, borderBits=1)


def write_pdf(img: np.ndarray) -> None:
    square_mm, marker_mm = BOARD.square_m * 1000, BOARD.marker_m * 1000
    bw, bh = BOARD.squares_x * square_mm, BOARD.squares_y * square_mm
    fig = plt.figure(figsize=(A4_MM[0] / MM_PER_IN, A4_MM[1] / MM_PER_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, A4_MM[0])
    ax.set_ylim(0, A4_MM[1])
    ax.set_aspect("equal")
    ax.axis("off")

    x0, y0 = (A4_MM[0] - bw) / 2, A4_MM[1] - 30 - bh - (PLATE - bh) / 2
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
              extent=(x0, x0 + bw, y0, y0 + bh))

    # trim marks at the plate outline
    m = (PLATE - bw) / 2
    for cx in (x0 - m, x0 + bw + m):
        for cy in (y0 - m, y0 + bh + m):
            sx = -1 if cx < x0 else 1
            sy = -1 if cy < y0 else 1
            ax.plot([cx + sx * 2, cx + sx * 8], [cy, cy], "k-", lw=0.3)
            ax.plot([cx, cx], [cy + sy * 2, cy + sy * 8], "k-", lw=0.3)

    # 100 mm scale check
    ry = y0 - m - 25
    rx = (A4_MM[0] - 100) / 2
    ax.plot([rx, rx + 100], [ry, ry], "k-", lw=0.4)
    for i in range(11):
        t = 4 if i % 5 == 0 else 2
        ax.plot([rx + 10 * i, rx + 10 * i], [ry, ry + t], "k-", lw=0.4)
    ax.text(A4_MM[0] / 2, ry - 5, "100 mm: check with calipers", ha="center", fontsize=8)

    lines = [
        "Print at 100% / Actual size (no 'fit to page'). Matte paper, laser printer.",
        f"ChArUco {BOARD.squares_x}x{BOARD.squares_y}, {BOARD.dictionary}, square {square_mm:.1f} mm, "
        f"marker {marker_mm:.1f} mm, OpenCV {cv2.__version__} (non-legacy pattern).",
        f"Trim on the marks ({PLATE:.0f} x {PLATE:.0f} mm) and glue onto the plate's flat face.",
        "Measure the square size with calipers and put the measured value in the calibration config.",
    ]
    for i, s in enumerate(lines):
        ax.text(A4_MM[0] / 2, ry - 15 - 5 * i, s, ha="center", fontsize=7)

    fig.savefig(OUT / "charuco_board.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img = board_image()
    cv2.imwrite(str(OUT / "charuco_board.png"), img)
    write_pdf(img)


if __name__ == "__main__":
    main()

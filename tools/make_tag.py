"""Printable drift tag (PDF at 1:1): the AprilTag that startup reads to decide whether the camera has moved.

    uv run --extra board tools/make_tag.py   # writes hardware/drift-tag/
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hand_eye_calib.config import DriftConfig

TAG = DriftConfig()
OUT = Path(__file__).resolve().parents[1] / "hardware" / "drift-tag"
NAME = f"tag36h11_id{TAG.tag_id}"
CELLS = 8  # OpenCV's 36h11: 6x6 bits inside a one-cell black border; tag_size_m is that black square's edge
PX_PER_CELL = 100

MARGIN_MM = 15.0  # white quiet zone around the black square, inside the trim marks
A4_MM = (210.0, 297.0)
MM_PER_IN = 25.4


def tag_image() -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAG.dictionary))
    return cv2.aruco.generateImageMarker(d, TAG.tag_id, CELLS * PX_PER_CELL, borderBits=1)


def write_pdf(img: np.ndarray) -> None:
    edge = TAG.tag_size_m * 1000
    fig = plt.figure(figsize=(A4_MM[0] / MM_PER_IN, A4_MM[1] / MM_PER_IN))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, A4_MM[0])
    ax.set_ylim(0, A4_MM[1])
    ax.set_aspect("equal")
    ax.axis("off")

    x0, y0 = (A4_MM[0] - edge) / 2, A4_MM[1] - 40 - edge
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(x0, x0 + edge, y0, y0 + edge))

    # trim marks MARGIN_MM outside the black square
    for cx in (x0 - MARGIN_MM, x0 + edge + MARGIN_MM):
        for cy in (y0 - MARGIN_MM, y0 + edge + MARGIN_MM):
            sx = -1 if cx < x0 else 1
            sy = -1 if cy < y0 else 1
            ax.plot([cx + sx * 2, cx + sx * 8], [cy, cy], "k-", lw=0.3)
            ax.plot([cx, cx], [cy + sy * 2, cy + sy * 8], "k-", lw=0.3)

    # 50 mm scale check
    ry = y0 - MARGIN_MM - 25
    rx = (A4_MM[0] - 50) / 2
    ax.plot([rx, rx + 50], [ry, ry], "k-", lw=0.4)
    for i in range(11):
        ax.plot([rx + 5 * i, rx + 5 * i], [ry, ry + (4 if i % 5 == 0 else 2)], "k-", lw=0.4)
    ax.text(A4_MM[0] / 2, ry - 5, "50 mm: check with calipers", ha="center", fontsize=8)

    lines = [
        "Print at 100% / Actual size (no 'fit to page'). Matte paper, laser printer.",
        f"AprilTag {TAG.dictionary}, id {TAG.tag_id}, black square {edge:.1f} mm, OpenCV {cv2.__version__}.",
        "Trim on the marks and glue flat on the table where the camera sees it and the arm never covers it.",
        "Do not move it after a calibration: startup compares its corners with the saved ones.",
        "Measure the black square's edge with calipers and put the value in drift.tag_size_m.",
    ]
    for i, s in enumerate(lines):
        ax.text(A4_MM[0] / 2, ry - 15 - 5 * i, s, ha="center", fontsize=7)

    fig.savefig(OUT / f"{NAME}.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img = tag_image()
    cv2.imwrite(str(OUT / f"{NAME}.png"), img)
    write_pdf(img)


if __name__ == "__main__":
    main()

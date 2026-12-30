"""Run storage and the ROS-free load()."""
import subprocess
import sys

import numpy as np
import pytest
import yaml

from hand_eye_calib import Calibration, load
from hand_eye_calib.config import CalibConfig
from hand_eye_calib.store import save_run
from test_solve import BOARD, K, samples_for
from hand_eye_calib.solve import solve

INTRINSICS = {"fx": 1912.746, "fy": 1912.746, "cx": 1175.594, "cy": 603.166, "width": 2208, "height": 1242}


@pytest.fixture(scope="module")
def solved():
    _, _, s = samples_for(3)
    return solve(s, BOARD, K, CalibConfig().solve), s


def meta(tag=True):
    return {
        "serial": 36986215,
        "resolution": "HD2K",
        "intrinsics": INTRINSICS,
        "tag_corners_px": np.array([[100.0, 100.0], [160.0, 100.0], [160.0, 160.0], [100.0, 160.0]]) if tag else None,
        "joints": np.zeros((20, 7)),
    }


def save(tmp_path, solved, **kw):
    sol, s = solved
    images = [np.full((24, 32, 3), 80, np.uint8)] * 2
    return save_run(tmp_path / "runs", sol, meta(**kw), s, images, CalibConfig(runs_dir=tmp_path / "runs"))


def test_save_load_round_trip(tmp_path, solved):
    sol, s = solved
    run = save(tmp_path, solved)
    for name in ("calibration.yaml", "samples.npz", "config.yaml", "pose_00.png", "pose_01.png"):
        assert (run / name).is_file(), name
    c = load(tmp_path / "runs")
    assert isinstance(c, Calibration)
    assert np.array_equal(c.T_base_cam, sol.T_base_cam) and np.array_equal(c.T_flange_board, sol.T_flange_board)
    assert c.rms_px == sol.rms_px and c.loo_mm == sol.loo_mm and c.spread_deg == sol.spread_deg
    assert c.serial == 36986215 and c.resolution == "HD2K" and c.intrinsics == INTRINSICS
    assert np.array_equal(c.tag_corners_px, meta()["tag_corners_px"])
    assert c.board["square_m"] == BOARD.square_m
    assert c.run_dir == run.resolve() and c.opencv_version and c.created
    assert (tmp_path / "runs" / "latest").resolve() == run.resolve()
    assert np.array_equal(load(run / "calibration.yaml").T_base_cam, c.T_base_cam)
    npz = np.load(run / "samples.npz")
    assert npz["T_base_flange"].shape == (len(s), 4, 4) and npz["joints"].shape == (20, 7)


def test_saved_record_does_not_alias_solution(tmp_path, solved):
    c = load(save(tmp_path, solved))
    with pytest.raises(ValueError):
        c.T_base_cam[0, 0] = 2.0  # read-only


def test_tag_none_round_trips(tmp_path, solved):
    assert load(save(tmp_path, solved, tag=False)).tag_corners_px is None


def test_load_without_runs_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="hand-eye-calib startup"):
        load(tmp_path / "runs")


@pytest.mark.parametrize(
    "edit, key",
    [
        (lambda d: d.pop("T_base_cam"), "T_base_cam"),
        (lambda d: d.update(T_base_cam=np.eye(3).tolist()), "T_base_cam"),
        (lambda d: d["T_flange_board"][0].__setitem__(3, float("nan")), "T_flange_board"),
        (lambda d: d.update(rms_px="x"), "rms_px"),
    ],
)
def test_load_malformed_raises_value_error(tmp_path, solved, edit, key):
    run = save(tmp_path, solved)
    path = run / "calibration.yaml"
    d = yaml.safe_load(path.read_text())
    edit(d)
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match=key):
        load(run)


def test_load_ignores_partial_run(tmp_path, solved):
    run = save(tmp_path, solved)
    partial = tmp_path / "runs" / "2999-01-01_000000"
    partial.mkdir()
    (partial / "samples.npz").write_bytes(b"")
    assert load(tmp_path / "runs").run_dir == run.resolve()


def test_second_run_moves_latest(tmp_path, solved):
    first = save(tmp_path, solved)
    second = save(tmp_path, solved)  # same second: a distinct directory
    assert first != second and load(tmp_path / "runs").run_dir == second.resolve()


def test_load_without_ros(tmp_path, solved):
    run = save(tmp_path, solved)
    code = (
        "import sys; sys.modules['rclpy'] = None; sys.modules['tf2_ros'] = None\n"
        "from hand_eye_calib import load\n"
        f"print(load({str(run)!r}).serial)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "36986215"

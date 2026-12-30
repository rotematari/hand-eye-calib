"""CLI input checks (no ROS: refusals happen before rclpy is imported)."""
import sys

import numpy as np
import pytest

from hand_eye_calib import geometry as g
from hand_eye_calib.cli import main, parse_args


def test_dry_run_cam_parsed():
    a, cfg = parse_args(["calibrate", "--mock", "--yes", "--dry-run-cam", "1.0 0.3 0.6 0.1 -0.2 0.3",
                         "--sweep.n_poses", "30"])
    assert cfg.mock and cfg.yes and cfg.sweep.n_poses == 30
    assert np.allclose(a.T_base_cam, g.from_rvec([0.1, -0.2, 0.3], [1.0, 0.3, 0.6]))


@pytest.mark.parametrize("cam", ["1 2 3", "1 2 3 4 5 x", "1 2 3 4 5 nan"])
def test_bad_dry_run_cam_refused(cam, capsys):
    assert main(["calibrate", "--mock", "--dry-run-cam", cam]) == 1
    assert "dry-run-cam" in capsys.readouterr().out


def test_yes_without_mock_refused(capsys):
    assert main(["calibrate", "--yes"]) == 1
    assert "mock" in capsys.readouterr().out


def test_mock_on_live_domain_refused(monkeypatch, capsys):
    monkeypatch.setenv("ROS_DOMAIN_ID", "85")
    assert main(["calibrate", "--mock", "--dry-run-cam", "1 0 0.6 0 0 0"]) == 1
    assert "85" in capsys.readouterr().out


def test_invalid_config_refused(capsys):
    assert main(["calibrate", "--mock", "--sweep.n_poses", "-3"]) == 1
    assert "n_poses" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["startup", "touch-test", "check-resolution", "publish"])
def test_dry_run_cam_only_with_calibrate(command, capsys):
    assert main([command, "--mock", "--dry-run-cam", "1 0 0.6 0 0 0"]) == 1
    assert "dry-run-cam" in capsys.readouterr().out


def test_publish_uses_runs_dir(tmp_path, capsys):
    """publish reads the configured runs directory, as startup and touch-test do."""
    runs = tmp_path / "elsewhere"
    assert main(["publish", "--runs_dir", str(runs)]) == 1
    assert str(runs) in capsys.readouterr().out


def test_approve_file_parsed(tmp_path):
    a, _ = parse_args(["calibrate", "--approve-file", str(tmp_path / "approve")])
    assert a.approve_file == tmp_path / "approve"


@pytest.mark.parametrize("name, flags, reason", [("nowhere/approve", [], "folder does not exist"),
                                                 ("", [], "is a directory"),
                                                 ("approve", ["--mock", "--yes"], "cannot be combined")])
def test_bad_approve_file_refused_before_ros(monkeypatch, tmp_path, capsys, name, flags, reason):
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    monkeypatch.setitem(sys.modules, "rclpy", None)  # any import of ROS would now fail the test
    assert main(["calibrate", *flags, "--approve-file", str(tmp_path / name)]) == 1
    out = capsys.readouterr().out
    assert reason in out and "EXIT: FAILED" in out

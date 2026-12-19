from datetime import datetime

import cv2
import pytest

from pipeline.cameras import register_camera
from pipeline.frame import extract_frame, main
from pipeline.models import Camera


def test_register_camera_requires_offset_and_upserts(session):
    with pytest.raises(ValueError):
        register_camera(session, "c", datetime(2026, 12, 19, 9, 0, 0))
    register_camera(session, "c", datetime.fromisoformat("2026-12-19T09:00:00+03:00"))
    register_camera(session, "c", datetime.fromisoformat("2026-12-19T10:00:00+03:00"), "renamed")
    cams = session.query(Camera).all()
    assert len(cams) == 1 and cams[0].name == "renamed"


def test_frame_cli_writes_images(tiny_video, tmp_path, capsys):
    assert (
        main(["--video", tiny_video, "--at", "0", "--at", "1.5", "--out-dir", str(tmp_path)]) == 0
    )
    files = sorted(p.name for p in tmp_path.glob("*.jpg"))
    assert files == ["tiny_t0s.jpg", "tiny_t1.5s.jpg"]
    assert cv2.imread(str(tmp_path / files[0])).shape[:2] == (48, 64)


def test_frame_past_end_rejected(tiny_video):
    with pytest.raises(ValueError):
        extract_frame(tiny_video, 99)


def test_overlay_draws_rules_and_cli_names_file(tiny_video, tmp_path):
    import numpy as np

    from pipeline.frame import draw_overlay
    from pipeline.rules import CameraRules, Rule

    cr = CameraRules(
        rules=(
            Rule("ln", "line_crossing", (), ((2.0, 24.0), (60.0, 24.0)), "down"),
            Rule("zn", "zone_entry", (), ((5.0, 5.0), (30.0, 5.0), (30.0, 20.0))),
        )
    )
    frame = np.zeros((48, 64, 3), np.uint8)
    out = draw_overlay(frame, cr)
    assert out.shape == frame.shape and out.any() and not frame.any()
    yaml = tmp_path / "t.yaml"
    yaml.write_text(
        "cameras:\n  c:\n    rules:\n      - {name: ln, type: line_crossing,"
        " points: [[2,24],[60,24]], direction: down}\n"
    )
    rc = main(
        [
            "--video",
            tiny_video,
            "--at",
            "1",
            "--out-dir",
            str(tmp_path),
            "--no-grid",
            "--overlay",
            "--camera-id",
            "c",
            "--rules",
            str(yaml),
        ]
    )
    assert rc == 0 and (tmp_path / "tiny_t1s_overlay.jpg").exists()

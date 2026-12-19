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

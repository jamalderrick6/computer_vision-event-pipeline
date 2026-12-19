"""Detector interface plus the Ultralytics YOLO + ByteTrack implementation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Detection:
    track_id: int
    cls: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 pixels


@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    detections: tuple[Detection, ...]


class Detector(Protocol):
    def track(self, video_path: str, vid_stride: int = 1) -> Iterator[FrameResult]: ...


class YoloByteTrackDetector:
    """Off-the-shelf pretrained YOLO with Ultralytics' built-in ByteTrack. No training."""

    def __init__(self, weights: str, conf: float = 0.25, device: str | None = None):
        from ultralytics import YOLO  # heavy import, kept lazy

        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def track(self, video_path: str, vid_stride: int = 1) -> Iterator[FrameResult]:
        """frame_index is the index in the ORIGINAL video, so time = frame_index / fps holds
        whatever the stride."""
        results = self.model.track(
            source=video_path,
            stream=True,
            tracker="bytetrack.yaml",
            persist=True,
            conf=self.conf,
            device=self.device,
            vid_stride=vid_stride,
            verbose=False,
        )
        for i, r in enumerate(results):
            dets: list[Detection] = []
            if r.boxes is not None and r.boxes.id is not None:  # untracked boxes have no id
                for box, tid, c, k in zip(
                    r.boxes.xyxy.tolist(),
                    r.boxes.id.int().tolist(),
                    r.boxes.conf.tolist(),
                    r.boxes.cls.int().tolist(),
                    strict=True,
                ):
                    dets.append(Detection(tid, r.names[k], float(c), tuple(box)))
            yield FrameResult(i * vid_stride, tuple(dets))

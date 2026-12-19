"""CLI: python -m pipeline.frame --video PATH --at 5 --at 12 --at 20

Saves a still at each requested second, with a labelled pixel grid, so you can read off
line / zone coordinates for config/triggers.yaml. Coordinates are pixels in the ORIGINAL frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frame(video: str, second: float):
    cap = cv2.VideoCapture(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not fps or fps <= 0:
            raise ValueError(f"could not read fps from {video}")
        index = int(round(second * fps))
        if total and index >= total:
            raise ValueError(f"{second}s is past the end ({total / fps:.2f}s long)")
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"could not read frame {index} at {second}s")
        return frame, index
    finally:
        cap.release()


def draw_grid(frame, step: int | None = None):
    h, w = frame.shape[:2]
    step = step or (200 if max(w, h) <= 2000 else 400)
    scale = max(w, h) / 1920.0
    out = frame.copy()
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 255, 255), max(1, int(scale)))
        cv2.putText(
            out,
            str(x),
            (x + 4, int(30 * scale) + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 * scale,
            (0, 255, 255),
            max(1, int(2 * scale)),
        )
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w, y), (0, 255, 255), max(1, int(scale)))
        cv2.putText(
            out,
            str(y),
            (4, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 * scale,
            (0, 255, 255),
            max(1, int(2 * scale)),
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.frame")
    ap.add_argument("--video", required=True)
    ap.add_argument("--at", type=float, action="append", required=True, help="second; repeatable")
    ap.add_argument("--out-dir", default="data/frames")
    ap.add_argument("--grid-step", type=int, default=None, help="pixels between grid lines")
    ap.add_argument("--no-grid", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    for sec in args.at:
        frame, idx = extract_frame(args.video, sec)
        h, w = frame.shape[:2]
        img = frame if args.no_grid else draw_grid(frame, args.grid_step)
        path = out_dir / f"{stem}_t{sec:g}s.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{path}  frame={idx}  size={w}x{h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

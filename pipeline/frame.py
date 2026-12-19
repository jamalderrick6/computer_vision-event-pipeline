"""CLI: python -m pipeline.frame --video PATH --at 5 --at 12 --at 20

Saves a still at each requested second, with a labelled pixel grid, so you can read off
line / zone coordinates for config/triggers.yaml. Coordinates are pixels in the ORIGINAL frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline import config
from pipeline.rules import load_rules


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


PALETTE = [(0, 0, 255), (0, 165, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 220, 220)]


def draw_overlay(frame, camera_rules):
    """Draw each configured line (with an arrow for its direction) and zone, labelled with the
    rule name. Coordinates are original-frame pixels, as in triggers.yaml."""
    h, w = frame.shape[:2]
    k = max(w, h) / 1920.0
    thick, font = max(2, int(3 * k)), 0.9 * k
    out = frame.copy()
    shade = frame.copy()
    for i, r in enumerate(camera_rules.rules):
        col = PALETTE[i % len(PALETTE)]
        pts = np.array([[int(x), int(y)] for x, y in r.points], np.int32)
        label = r.name + (" (comparison)" if r.comparison_only else "")
        if r.type == "zone_entry":
            cv2.fillPoly(shade, [pts], col)
            cv2.polylines(out, [pts], True, col, thick)
            anchor = (int(pts[:, 0].min()) + 8, int(pts[:, 1].min()) - int(12 * k))
        else:
            (x1, y1), (x2, y2) = pts
            cv2.line(out, (x1, y1), (x2, y2), col, thick)
            mid = ((x1 + x2) // 2, (y1 + y2) // 2)
            dx, dy = {"down": (0, 1), "up": (0, -1), "left": (-1, 0), "right": (1, 0)}.get(
                r.direction, (0, 0)
            )
            if r.direction in ("positive", "negative"):
                ln = np.hypot(x2 - x1, y2 - y1) or 1.0
                dx, dy = -(y2 - y1) / ln, (x2 - x1) / ln  # image-down side of a left-to-right line
                if r.direction == "negative":
                    dx, dy = -dx, -dy
            if dx or dy:
                tip = (int(mid[0] + dx * 70 * k), int(mid[1] + dy * 70 * k))
                cv2.arrowedLine(out, mid, tip, col, thick, tipLength=0.35)
            anchor = (min(x1, x2) + 8, min(y1, y2) - int(14 * k) - i * int(34 * k))
        cv2.putText(out, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 3)
        cv2.putText(out, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, font, col, thick)
    return cv2.addWeighted(shade, 0.25, out, 0.75, 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.frame")
    ap.add_argument("--video", required=True)
    ap.add_argument("--at", type=float, action="append", required=True, help="second; repeatable")
    ap.add_argument("--out-dir", default="data/frames")
    ap.add_argument("--grid-step", type=int, default=None, help="pixels between grid lines")
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--overlay", action="store_true", help="draw configured lines/zones + names")
    ap.add_argument("--camera-id", help="camera whose rules to draw (with --overlay)")
    ap.add_argument("--rules", default=config.TRIGGERS_PATH)
    args = ap.parse_args(argv)

    cam_rules = None
    if args.overlay:
        if not args.camera_id:
            ap.error("--overlay needs --camera-id")
        cam_rules = load_rules(args.rules).get(args.camera_id)
        if cam_rules is None or not cam_rules.rules:
            ap.error(f"no rules for {args.camera_id} in {args.rules}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    for sec in args.at:
        frame, idx = extract_frame(args.video, sec)
        h, w = frame.shape[:2]
        img = frame if args.no_grid else draw_grid(frame, args.grid_step)
        if cam_rules is not None:
            img = draw_overlay(img, cam_rules)
        suffix = "_overlay" if cam_rules is not None else ""
        path = out_dir / f"{stem}_t{sec:g}s{suffix}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{path}  frame={idx}  size={w}x{h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a looping demo video from a folder of images.

Lets you test the Argus detection pipeline against static pictures
(faces, objects, animals) as if they were a live feed:

    python scripts/make_demo_video.py --dir /path/to/images -o demo.mp4
    python -m argus.detection_pipeline --source demo.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


def build(
    images: list[Path],
    out: Path,
    *,
    fps: int = 10,
    width: int = 640,
    height: int = 360,
    frames_per_image: int = 30,
) -> Path:
    """Write ``out`` as an mp4 that loops over ``images``."""
    writer = cv2.VideoWriter(
        str(out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open writer for {out}")
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"warning: skipping unreadable image {img_path}", file=sys.stderr)
            continue
        frame = cv2.resize(frame, (width, height))
        for _ in range(frames_per_image):
            writer.write(frame)
    writer.release()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", help="folder of images (jpg/png)", required=True)
    parser.add_argument("-o", "--out", default="demo.mp4")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--frames-per-image", type=int, default=30,
                        help="how long each image stays on screen")
    args = parser.parse_args()

    images = sorted(
        p
        for p in Path(args.dir).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        parser.error(f"no jpg/png images found in {args.dir}")
    out = build(
        images,
        Path(args.out),
        fps=args.fps,
        width=args.width,
        height=args.height,
        frames_per_image=args.frames_per_image,
    )
    print(f"wrote {out} from {len(images)} images")


if __name__ == "__main__":
    main()

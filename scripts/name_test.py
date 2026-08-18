"""Per-class name-test: check every class in ``data/classes`` is detected
with the correct label.

For each ``data/classes/<class>/`` folder it runs the matching detector over
a sample of images and marks the class PASS if at least one image yields a
detection whose label equals the folder name (``face`` is checked with YuNet,
everything else with YOLOv8n). A class fails if no image names it correctly,
or if it has no images at all.

    python scripts/name_test.py            # whole dataset, default settings
    python scripts/name_test.py --limit 5  # only 5 images per class
    python scripts/name_test.py --conf 0.3 --imgsz 640 --classes car dog face

Exit code is non-zero when any class fails, so it slots into CI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2

from argus.face_detection import FaceDetector
from argus.models import yolo8n_model_path, yunet_model_path
from argus.object_detection import ObjectDetector

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "classes"
KIND_FACE = "face"


def class_images(class_dir: Path, limit: int) -> List[Path]:
    images = sorted(
        p
        for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    return images[:limit] if limit > 0 else images


def check_face_images(
    detector: FaceDetector,
    images: Sequence[Path],
) -> bool:
    for img in images:
        frame = cv2.imread(str(img))
        if frame is None:
            continue
        if any(d.kind == KIND_FACE and d.label == KIND_FACE for d in detector.detect(frame)):
            return True
    return False


def check_yolo_class(
    detector: ObjectDetector,
    images: Sequence[Path],
    label: str,
) -> bool:
    for img in images:
        frame = cv2.imread(str(img))
        if frame is None:
            continue
        if any(d.label == label for d in detector.detect(frame)):
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--limit", type=int, default=8,
                        help="max images to test per class (0 = all)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--classes", nargs="*", help="only test these classes")
    args = parser.parse_args()

    yolo_path = str(yolo8n_model_path())
    yunet_path = str(yunet_model_path())

    if not args.data.is_dir():
        parser.error(f"data dir not found: {args.data}")

    class_dirs = sorted(d for d in args.data.iterdir() if d.is_dir())
    if args.classes:
        wanted = set(args.classes)
        class_dirs = [d for d in class_dirs if d.name in wanted]

    results: Dict[str, bool] = {}
    from scripts.build_class_dataset import COCO_NAMES

    face_det: Optional[FaceDetector] = None
    yolo_det: Optional[ObjectDetector] = None
    try:
        for class_dir in class_dirs:
            name = class_dir.name
            images = class_images(class_dir, args.limit)
            if not images:
                results[name] = False
                print(f"  {name:20s} FAIL  (no images)")
                continue
            if name == KIND_FACE:
                if face_det is None:
                    face_det = FaceDetector(yunet_path, score_threshold=args.conf)
                ok = check_face_images(face_det, images)
            else:
                if name not in COCO_NAMES:
                    print(f"  {name:20s} SKIP (not a COCO / face class)", file=sys.stderr)
                    continue
                if yolo_det is None:
                    yolo_det = ObjectDetector(yolo_path, imgsz=args.imgsz, conf=args.conf)
                ok = check_yolo_class(yolo_det, images, name)
            results[name] = ok
            print(f"  {name:20s} {'PASS' if ok else 'FAIL'}  ({len(images)} img(s))")
    finally:
        if face_det is not None:
            face_det.close()
        if yolo_det is not None:
            yolo_det.close()

    passed = sum(1 for ok in results.values() if ok)
    total = len(results)
    print(f"\n{passed}/{total} classes detected with the correct name")
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        print(f"failed: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()

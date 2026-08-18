"""Build a per-class image dataset for name-testing the detectors.

Organises test images into ``data/classes/<class_name>/`` so every YOLO/face
class has at least one labelled example:

    1. Seed from a COCO128-style folder (images + per-image label files).
    2. Fill any classes still missing images by fetching candidates from
       Wikimedia Commons and keeping only those the detector verifies.

Then run ``python scripts/name_test.py`` to check every class is detected and
named correctly.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]
CLASSES = COCO_NAMES + ["face"]

# Search phrases per class: bare names hit logos/cartoons (e.g. "apple"),
# so give each class a descriptive query that favours real photos.
SEARCH_TERMS = {
    "fire hydrant": "fire hydrant red road",
    "parking meter": "parking meter coin street",
    "sheep": "sheep flock grazing field",
    "cow": "cow grazing pasture",
    "surfboard": "surfboard beach standing",
    "apple": "red apples fruit bowl",
    "keyboard": "computer keyboard desk",
    "toaster": "toaster toast breakfast kitchen",
    "hair drier": "hair dryer hand blow dry",
    "face": "portrait face front person",
}

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "classes"
USER_AGENT = "Argus-class-dataset/1.0 (test dataset builder, contact: local dev)"
REQUEST_DELAY = 1.2  # seconds between Wikimedia requests (their robot policy)
_last_request: float = 0.0


def _paced() -> None:
    """Throttle requests so Wikimedia's rate limit (1 req/s) is respected."""
    global _last_request
    wait = REQUEST_DELAY - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.time()


def _retry(fn, attempts: int = 4) -> bytes:
    """Call ``fn`` returning response bytes, backing off on 429/5xx."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(fn(), timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            _paced()
            time.sleep(1.5 * (attempt + 1))
    raise urllib.error.HTTPError(None, 429, "rate-limited after retries", {}, None)

yolo = None  # lazily-loaded YOLOv8n
yunet = None  # lazily-loaded YuNet


def _yolo(model_path: str):
    global yolo
    if yolo is None:
        from ultralytics import YOLO

        yolo = YOLO(model_path)
    return yolo


def _yunet(model_path: str):
    global yunet
    if yunet is None:
        yunet = cv2.FaceDetectorYN.create(model_path, "", (320, 240))
    return yunet


# --------------------------------------------------------------------------- #
# seeding from COCO128
# --------------------------------------------------------------------------- #
def read_coco128_labels(labels_dir: Path) -> Dict[str, Set[int]]:
    """Map image stem -> set of class ids from the per-image .txt labels."""
    by_stem: Dict[str, Set[int]] = {}
    for txt in labels_dir.glob("*.txt"):
        ids = set()
        for line in txt.read_text().splitlines():
            line = line.strip()
            if line:
                ids.add(int(line.split()[0]))
        if ids:
            by_stem[txt.stem] = ids
    return by_stem


def seed_from_coco128(images_dir: Path, labels_dir: Path, out_dir: Path) -> Set[str]:
    """Copy each COCO128 image into ``out_dir/<class>/`` per its labels."""
    by_stem = read_coco128_labels(labels_dir)
    covered: Set[str] = set()
    for image in images_dir.iterdir():
        ids = by_stem.get(image.stem)
        if not ids:
            continue
        for class_id in ids:
            name = COCO_NAMES[class_id]
            dest = out_dir / name / image.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(image.read_bytes())
            covered.add(name)
    return covered


# --------------------------------------------------------------------------- #
# gap filling via Wikimedia Commons + detector verification
# --------------------------------------------------------------------------- #
def commons_candidates(term: str, n: int) -> List[str]:
    """Return up to ``n`` thumbnail URLs from Wikimedia Commons search."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": term,
        "gsrnamespace": "6",
        "gsrlimit": str(n),
        "prop": "imageinfo",
        "iiprop": "url",
        "iiurlwidth": "640",
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    _paced()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = json.loads(_retry(lambda: req))
    pages = (data.get("query") or {}).get("pages") or {}
    out: List[str] = []
    for p in pages.values():
        ii = p.get("imageinfo") or []
        if not ii:
            continue
        u = ii[0].get("thumburl", ii[0].get("url"))
        if not u or ".pdf.jpg" in u:  # skip PDF page renders / non-photos
            continue
        out.append(u)
    return out


def fetch_image(url: str, dest: Path) -> bool:
    _paced()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = _retry(lambda: req)
    dest.write_bytes(data)
    return dest.stat().st_size > 0


def verify_yolo_class(img_path: Path, class_id: int, model_path: str,
                      min_conf: float, imgsz: int = 320) -> bool:
    result = _yolo(model_path).predict(
        str(img_path), imgsz=imgsz, conf=min_conf, device="cpu", verbose=False
    )[0]
    boxes = result.boxes
    if boxes is None:
        return False
    return any(int(c) == class_id for c in boxes.cls)


def verify_face(img_path: Path, model_path: str) -> bool:
    img = cv2.imread(str(img_path))
    if img is None:
        return False
    h, w = img.shape[:2]
    detector = _yunet(model_path)
    detector.setInputSize((w, h))
    raw = detector.detect(img)
    faces = raw[1] if isinstance(raw, tuple) else raw
    return bool(faces is not None and len(faces) > 0)


def fill_missing(classes: Iterable[str], out_dir: Path, yolo_path: str,
                 yunet_path: str, min_conf: float,
                 candidates_per_class: int) -> Set[str]:
    """Fetch + verify one image per class; return classes successfully added."""
    added: Set[str] = set()
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for name in classes:
            dest_dir = out_dir / name
            if any(dest_dir.glob("*.jpg")) or any(dest_dir.glob("*.png")):
                continue  # already covered
            dest_dir.mkdir(parents=True, exist_ok=True)
            class_id = COCO_NAMES.index(name) if name != "face" else -1
            ok = False
            for i, url in enumerate(
                commons_candidates(SEARCH_TERMS.get(name, name), candidates_per_class),
                start=1,
            ):
                if not url.split("?")[0].lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                probe = tmpdir / f"{name}_{i}.jpg"
                try:
                    if not fetch_image(url, probe):
                        continue
                    if name == "face":
                        ok = verify_face(probe, yunet_path)
                    else:
                        ok = verify_yolo_class(probe, class_id, yolo_path, min_conf, imgsz=640)
                except Exception:
                    continue
                if ok:
                    probe.rename(dest_dir / f"{name}_{i}.jpg")
                    break
                probe.unlink(missing_ok=True)
            if ok:
                added.add(name)
                print(f"  {name:14s} OK (verified)")
            else:
                print(f"  {name:14s} FAILED (no verified image found)")
    return added
# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coco128", help="coco128 root (contains images/train2017 labels/train2017)"
    )
    parser.add_argument(
        "--model", default=None, help="path to yolov8n.pt (and YuNet sibling)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-conf", type=float, default=0.35)
    parser.add_argument("--candidates", type=int, default=6)
    args = parser.parse_args()

    if args.model is None:
        from argus.models import yolo8n_model_path, yunet_model_path

        args.model = str(yolo8n_model_path())
        yunet_path = str(yunet_model_path())
    else:
        yunet_path = str(Path(args.model).parent / "yunet.onnx")

    covered: Set[str] = set()
    if args.coco128:
        root = Path(args.coco128)
        covered = seed_from_coco128(
            root / "images" / "train2017",
            root / "labels" / "train2017",
            args.out,
        )
        print(f"seeded {len(covered)} classes from coco128")

    missing = [c for c in CLASSES if c not in covered]
    print(f"filling {len(missing)} missing classes: {missing}")
    added = fill_missing(missing, args.out, args.model, yunet_path, args.min_conf,
                         args.candidates)
    missing_after = [c for c in CLASSES
                     if not any((args.out / c).glob("*.jpg"))
                     and not any((args.out / c).glob("*.png"))]
    print(f"dataset ready at {args.out}")
    print(f"  classes covered: {len(CLASSES) - len(missing_after)}/{len(CLASSES)}")
    if missing_after:
        print(f"  still missing: {missing_after}")
        sys.exit(1)


if __name__ == "__main__":
    main()

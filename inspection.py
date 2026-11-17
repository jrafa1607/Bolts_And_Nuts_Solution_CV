"""Bolts & Nuts: automated visual inspection of packaged sets with OpenCV.

Each set must contain exactly 10 bolts and 10 nuts. The pipeline:
  1. Grayscale and white top-hat: removes uneven lighting and wide reflections (glare),
     keeping only small bright objects (bolts and nuts).
  2. Otsu threshold plus a small morphological opening and closing to remove noise.
  3. External contours; each object is measured with a minimum-area rectangle.
  4. Shape classification: elongated objects (length / width >= 2) are bolts, compact ones are nuts.
     Shape does not depend on camera distance, unlike a fixed pixel-area rule.
  5. Fragments much smaller than the typical bolt or nut are discarded.
  6. Validation against the expected count, reporting missing and extra items.

Usage:
  python inspection.py                      # inspect every image in Dataset/ and compare with Dataset/labels.csv
  python inspection.py Dataset/img04.jpg    # inspect one image
  python inspection.py --annotate out/      # also save annotated images
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

EXPECTED_BOLTS = 10
EXPECTED_NUTS = 10
TOPHAT_KERNEL = 31          # larger than a bolt is wide, smaller than a glare stripe
BOLT_ASPECT_RATIO = 2.0     # length / width; stable between 1.6 and 2.2 on this dataset
MIN_OBJECT_AREA = 30        # pixels; removes specks of noise
MIN_BOLT_LENGTH_FRACTION = 0.5   # of the median bolt length
MIN_NUT_AREA_FRACTION = 0.25     # of the median nut area


@dataclass
class DetectedObject:
    kind: str                # "bolt" or "nut"
    area: float
    length: float
    aspect_ratio: float
    box: np.ndarray          # 4 corner points of the minimum-area rectangle


@dataclass
class InspectionResult:
    bolts: int
    nuts: int
    status: str              # "APPROVED" or "REJECTED"
    message: str
    objects: list[DetectedObject] = field(default_factory=list)


def segment(image: np.ndarray, kernel_size: int = TOPHAT_KERNEL) -> np.ndarray:
    """Returns a binary mask of small bright objects, robust to uneven lighting and glare."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    _, mask = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    small = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small)


def classify(mask: np.ndarray, aspect_ratio: float = BOLT_ASPECT_RATIO) -> list[DetectedObject]:
    """Classifies each connected object as a bolt (elongated) or a nut (compact)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bolts, nuts = [], []
    for contour in contours:
        area = cv2.contourArea(contour)
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if area < MIN_OBJECT_AREA or min(width, height) == 0:
            continue
        ratio = max(width, height) / min(width, height)
        obj = DetectedObject("bolt" if ratio >= aspect_ratio else "nut", area, max(width, height), ratio, cv2.boxPoints(rect))
        (bolts if obj.kind == "bolt" else nuts).append(obj)

    # Discard fragments: pieces much shorter than a typical bolt or much smaller than a typical nut.
    if bolts:
        median_length = float(np.median([o.length for o in bolts]))
        bolts = [o for o in bolts if o.length >= MIN_BOLT_LENGTH_FRACTION * median_length]
    if nuts:
        median_area = float(np.median([o.area for o in nuts]))
        nuts = [o for o in nuts if o.area >= MIN_NUT_AREA_FRACTION * median_area]
    return bolts + nuts


def validate(bolts: int, nuts: int, expected_bolts: int = EXPECTED_BOLTS, expected_nuts: int = EXPECTED_NUTS) -> tuple[str, str]:
    """Returns the status and a message that lists missing and extra items."""
    problems = []
    for name, found, expected in (("bolt", bolts, expected_bolts), ("nut", nuts, expected_nuts)):
        if found < expected:
            problems.append(f"{expected - found} {name}(s) missing")
        elif found > expected:
            problems.append(f"{found - expected} extra {name}(s)")
    if not problems:
        return "APPROVED", "Set approved"
    return "REJECTED", "Set rejected: " + ", ".join(problems)


def inspect_image(image: np.ndarray) -> InspectionResult:
    objects = classify(segment(image))
    bolts = sum(o.kind == "bolt" for o in objects)
    nuts = sum(o.kind == "nut" for o in objects)
    status, message = validate(bolts, nuts)
    return InspectionResult(bolts, nuts, status, message, objects)


def annotate(image: np.ndarray, result: InspectionResult) -> np.ndarray:
    """Draws each detected object (blue: bolt, orange: nut) and the final status."""
    output = image.copy()
    colors = {"bolt": (255, 128, 0), "nut": (0, 165, 255)}
    for obj in result.objects:
        cv2.drawContours(output, [obj.box.astype(np.int32)], 0, colors[obj.kind], 2)
    status_color = (0, 170, 0) if result.status == "APPROVED" else (0, 0, 220)
    cv2.rectangle(output, (0, 0), (output.shape[1], 70), (255, 255, 255), -1)
    cv2.putText(output, f"Bolts: {result.bolts}  Nuts: {result.nuts}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    cv2.putText(output, result.message, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    return output


def load_labels(path: Path) -> dict[str, tuple[int, int]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["image"]: (int(row["bolts"]), int(row["nuts"])) for row in csv.DictReader(handle)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect bolt and nut sets.")
    parser.add_argument("images", nargs="*", help="image files (default: every .jpg in Dataset/)")
    parser.add_argument("--labels", default="Dataset/labels.csv", help="CSV with the expected counts per image")
    parser.add_argument("--annotate", metavar="DIR", help="folder for annotated images")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.images] or sorted(Path("Dataset").glob("*.jpg"))
    labels = load_labels(Path(args.labels)) if Path(args.labels).exists() else {}
    if args.annotate:
        Path(args.annotate).mkdir(parents=True, exist_ok=True)

    correct = 0
    print(f"{'image':<10} {'bolts':>5} {'nuts':>5}  {'expected':>8}  result")
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name:<10} could not read the image", file=sys.stderr)
            continue
        result = inspect_image(image)
        expected = labels.get(path.name)
        check = ""
        if expected:
            match = (result.bolts, result.nuts) == expected
            correct += match
            check = f"{expected[0]:>3}/{expected[1]:<3}  {'OK ' if match else 'ERR'} "
        print(f"{path.name:<10} {result.bolts:>5} {result.nuts:>5}  {check}{result.message}")
        if args.annotate:
            cv2.imwrite(str(Path(args.annotate) / path.name), annotate(image, result))

    labeled = sum(p.name in labels for p in paths)
    if labeled:
        print(f"\nCounts matching the labels: {correct}/{labeled}")
        return 0 if correct == labeled else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

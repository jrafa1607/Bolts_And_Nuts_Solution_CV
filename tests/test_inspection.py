"""Regression tests: the pipeline must reproduce the labeled counts of all 20 images."""

from pathlib import Path

import cv2
import numpy as np
import pytest

import inspection

ROOT = Path(__file__).resolve().parents[1]
LABELS = inspection.load_labels(ROOT / "Dataset" / "labels.csv")


@pytest.mark.parametrize("name", sorted(LABELS))
def test_counts_match_labels(name):
    result = inspection.inspect_image(cv2.imread(str(ROOT / "Dataset" / name)))
    assert (result.bolts, result.nuts) == LABELS[name]


@pytest.mark.parametrize("kernel_size", [21, 25, 31, 37, 45])
@pytest.mark.parametrize("aspect_ratio", [1.8, 2.0, 2.2])
def test_parameters_are_not_fragile(kernel_size, aspect_ratio):
    """Nearby parameter values must give the same answer on every image."""
    for name, expected in LABELS.items():
        image = cv2.imread(str(ROOT / "Dataset" / name))
        objects = inspection.classify(inspection.segment(image, kernel_size), aspect_ratio)
        counts = (sum(o.kind == "bolt" for o in objects), sum(o.kind == "nut" for o in objects))
        assert counts == expected, f"{name} with kernel={kernel_size}, aspect={aspect_ratio}"


@pytest.mark.parametrize(
    "bolts, nuts, status, message",
    [
        (10, 10, "APPROVED", "Set approved"),
        (7, 10, "REJECTED", "Set rejected: 3 bolt(s) missing"),
        (10, 9, "REJECTED", "Set rejected: 1 nut(s) missing"),
        (11, 10, "REJECTED", "Set rejected: 1 extra bolt(s)"),
        (9, 12, "REJECTED", "Set rejected: 1 bolt(s) missing, 2 extra nut(s)"),
        (0, 0, "REJECTED", "Set rejected: 10 bolt(s) missing, 10 nut(s) missing"),
    ],
)
def test_validation_messages(bolts, nuts, status, message):
    assert inspection.validate(bolts, nuts) == (status, message)


def test_empty_image_is_rejected():
    result = inspection.inspect_image(np.full((400, 600, 3), 90, np.uint8))
    assert (result.bolts, result.nuts, result.status) == (0, 0, "REJECTED")


def test_annotation_keeps_image_size():
    image = cv2.imread(str(ROOT / "Dataset" / "img01.jpg"))
    assert inspection.annotate(image, inspection.inspect_image(image)).shape == image.shape

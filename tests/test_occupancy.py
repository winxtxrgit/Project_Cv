"""Unit tests for Team 6 Parking Occupancy System (geometry, ground-truth parser, classical features)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from make_gt import parse_image_key
from src.parking_system import (
    Slot,
    apply_clahe_lab,
    centre_match,
    extract_classical_slot_features,
    load_slots_from_json,
    overlap_hungarian_match,
)


class TestParkingSystem(unittest.TestCase):
    def setUp(self):
        self.slot_a = Slot(slot_id=1, x=0.0, y=0.0, w=50.0, h=50.0)
        self.slot_b = Slot(slot_id=2, x=50.0, y=0.0, w=50.0, h=50.0)

    def test_parse_image_key_matches_cnr_csv_convention(self):
        item, cam, dt = parse_image_key(
            "FULL_IMAGE_1000x750/SUNNY/2015-12-17/camera5/2015-12-17_1656.jpg"
        )
        self.assertEqual(item, "camera5_2015-12-17_1656")
        self.assertEqual(cam, "05")
        self.assertEqual(dt, "2015-12-17_16.56")

    def test_centre_match_baseline_rule(self):
        boxes = np.array([[10, 10, 40, 40, 0.9, 2]], dtype=np.float32)
        occ = centre_match([self.slot_a, self.slot_b], boxes)
        self.assertEqual(occ.tolist(), [1, 0])

    def test_oblique_shifted_car_missed_by_centre_but_caught_by_overlap(self):
        # Vehicle box overlaps 60% of slot_a (x: 0..35, y: -30..45) but centre is at (17.5, 7.5)?
        # Put centre outside slot_a (e.g. y in [-40, 35] -> centre y = -2.5 < 0) while lower 80% overlaps slot_a!
        boxes = np.array([[5, -40, 45, 38, 0.8, 2]], dtype=np.float32)
        self.assertEqual(centre_match([self.slot_a], boxes).tolist(), [0])
        occ, confs = overlap_hungarian_match([self.slot_a], boxes, conf_thresh=0.04, overlap_thresh=0.28)
        self.assertEqual(occ.tolist(), [1])
        self.assertAlmostEqual(float(confs[0]), 0.8, places=4)

    def test_one_vehicle_cannot_occupy_two_slots(self):
        # One wide box spanning both slot_a and slot_b
        boxes = np.array([[5, 5, 95, 45, 0.9, 2]], dtype=np.float32)
        occ, _ = overlap_hungarian_match([self.slot_a, self.slot_b], boxes, one_to_one=True)
        self.assertEqual(int(occ.sum()), 1)

    def test_empty_boxes_returns_all_free(self):
        empty = np.zeros((0, 6), dtype=np.float32)
        occ, confs = overlap_hungarian_match([self.slot_a, self.slot_b], empty)
        self.assertEqual(occ.tolist(), [0, 0])
        self.assertEqual(confs.tolist(), [0.0, 0.0])

    def test_clahe_preserves_shape_and_dtype(self):
        img = np.full((120, 160, 3), 80, dtype=np.uint8)
        out = apply_clahe_lab(img)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_classical_feature_extractor_shape_and_subset(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        f_all = extract_classical_slot_features(img, [self.slot_a, self.slot_b])
        self.assertEqual(f_all.shape, (2, 23))
        f_sub = extract_classical_slot_features(img, [self.slot_a, self.slot_b], indices=[1])
        self.assertEqual(f_sub.shape, (1, 23))
        np.testing.assert_allclose(f_sub[0], f_all[1], atol=1e-5)

    def test_load_slots_from_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "slots.json"
            p.write_text('[{"id": "10", "points": [[10, 20], [50, 20], [50, 60], [10, 60]]}]')
            slots = load_slots_from_json(p)
            self.assertEqual(len(slots), 1)
            self.assertEqual(slots[0], Slot(slot_id=10, x=10.0, y=20.0, w=40.0, h=40.0))


if __name__ == "__main__":
    unittest.main()

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline_demo import centre_predictions, pklot_slots
from parking import match_slots


class ParkingRules(unittest.TestCase):
    def setUp(self):
        self.slot = ("A", [[0, 0], [10, 0], [10, 10], [0, 10]], None)

    def test_centre_at_edge_matches_integer_pixel_rule(self):
        self.assertEqual(centre_predictions([self.slot], [[10, 4, 11, 6]]), [1])

    def test_one_vehicle_cannot_fill_two_overlapping_slots(self):
        vehicle = np.array([[0, 0, 10, 10, 0.9, 2]], np.float32)
        self.assertEqual(sum(match_slots([self.slot, self.slot], vehicle, .2, .18)), 1)
        self.assertEqual(sum(match_slots([self.slot], vehicle[:0], .2, .18)), 0)

    def test_pklot_uppercase_point_tags(self):
        xml = '<parking><space id="1" occupied="1"><contour><Point x="1" y="2"/><Point x="4" y="2"/><Point x="4" y="5"/></contour></space></parking>'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.xml"
            path.write_text(xml)
            self.assertEqual(pklot_slots(path), [("1", [[1, 2], [4, 2], [4, 5]], 1)])

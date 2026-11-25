import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parking import (adaptive_size, appearance_features, detector_features, match_scores, match_slots,
                     roi_size, slot_widths, slots_roi, texture_features)
from temporal import SlotSmoother, smooth_sequence

SLOT_A = ("A", [[100, 100], [140, 100], [140, 180], [100, 180]], None)
SLOT_B = ("B", [[150, 100], [190, 100], [190, 180], [150, 180]], None)


class RoiCrop(unittest.TestCase):
    def test_roi_covers_slots_and_pads_top_more(self):
        x1, y1, x2, y2 = slots_roi([SLOT_A, SLOT_B], (400, 600, 3))
        self.assertLessEqual(x1, 100)
        self.assertGreaterEqual(x2, 190)
        self.assertGreater(100 - y1, y2 - 180)  # roof side gets the bigger margin

    def test_roi_is_clipped_to_image(self):
        slot = ("E", [[0, 0], [599, 0], [599, 399], [0, 399]], None)
        self.assertEqual(slots_roi([slot], (400, 600, 3)), (0, 0, 600, 400))

    def test_roi_size_keeps_scale(self):
        # Half the width of a 1280-wide frame at 1600 -> 800 px at 1.25x = 800
        self.assertEqual(roi_size((720, 1280, 3), (0, 0, 640, 300), 1600), 800)
        self.assertEqual(roi_size((720, 1280, 3), (0, 0, 10, 10), 1600), 64)


class AdaptiveScale(unittest.TestCase):
    def test_slot_width_is_short_side(self):
        self.assertEqual(list(slot_widths([SLOT_A, SLOT_B])), [40, 40])  # 40 x 80 slots

    def test_size_makes_narrow_slots_target_wide(self):
        # 40 px slots in a 1280 frame, target 60 px -> 1280 * 60 / 40 = 1920
        self.assertEqual(adaptive_size((720, 1280, 3), [SLOT_A, SLOT_B], 60), 1920)

    def test_size_is_clipped_and_stride_aligned(self):
        self.assertEqual(adaptive_size((720, 1280, 3), [SLOT_A], 1000), 2880)
        self.assertEqual(adaptive_size((720, 1280, 3), [SLOT_A], 1), 640)
        self.assertEqual(adaptive_size((750, 1000, 3), [SLOT_A], 61) % 32, 0)


class Matching(unittest.TestCase):
    def test_match_scores_agree_with_match_slots(self):
        boxes = np.array([[95, 60, 145, 185, 0.9, 2], [150, 60, 192, 182, 0.03, 2]], np.float32)
        scores = match_scores([SLOT_A, SLOT_B], boxes, 0.04, 0.18)
        self.assertGreater(scores[0], 0)
        self.assertEqual(scores[1], 0)  # below the confidence threshold
        self.assertEqual(list(match_slots([SLOT_A, SLOT_B], boxes, 0.04, 0.18)), [1, 0])

    def test_detector_features_shape_and_empty(self):
        boxes = np.array([[95, 60, 145, 185, 0.9, 2]], np.float32)
        feats = detector_features([SLOT_A, SLOT_B], boxes)
        self.assertEqual(feats.shape, (2, 5))
        self.assertAlmostEqual(float(feats[0, 1]), 0.9, places=5)
        self.assertEqual(float(feats[1, 0]), 0)
        self.assertFalse(detector_features([SLOT_A], boxes[:0]).any())


class Appearance(unittest.TestCase):
    def test_feature_sizes(self):
        image = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
        self.assertEqual(texture_features(image, [SLOT_A]).shape, (1, 50))
        self.assertEqual(appearance_features(image, [SLOT_A, SLOT_B]).shape, (2, 55))


class Smoothing(unittest.TestCase):
    def test_majority_vote_removes_single_miss(self):
        frames = [[1, 0], [0, 0], [1, 0]]
        self.assertEqual(list(smooth_sequence(frames, 3, 2)), [1, 0])

    def test_vote_with_short_history_uses_what_it_has(self):
        self.assertEqual(list(smooth_sequence([[1, 0]], 3, 2)), [1, 0])

    def test_hysteresis_needs_consecutive_frames(self):
        s = SlotSmoother(3, 2, "hysteresis")
        self.assertEqual(list(s.update([0])), [0])
        self.assertEqual(list(s.update([1])), [0])  # one frame is not enough
        self.assertEqual(list(s.update([0])), [0])
        self.assertEqual(list(s.update([1])), [0])
        self.assertEqual(list(s.update([1])), [1])  # two in a row flips it

    def test_new_slot_count_resets(self):
        s = SlotSmoother(3, 2)
        s.update([1, 1])
        self.assertEqual(list(s.update([0, 0, 0])), [0, 0, 0])

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            SlotSmoother(2, 3)


class Protocol(unittest.TestCase):
    def test_mcnemar_counts_and_direction(self):
        from improve import mcnemar
        truth = [1] * 20
        current = [0] * 10 + [1] * 10
        better = [1] * 20
        r = mcnemar(truth, current, better)
        self.assertEqual((r["fixed"], r["broken"]), (10, 0))
        self.assertLess(r["p_value"], 0.01)
        self.assertEqual(mcnemar(truth, better, current)["p_value"], 1.0)  # worse is never adopted

    def test_parse_source(self):
        from system import parse_source
        self.assertEqual(parse_source("full2240"), (2240, False, False))
        self.assertEqual(parse_source("clahe_roi1600"), (1600, True, True))


if __name__ == "__main__":
    unittest.main()

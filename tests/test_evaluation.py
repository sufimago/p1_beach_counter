import unittest

import numpy as np

from src.background import water_mask
from src.evaluation import match_points, points_in_roi, summarize


class EvaluationTests(unittest.TestCase):
    def test_matching_is_one_to_one_and_includes_radius_boundary(self):
        gt = np.array([[0, 0], [100, 100]])
        pred = np.array([[3, 4], [0, 1], [200, 200]])
        self.assertEqual(match_points(gt, pred, 5), (1, 2, 1))
        self.assertEqual(match_points(gt[:1], pred[:1], 5), (1, 0, 0))

    def test_roi_rejects_invalid_coordinates_before_indexing(self):
        roi = np.full((2, 3), 255, dtype=np.uint8)
        points = np.array([[-.1, 0], [3, 0], [0, 2], [np.nan, 0], [np.inf, 0], [2, 1]])
        np.testing.assert_array_equal(points_in_roi(points, roi), [[2, 1]])
        self.assertEqual(points_in_roi(np.empty((0, 2)), roi).shape, (0, 2))

    def test_average_accuracy_weights_images_equally(self):
        result = summarize([('a', 1, 1, 1, 0, 0), ('b', 9, 0, 0, 0, 9)])
        self.assertEqual(result['mean_accuracy'], .5)
        self.assertEqual(result['accuracy'], .1)
        self.assertEqual(result['mse'], 40.5)

    def test_constant_counts_have_no_correlation(self):
        self.assertIsNone(summarize([('a', 0, 0, 0, 0, 0)])['correlation'])

    def test_no_water_returns_empty_mask(self):
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        roi = np.full((40, 40), 255, dtype=np.uint8)
        self.assertFalse(water_mask(img, roi).any())


if __name__ == '__main__':
    unittest.main()

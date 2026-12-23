import unittest

import numpy as np

from flash_head.warp import build_maps


class WarpTests(unittest.TestCase):
    def test_identity(self):
        x, y = np.meshgrid(np.arange(64), np.arange(96))
        maps = build_maps(64, 96, (12, 20, 28, 44), 1)
        for actual, expected in zip(maps, (x, y, x, y)):
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, expected)

    def test_invertible_and_centered(self):
        wx, wy, rx, ry = build_maps(160, 240, (32, 60, 72, 120))
        for source, restored, center in [(wx[0], rx[0], 52), (wy[:, 0], ry[:, 0], 90)]:
            grid = np.arange(source.size)
            for axis in (source, restored):
                self.assertTrue(np.all(np.diff(axis) > 0))
                np.testing.assert_array_equal(axis[[0, -1]], grid[[0, -1]])
            np.testing.assert_allclose(np.interp(restored, grid, source), grid, atol=0.005)
            self.assertAlmostEqual((restored[center+1] - restored[center-1]) / 2, 1.25, places=3)

    def test_invalid_geometry(self):
        for box, scale in [((6, 8, 6, 10), 1), ((0, 0, 64, 64), 2),
                           ((2, 2, 10, 10), float("nan"))]:
            with self.assertRaises(ValueError):
                build_maps(64, 64, box, scale)

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from generate_pro import audio_windows, parse_args, prepare_image


class ProTests(unittest.TestCase):
    def test_windows_reset_and_pad(self):
        for _ in range(2):
            windows = list(audio_windows(np.arange(1, 6), 3, 5))
            np.testing.assert_array_equal(windows, [[0, 0, 1, 2, 3], [2, 3, 4, 5, 0]])
        self.assertEqual(len(list(audio_windows(np.arange(6), 3, 5))), 2)

    def test_preserve_canvas(self):
        with tempfile.TemporaryDirectory() as folder:
            source = str(Path(folder) / "source.png")
            image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
            self.assertTrue(cv2.imwrite(source, image))
            args = parse_args(["--image", source, "--audio", "audio.wav", "--output",
                               "out.mp4", "--width", "32", "--height", "16"])
            path, restore = prepare_image(args, folder)
            self.assertIsNone(restore)
            expected = np.pad(image, ((0, 0), (8, 8), (0, 0)), mode="edge")
            np.testing.assert_array_equal(cv2.imread(path), expected)


if __name__ == "__main__":
    unittest.main()

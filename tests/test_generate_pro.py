import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from generate_pro import audio_windows, configure_env, parse_args, prepare_image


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

    def test_configure_env_defaults_dual_and_respects_override(self):
        keys = ["FLASHHEAD_DIT_MODE", "FLASHHEAD_DIT_EVENTS",
                "FLASHHEAD_DIT_COMPILE_THREADS", "FLASHHEAD_LOSSY_ACCEL",
                "FLASHHEAD_SELF_ATTN_MODE", "FLASHHEAD_SOL_TAU",
                "FLASHHEAD_SOL_GUARD"]
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            configure_env()
            self.assertEqual(os.environ["FLASHHEAD_DIT_MODE"], "compile_blocks")
            self.assertEqual(os.environ["FLASHHEAD_DIT_EVENTS"], "1")
            self.assertEqual(os.environ["FLASHHEAD_SELF_ATTN_MODE"], "sol_triton")
            self.assertEqual(os.environ["FLASHHEAD_SOL_TAU"], "1.0")
            self.assertEqual(os.environ["FLASHHEAD_SOL_GUARD"], "step0only")
            os.environ["FLASHHEAD_DIT_MODE"] = "off"
            os.environ["FLASHHEAD_DIT_EVENTS"] = "0"
            os.environ["FLASHHEAD_SELF_ATTN_MODE"] = "sage"
            os.environ["FLASHHEAD_SOL_TAU"] = "1.3"
            os.environ["FLASHHEAD_SOL_GUARD"] = "guard"
            configure_env()
            self.assertEqual(os.environ["FLASHHEAD_DIT_MODE"], "off")
            self.assertEqual(os.environ["FLASHHEAD_DIT_EVENTS"], "0")
            self.assertEqual(os.environ["FLASHHEAD_SELF_ATTN_MODE"], "sage")
            self.assertEqual(os.environ["FLASHHEAD_SOL_TAU"], "1.3")
            self.assertEqual(os.environ["FLASHHEAD_SOL_GUARD"], "guard")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from evaluate import evaluate, gray_world, pairs


class ColorTests(unittest.TestCase):
    def test_neutral_and_black(self):
        for value in [0, 128, 255]:
            image = np.full((8, 8, 3), value, np.uint8)
            np.testing.assert_array_equal(gray_world(image), image)

    def test_color_cast(self):
        image = np.full((8, 8, 3), [30, 60, 90], np.uint8)
        np.testing.assert_array_equal(gray_world(image), np.full_like(image, 60))

    def test_no_silent_drops(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for subdir in ['Inp', 'GTr']:
                (root / subdir).mkdir()
            image = Image.new('RGB', (8, 8), 'gray')
            image.save(root / 'Inp/a.png')
            with self.assertRaises(ValueError):
                list(pairs(root))
            image.save(root / 'GTr/a.png')
            self.assertEqual(evaluate(root), [('a.png', 1, 1, 0)])
            image.resize((16, 16)).save(root / 'GTr/a.png')
            with self.assertRaises(ValueError):
                evaluate(root)

import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from check_lock import Tracker, check_image


class LockTests(unittest.TestCase):
    def test_reference_directions(self):
        frame = np.full((360, 640, 3), 160, np.uint8)
        for ref, expected in zip(Tracker().refs, ('locked', 'unlocked')):
            with self.subTest(expected=expected):
                frame[150:278, 270:414] = ref[:, :, None]
                self.assertEqual(check_image(cv.imencode('.png', frame)[1].tobytes())['status'], expected)

    def test_reflective_lock(self):
        path = Path(__file__).with_name('original.jpg')
        if not path.exists():
            self.skipTest('Private test image unavailable')
        data = path.read_bytes()
        self.assertEqual(check_image(data)['status'], 'locked')
        frame = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        tracker = Tracker()
        for value in (0, 128, 255):
            with self.subTest(cover=value):
                frame[655:740, 610:700] = value
                self.assertEqual(tracker.detect(frame)['orientation'], 'unknown')

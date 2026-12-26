import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from .lambda_function import lambda_handler


class LambdaTests(unittest.TestCase):
    def setUp(self):
        self.event = {
            "deviceId": "7CDDE90386CB",
            "imageUrl": "https://j.flux-objects.soracom.io/example?Signature=private",
            "harvestFilesPath": "/flux-key-lock-check/ATOM Cam 2.jpg",
        }

    @patch(__package__ + ".lambda_function.check_url")
    def test_response(self, check):
        for status, orientation, reason in [
            ("unlocked", "vertical", "サムターンの縦方向の類似度が0.851でした"),
            ("locked", "horizontal", "サムターンの横方向の類似度が0.900でした"),
            ("unknown", "unknown", "サムターンの向きを特定できませんでした"),
        ]:
            with self.subTest(status=status):
                check.return_value = {"status": status, "orientation": orientation,
                                      "vertical": 0.851, "horizontal": 0.9}
                self.assertEqual(lambda_handler(self.event, None), {
                    "output": {"status": status, "orientation": orientation, "reason": reason},
                    "usage": {"model": "OpenCV"},
                })

    @patch("check_lock.requests.get")
    def test_image(self, get):
        path = Path(__file__).resolve().parents[1] / "original.jpg"
        if not path.exists():
            self.skipTest("Private test image unavailable")
        response = get.return_value.__enter__.return_value
        response.status_code = 200
        response.iter_content.return_value = [path.read_bytes()]
        result = lambda_handler(self.event, None)
        self.assertEqual(result["output"]["status"], "locked")
        self.assertIn("輪郭", result["output"]["reason"])
        self.assertNotIn("private", str(result))
        self.assertEqual(get.call_args.kwargs["timeout"], (2, 3))
        self.assertFalse(get.call_args.kwargs["allow_redirects"])

    @patch("check_lock.requests.get")
    def test_warmup(self, get):
        result = lambda_handler({"warmup": True}, None)
        self.assertEqual(result["output"]["status"], "unknown")
        self.assertIn("初期化", result["output"]["reason"])
        get.assert_not_called()

    @patch("check_lock.requests.get")
    def test_invalid(self, get):
        for event in (None, {}, {"imageUrl": "https://j.flux-objects.soracom.io@other.org/"}):
            self.assertEqual(lambda_handler(event, None)["output"]["status"], "unknown")
        get.assert_not_called()

    @patch("check_lock.requests.get")
    def test_errors(self, get):
        get.return_value.__enter__.return_value.status_code = 403
        result = lambda_handler(self.event, None)
        self.assertIn("403", result["output"]["reason"])
        get.side_effect = requests.Timeout(self.event["imageUrl"])
        result = lambda_handler(self.event, None)
        self.assertIn("タイムアウト", result["output"]["reason"])
        self.assertEqual(result["output"]["status"], "unknown")
        self.assertNotIn("private", str(result))

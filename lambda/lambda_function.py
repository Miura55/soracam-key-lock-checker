"""Direct Lambda invocation from SORACOM Flux."""
import os
from time import perf_counter
from urllib.parse import urlsplit

_started = perf_counter()

import cv2 as cv
import requests

from check_lock import Tracker, check_image, download_image, edge_orientation
import numpy as np

cv.setNumThreads(1)

print(f"module_import_ms={(perf_counter() - _started) * 1000:.0f}", flush=True)


def warm_up():
    """Exercise JPEG decoding, template matching and the edge fallback offline."""
    start = perf_counter()
    image = np.full((360, 640), 160, np.uint8)
    image[150:278, 270:414] = Tracker().refs[0]
    frame = cv.resize(image, (1920, 1080))
    check_image(cv.imencode(".jpg", frame)[1].tobytes())
    edge_orientation(cv.cvtColor(frame, cv.COLOR_GRAY2BGR),
                     np.array([302., 182.]), 0, 1.)
    print(f"warmup_ms={(perf_counter() - start) * 1000:.0f}", flush=True)


if os.getenv("AWS_LAMBDA_INITIALIZATION_TYPE") == "provisioned-concurrency":
    warm_up()


def check_url(url):
    start = perf_counter()
    try:
        data = download_image(url, timeout=(2, 3))
    finally:
        print(f"download_ms={(perf_counter() - start) * 1000:.0f}")
    start = perf_counter()
    try:
        return check_image(data)
    finally:
        print(f"detection_ms={(perf_counter() - start) * 1000:.0f}")


def response(reason, status="unknown", orientation="unknown"):
    return {
        "output": {"status": status, "orientation": orientation, "reason": reason},
        "usage": {"model": "OpenCV"},
    }


def format_result(result):
    orientation = result["orientation"]
    if orientation == "unknown":
        return response("サムターンの向きを特定できませんでした")

    direction = {"horizontal": "横", "vertical": "縦"}[orientation]
    if result.get("method") == "edges":
        reason = f"サムターンの輪郭から{direction}方向と判定しました"
    else:
        reason = f"サムターンの{direction}方向の類似度が{result[orientation]:.3f}でした"
    return response(reason, result["status"], orientation)


def lambda_handler(event, context):
    if not isinstance(event, dict):
        return response("イベントはJSONオブジェクトで指定してください")

    if event == {"warmup": True}:
        warm_up()
        return response("初期化が完了しました")

    url = event.get("imageUrl")
    try:
        parsed = urlsplit(url) if isinstance(url, str) else None
        if (not parsed or parsed.scheme != "https"
                or parsed.netloc != "j.flux-objects.soracom.io"):
            raise ValueError
    except ValueError:
        return response("SORACOM FluxのHTTPS画像URLを指定してください")

    try:
        result = check_url(url)
    except requests.Timeout:
        return response("画像の取得がタイムアウトしました")
    except requests.RequestException:
        # Request exceptions may contain the full signed URL.
        return response("画像の取得に失敗しました")
    except ValueError as exc:
        return response(str(exc))
    except (cv.error, OSError):
        return response("画像の処理に失敗しました")
    return format_result(result)

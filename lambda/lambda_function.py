"""Direct Lambda invocation from SORACOM Flux."""
from urllib.parse import urlsplit

import cv2 as cv
import requests

from check_lock import check_url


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
    except requests.RequestException:
        # Request exceptions may contain the full signed URL.
        return response("画像の取得に失敗しました")
    except ValueError as exc:
        return response(str(exc))
    except (cv.error, OSError):
        return response("画像の処理に失敗しました")
    return format_result(result)

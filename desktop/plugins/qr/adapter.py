"""Read one unambiguous QR payload from a label image."""
import cv2
import numpy as np


def observe(image, question, *, score):
    gray = np.asarray(image.convert("L"))
    detector = cv2.QRCodeDetector()
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    for view in (gray, binary):
        ok, texts, corners, _ = detector.detectAndDecodeMulti(view)
        if ok and len(texts) > 1:
            return []
        if ok and len(texts) == 1 and texts[0]:
            text, points = texts[0], corners[0]
        else:
            text, points, _ = detector.detectAndDecode(view)
        if text:
            break
    else:
        return []
    # Joint detection can miss a second code. Check what remains after the first.
    masked = gray.copy()
    cv2.fillConvexPoly(masked, np.rint(points).astype(np.int32).reshape(-1, 2), 255)
    if detector.detect(masked)[0]:
        return []
    coords = np.asarray(points).reshape(-1, 2) / np.array(image.size)
    rect = np.clip(np.r_[coords.min(axis=0), coords.max(axis=0)], 0, 1).tolist()
    return [{"value": text, "raw_score": 1.0, "box": rect, "score_kind": "decoded_payload"}]

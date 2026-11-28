"""Experimental five-point atlas for a single, upright frontal face."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


# AcuSim uses subject-side names; a frontal subject's left is the image's right.
POINTS = {
    "DU25_素髎": "素髎 GV25",
    "DU26_水沟": "水沟 GV26",
    "RN24_承浆": "承浆 CV24",
    "ST4_地仓_left": "左地仓 ST4",
    "ST4_地仓_right": "右地仓 ST4",
}


def face_frame(detector, image):
    """Return anchor positions in source pixels, eye-based axes, and face score."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = 512 / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    rgb = np.asarray(image.resize(new_size, Image.Resampling.BILINEAR))
    square = np.zeros((512, 512, 3), dtype=np.uint8)
    square[:new_size[1], :new_size[0]] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    _, faces = detector.detect(square)
    if faces is None or len(faces) != 1:
        return None
    face = faces[0]
    scales = np.array([width / new_size[0], height / new_size[1]])
    eye_l, eye_r, nose, mouth_l, mouth_r = face[4:14].reshape(5, 2) * scales
    horizontal = eye_r - eye_l
    vertical = np.array([-horizontal[1], horizontal[0]])
    axes = np.stack([horizontal, vertical])
    eye_distance = np.linalg.norm(horizontal)
    if eye_distance < 12 or horizontal[0] < .94 * eye_distance:
        return None
    eye_center = (eye_r + eye_l) / 2
    nose_offset = (nose - eye_center) @ axes.T / eye_distance**2
    if abs(nose_offset[0]) > .26 or not .25 < nose_offset[1] < 1.15:
        return None
    mouth = (mouth_l + mouth_r) / 2
    anchors = [nose, (mouth + nose) / 2, mouth, mouth_r, mouth_l]
    return np.array(anchors), axes, float(face[-1]), (width, height)


def make_detector(path):
    # Passing bytes also supports non-ASCII Windows workspace paths.
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    return cv2.FaceDetectorYN.create("onnx", data, np.empty(0, dtype=np.uint8), (512, 512), .8, .3)


def load_acupoint(path: str | Path, device: str = "cpu"):
    """Return names, YuNet face scores (not calibrated point confidence), and x/y."""
    if str(device) != "cpu":
        raise ValueError("The YuNet registration baseline uses CPU OpenCV DNN.")
    root = Path(path)
    detector = make_detector(root / "yunet_2023mar.onnx")
    atlas = json.loads((root / "frontal_atlas.json").read_text(encoding="utf-8"))
    if atlas["ordered_keys"] != list(POINTS):
        raise ValueError("AcuSim atlas and predictor labels are inconsistent")
    offsets = np.array(atlas["offsets"], dtype=float)
    if offsets.shape != (len(POINTS), 2) or not np.isfinite(offsets).all():
        raise ValueError("Invalid atlas offsets")

    def predict(image: Image.Image):
        frame = face_frame(detector, image)
        if frame is None:
            return []
        anchors, axes, face_score, size = frame
        normalized = (anchors + offsets @ axes) / size
        return [(name, face_score, tuple(xy.tolist()))
                for name, xy in zip(POINTS.values(), normalized)
                if np.all((xy >= 0) & (xy <= 1))]

    return predict

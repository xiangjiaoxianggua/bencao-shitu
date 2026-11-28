"""Local PP-OCRv5 mobile text-line expert for printed Chinese labels."""

from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from threading import Lock
import weakref

import numpy as np
from PIL import Image


def load_ocr(path, device="cpu"):
    """Load the detector and recognizer once. Scores are raw recognition scores."""
    root = Path(path).resolve()
    det = root / "PP-OCRv5_mobile_det"
    rec = root / "PP-OCRv5_mobile_rec"
    for directory in (det, rec):
        for filename in ("inference.json", "inference.pdiparams", "inference.yml"):
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)

    if os.name == "nt":
        # Paddle's native Windows loader can fail to open non-ASCII model paths.
        # A dedicated worker gives Paddle ASCII relative paths from any caller cwd.
        return _WorkerOCR(root, str(device))
    return _build_engine(root, device)


def _build_engine(root, device):
    from paddleocr import PaddleOCR

    det = root / "PP-OCRv5_mobile_det"
    rec = root / "PP-OCRv5_mobile_rec"

    engine = PaddleOCR(
        text_detection_model_name=det.name, text_detection_model_dir=str(det),
        text_recognition_model_name=rec.name, text_recognition_model_dir=str(rec),
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=str(device),
        enable_mkldnn=False, cpu_threads=2,
    )

    def recognize(image: Image.Image):
        # PaddleOCR's ndarray entry point expects contiguous BGR input.
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        result = engine.predict(bgr)[0]
        dimensions = np.asarray([image.width, image.height, image.width, image.height])
        rows = []
        for text, score, box in zip(
            result["rec_texts"], result["rec_scores"], result["rec_boxes"], strict=True,
        ):
            if text:
                normalized = tuple(np.clip(box / dimensions, 0, 1).tolist())
                rows.append((text, float(score), normalized))
        return rows

    return recognize


def _send(stream, payload):
    stream.write(struct.pack(">Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _receive(stream):
    header = stream.read(8)
    if not header:
        raise EOFError("OCR worker disconnected")
    size, = struct.unpack(">Q", header)
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Truncated OCR message")
    return data


class _WorkerOCR:
    def __init__(self, root, device):
        self.lock = Lock()
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", device],
            cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self.cleanup = weakref.finalize(self, _WorkerOCR._close, self.process)
        try:
            self._response()
        except BaseException:
            self.cleanup()
            raise

    def _response(self):
        reply = json.loads(_receive(self.process.stdout))
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply.get("rows", [])

    def __call__(self, image: Image.Image):
        with BytesIO() as buf:
            image.convert("RGB").save(buf, format="PNG", compress_level=1)
            with self.lock:
                _send(self.process.stdin, buf.getvalue())
                return [(text, score, tuple(box)) for text, score, box in self._response()]

    @staticmethod
    def _close(process):
        process.stdin.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            process.stdout.close()

    def close(self):
        self.cleanup()


def _run_worker(device):
    # Keep the protocol on a dedicated descriptor; Paddle and native libraries log.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            engine = _build_engine(Path("."), device)
        except Exception as exc:
            _send(output, json.dumps({"error":repr(exc)}).encode())
            return
        _send(output, b"{}")
        while True:
            try:
                data = _receive(sys.stdin.buffer)
            except EOFError:
                return
            try:
                with Image.open(BytesIO(data)) as image:
                    rows = engine(image)
                reply = {"rows":rows}
            except Exception as exc:
                reply = {"error":repr(exc)}
            _send(output, json.dumps(reply).encode())


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _run_worker(sys.argv[2])

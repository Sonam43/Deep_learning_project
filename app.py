from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request


HEIGHT = 224
WIDTH = 224
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp")
MODEL_PATH = Path("bhutan_colorizer_latest.keras")


def load_model(model_path: Path) -> tf.keras.Model:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Place the trained `.keras` model in the project root."
        )
    model = tf.keras.models.load_model(model_path)
    model.make_predict_function()  # Warm-up graph compilation for faster first request
    return model


model = load_model(MODEL_PATH)

app = Flask(__name__)


def read_image_from_request() -> Optional[np.ndarray]:
    uploaded_file = request.files.get("image")
    if uploaded_file is None or uploaded_file.filename == "":
        return None

    suffix = Path(uploaded_file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    file_bytes = uploaded_file.read()
    np_bytes = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(np_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Unable to decode the uploaded image.")
    return image_bgr


def prepare_inference_tensors(image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (WIDTH, HEIGHT))

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    lab_gray = cv2.cvtColor(gray_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    l_input = lab_gray[:, :, 0:1] / 255.0
    return l_input[np.newaxis, ...], gray_rgb


def predict_and_reconstruct(l_batch: np.ndarray) -> np.ndarray:
    pred_ab = model.predict(l_batch, verbose=0)
    l_channel = l_batch[0, :, :, 0:1] * 255.0
    ab_channels = pred_ab[0] * 128.0 + 128.0

    lab_image = np.concatenate([l_channel, ab_channels], axis=-1)
    lab_uint8 = np.clip(lab_image, 0, 255).astype(np.uint8)
    rgb_pred = cv2.cvtColor(lab_uint8, cv2.COLOR_Lab2RGB)
    return rgb_pred


def encode_image_to_base64(image_rgb: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not success:
        raise ValueError("Failed to encode the image.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result_b64 = None
    grayscale_b64 = None

    if request.method == "POST":
        try:
            image_bgr = read_image_from_request()
            if image_bgr is None:
                error = "Please choose an image before uploading."
            else:
                l_batch, gray_rgb = prepare_inference_tensors(image_bgr)
                colorized_rgb = predict_and_reconstruct(l_batch)

                grayscale_b64 = encode_image_to_base64(gray_rgb)
                result_b64 = encode_image_to_base64(colorized_rgb)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)

    return render_template(
        "index.html",
        error=error,
        result_image=result_b64,
        grayscale_image=grayscale_b64,
        model_name=MODEL_PATH.name,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)


import base64
import os
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from llm_analyzer import analyze_daily_summary
from posture_engine import PostureEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SAMPLES_DIR = os.path.join(BASE_DIR, "static", "samples")

app = Flask(__name__, template_folder="templates", static_folder="static")
engine = PostureEngine(MODELS_DIR)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "app": "ErgoDesk",
        "slogan": "AI-Based Office Sitting Posture Monitoring Software",
        "model_name": engine.metadata.get("model_name"),
        "test_accuracy": round(engine.metadata.get("test_accuracy", 0) * 100, 2),
        "test_macro_f1": round(engine.metadata.get("test_macro_f1", 0), 4),
        "test_roc_auc": round(engine.metadata.get("test_roc_auc", 0), 4),
        "feature_count": len(engine.feature_cols),
        "camera_requirement": "Left-profile side view (matching training dataset)",
    })


@app.route("/api/analyze_frame", methods=["POST"])
def analyze_frame():
    bgr_img = None

    if "frame" in request.files:
        raw_bytes = request.files["frame"].read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        data = request.get_json(silent=True) or {}
        img_b64 = data.get("image", "")
        if "," in img_b64:
            img_b64 = img_b64.split(",", 1)[1]
        if img_b64:
            raw_bytes = base64.b64decode(img_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if bgr_img is None:
        return jsonify({"detected": False, "error": "No valid image payload received."}), 400

    res = engine.analyze_bgr_image(bgr_img)
    return jsonify(res)


@app.route("/api/samples", methods=["GET"])
def list_samples():
    if not os.path.exists(SAMPLES_DIR):
        return jsonify({"samples": []})
    files = sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    catalog = []
    for f in files:
        label_hint = "Ergonomic Sample" if "ergonomic" in f else "Habitual / Uncorrected Sample"
        catalog.append({"filename": f, "title": label_hint, "url": f"/static/samples/{f}"})
    return jsonify({"samples": catalog})


@app.route("/api/analyze_sample/<path:filename>", methods=["GET"])
def analyze_sample(filename: str):
    safe_name = os.path.basename(filename)
    path = os.path.join(SAMPLES_DIR, safe_name)
    if not os.path.exists(path):
        return jsonify({"detected": False, "error": "Sample not found"}), 404
    bgr_img = cv2.imread(path)
    res = engine.analyze_bgr_image(bgr_img)
    res["sample_url"] = f"/static/samples/{safe_name}"
    return jsonify(res)


@app.route("/api/daily_summary/recommendations", methods=["POST"])
def daily_recommendations():
    payload = request.get_json(silent=True) or {}
    summary = payload.get("summary", {})
    groq_key = payload.get("groq_api_key", "")
    result = analyze_daily_summary(summary, groq_api_key=groq_key)
    return jsonify(result)


if __name__ == "__main__":
    from werkzeug.serving import run_simple

    print(" * Serving ErgoDesk Flask app 'app'", flush=True)
    run_simple("127.0.0.1", 5000, app, threaded=True, use_reloader=False, use_debugger=False)

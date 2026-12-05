import math
import os
import threading
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


class PostureEngine:
    """MediaPipe Pose + Joint Angle Calculation + Best ML Classification Pipeline."""

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.task_path = os.path.join(models_dir, "pose_landmarker_lite.task")
        self.pipe_path = os.path.join(models_dir, "ergodesk_mediapipe_pipeline.joblib")
        self.meta_path = os.path.join(models_dir, "ergodesk_mediapipe_metadata.joblib")

        if not os.path.exists(self.task_path):
            raise FileNotFoundError(f"MediaPipe model not found: {self.task_path}")
        if not os.path.exists(self.pipe_path):
            raise FileNotFoundError(f"ML pipeline not found: {self.pipe_path}")

        self.pipeline = joblib.load(self.pipe_path)
        self.metadata = joblib.load(self.meta_path)
        self.feature_cols = self.metadata["feature_cols"]

        base_options = mp_python.BaseOptions(model_asset_path=self.task_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.35,
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    @staticmethod
    def _angle_3pt(a, b, c) -> float:
        ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
        bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
        cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    @staticmethod
    def _angle_to_vertical(top, bottom) -> float:
        dx = top[0] - bottom[0]
        dy = top[1] - bottom[1]
        return float(abs(np.degrees(np.arctan2(dx, -dy))))

    @staticmethod
    def _angle_to_horizontal(p1, p2) -> float:
        dx = abs(p2[0] - p1[0])
        dy = p1[1] - p2[1]
        return float(np.degrees(np.arctan2(dy, dx + 1e-8)))

    def _extract_features_and_keypoints(self, lm):
        # Prefer left side (matching dataset training profile), fallback to right if clearer
        left_vis = (lm[7].visibility + lm[11].visibility + lm[23].visibility) / 3.0
        right_vis = (lm[8].visibility + lm[12].visibility + lm[24].visibility) / 3.0
        use_left = left_vis >= right_vis

        idx = {
            "nose": 0,
            "ear": 7 if use_left else 8,
            "eye": 2 if use_left else 5,
            "shoulder": 11 if use_left else 12,
            "elbow": 13 if use_left else 14,
            "wrist": 15 if use_left else 16,
            "hip": 23 if use_left else 24,
            "knee": 25 if use_left else 26,
            "ankle": 27 if use_left else 28,
        }

        pts = {k: (float(lm[v].x), float(lm[v].y), float(lm[v].visibility)) for k, v in idx.items()}

        ear = pts["ear"][:2]
        nose = pts["nose"][:2]
        shoulder = pts["shoulder"][:2]
        elbow = pts["elbow"][:2]
        wrist = pts["wrist"][:2]
        hip = pts["hip"][:2]
        knee = pts["knee"][:2]
        ankle = pts["ankle"][:2]

        head_angle = self._angle_to_horizontal(ear, nose)
        cva_angle = self._angle_to_horizontal(shoulder, ear)
        neck_angle = self._angle_to_vertical(ear, shoulder)
        shoulder_angle = self._angle_3pt(ear, shoulder, hip)
        trunk_angle = self._angle_to_vertical(shoulder, hip)
        lower_back_angle = self._angle_3pt(shoulder, hip, knee)
        knee_angle = self._angle_3pt(hip, knee, ankle)
        shin_angle = self._angle_to_vertical(knee, ankle)
        elbow_angle = self._angle_3pt(shoulder, elbow, wrist)

        torso_len = math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]) + 1e-6
        ear_forward_norm = abs(ear[0] - hip[0]) / torso_len
        shoulder_forward_norm = abs(shoulder[0] - hip[0]) / torso_len
        neck_trunk_diff = neck_angle - trunk_angle
        head_neck_diff = cva_angle - neck_angle

        # Side-view alignment quality check (shoulder width vs torso height)
        shoulder_span_x = abs(lm[11].x - lm[12].x)
        is_side_view = shoulder_span_x < (torso_len * 0.65)

        features = {
            "head_angle": round(head_angle, 2),
            "cva_angle": round(cva_angle, 2),
            "neck_angle": round(neck_angle, 2),
            "shoulder_angle": round(shoulder_angle, 2),
            "trunk_angle": round(trunk_angle, 2),
            "lower_back_angle": round(lower_back_angle, 2),
            "knee_angle": round(knee_angle, 2),
            "shin_angle": round(shin_angle, 2),
            "elbow_angle": round(elbow_angle, 2),
            "ear_forward_norm": round(ear_forward_norm, 4),
            "shoulder_forward_norm": round(shoulder_forward_norm, 4),
            "neck_trunk_diff": round(neck_trunk_diff, 2),
            "head_neck_diff": round(head_neck_diff, 2),
        }

        keypoints = {
            k: {"x": round(v[0], 4), "y": round(v[1], 4), "visibility": round(v[2], 3)}
            for k, v in pts.items()
        }

        return features, keypoints, ("left" if use_left else "right"), bool(is_side_view)

    def analyze_bgr_image(self, bgr_img: np.ndarray) -> dict:
        if bgr_img is None or bgr_img.size == 0:
            return {"detected": False, "error": "Invalid image frame"}

        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        # Keep inference fast & consistent while preserving aspect ratio
        h, w = rgb.shape[:2]
        max_dim = 640
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self.landmarker.detect(mp_img)

        if not result.pose_landmarks:
            return {
                "detected": False,
                "status": "No Person Detected",
                "is_ergonomic": None,
                "message": "Posisikan tubuh tampak samping (side view) agar terlihat kamera.",
            }

        features, keypoints, profile_side, is_side_view = self._extract_features_and_keypoints(
            result.pose_landmarks[0]
        )

        X_row = pd.DataFrame([[features[c] for c in self.feature_cols]], columns=self.feature_cols)
        pred = int(self.pipeline.predict(X_row)[0])
        proba = self.pipeline.predict_proba(X_row)[0]
        ergonomic_prob = float(proba[1])
        uncorrected_prob = float(proba[0])
        confidence = float(max(ergonomic_prob, uncorrected_prob))

        status_label = "Ergonomically Adjusted" if pred == 1 else "Habitual / Uncorrected"

        return {
            "detected": True,
            "is_ergonomic": pred,
            "status": status_label,
            "confidence": round(confidence * 100, 1),
            "ergonomic_probability": round(ergonomic_prob * 100, 1),
            "uncorrected_probability": round(uncorrected_prob * 100, 1),
            "profile_side": profile_side,
            "is_side_view": is_side_view,
            "angles": {
                "head_angle": features["head_angle"],
                "cva_angle": features["cva_angle"],
                "neck_angle": features["neck_angle"],
                "shoulder_angle": features["shoulder_angle"],
                "trunk_angle": features["trunk_angle"],
                "lower_back_angle": features["lower_back_angle"],
                "knee_angle": features["knee_angle"],
            },
            "features": features,
            "keypoints": keypoints,
        }

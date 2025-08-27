from flask import Flask, request, jsonify, render_template
import cv2
import mediapipe as mp
import numpy as np
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Mediapipe Face Detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # Read image
    image = cv2.imread(filepath)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Run Mediapipe Face Detection
    results = face_detection.process(image_rgb)
    predictions = []

    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            predictions.append({
                "score": detection.score[0],
                "box": {
                    "xmin": bboxC.xmin,
                    "ymin": bboxC.ymin,
                    "width": bboxC.width,
                    "height": bboxC.height
                }
            })

    return jsonify({"predictions": predictions})

if __name__ == "__main__":
    app.run(debug=True)

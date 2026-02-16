import urllib.request
import os
from pathlib import Path

# Create models directory if it doesn't exist
Path("models").mkdir(exist_ok=True)

print("=" * 50)
print("Downloading AI Models for Exam Invigilation")
print("=" * 50)

# Download face detection model files
print("\n[1/3] Downloading face detection model...")
face_model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
face_prototxt_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"

print("   Downloading model (this may take a minute)...")
urllib.request.urlretrieve(face_model_url, "models/res10_300x300_ssd_iter_140000.caffemodel")
urllib.request.urlretrieve(face_prototxt_url, "models/deploy.prototxt")
print("✓ Face detection model downloaded")

print("\n[2/3] YOLOv8 will be downloaded automatically on first run")
print("[3/3] Setup complete!")

print("\n" + "=" * 50)
print("✅ All models ready!")
print("=" * 50)
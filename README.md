# YOLOv9 Hand Gesture Detection — Training Experiments

A separate experimental computer vision repository for two-class object detection using Ultralytics YOLOv9, OpenCV and a Flask webcam interface. It is not the YOLOv8 classifier used by Kenny Gesture Lab.

## Objectives and features

Prepare an annotated YOLO dataset, train a small detection model and inspect camera inference. The Flask application source describes MJPEG streaming, camera selection, confidence adjustment, FPS/inference time/detection-count telemetry, snapshot saving/gallery and mirror flip.

## Files and workflow

| File | Purpose |
|---|---|
| `prepare_dataset.py` | Combines and remaps source datasets |
| `train.py` | YOLOv9 training |
| `live_detect.py` | Live detection |
| `detect_camera.py` | Camera selection and inference options |
| `hand_detector.py` | HandGestureDetector helper |
| `app.py` | Flask webcam interface |

```mermaid
flowchart LR
 A[Roboflow thumbs-up annotations] --> C[Dataset preparation]
 B[Local openPalm images] --> C
 C --> D[YOLO train and validation]
 D --> E[YOLOv9t weights]
 E --> F[Camera or Flask demo]
```

## Dataset and training

Class 0 = openPalm; class 1 = thumbsUp. Preparation uses seed 42 and an 80% training split. Thumbs-up source is Roboflow Hand gestures.v9 with source label 1; OpenPalm images receive generated near-full-image boxes instead of manually verified tight annotations. Configure the machine-specific source dataset path using legally obtained data. Confirm source licenses and capture-group independence before redistribution or evaluation.

Training config: yolov9t.pt, dataset.yaml, 50 epochs, image size 640, batch 16, automatic optimizer, patience 10 and pretrained weights. Output: runs/detect/hand_gesture/weights/best.pt. The training script may overwrite an existing run (exist_ok=True); back up first.

## Setup and usage

No root requirements file was found. Proposed unpinned environment based on inspected imports, not a reproduced installation:

```bash
python -m venv .venv
# Activate the environment for your OS
python -m pip install ultralytics opencv-python numpy pillow flask
```

After configuring source paths and checking dataset.yaml:

```bash
python prepare_dataset.py
python train.py
python detect_camera.py --camera 2 --conf 0.6
python app.py
```

Use your actual camera index and check the terminal for the Flask URL. The app searches for best.pt at the root, then training output and other runs. Use trusted checkpoints and confirm the selected model. Training may download weights and require substantial compute.

## Evaluation and responsible use

No checkpoint-matched performance figures were verified. Measure detection precision, recall, mAP, latency and independently captured camera tests before making claims. Generated boxes and correlated samples can distort accuracy. Do not transfer results from the YOLOv8 projects. This is a learning prototype, not a verified robot controller. Respect dataset and model licenses; no new license is granted.

EdgeVision AI — Intelligent CCTV Monitoring, Tracking and Evidence Management System

Project Overview

An AI-powered computer vision application developed using Python, OpenCV, Ultralytics YOLO11, ByteTrack and Streamlit.

The project detects objects in images and tracks objects across video frames through an interactive web dashboard.

Features

- Image upload and object detection
- Object classification with bounding boxes
- Confidence threshold adjustment
- Object category filtering
- Object counting
- Detection details table with coordinates and CSV export
- Annotated detection screenshot downloads
- PDF detection reports with summary, annotated image, and result table
- Image zoom and pan controls for uploaded photos
- Light and dark dashboard themes
- YOLO11 model choice: Nano for speed, Small for balance, Medium for accuracy
- Vehicle detection for bicycles, cars, motorcycles, buses and trucks
- Face detection and optional facial-expression estimates
- Live 3D face mesh and head-pose direction estimation
- Live webcam detection, zoom and pan controls, and temporary ByteTrack IDs for people and vehicles
- Live alerts, sound alerts, detection zones, line-crossing counts, real-time FPS/latency counters, and optional face blur
- Live people and vehicle count chart in webcam detection
- Live event log with time, object type, tracking ID, and confidence
- CSV export for live event logs
- Alert snapshot gallery with PNG downloads
- Optional email alerts with annotated snapshot attachments
- Detection history with CSV download
- Detection History filtering by object type
- Video upload and object tracking
- Video tracking summary with unique tracking IDs and category totals
- Annotated screenshot download from processed tracking videos
- Tracking IDs using ByteTrack
- Downloadable processed videos
- Interactive Streamlit dashboard

Technologies Used

- Python
- OpenCV
- YOLO11
- PyTorch
- ByteTrack
- Streamlit
- NumPy
- Pillow
- ImageIO-FFmpeg
- ONNX Runtime DirectML (AMD Windows acceleration)
- TensorRT (NVIDIA GPU deployment)

Installation

Clone the repository and open the project directory.

Create a virtual environment:

python -m venv .venv

Activate it on Windows Command Prompt:

.venv\Scripts\activate

Install dependencies:

python -m pip install -r requirements.txt

The first use of emotion detection downloads the DeepFace emotion model. Face
locations still work if DeepFace is not installed.

To enable email alerts, copy `.env.example` to `.env` and enter your SMTP
host, port, sender account, app password, and recipient email. The `.env` file
is excluded from version control.

Live webcam detection requires camera permission in the browser. It detects
people and vehicle types but does not identify a person's identity from a
reference photo.

The first use of 3D face mesh downloads the MediaPipe Face Landmarker model.

## AI Inference Benchmarks

The following measurements were recorded for this project:

| Runtime | Hardware | Inference FPS |
| --- | --- | ---: |
| ONNX Runtime DirectML | AMD Radeon(TM) Graphics | 88.23 |
| TensorRT | NVIDIA Tesla T4 | 464.42 |

TensorRT measured a **5.02x speedup** over the PyTorch baseline. TensorRT
engines are NVIDIA GPU-specific and remain separate from the Windows AMD
DirectML workflow.

## AMD DirectML setup

Install the base dependencies first, then the AMD add-on. Do not install the
regular `onnxruntime` package in the same environment as DirectML.

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements_amd.txt
powershell -ExecutionPolicy Bypass -File tools\install_amd_insightface.ps1
python run_directml.py
```

The final command launches Streamlit with `DmlExecutionProvider` for ONNX
models. TensorRT is only selected on an NVIDIA CUDA system with TensorRT.

## NVIDIA Edge AI deployment (6–10 cameras)

Keep the AMD DirectML environment separate. On the dedicated NVIDIA edge PC,
install the NVIDIA driver, CUDA-enabled PyTorch and the TensorRT version that
matches the driver/CUDA stack. Then run:

```powershell
python tools/verify_nvidia_edge_ai.py
python tools/export_optimized_models.py --format engine --half
```

The `.engine` file is specific to that NVIDIA GPU. Select
**TensorRT (.engine) - NVIDIA GPU** in the dashboard only on that edge PC.
For 6–10 cameras, use at least 12 GB VRAM, 32 GB RAM, NVMe storage for
models/system, and separate high-capacity storage for recordings.

Run the Dashboard

python -m streamlit run app.py

Open the local URL displayed in the terminal.

How It Works

1. The user uploads an image or video.
2. YOLO11 performs object detection.
3. Users can adjust the detection confidence threshold.
4. ByteTrack associates detections across consecutive video frames.
5. The dashboard displays annotated results.
6. Processed videos can be downloaded.

Future Improvements

- Live webcam integration into Streamlit
- Detection analytics and reporting
- Database integration

Project Purpose

This project demonstrates practical skills in computer vision, deep learning inference, object detection, multi-object tracking and Python application development.

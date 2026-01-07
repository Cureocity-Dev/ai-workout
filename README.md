# Workout AI Demo

An AI-powered fitness tracking application that performs real-time pose detection and counts exercise repetitions such as squats and bicep curls using computer vision.

## Features
- Real-time human pose detection
- Squat and bicep curl repetition counting
- Skeleton overlay on live video
- Posture feedback using joint angle analysis
- Web-based interface using Streamlit

## Technology Stack
- Python
- MediaPipe Pose (Deep Learning)
- OpenCV
- Streamlit
- WebRTC
- NumPy

## How It Works
The system detects human body landmarks using a deep learning pose estimation model.  
Joint angles are calculated between key body points.  
Based on angle thresholds and movement state transitions, the application identifies correct exercise repetitions and posture.

## How to Run Locally
1. Install dependencies  
2. Run:streamlit run app.py

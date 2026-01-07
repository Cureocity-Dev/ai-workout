# Workout AI System Architecture

## 1. Overview
The system performs real-time human pose estimation using computer vision and deep learning to analyze exercise movements and provide feedback.

## 2. Core Components

### a. Video Input Layer
- Captures live camera feed using WebRTC
- Streams frames to processing pipeline

### b. AI Pose Estimation Layer
- MediaPipe Pose deep learning model
- Detects 33 body landmarks per frame

### c. Motion Analysis Engine
- Computes joint angles between landmarks
- Tracks movement states (up, down)
- Filters noise using frame stability logic

### d. Exercise Logic Layer
- Squat detection logic
- Bicep curl detection logic
- Repetition counting
- Posture validation

### e. Feedback & UI Layer
- Skeleton rendering
- Repetition counter
- Angle overlays
- Streamlit-based interface

## 3. Data Flow
Camera → Frame Preprocessing → Pose Estimation → Motion Analysis → Exercise Logic → UI Feedback


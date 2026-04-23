# 🏋️ Cureocity AI Trainer Pro
### Real-Time Neural Pose Tracking & Fitness Analytics

[![Streamlit App](https://static.streamlit.io/badge_indicator_svg.svg)](https://cureocity-ai-trainer.streamlit.app/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Cureocity AI Trainer Pro** is an enterprise-grade fitness intelligence platform that leverages computer vision to provide real-time coaching, biomechanical analysis, and automated rep/timer tracking. Designed for both dynamic movements and isometric holds, it transforms a standard webcam into a high-precision fitness laboratory.

---

## ✨ Key Features

*   **🧠 Neural Pose Estimation**: Powered by MediaPipe Heavy Pose Landmarker for sub-millimeter tracking accuracy.
*   **🧘 Isometric Intelligence**: Specialized tracking for exercises like **Planks** with automatic timer triggering and hold duration analysis.
*   *🚀 Real-Time Coaching**: A glassmorphic "Live AI Coach" HUD that provides actionable form corrections (e.g., "Lower your hips", "Straighten back").
*   **📊 Deep Analytics**: Post-workout intelligence reports including Time Under Tension (TUT), Peak Depth tracking, and Symmetry scores.
*   **🎙️ Smart Calibration**: "Teach AI" mode allows users to train the engine on custom exercises in under 60 seconds.
*   **🔊 Voice Guidance**: Integrated Text-to-Speech (TTS) for hands-free training sessions.

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Afthuafthab/Workout-demo.git
cd Workout-demo
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app.py
```

---

## 🏗️ Technical Architecture

*   **Frontend**: Streamlit with custom CSS/JS for a premium cinematic interface.
*   **Inference Engine**: Python MediaPipe Tasks API.
*   **State Machine**: Custom `ExerciseEngine` for biomechanical state transitions and error detection.
*   **Streaming**: Dual-mode support for Native Camera (high performance) and WebRTC (cloud/browser-based).

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 🤝 Contact

**Afthab** - [GitHub](https://github.com/Afthuafthab)

Project Link: [https://github.com/Afthuafthab/Workout-demo](https://github.com/Afthuafthab/Workout-demo)

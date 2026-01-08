import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import os
import urllib.request
import time
import threading
from bicep_curl import BicepCurlVideoProcessor

st.set_page_config(
    page_title="Cureocity Motion AI",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- TASK: UI/UX IMPROVEMENTS (Themed Dashboard) ---
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #3b82f6;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    h1 { color: #3b82f6; font-weight: 800; letter-spacing: -1px; }
    .stSelectbox label { color: #3b82f6 !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- TASK: UI/UX IMPROVEMENTS (Professional HUD Function) ---
def draw_ui_hud(img, count, state, feedback, angles):
    # 1. Top Bar - Rep Counter HUD
    cv2.rectangle(img, (0, 0), (220, 70), (59, 130, 246), -1) 
    cv2.putText(img, f"REPS: {count}", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)

    # 2. Status Indicator
    state_color = (0, 255, 0) if state == "up" else (0, 255, 255)
    cv2.putText(img, f"STATUS: {state.upper()}", (img.shape[1]-220, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

    # 3. Angle Telemetry (Clinical Readout)
    y_offset = 110
    for label, val in angles.items():
        cv2.rectangle(img, (10, y_offset-20), (185, y_offset+10), (0,0,0), -1)
        cv2.putText(img, f"{label}: {int(val)}deg", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_offset += 35

    # 4. Large Feedback Alert (Bottom Center)
    if feedback:
        text_size = cv2.getTextSize(feedback, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (img.shape[1] - text_size[0]) // 2
        cv2.rectangle(img, (text_x - 15, img.shape[0] - 70), (text_x + text_size[0] + 15, img.shape[0] - 20), (0, 0, 180), -1)
        cv2.putText(img, feedback, (text_x, img.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# --- CORE LOGIC ---
if 'live_stats' not in st.session_state:
    st.session_state.live_stats = {'squat_count': 0, 'bicep_curl_count': 0, 'state': 'up'}

st.title("🏋️ Cureocity Motion Engine")
st.markdown("**Clinical-grade biomechanical analysis and rep counting**")

exercise = st.sidebar.selectbox(
    "Select Workout:",
    ["Select an exercise", "Squats", "Bicep Curls"],
    index=0
)

if exercise == "Select an exercise":
    st.info("Select an exercise in the sidebar to begin analysis.")
    st.stop()

# Model Setup
model_path = "pose_landmarker.task"
if not os.path.exists(model_path):
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(url, model_path)

options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    output_segmentation_masks=True)
pose_landmarker = vision.PoseLandmarker.create_from_options(options)

RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

class VideoProcessor:
    def __init__(self, pose_landmarker):
        self.pose_landmarker = pose_landmarker
        self.squat_count = 0
        self.state = "up"
        self.down_counter = 0
        self.up_counter = 0
        self.min_down_frames = 10
        self.min_up_frames = 5

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        results = pose_landmarker.detect(mp_image)

        feedback_message = ""
        angles = {"Knee": 0, "Back": 0}

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            
            # Draw Connections with better visibility
            for landmark in lm:
                px, py = int(landmark.x * img.shape[1]), int(landmark.y * img.shape[0])
                cv2.circle(img, (px, py), 4, (255, 255, 0), -1)

            # Squat Logic
            l_hip, l_knee, l_ankle = [lm[23].x, lm[23].y], [lm[25].x, lm[25].y], [lm[27].x, lm[27].y]
            knee_angle = calculate_angle(l_hip, l_knee, l_ankle)
            
            l_shldr = [lm[11].x, lm[11].y]
            back_angle = calculate_angle(l_shldr, l_hip, l_knee)
            angles = {"Knee": knee_angle, "Back": back_angle}

            if knee_angle < 85:
                self.down_counter += 1
                if self.down_counter >= self.min_down_frames and self.state == "up":
                    self.state = "down"
            elif knee_angle > 160:
                if self.state == "down":
                    self.squat_count += 1
                    self.state = "up"
                self.down_counter = 0

            if back_angle < 150: feedback_message = "KEEP BACK STRAIGHT"

        # --- TASK: HUD INTEGRATION ---
        draw_ui_hud(img, self.squat_count, self.state, feedback_message, angles)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    processor_factory = lambda: VideoProcessor(pose_landmarker) if exercise == "Squats" else BicepCurlVideoProcessor(pose_landmarker)
    webrtc_streamer(
        key="workout-ai",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=processor_factory,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col2:
    st.markdown('<div class="metric-card"><h3>📊 Real-Time Biometrics</h3></div>', unsafe_allow_html=True)
    state_placeholder = st.empty()
    st.info("Tips: Ensure your full body is visible and stand in a well-lit area.")

# Instructions (Expanded)
with st.expander("📋 Cureocity Product Vision & Usage", expanded=False):
    st.markdown("""
    **Vision:** Building an in-house engine for IP ownership and clinical data privacy. 
    **Sency Comparison:** Unlike generic SDKs, Cureocity focuses on distance-invariant kinematics for rehabilitation.
    """)

st.markdown("---")
st.markdown("Built for Cureocity | Powered by MediaPipe & Streamlit")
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
from exercise_engine import ExerciseEngine

# --- TASK: ONE-SCREEN UI & CLARITY ---
st.set_page_config(page_title="Cureocity Motion AI v3", layout="wide")

# Custom CSS to fix layout, prevent scrolling, and add professional theme
st.markdown("""
<style>
    .stApp { background-color: #0b0e14; color: #ffffff; overflow: hidden; }
    [data-testid="stSidebar"] { background-color: #10141d; border-right: 2px solid #3b82f6; }
    .metric-container { 
        background: #161b22; 
        padding: 20px; 
        border-radius: 12px; 
        border: 1px solid #30363d;
        margin-top: 10px;
    }
    h1 { color: #3b82f6; font-family: 'Helvetica Neue', sans-serif; }
</style>
""", unsafe_allow_html=True)

# --- TASK: SKELETON SMOOTHING ENGINE ---
class VideoProcessor:
    def __init__(self, pose_landmarker, engine, exercise_type):
        self.pose_landmarker = pose_landmarker
        self.engine = engine
        self.exercise_type = exercise_type
        self.prev_pts = None
        self.alpha = 0.1  # EMA Smoothing Factor: High = reactive, Low = super stable

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        results = self.pose_landmarker.detect(mp_image)

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]

            # --- ANTI-SHIVER (Exponential Moving Average) ---
            curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
            if self.prev_pts is None:
                self.prev_pts = curr_pts
            else:
                self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts

            pts = self.prev_pts.astype(int)

            # Draw Clinical Skeleton (Cyan Joints / White Connections)
            for p in pts:
                cv2.circle(img, (p[0], p[1]), 5, (255, 255, 0), -1)

            # Major Kinematic Connections
            conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
            for s, e in conn:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 3)

            # --- ACCURATE COUNTING ENGINE ---
            # Set exercise type for this frame
            self.engine.current_exercise = self.exercise_type
            state, feedback, _ = self.engine.process(lm)

            # Extract relevant count and state based on current selection
            if self.exercise_type == "Squats":
                count = state.get('squat_count', 0)
                display_text = f"COUNT: {count}"
            elif self.exercise_type == "Bicep Curls":
                count = state.get('bicep_curl_count', 0)
                display_text = f"COUNT: {count}"
            else:  # Push-ups
                count = state.get('pushup_count', 0)
                pushup_state = state.get('state', 'up')
                display_text = f"Push-ups: {count}"

            # MODERN HUD
            cv2.rectangle(img, (10, 10), (260, 110), (59, 130, 246), -1)
            cv2.putText(img, display_text, (25, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255,255,255), 2)
            if self.exercise_type == "Push-ups":
                cv2.putText(img, f"State: {pushup_state}", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            if feedback:
                # Warning Banner
                cv2.rectangle(img, (0, h-60), (w, h), (0, 0, 150), -1)
                cv2.putText(img, feedback, (w//4, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- INITIALIZATION ---
# Load MediaPipe Pose Landmarker
model_path = "pose_landmarker.task"
if not os.path.exists(model_path):
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(url, model_path)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        output_segmentation_masks=False
    )
)

# Global engine instance for video processor
global_engine = ExerciseEngine()

# --- APP INTERFACE ---
st.title("🏋️ Cureocity Motion Engine")

# Sidebar Configuration
st.sidebar.header("Settings")
ex_choice = st.sidebar.selectbox("Select Exercise", ["Squats", "Bicep Curls", "Push-ups"], key="ex_type")

# Initialize Engine
if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine()
st.session_state.engine.current_exercise = ex_choice

# Create engine reference for video processor
engine = st.session_state.engine

# Layout Columns
col1, col2 = st.columns([3, 1])

with col1:
    # WebRTC Streamer with Fixed Height to Prevent Scrolling
    webrtc_streamer(
        key="engine-v3",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: VideoProcessor(pose_landmarker, global_engine, ex_choice),
        media_stream_constraints={"video": {"height": 480}, "audio": False},
        async_processing=True,
    )

with col2:
    st.markdown("""
    <div class="metric-container">
        <h3>Live Biometrics</h3>
        <p><b>Exercise:</b> """ + ex_choice + """</p>
        <p>Ensure your full body is visible in the frame for clinical accuracy.</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🔄 Reset Rep Counter"):
        st.session_state.engine = ExerciseEngine()
        st.rerun()

st.markdown("---")
st.caption("Built for Cureocity | Clinical Motion Analysis v2.0")
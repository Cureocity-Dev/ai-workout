import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av
import os
import urllib.request
import time
from exercise_engine import ExerciseEngine

# --- 1. INITIALIZE SESSION STATE (MUST BE FIRST) ---
if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine()

# Create a stable local reference for the background thread
current_engine = st.session_state.engine

# --- 2. UI CONFIGURATION ---
st.set_page_config(page_title="Cureocity Motion Engine v4.0", layout="wide")
st.markdown("""
<style>
    .stApp { background-color: #0b0e14; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #10141d; border-right: 1px solid #3b82f6; }
    h1 { color: #3b82f6; font-family: 'Helvetica Neue', sans-serif; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# --- 3. VIDEO PROCESSOR WITH CLEAN UI ---
class VideoProcessor:
    def __init__(self, pose_landmarker, engine, exercise_type):
        self.pose_landmarker = pose_landmarker
        self.engine = engine
        self.exercise_type = exercise_type
        self.prev_pts = None
        self.alpha = 0.15 
        self.display_feedback = ""
        self.feedback_expiry = 0

    def draw_ui_text(self, img, text, pos, font_scale, color, thickness):
        # Draw shadow (black) for high contrast
        cv2.putText(img, text, (pos[0]+2, pos[1]+2), cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), thickness+1, cv2.LINE_AA)
        # Draw main text
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness, cv2.LINE_AA)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]

        # Deep copy to prevent buffer corruption (Green Screen fix)
        ai_img = np.copy(img)
        ai_img = cv2.cvtColor(ai_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_img)
        results = self.pose_landmarker.detect(mp_image)

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            
            # --- EMA STABILIZATION ---
            curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
            if self.prev_pts is None: self.prev_pts = curr_pts
            else: self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
            pts = self.prev_pts.astype(int)

            # Minimalist Skeleton
            conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
            for s, e in conn:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)
            for p in pts[11:29]:
                cv2.circle(img, (p[0], p[1]), 3, (255, 255, 0), -1)

            # --- ENGINE PROCESSING ---
            self.engine.current_exercise = self.exercise_type
            state, feedback, _ = self.engine.process(lm)
            
            # Get Current Count or Time
            ex = self.exercise_type
            if ex == "Plank":
                display_value = f"TIME: {state.get('plank_timer', 0.0):.1f}s"
            else:
                count = state.get('squat_count', 0) if ex == "Squats" else \
                        state.get('bicep_curl_count', 0) if ex == "Bicep Curls" else \
                        state.get('pushup_count', 0)
                display_value = f"REPS: {count}"

            # Feedback Timer Logic (Steady UI)
            if feedback:
                self.display_feedback = feedback
                self.feedback_expiry = time.time() + 1.5

            # --- RENDER HUD ---
            # REPS or TIME (Top Left)
            self.draw_ui_text(img, display_value, (30, 50), 0.9, (59, 130, 246), 2)

            # FEEDBACK (Bottom Center)
            if time.time() < self.feedback_expiry:
                # Color code: Green for "GOOD/COMPLETE", Orange for Errors
                f_color = (0, 255, 0) if any(x in self.display_feedback for x in ["GOOD", "COMPLETE"]) else (0, 165, 255)
                t_size = cv2.getTextSize(self.display_feedback, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
                self.draw_ui_text(img, self.display_feedback, ((w - t_size[0]) // 2, h - 35), 0.7, f_color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 4. INITIALIZATION & MODEL LOAD ---
model_path = "pose_landmarker.task"
if not os.path.exists(model_path):
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(url, model_path)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=model_path))
)

# --- 5. MAIN UI LAYOUT ---
st.title("🏋️ Cureocity Motion Engine")
ex_choice = st.sidebar.selectbox("Select Exercise", ["Squats", "Bicep Curls", "Push-ups", "Plank"])
current_engine.current_exercise = ex_choice

col1, col2 = st.columns([3, 1])

with col1:
    webrtc_streamer(
        key="motion-engine-v4",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: VideoProcessor(pose_landmarker, current_engine, ex_choice),
        media_stream_constraints={"video": {"height": 480}, "audio": False},
        async_processing=True,
    )

with col2:
    st.info(f"Targeting: {ex_choice}")
    if st.button("🔄 Reset Counter"):
        st.session_state.eng
        ine = ExerciseEngine()
        st.rerun()

st.caption("Cureocity | Clinical Motion Analysis v4.0")
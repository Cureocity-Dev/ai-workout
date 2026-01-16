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

EXERCISES = {
    "Squats": "assets/demos/squat.mp4",
    "Bicep Curls": "assets/demos/bicep_curl.mp4",
    "Push-ups": "assets/demos/pushup.mp4",
    "Plank": "assets/demos/plank.mp4"
}

# --- 1. INITIALIZE SESSION STATE (MUST BE FIRST) ---
if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine()

# Create a stable local reference for the background thread
current_engine = st.session_state.engine

# --- 2. UI CONFIGURATION ---
st.set_page_config(page_title="Cureocity AI Trainer", layout="wide", page_icon="🏋️")
st.markdown("""
<style>
body {
    background-color: #0f172a;
    font-family: 'Inter', sans-serif;
}
.stApp {
    background-color: #0f172a;
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 2px solid #22c55e;
}
h1, h2, h3 {
    color: #e5e7eb;
    font-weight: bold;
}
h1 {
    font-size: 2.5rem;
}
h2, h3 {
    font-size: 1.5rem;
}
.stButton>button {
    background-color: #22c55e;
    color: white;
    border-radius: 12px;
    padding: 0.75rem 1.5rem;
    border: none;
    font-weight: 500;
    transition: all 0.3s ease;
    box-shadow: 0 4px 6px rgba(34, 197, 94, 0.2);
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(34, 197, 94, 0.3);
}
.stMetric {
    background-color: #111827;
    border-radius: 12px;
    padding: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    border: 1px solid #374151;
}
.stMetric > div > div:first-child {
    color: #9ca3af;
    font-size: 0.875rem;
    font-weight: 500;
}
.stMetric > div > div:last-child {
    color: #e5e7eb;
    font-size: 1.5rem;
    font-weight: 700;
}
.stVideo {
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    border: 2px solid #374151;
}
.panel {
    background-color: #111827;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}
.demo-card {
    background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.4);
    border: 1px solid #374151;
    transition: all 0.3s ease;
}
.demo-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 20px 40px rgba(0,0,0,0.5);
}
.demo-title {
    font-size: 16px;
    font-weight: 700;
    color: #f3f4f6;
    margin-bottom: 10px;
    text-align: center;
}
.demo-description {
    font-size: 12px;
    color: #9ca3af;
    margin-bottom: 10px;
    text-align: center;
}
/* Control the actual video size */
.demo-card video {
    width: 100% !important;
    max-height: 200px !important;
    object-fit: contain !important;
    border-radius: 12px;
}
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
# Initialize selected exercise
if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

# Header
st.markdown('<div class="panel"><h1 style="text-align: center; font-size: 2.5rem;">Cureocity AI Fitness Trainer</h1><p style="text-align: center; font-size: 1.2rem; color: #9ca3af;">Your personal AI-powered fitness companion</p></div>', unsafe_allow_html=True)

# Exercise Selector
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("Squat"):
        st.session_state.selected_exercise = "Squats"
        st.rerun()
with col2:
    if st.button("Bicep Curl"):
        st.session_state.selected_exercise = "Bicep Curls"
        st.rerun()
with col3:
    if st.button("Push-up"):
        st.session_state.selected_exercise = "Push-ups"
        st.rerun()
with col4:
    if st.button("Plank"):
        st.session_state.selected_exercise = "Plank"
        st.rerun()

selected_exercise = st.session_state.selected_exercise
current_engine.current_exercise = selected_exercise

# Main Workout Panel
left, right = st.columns([3,1])
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    webrtc_ctx = webrtc_streamer(
        key="motion-engine-v4",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: VideoProcessor(pose_landmarker, current_engine, selected_exercise),
        media_stream_constraints={"video": {"height": 480}, "audio": False},
        async_processing=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)
with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.metric("Current Exercise", selected_exercise)
    if selected_exercise == "Plank":
        timer = current_engine.state_data.get('plank_timer', 0.0)
        st.metric("Timer", f"{timer:.1f}s")
    else:
        if selected_exercise == "Squats":
            reps = current_engine.state_data.get('squat_count', 0)
        elif selected_exercise == "Bicep Curls":
            reps = current_engine.state_data.get('bicep_curl_count', 0)
        elif selected_exercise == "Push-ups":
            reps = current_engine.state_data.get('pushup_count', 0)
        st.metric("Reps", reps)
    st.metric("Feedback", "Good form!")  # Placeholder for feedback
    if st.button("🔄 Reset"):
        st.session_state.engine = ExerciseEngine()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Instruction Panel
_, demo_col, _ = st.columns([1, 2, 1])
with demo_col:
    st.markdown(f"""
    <div class="demo-card">
        <div class="demo-title">AI Exercise Guide - {selected_exercise}</div>
        <div class="demo-description">Watch the proper form for {selected_exercise.lower()} to maximize your workout effectiveness.</div>
    """, unsafe_allow_html=True)

    st.video(EXERCISES[selected_exercise])

    st.markdown("</div>", unsafe_allow_html=True)

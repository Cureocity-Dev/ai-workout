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
import threading

# Custom Project Modules
from exercise_engine import ExerciseEngine
from user_awareness import is_user_fully_visible
from phase3_logger import WorkoutLogger

# --- 1. INITIALIZE SESSION STATE (Fixes AttributeError) ---
st.set_page_config(page_title="Cureocity AI Trainer", layout="wide", page_icon="🏋️")

if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"
if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine(logger=WorkoutLogger())

# Define local variable for the background thread to use safely
active_ex = st.session_state.selected_exercise
current_engine = st.session_state.engine

# Shared state for communication between video thread and UI thread
lock = threading.Lock()
shared_state = {"reps": 0, "timer": 0.0, "feedback": "Ready", "quality": 100}

# --- 2. MODEL LOADING ---
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH):
    pose_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(pose_url, MODEL_PATH)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO
    )
)

# --- 3. VIDEO PROCESSOR ---
class VideoProcessor:
    def __init__(self, pose_landmarker, engine, ex_type, lock, shared):
        self.pose_landmarker = pose_landmarker
        self.engine = engine
        self.ex_type = ex_type
        self.lock = lock
        self.shared = shared
        self.alpha = 0.08 # EMA smoothing for landmark stability
        self.prev_pts = None
        self.prev_reps = 0  # Track previous reps to detect changes

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # Important: use detect_for_video for stabilized tracking
        results = self.pose_landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            
            # Draw Stabilized Skeleton
            curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
            if self.prev_pts is None: self.prev_pts = curr_pts
            else: self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
            pts = self.prev_pts.astype(int)
            
            conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
            for s, e in conn:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)

            # Logic Processing
            self.engine.current_exercise = self.ex_type
            state, feedback, _, quality = self.engine.process(lm)

            with self.lock:
                if self.ex_type == "Plank":
                    self.shared["timer"] = state.get('plank_timer', 0.0)
                else:
                    current_reps = state.get('squat_count', 0) if self.ex_type == "Squats" else \
                                   state.get('bicep_curl_count', 0) if self.ex_type == "Bicep Curls" else \
                                   state.get('pushup_count', 0)
                    if current_reps != self.prev_reps:
                        self.shared["reps"] = current_reps
                        self.prev_reps = current_reps
                self.shared["feedback"] = feedback
                self.shared["quality"] = quality

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 4. UI LAYOUT ---
st.title("Cureocity AI Trainer")
cols = st.columns(4)
for i, ex in enumerate(["Squats", "Bicep Curls", "Push-ups", "Plank"]):
    if cols[i].button(ex):
        st.session_state.selected_exercise = ex
        st.rerun()

left, right = st.columns([3, 1])
with left:
    webrtc_ctx = webrtc_streamer(
        key=f"ai-coach-{active_ex}",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: VideoProcessor(pose_landmarker, current_engine, active_ex, lock, shared_state),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with right:
    st.subheader(f"Session: {active_ex}")
    rep_met = st.empty()
    qual_met = st.empty()
    feed_txt = st.empty()
    st.markdown("---")
    st.subheader("Form Guide")
    EXERCISES = {"Squats": "assets/demos/squat.mp4", "Bicep Curls": "assets/demos/bicep_curl.mp4", "Push-ups": "assets/demos/pushup.mp4", "Plank": "assets/demos/plank.mp4"}
    st.video(EXERCISES[active_ex])

# Live Metric Update Loop (Non-blocking)
if webrtc_ctx.state.playing:
    while True:
        with lock:
            r, t, f, q = shared_state["reps"], shared_state["timer"], shared_state["feedback"], shared_state["quality"]
        
        rep_met.metric("Reps" if active_ex != "Plank" else "Timer", r if active_ex != "Plank" else f"{t:.1f}s")
        qual_met.metric("Form Quality", f"{q:.0f}%")
        feed_txt.info(f"Coach: {f}")
        time.sleep(0.1)
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
# Explicit imports to prevent Namespace/Import Errors on Windows
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av, os, time, threading, urllib.request

# --- 1. Custom Module Imports ---
from exercise_engine import ExerciseEngine
from privacy_module import PrivacyEngine
from ml_dataset_builder import MLDatasetBuilder

# Global variables for engine to work without session state
global engine, engine_ready
engine = None
engine_ready = False

# --- 2. FORCED INITIALIZATION (The "Ready Guard") ---
# This block prevents the AttributeError by ensuring 'engine' exists before the UI loads.
if 'engine' not in st.session_state:
    try:
        # Initialize the ML logger and the Exercise Engine once per session
        ml_logger = MLDatasetBuilder("cureocity_ml_dataset.csv")
        engine = ExerciseEngine(logger=ml_logger)
        st.session_state.engine = engine
        engine_ready = True
        st.session_state['engine_ready'] = True
    except Exception as e:
        st.error(f"Critical Error: Could not initialize engine. {e}")
        st.stop()
else:
    engine = st.session_state.engine
    engine_ready = st.session_state.get('engine_ready', False)

if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

# --- 3. Page Configuration ---
st.set_page_config(page_title="Cureocity AI Trainer Pro", layout="wide", page_icon="🏋️")

# --- 4. Global Setup & Model Download ---
lock = threading.Lock()
shared_state = {"reps": 0, "timer": 0.0, "feedback": "Ready", "quality": 100}

# Local Video Database (Ensure these .mp4 files are in your project folder)
DEMO_VIDEOS = {
    "Squats": "squat.mp4",
    "Bicep Curls": "bicep_curl.mp4",
    "Push-ups": "pushup.mp4",
    "Plank": "plank.mp4"
}

# Pose Landmarker Setup
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task", 
        MODEL_PATH
    )

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO
    )
)

# --- 5. Video Processing Class ---
class VideoProcessor:
    def __init__(self, landmarker, engine, ex_type, lock, shared):
        self.landmarker = landmarker
        self.engine = engine
        self.ex_type = ex_type
        self.lock = lock
        self.shared = shared
        self.privacy_engine = PrivacyEngine()

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        
        # Privacy Background Removal
        clean_ai_img = self.privacy_engine.get_isolated_user(img)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(clean_ai_img, cv2.COLOR_BGR2RGB))
        results = self.landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            
            # AI Engine Logic
            self.engine.current_exercise = self.ex_type
            state, feedback, angle, quality = self.engine.process(lm)
            
            # Map the correct count for the UI and ML Logger
            count = state.get('squat_count', 0) if self.ex_type == "Squats" else \
                    state.get('bicep_curl_count', 0) if self.ex_type == "Bicep Curls" else \
                    state.get('pushup_count', 0) if self.ex_type == "Push-ups" else 0
            
            # ML Data Collection Trigger
            # Runs only when a rep is completed (quality > 0 is our signal from modules)
            if "COMPLETE" in feedback and quality > 0:
                rep_duration = state.get('last_rep_duration', 1.0)
                self.engine.logger.log_ml_rep(
                    lm, self.ex_type, count, rep_duration,
                    state.get('min_depth', angle), 180.0,
                    quality, 0.98, True
                )
            
            # Update UI Shared State
            with self.lock:
                self.shared["timer"] = state.get('plank_timer', 0.0) if self.ex_type == "Plank" else 0
                self.shared["reps"] = count if self.ex_type != "Plank" else 0
                self.shared["feedback"], self.shared["quality"] = feedback, quality

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 6. User Interface ---
st.title("🏋️ AI Fitness Pro: Phase 4")
st.markdown("---")

# Exercise Selection
cols = st.columns(4)
for i, ex in enumerate(DEMO_VIDEOS.keys()):
    if cols[i].button(ex, use_container_width=True):
        st.session_state.selected_exercise = ex
        st.rerun()

left, right = st.columns([3, 1])
active_ex = st.session_state.selected_exercise

with left:
    # Safety Check: only load WebRTC if the engine is ready in state
    if st.session_state.get('engine_ready'):
        webrtc_ctx = webrtc_streamer(
            key=f"coach-{active_ex}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: VideoProcessor(
                pose_landmarker, engine, active_ex, lock, shared_state
            ),
            async_processing=True
        )
    else:
        st.info("🔄 Initializing AI Engine... Please wait.")

with right:
    st.subheader(f"Demo: {active_ex}")
    # Display your local demo video
    v_file = DEMO_VIDEOS.get(active_ex)
    if os.path.exists(v_file):
        st.video(v_file)
    else:
        st.error(f"Missing: {v_file}")
    
    st.markdown("---")
    rep_met = st.metric("Timer" if active_ex == "Plank" else "Reps", "0")
    qual_met = st.metric("Form Quality", "100%")
    feed_txt = st.empty()

# 7. UI Update Loop
if webrtc_ctx and webrtc_ctx.state.playing:
    while True:
        with lock:
            r, t, f, q = shared_state["reps"], shared_state["timer"], shared_state["feedback"], shared_state["quality"]
        
        rep_met.metric("Timer" if active_ex == "Plank" else "Reps", f"{t:.1f}s" if active_ex == "Plank" else r)
        qual_met.metric("Form Quality", f"{q:.0f}%")
        feed_txt.markdown(f"**Coach:** {f}")
        time.sleep(0.1)
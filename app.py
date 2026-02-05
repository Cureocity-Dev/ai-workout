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
from user_awareness import user_in_frame, is_user_fully_visible
from phase3_logger import WorkoutLogger

# --- 1. INITIALIZE SESSION STATE (MUST BE AT THE TOP) ---
# This ensures variables are available to background threads immediately
if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine()

if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

current_engine = st.session_state.engine
selected_ex_type = st.session_state.selected_exercise

# Initialize Global Logger
logger = WorkoutLogger()

# --- SHARED STATE FOR THREAD-SAFE UI UPDATES ---
lock = threading.Lock()
shared_state = {
    "reps": 0,
    "timer": 0.0,
    "feedback": "Start your exercise!",
    "quality_score": 100
}

EXERCISES = {
    "Squats": "assets/demos/squat.mp4",
    "Bicep Curls": "assets/demos/bicep_curl.mp4",
    "Push-ups": "assets/demos/pushup.mp4",
    "Plank": "assets/demos/plank.mp4"
}

# --- 2. UI CONFIGURATION ---
st.set_page_config(page_title="Cureocity AI Trainer", layout="wide", page_icon="🏋️")
st.markdown("""
<style>
    body { background-color: #0f172a; font-family: 'Inter', sans-serif; }
    .stApp { background-color: #0f172a; color: #e5e7eb; }
    .stButton>button { 
        background-color: #22c55e; color: white; border-radius: 12px; 
        font-weight: 500; width: 100%; transition: all 0.3s ease;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(34, 197, 94, 0.3); }
    .panel { 
        background-color: #111827; border-radius: 12px; padding: 1.5rem; 
        margin-bottom: 1rem; border: 1px solid #374151; 
    }
    .demo-card { 
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%); 
        border-radius: 16px; padding: 20px; border: 1px solid #374151; 
    }
</style>
""", unsafe_allow_html=True)

# --- 3. VIDEO PROCESSOR ---
class VideoProcessor:
    def __init__(self, pose_landmarker, engine, exercise_type, lock, shared_state):
        self.pose_landmarker = pose_landmarker
        self.engine = engine
        self.exercise_type = exercise_type
        self.lock = lock
        self.shared_state = shared_state
        self.prev_pts = None
        self.alpha = 0.1  # Smoothing for Requirement 2.A.Stability
        self.display_feedback = ""
        self.feedback_expiry = 0
        self.rep_start_time = None
        self.last_rep_count = 0

    def stabilize_lighting(self, img):
        """Pre-processes frame to maintain skeleton stability in dim light."""
        img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    def draw_ui_text(self, img, text, pos, font_scale, color, thickness):
        cv2.putText(img, text, (pos[0]+2, pos[1]+2), cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), thickness+1, cv2.LINE_AA)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness, cv2.LINE_AA)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]

        # Requirement 2.A: Stability/Dim lighting check
        processed_img = self.stabilize_lighting(img)
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB))
        results = self.pose_landmarker.detect(mp_image)

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]

            # Success Criteria: User Detection / Full body visible check [cite: 24]
            if not is_user_fully_visible(lm):
                self.draw_ui_text(img, "Step back. Full body not visible.", (30, 60), 0.7, (0, 165, 255), 2)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

            # Normalizing skeleton for Perspective Independence [cite: 8, 9, 10]
            curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
            if self.prev_pts is None: self.prev_pts = curr_pts
            else: self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
            pts = self.prev_pts.astype(int)

            # Draw "Digital Skeleton" (Requirement 5.No Lag) [cite: 38]
            conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
            for s, e in conn:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)

            # Processing via Exercise Engine [cite: 3, 11]
            self.engine.current_exercise = self.exercise_type
            state, feedback, _, quality_score = self.engine.process(lm)

            with self.lock:
                # Requirement 2.B: Repetition Logic [cite: 14]
                if feedback and any(x in feedback for x in ["Down", "Lowering", "Start"]):
                    if self.rep_start_time is None: self.rep_start_time = time.time()

                if self.exercise_type == "Plank":
                    self.shared_state["timer"] = state.get('plank_timer', 0.0)
                else:
                    self.shared_state["reps"] = state.get('squat_count', 0) if self.exercise_type == "Squats" else \
                                                state.get('bicep_curl_count', 0) if self.exercise_type == "Bicep Curls" else \
                                                state.get('pushup_count', 0)
                
                if feedback: self.shared_state["feedback"] = feedback

                # Requirement 4: Logging Rep Completion Metrics [cite: 31, 35]
                current_reps = self.shared_state["reps"]
                if current_reps > self.last_rep_count:
                    rep_duration = time.time() - (self.rep_start_time or time.time())
                    logger.log_rep(
                        exercise=self.exercise_type,
                        rep_number=current_reps,
                        rep_duration=rep_duration,
                        min_angle=state.get("min_angle", 0),
                        max_angle=state.get("max_angle", 0),
                        quality_score=quality_score,
                        authenticity_flag=True # Prototype flag
                    )
                    self.last_rep_count = current_reps
                    self.rep_start_time = None
                    self.shared_state["quality_score"] = quality_score

            # Live HUD [cite: 32]
            disp_val = f"TIME: {self.shared_state['timer']:.1f}s" if self.exercise_type == "Plank" else f"REPS: {self.shared_state['reps']}"
            self.draw_ui_text(img, disp_val, (30, 50), 0.9, (59, 130, 246), 2)
            
            if feedback:
                self.display_feedback = feedback
                self.feedback_expiry = time.time() + 1.5
            
            if time.time() < self.feedback_expiry:
                self.draw_ui_text(img, self.display_feedback, (30, h-35), 0.7, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 4. INITIALIZATION ---
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH):
    pose_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(pose_url, MODEL_PATH)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL_PATH))
)

# --- 5. MAIN UI LAYOUT ---
st.markdown('<div class="panel"><h1 style="text-align: center;">Cureocity AI Trainer</h1></div>', unsafe_allow_html=True)

# Exercise selection logic
cols = st.columns(4)
for i, ex in enumerate(EXERCISES.keys()):
    if cols[i].button(ex):
        st.session_state.selected_exercise = ex
        st.rerun()

left, right = st.columns([3, 1])
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    webrtc_ctx = webrtc_streamer(
        key="motion-engine-v4",
        mode=WebRtcMode.SENDRECV,
        # IMPORTANT: Pass local variables, not session_state directly inside lambda
        video_processor_factory=lambda: VideoProcessor(
            pose_landmarker, 
            current_engine, 
            selected_ex_type, 
            lock, 
            shared_state
        ),
        media_stream_constraints={"video": {"height": 480}, "audio": False},
        async_processing=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.metric("Exercise", st.session_state.selected_exercise)
    rep_placeholder = st.empty()
    feedback_placeholder = st.empty()
    quality_placeholder = st.empty()
    st.markdown('</div>', unsafe_allow_html=True)

if webrtc_ctx.state.playing:
    while True:
        with lock:
            r, t, f, q = shared_state["reps"], shared_state["timer"], shared_state["feedback"], shared_state["quality_score"]
        
        if st.session_state.selected_exercise == "Plank":
            rep_placeholder.metric("Timer", f"{t:.1f}s")
        else:
            rep_placeholder.metric("Reps", r)
            quality_placeholder.metric("Quality", f"{q:.0f}%")
        
        feedback_placeholder.info(f"Coach: {f}")
        time.sleep(0.1)

# --- 6. INSTRUCTION PANEL AND DEMO VIDEO [cite: 18] ---
_, demo_col, _ = st.columns([1, 2, 1])
with demo_col:
    st.markdown(f"""
    <div class="demo-card">
        <h3 style="text-align:center;">AI Guide: {st.session_state.selected_exercise}</h3>
        <p style="text-align:center; color:#9ca3af;">Match your form to this reference video.</p>
    """, unsafe_allow_html=True)
    st.video(EXERCISES[st.session_state.selected_exercise])
    st.markdown("</div>", unsafe_allow_html=True)
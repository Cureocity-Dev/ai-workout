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

# Initialize Logger
logger = WorkoutLogger()

# --- SHARED STATE FOR UI UPDATES ---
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

# --- 1. INITIALIZE SESSION STATE ---
if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine()

current_engine = st.session_state.engine

# --- 2. UI CONFIGURATION ---
st.set_page_config(page_title="Cureocity AI Trainer", layout="wide", page_icon="🏋️")
st.markdown("""
<style>
    body { background-color: #0f172a; font-family: 'Inter', sans-serif; }
    .stApp { background-color: #0f172a; color: #e5e7eb; }
    h1, h2, h3 { color: #e5e7eb; font-weight: bold; }
    .stButton>button { background-color: #22c55e; color: white; border-radius: 12px; font-weight: 500; }
    .panel { background-color: #111827; border-radius: 12px; padding: 1rem; margin-bottom: 1rem; border: 1px solid #374151; }
    .demo-card { background: linear-gradient(135deg, #111827 0%, #1f2937 100%); border-radius: 16px; padding: 16px; border: 1px solid #374151; }
    .demo-card video { width: 100% !important; max-height: 200px !important; object-fit: contain !important; border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

# --- 3. VIDEO PROCESSOR WITH DUAL-STREAM & STABILIZATION ---
class VideoProcessor:
    def __init__(self, pose_landmarker, segmenter, engine, exercise_type, lock, shared_state):
        self.pose_landmarker = pose_landmarker
        self.segmenter = segmenter  # Added for hidden background segmentation
        self.engine = engine
        self.exercise_type = exercise_type
        self.lock = lock
        self.shared_state = shared_state
        self.prev_pts = None
        self.alpha = 0.08  # EMA smoothing factor
        self.display_feedback = ""
        self.feedback_expiry = 0
        self.locked_person_id = None
        self.hip_history = {}
        self.max_history = 10
        self.rep_start_time = None
        self.last_rep_count = 0
        self.last_rep_quality = 100

    def stabilize_lighting(self, img):
        """Applies Histogram Equalization to the Y channel for dim lighting stability."""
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

        # --- PRE-PROCESSING: LIGHTING STABILIZATION ---
        processed_img = self.stabilize_lighting(img)
        
        # --- HIDDEN BACKGROUND SEGMENTATION ---
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB))
        segmentation_result = self.segmenter.segment(mp_image)
        category_mask = segmentation_result.category_mask.numpy_view()
        
        # Create a segmented frame (Subject only) for AI detection
        # Logic: 0 is background, >0 is person
        mask = (category_mask > 0.1).astype(np.uint8) 
        segmented_frame = cv2.bitwise_and(processed_img, processed_img, mask=mask)
        
        # --- POSE DETECTION ON SEGMENTED FRAME ---
        ai_input = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(segmented_frame, cv2.COLOR_BGR2RGB))
        results = self.pose_landmarker.detect(ai_input)

        if results.pose_landmarks:
            # We pick the first detected pose for this simple logic
            lm = results.pose_landmarks[0]

            # User In-Frame Check (User Awareness Layer)
            if not is_user_fully_visible(lm):
                self.draw_ui_text(img, "Step back. Full body not visible.", (30, 60), 0.7, (0, 165, 255), 2)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

            # --- EMA STABILIZATION ---
            curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
            if self.prev_pts is None: self.prev_pts = curr_pts
            else: self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
            pts = self.prev_pts.astype(int)

            # Draw Skeleton on original image (Natural Feed)
            conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
            for s, e in conn:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)
            for p in pts[11:29]:
                cv2.circle(img, (p[0], p[1]), 3, (255, 255, 0), -1)

            # --- ENGINE PROCESSING ---
            self.engine.current_exercise = self.exercise_type
            state, feedback, _, quality_score = self.engine.process(lm)

            # Rep Start Time for Duration Tracking
            if feedback and any(x in feedback for x in ["Down", "Lowering", "Start"]):
                if self.rep_start_time is None: self.rep_start_time = time.time()

            # Update Shared State
            with self.lock:
                if self.exercise_type == "Plank":
                    self.shared_state["timer"] = state.get('plank_timer', 0.0)
                else:
                    self.shared_state["reps"] = state.get('squat_count', 0) if self.exercise_type == "Squats" else \
                                                state.get('bicep_curl_count', 0) if self.exercise_type == "Bicep Curls" else \
                                                state.get('pushup_count', 0)
                
                if feedback: self.shared_state["feedback"] = feedback
                
                # --- PHASE 3 LOGGING ON REP COMPLETION ---
                current_reps = self.shared_state["reps"]
                if current_reps > self.last_rep_count:
                    rep_duration = time.time() - (self.rep_start_time or time.time())
                    # Authenticity check: logic per requirements
                    auth_flag = not (rep_duration < 0.4 or rep_duration > 8.0)
                    
                    logger.log_rep(
                        exercise=self.exercise_type,
                        rep_number=current_reps,
                        rep_duration=rep_duration,
                        min_angle=state.get("min_angle", 0),
                        max_angle=state.get("max_angle", 0),
                        quality_score=quality_score,
                        in_frame_confidence=1.0,
                        authenticity_flag=auth_flag
                    )
                    self.last_rep_count = current_reps
                    self.rep_start_time = None
                    self.shared_state["quality_score"] = quality_score

            # Render HUD on img
            disp_val = f"TIME: {state.get('plank_timer', 0.0):.1f}s" if self.exercise_type == "Plank" else f"REPS: {self.shared_state['reps']}"
            self.draw_ui_text(img, disp_val, (30, 50), 0.9, (59, 130, 246), 2)
            
            if feedback:
                self.display_feedback = feedback
                self.feedback_expiry = time.time() + 1.5
            
            if time.time() < self.feedback_expiry:
                t_size = cv2.getTextSize(self.display_feedback, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
                self.draw_ui_text(img, self.display_feedback, ((w - t_size[0]) // 2, h - 35), 0.7, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- 4. INITIALIZATION & MODEL LOAD ---
# Tasks API Models
base_model_path = "pose_landmarker.task"
seg_model_path = "selfie_segmenter.landmark" # Ensure you have the segmenter model

# Logic to download models if they don't exist could be added here similar to your original code

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=base_model_path))
)
# Note: You need a selfie_segmenter.task or similar for the new Tasks API segmenter
segmenter = vision.ImageSegmenter.create_from_options(
    vision.ImageSegmenterOptions(base_options=python.BaseOptions(model_asset_path="selfie_segmenter.task"))
)

# --- 5. MAIN UI LAYOUT ---
if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

st.markdown('<div class="panel"><h1 style="text-align: center;">Cureocity AI Fitness Trainer</h1></div>', unsafe_allow_html=True)

def reset_state():
    st.session_state.engine = ExerciseEngine()
    with lock:
        shared_state.update({"reps": 0, "timer": 0.0, "feedback": "Start!", "quality_score": 100})

cols = st.columns(4)
exercise_list = ["Squats", "Bicep Curls", "Push-ups", "Plank"]
for i, ex in enumerate(exercise_list):
    if cols[i].button(ex):
        st.session_state.selected_exercise = ex
        reset_state()
        st.rerun()

selected_exercise = st.session_state.selected_exercise
left, right = st.columns([3, 1])

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    webrtc_ctx = webrtc_streamer(
        key="motion-engine-v5",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: VideoProcessor(pose_landmarker, segmenter, current_engine, selected_exercise, lock, shared_state),
        media_stream_constraints={"video": {"height": 480}, "audio": False},
        async_processing=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.metric("Exercise", selected_exercise)
    rep_placeholder = st.empty()
    feedback_placeholder = st.empty()
    quality_placeholder = st.empty()
    if st.button("🔄 Reset Session"): reset_state(); st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Live UI loop
if webrtc_ctx.state.playing:
    while True:
        with lock:
            r, t, f, q = shared_state["reps"], shared_state["timer"], shared_state["feedback"], shared_state["quality_score"]
        
        if selected_exercise == "Plank":
            rep_placeholder.metric("Timer", f"{t:.1f}s")
            quality_placeholder.metric("Form Score", f"{q}/100")
        else:
            rep_placeholder.metric("Reps", r)
            quality_placeholder.metric("Quality", f"{q:.0f}%")
        
        feedback_placeholder.info(f"Coach: {f}")
        time.sleep(0.1)

# Demo Video
_, demo_col, _ = st.columns([1, 2, 1])
with demo_col:
    st.markdown(f'<div class="demo-card"><div class="demo-title">Guide: {selected_exercise}</div>', unsafe_allow_html=True)
    st.video(EXERCISES[selected_exercise])
    st.markdown('</div>', unsafe_allow_html=True)
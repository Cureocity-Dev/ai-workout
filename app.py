import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python, vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av, os, time, threading, urllib.request

from exercise_engine import ExerciseEngine
from privacy_modules import PrivacyEngine
from phase3_logger import WorkoutLogger

st.set_page_config(page_title="Cureocity AI Trainer", layout="wide", page_icon="🏋️")

if 'engine' not in st.session_state:
    st.session_state.engine = ExerciseEngine(logger=WorkoutLogger())
if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

lock = threading.Lock()
shared_state = {"reps": 0, "timer": 0.0, "feedback": "Ready", "quality": 100}

# Pose Landmarker Model Setup
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task", MODEL_PATH)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL_PATH), running_mode=vision.RunningMode.VIDEO)
)

class VideoProcessor:
    def __init__(self, landmarker, engine, ex_type, lock, shared):
        self.landmarker, self.engine, self.ex_type, self.lock, self.shared = landmarker, engine, ex_type, lock, shared
        self.privacy_engine, self.alpha, self.prev_pts = PrivacyEngine(), 0.08, None

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        h, w = img.shape[:2]
        
        # Phantom Processing (Hidden Background Removal)
        clean_ai_img = self.privacy_engine.get_isolated_user(img)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(clean_ai_img, cv2.COLOR_BGR2RGB))
        results = self.landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            # EMA Stabilization
            curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
            self.prev_pts = curr_pts if self.prev_pts is None else (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
            pts = self.prev_pts.astype(int)
            
            # Draw Skeleton on original image
            for s, e in [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28)]:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)

            # Engine logic
            self.engine.current_exercise = self.ex_type
            state, feedback, _, quality = self.engine.process(lm)
            
            with self.lock:
                self.shared["timer"] = state.get('plank_timer', 0.0) if self.ex_type == "Plank" else 0
                self.shared["reps"] = state.get('squat_count', 0) if self.ex_type == "Squats" else \
                                     state.get('bicep_curl_count', 0) if self.ex_type == "Bicep Curls" else state.get('pushup_count', 0)
                self.shared["feedback"], self.shared["quality"] = feedback, quality

        return av.VideoFrame.from_ndarray(img, format="bgr24")

st.title("🏋️ AI Fitness Pro")
cols = st.columns(4)
for i, ex in enumerate(["Squats", "Bicep Curls", "Push-ups", "Plank"]):
    if cols[i].button(ex):
        st.session_state.selected_exercise = ex
        st.rerun()

left, right = st.columns([3, 1])
active_ex = st.session_state.selected_exercise
with left:
    webrtc_ctx = webrtc_streamer(key=f"coach-{active_ex}", mode=WebRtcMode.SENDRECV, video_processor_factory=lambda: VideoProcessor(pose_landmarker, st.session_state.engine, active_ex, lock, shared_state), async_processing=True)

with right:
    st.subheader(f"Session: {active_ex}")
    rep_met, qual_met, feed_txt = st.empty(), st.empty(), st.empty()

if webrtc_ctx.state.playing:
    while True:
        with lock: r, t, f, q = shared_state["reps"], shared_state["timer"], shared_state["feedback"], shared_state["quality"]
        rep_met.metric("Timer" if active_ex == "Plank" else "Reps", f"{t:.1f}s" if active_ex == "Plank" else r)
        qual_met.metric("Form Quality", f"{q:.0f}%")
        feed_txt.info(f"Coach: {f}")
        time.sleep(0.1)
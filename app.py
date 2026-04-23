import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import mediapipe as mp
import os
from streamlit_webrtc import webrtc_streamer, RTCConfiguration, WebRtcMode
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import av, time, threading, urllib.request
import math, base64

# ==========================================
# --- PRO UI DESIGN SYSTEM ---
# ==========================================
def draw_live_accuracy_meter(frame, score, x_center, y_center, radius):
    """Draws a professional semi-circle RPM gauge with a dark background plate."""
    thickness = 8
    
    # 1. Draw sleek dark background circle for the meter
    overlay = frame.copy()
    cv2.circle(overlay, (x_center, y_center), radius + 15, (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # 2. Draw colored arcs with Anti-Aliasing
    cv2.ellipse(frame, (x_center, y_center), (radius, radius), 0, 180, 270, (80, 80, 255), thickness, cv2.LINE_AA) 
    cv2.ellipse(frame, (x_center, y_center), (radius, radius), 0, 270, 324, (0, 215, 255), thickness, cv2.LINE_AA) 
    cv2.ellipse(frame, (x_center, y_center), (radius, radius), 0, 324, 360, (128, 255, 128), thickness, cv2.LINE_AA) 
    
    # 3. Draw Needle
    needle_angle_deg = 180 + (score / 100.0) * 180
    needle_angle_rad = math.radians(needle_angle_deg)
    tip_x = int(x_center + (radius - 5) * math.cos(needle_angle_rad))
    tip_y = int(y_center + (radius - 5) * math.sin(needle_angle_rad))
    
    cv2.line(frame, (x_center, y_center), (tip_x, tip_y), (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, (x_center, y_center), 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (x_center, y_center), 3, (50, 50, 50), -1, cv2.LINE_AA)
    
    # 4. Clean Percentage Text
    text = f"{int(score)}%"
    t_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
    cv2.putText(frame, text, (x_center - (t_size[0]//2), y_center + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    
    return frame

def draw_rounded_rect(img, pt1, pt2, color, thickness, r):
    x1, y1 = pt1
    x2, y2 = pt2
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)
    return img

def render_modern_hud(img, reps, feedback, feedback_expiry, errors, score):
    """Draws a premium semi-transparent overlay and crisp text with text-wrapping."""
    h, w = img.shape[:2]
    
    # --- 1. DARK OVERLAYS ---
    overlay = img.copy()
    
    # Top HUD bar (Thinner!)
    draw_rounded_rect(overlay, (10, 10), (w - 10, 65), (25, 25, 25), -1, 15)
    
    # Bottom Right Cue Box & Smart Text Wrapping
    wrapped_errors = []
    if errors:
        words = errors[0].split()
        line = ""
        for word in words:
            if len(line) + len(word) > 25: # Wrap after ~25 characters
                wrapped_errors.append(line)
                line = word + " "
            else:
                line += word + " "
        if line: wrapped_errors.append(line)
        
        # Calculate dynamic box height based on number of lines
        box_h = len(wrapped_errors) * 25 + 45
        draw_rounded_rect(overlay, (w - 320, h - box_h - 20), (w - 10, h - 20), (20, 20, 100), -1, 15) # Dark Red hue
        
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # --- 2. CRISP TEXT RENDERING (Top Bar) ---
    # Reps (Top Right)
    rep_text = f"REPS: {reps}"
    cv2.putText(img, rep_text, (w - 180, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(img, rep_text, (w - 180, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 255, 128), 2, cv2.LINE_AA)
    
    # Feedback (Top Center)
    if time.time() < feedback_expiry and feedback:
        f_color = (128, 255, 128) if any(x in feedback for x in ["Good", "Counted", "Hold"]) else (255, 255, 255)
        t_size = cv2.getTextSize(feedback, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = max(10, (w - t_size[0]) // 2)
        cv2.putText(img, feedback, (text_x+1, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20,20,20), 3, cv2.LINE_AA)
        cv2.putText(img, feedback, (text_x, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, f_color, 2, cv2.LINE_AA)
        
    # --- 3. BOTTOM RIGHT CUES (Smart Wrap) ---
    if wrapped_errors:
        start_y = h - box_h - 20
        cv2.putText(img, "COACH CUE:", (w - 300, start_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(img, "COACH CUE:", (w - 300, start_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 200, 255), 1, cv2.LINE_AA)
        
        y_offset = start_y + 55
        for line in wrapped_errors:
            cv2.putText(img, line.strip(), (w - 300, y_offset+1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20,20,20), 3, cv2.LINE_AA)
            cv2.putText(img, line.strip(), (w - 300, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            y_offset += 25
            
    # --- 4. GAUGE METER ---
    draw_live_accuracy_meter(img, score, w - 85, 130, 50)
    
    return img

st.set_page_config(page_title="Cureocity AI Trainer Pro", layout="wide", page_icon="ðŸ‹ï¸")

# --- CUSTOM CSS INJECTION ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&family=Manrope:wght@600;800&display=swap');

/* â”€â”€ Hide sidebar entirely â”€â”€ */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
section[data-testid="stSidebarNav"] {
    display: none !important;
}

/* â”€â”€ Expand main content to full width â”€â”€ */
.main .block-container {
    max-width: 1200px !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* â”€â”€ Reset backgrounds so video shows through â”€â”€ */
html, body {
    background: transparent !important;
}

/* Streamlit root layers must be transparent */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
.main {
    background: transparent !important;
}

/* â”€â”€ Full-screen looping video â”€â”€ */
.video-background {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    object-fit: cover;
    z-index: -2;
    opacity: 0.55;
    pointer-events: none;
}

/* â”€â”€ Dark gradient overlay on top of video â”€â”€ */
.video-overlay {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(
        160deg,
        rgba(84, 14, 18, 0.82) 0%,
        rgba(0, 0, 0, 0.88) 60%,
        rgba(0, 0, 0, 0.96) 100%
    );
    z-index: -1;
    pointer-events: none;
}

/* â”€â”€ Micro-mesh dot texture â”€â”€ */
.video-overlay::after {
    content: "";
    position: absolute;
    inset: 0;
    background-image: radial-gradient(circle at 1px 1px, rgba(255,255,255,0.3) 1px, transparent 0);
    background-size: 3px 3px;
    opacity: 0.05;
}

/* â”€â”€ Typography â”€â”€ */
html, body {
    background-color: #000 !important;
    font-family: 'Inter', sans-serif;
    color: #fff;
    scroll-behavior: smooth !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Manrope', sans-serif;
    letter-spacing: -0.75px;
    font-weight: 700;
    color: #FFFFFF;
}

/* â”€â”€ Sidebar Glassmorphism â”€â”€ */
[data-testid="stSidebar"] {
    background-color: rgba(10, 5, 5, 0.55) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: 4px 0 32px rgba(0, 0, 0, 0.6);
}

/* â”€â”€ Buttons â”€â”€ */
[data-testid="stButton"] button {
    background-color: rgba(255, 255, 255, 0.07) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: white !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}
[data-testid="stButton"] button:hover {
    background-color: rgba(255, 255, 255, 0.12) !important;
    box-shadow: 0 0 20px rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.3) !important;
}
[data-testid="stButton"] button[kind="primary"] {
    background-color: rgba(255, 255, 255, 0.92) !important;
    border: none !important;
    color: #111 !important;
    font-weight: 600 !important;
    font-size: 17px !important;
}
[data-testid="stButton"] button[kind="primary"]:hover {
    background-color: #fff !important;
    box-shadow: 0 0 24px rgba(255,255,255,0.25);
}

/* â”€â”€ Glass containers â”€â”€ */
[data-testid="metric-container"],
.glass-container {
    background-color: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
}

/* â”€â”€ Smooth scroll + reveal animations â”€â”€ */
html { scroll-behavior: smooth; }

@keyframes fadeUp {
    0%   { opacity: 0; transform: translateY(28px); filter: blur(6px); }
    100% { opacity: 1; transform: translateY(0);    filter: blur(0);   }
}

.stApp h1 { animation: fadeUp 0.9s cubic-bezier(0.16,1,0.3,1) 0.05s both; }
.stApp h2, .stApp h3 { animation: fadeUp 0.9s cubic-bezier(0.16,1,0.3,1) 0.12s both; }
.stApp p  { animation: fadeUp 0.9s cubic-bezier(0.16,1,0.3,1) 0.18s both; }
.glass-container { animation: fadeUp 0.9s cubic-bezier(0.16,1,0.3,1) 0.28s both; }
[data-testid="stSidebar"] { animation: fadeUp 0.8s cubic-bezier(0.16,1,0.3,1) both; }

/* â”€â”€ Cinematic Camera View â”€â”€ */
[data-testid="column"] .stImage img, 
[data-testid="column"] video {
    border-radius: 28px !important;
    border: 2px solid rgba(255,255,255,0.1) !important;
    box-shadow: 0 40px 100px rgba(0,0,0,0.8) !important;
    transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
}

.cam-overlay-container {
    position: relative;
    width: 100%;
}

.live-indicator {
    position: absolute;
    top: 20px;
    left: 20px;
    z-index: 1000;
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(220, 20, 20, 0.85);
    backdrop-filter: blur(10px);
    padding: 6px 14px;
    border-radius: 50px;
    font-size: 0.7rem;
    font-weight: 800;
    color: white;
    letter-spacing: 0.12em;
    border: 1px solid rgba(255,255,255,0.3);
    box-shadow: 0 0 20px rgba(220, 20, 20, 0.4);
    pointer-events: none;
}

.live-dot {
    width: 8px;
    height: 8px;
    background: #fff;
    border-radius: 50%;
    animation: pulse-glow 1s infinite;
}

.tech-label {
    position: absolute;
    top: 20px;
    right: 20px;
    z-index: 1000;
    background: rgba(0,0,0,0.5);
    backdrop-filter: blur(10px);
    padding: 6px 14px;
    border-radius: 50px;
    font-size: 0.65rem;
    font-weight: 700;
    color: rgba(255,255,255,0.7);
    border: 1px solid rgba(255,255,255,0.1);
    letter-spacing: 0.05em;
    pointer-events: none;
}
</style>

<!-- Cureocity HD video background -->
<video autoplay loop muted playsinline class="video-background">
    <source src="https://cureocity.in/videos/gym-section.mp4" type="video/mp4">
    <source src="https://cureocity.in/videos/hero-section.mp4" type="video/mp4">
</video>

<!-- Dark gradient overlay so text remains readable -->
<div class="video-overlay"></div>
""", unsafe_allow_html=True)


def is_user_fully_visible(landmarks):
    for lm in landmarks:
        if lm.x < 0 or lm.x > 1 or lm.y < 0 or lm.y > 1: return False
    return True

# --- Custom Modules ---
from exercise_engine import ExerciseEngine
from exercise_modules import EXERCISE_CUES
from privacy_module import PrivacyEngine
try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False
import queue
from collections import deque, Counter

# --- TTS ENGINE ---
class TextToSpeech:
    def __init__(self):
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._process_queue, daemon=True)
        self.worker.start()
        self.last_spoken = ""
        self.last_time = 0

    def _process_queue(self):
        try:
            if HAS_TTS:
                import pyttsx3, pythoncom, win32com.client
                pythoncom.CoInitialize()
                st.session_state.engine_ready = True
                speaker = win32com.client.Dispatch("SAPI.SpVoice")
                speaker.Rate = 2 
            else: speaker = None
            
            while True:
                text = self.queue.get()
                if text and HAS_TTS and speaker:
                    try: speaker.Speak(text)
                    except Exception: pass
                self.queue.task_done()
        except Exception: st.session_state.engine_ready = False

    def clear_queue(self):
        with self.queue.mutex: self.queue.queue.clear()

    def speak(self, text):
        current_time = time.time()
        clean_text = text.replace("/", " ").replace("(", "").replace(")", "").replace("!", "").replace("°", " degrees")
        is_correction = ":" in clean_text or "Error" in clean_text or "Valgus" in clean_text
        
        if clean_text == self.last_spoken and (current_time - self.last_time < 10.0): return
        if not is_correction and (current_time - self.last_time < 3.0): return
            
        self.last_spoken = clean_text
        self.last_time = current_time
        if is_correction: self.clear_queue()
        self.queue.put(clean_text)

@st.cache_resource
def get_tts_engine(): return TextToSpeech()
tts_engine = get_tts_engine()

if 'engine' not in st.session_state: st.session_state.engine = ExerciseEngine(logger=None)
else: engine = st.session_state.engine

if 'selected_exercise' not in st.session_state: st.session_state.selected_exercise = None

lock = threading.Lock()

if 'shared_state' not in st.session_state:
    st.session_state.shared_state = {"reps": 0, "timer": 0.0, "feedback": "Ready", "quality": 100, "active_errors": [], "total_tut": 0.0, "depth_history": [], "symmetry_score": 100, "session_start_time": 0.0}
shared_state = st.session_state.shared_state

if 'demo_videos' not in st.session_state:
    st.session_state.demo_videos = {
        "Squats": "assets/demos/squat.mp4", 
        "Bicep Curls": "assets/demos/bicep_curl.mp4", 
        "Push-ups": "assets/demos/pushup.mp4", 
        "Plank": "assets/demos/plank.mp4"
    }
DEMO_VIDEOS = st.session_state.demo_videos
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH): urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task", MODEL_PATH)

# --- WEBRTC VIDEO PROCESSOR ---
class VideoProcessor:
    def __init__(self, model_path, engine, ex_type, lock, shared):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(options)
        self.engine, self.exercise_type, self.lock, self.shared_state = engine, ex_type, lock, shared
        self.prev_pts, self.alpha, self.feedback_expiry, self.feedback_buffer = None, 0.6, 0, deque(maxlen=3) 
        self.locked_person_id, self.hip_history, self.max_history = None, {}, 10
        self.rep_start_time, self.last_rep_count, self.last_rep_quality = None, 0, 0
        self.frame_count, self.last_results, self.smoothed_score, self.stable_feedback = 0, None, 0, ""

    def recv(self, frame):
        try:
            self.frame_count += 1
            img = frame.to_ndarray(format="bgr24")
            img = cv2.flip(img, 1)
            h, w = img.shape[:2]

            if self.frame_count % 2 == 0:  
                try:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    self.last_results = self.pose_landmarker.detect_for_video(mp_image, int(time.time() * 1000))
                except Exception: pass
            
            results, state, quality_score = self.last_results, {}, getattr(self, 'last_rep_quality', 100)

            if results and results.pose_landmarks:
                candidates, current_person_ids = [], set()
                for idx, lm in enumerate(results.pose_landmarks):
                    x_coords, y_coords = [l.x for l in lm], [l.y for l in lm]
                    bbox_area = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))
                    hip_x, hip_y = (lm[23].x + lm[24].x) / 2, (lm[23].y + lm[24].y) / 2
                    current_person_ids.add(idx)
                    if idx not in self.hip_history: self.hip_history[idx] = []
                    self.hip_history[idx].append((hip_x, hip_y))
                    if len(self.hip_history[idx]) > self.max_history: self.hip_history[idx].pop(0)
                    variance = np.var(np.array(self.hip_history[idx]), axis=0).mean() if len(self.hip_history[idx]) >= 3 else float('inf')
                    candidates.append({'id': idx, 'landmarks': lm, 'bbox_area': bbox_area, 'variance': variance})

                if candidates:
                    if self.locked_person_id is not None and self.locked_person_id in current_person_ids:
                        try: selected = next(c for c in candidates if c['id'] == self.locked_person_id)
                        except: selected = candidates[0]; self.locked_person_id = selected['id']
                    else:
                        candidates.sort(key=lambda c: (-c['bbox_area'], c['variance']))
                        selected = candidates[0]; self.locked_person_id = selected['id']
                    lm = selected['landmarks']
                    for pid in set(self.hip_history.keys()) - current_person_ids: del self.hip_history[pid]
                    if self.locked_person_id not in current_person_ids: self.locked_person_id = None
                else: lm = None 
                
                if lm:
                    curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
                    self.prev_pts = curr_pts if self.prev_pts is None else (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
                    pts = self.prev_pts.astype(int)

                    if self.shared_state.get('show_skeleton', True):
                        conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
                        for s, e in conn:
                            if lm[s].visibility > 0.5 and lm[e].visibility > 0.5:
                                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (220, 220, 220), 2, cv2.LINE_AA)
                        for i, p in enumerate(pts[11:29]):
                            if lm[i+11].visibility > 0.5:
                                cv2.circle(img, (p[0], p[1]), 4, (128, 255, 128), -1, cv2.LINE_AA)

                    self.engine.current_exercise = self.exercise_type
                    try: state, feedback, angle, quality_score = self.engine.process(lm)
                    except Exception: state, feedback, angle, quality_score = {}, "Error", 0, 0

                    if feedback and any(x in feedback for x in ["Down", "Lowering", "Start"]):
                        if self.rep_start_time is None: self.rep_start_time = time.time()
                    
                    self.feedback_buffer.append(feedback)
                    if self.feedback_buffer:
                        self.stable_feedback = Counter(self.feedback_buffer).most_common(1)[0][0]
                        self.feedback_expiry = time.time() + 2.0 

                    raw_errors = state.get("errors", []) if state else []
                    if raw_errors:
                        self.persistent_errors = raw_errors
                        self.error_expiry = time.time() + 4.0
                    elif time.time() > getattr(self, 'error_expiry', 0): self.persistent_errors = []
                    current_errors = getattr(self, 'persistent_errors', [])

                    with self.lock:
                        self.shared_state["session_active"] = state.get("session_active", True) 
                        if self.exercise_type == "Plank": self.shared_state["timer"] = state.get('plank_timer', 0.0)
                        elif self.exercise_type == "Squats": self.shared_state["reps"] = state.get('squat_count', 0)
                        elif self.exercise_type == "Bicep Curls": self.shared_state["reps"] = state.get('bicep_curl_count', 0)
                        elif self.exercise_type == "Push-ups": self.shared_state["reps"] = state.get('pushup_count', 0)
                        elif self.exercise_type.startswith("Custom:"): self.shared_state["reps"] = state.get('custom_count', 0)
                        
                        current_reps = self.shared_state.get("reps", 0)
                        if current_reps > self.last_rep_count:
                            self.shared_state['total_tut'] = state.get('total_tut', 0.0)
                            true_depth = state.get('last_rep_depth', 0)
                            if true_depth > 0: self.shared_state['depth_history'].append(true_depth)
                            self.last_rep_quality, self.last_rep_count, self.rep_start_time = quality_score, current_reps, None
            else: self.prev_pts, state = None, {}

            # --- SMART AUDIO ---
            audio_to_speak = ""
            current_errors = getattr(self, 'persistent_errors', state.get("errors", []) if state else [])
            if current_errors: audio_to_speak = current_errors[0]
            elif "Raise Hand" in self.stable_feedback: audio_to_speak = "Raise hand to start."
            elif "SESSION STARTED" in self.stable_feedback: audio_to_speak = "Session started."
            elif "Start Rep" in self.stable_feedback: audio_to_speak = "Start rep."

            current_reps = self.shared_state.get('reps', 0)
            if not self.shared_state.get('session_active', True):
                try: tts_engine.clear_queue()
                except: pass
                
            if audio_to_speak and audio_to_speak != getattr(self, 'last_queued_audio', ''):
                if not (any(prompt in audio_to_speak for prompt in ["Start rep", "Ready"]) and current_reps > 0):
                    try: tts_engine.speak(audio_to_speak); self.last_queued_audio = audio_to_speak
                    except: pass
            if not audio_to_speak: self.last_queued_audio = ""

            # --- ACCURATE LIVE GAUGE LOGIC ---
            # Start at 100%, subtract 25% for each active error
            active_errors_count = len(current_errors)
            target_accuracy = max(0, 100 - (active_errors_count * 25))
            
            # If session hasn't started or no reps yet, but they are in position, show high score
            if not current_errors and self.stable_feedback != "Ready":
                target_accuracy = 100
                
            # Smooth the transition for a professional feel
            self.smoothed_score = (0.1 * target_accuracy) + (0.9 * self.smoothed_score)
            img = render_modern_hud(img, current_reps, self.stable_feedback, self.feedback_expiry, current_errors, self.smoothed_score)
            
            # Warning if body missing (Cleaned up font)
            if results and results.pose_landmarks and not is_user_fully_visible(results.pose_landmarks[0]):
                cv2.putText(img, "Stand back. Body not fully visible.", (w//2 - 200, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20,20,20), 3, cv2.LINE_AA)
                cv2.putText(img, "Stand back. Body not fully visible.", (w//2 - 200, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128,128,255), 2, cv2.LINE_AA)

            return av.VideoFrame.from_ndarray(img, format="bgr24")
        except Exception: return frame

# --- PREMIUM HERO HEADER ---
st.markdown("""
<style>
@keyframes pulse-glow {
    0%, 100% { opacity: 0.4; transform: scale(1); }
    50%       { opacity: 0.7; transform: scale(1.08); }
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position:  200% center; }
}
.hero-wrapper {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2.5rem;
    padding: 3rem 3rem 2.5rem;
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.1);
    background: linear-gradient(135deg, rgba(84,14,18,0.55) 0%, rgba(20,5,5,0.7) 100%);
    backdrop-filter: blur(20px);
    box-shadow: 0 20px 60px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.08);
    overflow: hidden;
    margin-bottom: 2rem;
}
.hero-glow-1 {
    position: absolute; top: -60px; left: -60px;
    width: 280px; height: 280px; border-radius: 50%;
    background: radial-gradient(circle, rgba(220,40,40,0.35) 0%, transparent 70%);
    animation: pulse-glow 5s ease-in-out infinite;
    pointer-events: none;
}
.hero-glow-2 {
    position: absolute; bottom: -80px; left: 35%;
    width: 240px; height: 240px; border-radius: 50%;
    background: radial-gradient(circle, rgba(180,20,20,0.2) 0%, transparent 70%);
    animation: pulse-glow 7s ease-in-out infinite 1.5s;
    pointer-events: none;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 14px; border-radius: 50px;
    background: rgba(220,40,40,0.15);
    border: 1px solid rgba(220,40,40,0.4);
    font-size: 0.78rem; font-weight: 600;
    color: #ff6b6b; letter-spacing: 0.06em;
    text-transform: uppercase; margin-bottom: 1.2rem;
}
.hero-badge-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #ff4444;
    box-shadow: 0 0 8px #ff4444;
    animation: pulse-glow 1.8s ease-in-out infinite;
}
.hero-title {
    font-size: 3.2rem !important;
    font-weight: 900 !important;
    line-height: 1.08 !important;
    margin: 0 0 1rem 0 !important;
    background: linear-gradient(135deg, #ffffff 30%, rgba(255,150,150,0.9) 70%, #ff6b6b 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 4s linear infinite;
}
.hero-sub {
    font-size: 1.05rem; color: rgba(255,255,255,0.6);
    line-height: 1.7; margin: 0 0 1.8rem 0;
}
.hero-stats {
    display: flex; gap: 1.5rem; flex-wrap: wrap;
}
.hero-stat {
    text-align: center;
}
.hero-stat-val {
    font-size: 1.5rem; font-weight: 800; color: #fff; display: block; line-height: 1;
}
.hero-stat-label {
    font-size: 0.72rem; color: rgba(255,255,255,0.45);
    text-transform: uppercase; letter-spacing: 0.08em;
}
.hero-divider {
    width: 1px; background: rgba(255,255,255,0.12); align-self: stretch;
}
.hero-video-wrap {
    flex: 0 0 380px; height: 260px;
    border-radius: 20px; overflow: hidden;
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0 20px 60px rgba(0,0,0,0.7), 0 0 0 1px rgba(255,255,255,0.04);
    position: relative;
}
.hero-video-wrap::before {
    content: "";
    position: absolute; inset: 0; z-index: 1;
    background: linear-gradient(100deg, rgba(60,5,5,0.6) 0%, rgba(0,0,0,0.1) 50%, transparent 100%);
}
.hero-video-label {
    position: absolute; bottom: 14px; left: 18px; z-index: 2;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: rgba(255,255,255,0.7);
    background: rgba(0,0,0,0.4); backdrop-filter: blur(8px);
    padding: 4px 12px; border-radius: 30px;
    border: 1px solid rgba(255,255,255,0.12);
}
</style>
<div class="hero-wrapper">
    <div class="hero-glow-1"></div>
    <div class="hero-glow-2"></div>
    <div style="flex:1;min-width:0;position:relative;z-index:2;">
        <img src="https://cureocity.in/images/logos/white-logo.png" alt="Cureocity" style="max-width:180px;margin-bottom:1.4rem;display:block;filter:drop-shadow(0 0 12px rgba(255,100,100,0.3));">
        <div class="hero-badge"><span class="hero-badge-dot"></span>AI-Powered &bull; Live Tracking</div>
        <h1 class="hero-title">AI Fitness<br>Trainer</h1>
        <p class="hero-sub">Real-time pose analysis &amp; intelligent rep counting.<br>Train smarter. Move better. Perform at your peak.</p>
        <div class="hero-stats">
            <div class="hero-stat"><span class="hero-stat-val">10+</span><span class="hero-stat-label">Exercises</span></div>
            <div class="hero-divider"></div>
            <div class="hero-stat"><span class="hero-stat-val">AI</span><span class="hero-stat-label">Coached</span></div>
            <div class="hero-divider"></div>
            <div class="hero-stat"><span class="hero-stat-val">Live</span><span class="hero-stat-label">Feedback</span></div>
        </div>
    </div>
    <div class="hero-video-wrap" style="z-index:2;">
        <span class="hero-video-label">&#9654; Live Gym Feed</span>
        <video autoplay loop muted playsinline style="width:100%;height:100%;object-fit:cover;display:block;">
            <source src="https://cureocity.in/videos/gym-section.mp4" type="video/mp4">
            <source src="https://cureocity.in/videos/hero-section.mp4" type="video/mp4">
        </video>
    </div>
</div>
""", unsafe_allow_html=True)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 1 â€” CHOOSE YOUR EXERCISE
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
if 'exercise_meta' not in st.session_state:
    st.session_state.exercise_meta = {
        "Squats":        {"icon": "&#127947;", "desc": "Legs & Glutes",      "color": "#ff6b6b"},
        "Bicep Curls":   {"icon": "&#128170;", "desc": "Arms & Biceps",      "color": "#fbbf24"},
        "Push-ups":      {"icon": "&#129351;", "desc": "Chest & Triceps",    "color": "#34d399"},
        "Lunges":        {"icon": "&#127939;", "desc": "Legs & Core",        "color": "#60a5fa"},
        "Shoulder Press":{"icon": "&#127950;", "desc": "Shoulders & Arms",   "color": "#a78bfa"},
        "Deadlift":      {"icon": "&#127950;", "desc": "Back & Hamstrings",  "color": "#f472b6"},
        "Plank":         {"icon": "&#129496;", "desc": "Core Stability",    "color": "#fbbf24"},
    }
EXERCISE_META = st.session_state.exercise_meta

st.markdown(
    '<div style="display:flex;align-items:center;gap:10px;margin-bottom:1rem;">'
    '<div style="width:28px;height:28px;border-radius:50%;background:#ff6b6b;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:800;color:#fff;flex-shrink:0;">1</div>'
    '<p style="font-size:0.72rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:rgba(255,255,255,0.5);margin:0;">Choose Your Exercise</p>'
    '</div>',
    unsafe_allow_html=True
)

# --- Ensure Unique List of Exercises ---
default_exs = ["Squats", "Bicep Curls", "Push-ups", "Plank"]
custom_exs = [f"Custom:{k}" for k in st.session_state.engine.custom_exercises.keys() if k != "Temp_Custom"]
all_exs = list(dict.fromkeys(default_exs + custom_exs)) # Maintain order while removing duplicates
display_exs = all_exs + ["_CREATE_NEW_"]

cols_per_row = 4
for i in range(0, len(display_exs), cols_per_row):
    cols = st.columns(cols_per_row)
    for j in range(cols_per_row):
        if i + j < len(display_exs):
            ex_name = display_exs[i + j]
            
            if ex_name == "_CREATE_NEW_":
                # Render Create New Card
                cols[j].markdown(
                    f'<div style="background:rgba(255,255,255,0.03);border:1px dashed rgba(255,255,255,0.2);border-radius:14px;'
                    f'padding:1rem;text-align:center;transition:all 0.3s;">'
                    f'<div style="font-size:1.8rem;margin-bottom:4px;color:rgba(255,255,255,0.4);">&#10010;</div>'
                    f'<div style="font-size:0.9rem;font-weight:700;color:rgba(255,255,255,0.6);">Create New</div>'
                    f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.3);margin-top:2px;">Add Custom</div>'
                    f'</div>', unsafe_allow_html=True
                )
                if cols[j].button("Add Exercise", key="btn_create_new", use_container_width=True):
                    st.session_state.selected_exercise = "Calibrate_New"
                    if 'engine' in st.session_state: st.session_state.engine.calib_stage = "IDLE"
                    st.rerun()
            else:
                display_name = ex_name.replace("Custom:", "")
                meta = EXERCISE_META.get(display_name, {"icon": "ðŸ”¥", "desc": "Custom AI", "color": "#ff6b6b"})
                is_active = (st.session_state.selected_exercise == ex_name)
                border_color = meta["color"] if is_active else "rgba(255,255,255,0.1)"
                bg = "rgba(255,255,255,0.08)" if is_active else "rgba(255,255,255,0.03)"
                glow = f"0 0 20px {meta['color']}40" if is_active else "none"
                cols[j].markdown(
                    f'<div style="background:{bg};border:1px solid {border_color};border-radius:14px;'
                    f'padding:1rem;text-align:center;box-shadow:{glow};">'
                    f'<div style="font-size:1.8rem;margin-bottom:4px;">{meta["icon"]}</div>'
                    f'<div style="font-size:0.9rem;font-weight:700;color:#fff;">{display_name}</div>'
                    f'<div style="font-size:0.72rem;color:rgba(255,255,255,0.45);margin-top:2px;">{meta["desc"]}</div>'
                    f'</div>', unsafe_allow_html=True
                )
                if cols[j].button("Selected âœ“" if is_active else "Select", key=f"main_{ex_name}", use_container_width=True):
                    st.session_state.selected_exercise = ex_name
                    st.rerun()
                
                # --- DELETE OPTION FOR CUSTOM ---
                if ex_name.startswith("Custom:"):
                    if cols[j].button("ðŸ—‘ Delete", key=f"del_{ex_name}", use_container_width=True, type="secondary"):
                        real_name = ex_name.replace("Custom:", "")
                        if real_name in st.session_state.engine.custom_exercises:
                            del st.session_state.engine.custom_exercises[real_name]
                        if real_name in st.session_state.exercise_meta:
                            del st.session_state.exercise_meta[real_name]
                        if ex_name in st.session_state.demo_videos:
                            del st.session_state.demo_videos[ex_name]
                        st.session_state.selected_exercise = None
                        st.rerun()

st.markdown('<div id="exercise-details-anchor"></div>', unsafe_allow_html=True)

active_ex = st.session_state.selected_exercise

# --- Auto-Scroll Logic ---
if active_ex and st.session_state.get('prev_ex') != active_ex:
    components.html(
        f"""
        <script>
            function scrollToAnchor() {{
                var element = window.parent.document.getElementById('exercise-details-anchor');
                if (element) {{
                    element.scrollIntoView({{behavior: 'smooth', block: 'start'}});
                }} else {{
                    setTimeout(scrollToAnchor, 100);
                }}
            }}
            scrollToAnchor();
        </script>
        """,
        height=0,
    )
    st.session_state['prev_ex'] = active_ex

st.markdown('<div id="exercise-details-anchor" style="height:0px; margin-top:-50px;"></div>', unsafe_allow_html=True)

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# STEP 2 â€” LEARN THE EXERCISE (only when selected)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
if active_ex == "Calibrate_New":
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:1rem;">'
        '<div style="width:28px;height:28px;border-radius:50%;background:#ff6b6b;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:800;color:#fff;flex-shrink:0;">!</div>'
        '<p style="font-size:0.72rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:rgba(255,255,255,0.5);margin:0;">AI Neural Calibration</p>'
        '</div>',
        unsafe_allow_html=True
    )
    
    cal_col1, cal_col2 = st.columns([1, 1])
    
    with cal_col1:
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.05); border:1px solid rgba(255,107,107,0.3); border-radius:24px; padding:2rem; backdrop-filter:blur(20px);">
            <div style="font-size:1.4rem; font-weight:900; color:#fff; margin-bottom:1rem;">Teach Your AI</div>
            <p style="font-size:0.9rem; color:rgba(255,255,255,0.5); line-height:1.6; margin-bottom:1.5rem;">
                Perform 3 repetitions of your new exercise. This allows the neural engine to map your joint mechanics and identify perfection vs. error.
            </p>
            <div style="background:rgba(255,255,255,0.03); border-radius:12px; padding:1rem; border-left:4px solid #ff6b6b;">
                <div style="font-size:0.7rem; color:#ff6b6b; font-weight:800; text-transform:uppercase;">Current Stage</div>
                <div style="font-size:1.1rem; font-weight:700; color:#fff; margin-top:4px;">{st.session_state.engine.calib_stage.replace('_', ' ')}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with cal_col2:
        st.markdown('<div style="height:0.5rem"></div>', unsafe_allow_html=True)
        stage = st.session_state.engine.calib_stage
        
        if stage == "WAIT_GOOD":
            st.info(f"👉 Ready for **PERFECT Rep {st.session_state.engine.calib_rep_count + 1}/3**")
            if st.button("🔴 Start Recording Perfect Rep", use_container_width=True, type="primary"):
                st.session_state.engine.calib_stage = "REC_GOOD"
                st.rerun()
        
        elif stage == "REC_GOOD":
            st.error(f"🔴 RECORDING PERFECT REP {st.session_state.engine.calib_rep_count + 1}...")
            if st.button("â¹ Stop & Save Rep", use_container_width=True):
                st.session_state.engine.calib_rep_count += 1
                if st.session_state.engine.calib_rep_count >= 3:
                    st.session_state.engine.calib_stage = "WAIT_BAD"
                    st.session_state.engine.calib_rep_count = 0
                else:
                    st.session_state.engine.calib_stage = "WAIT_GOOD"
                st.rerun()
        
        elif stage == "WAIT_BAD":
            st.warning(f"👉 Now show a **BAD Rep {st.session_state.engine.calib_rep_count + 1}/3** (e.g. low depth, bad form)")
            if st.button("🟡 Start Recording Bad Rep", use_container_width=True):
                st.session_state.engine.calib_stage = "REC_BAD"
                st.rerun()
                
        elif stage == "REC_BAD":
            st.error(f"🟡 RECORDING ERROR PATTERN {st.session_state.engine.calib_rep_count + 1}...")
            if st.button("â¹ Stop & Save Error", use_container_width=True):
                st.session_state.engine.calib_rep_count += 1
                if st.session_state.engine.calib_rep_count >= 3:
                    st.session_state.engine.calib_stage = "PROCESS"
                else:
                    st.session_state.engine.calib_stage = "WAIT_BAD"
                st.rerun()
        
        elif stage == "PROCESS":
            st.success("âœ… Data Collected! Analyzing mechanics...")
            if st.button("ðŸ§  Finalize AI Training", use_container_width=True, type="primary"):
                # Call processing logic
                from exercise_modules import auto_detect_exercise_mechanics
                config = auto_detect_exercise_mechanics(st.session_state.engine.calib_frames_good, st.session_state.engine.calib_frames_bad)
                st.session_state.engine.custom_exercises["Temp_Custom"] = config
                st.session_state.engine.calib_stage = "DONE"
                st.rerun()
                
        elif stage == "DONE":
            new_name = st.text_input("Name your new exercise", value="My Exercise")
            if st.button(f"Save '{new_name}' to Dashboard", use_container_width=True, type="primary"):
                # Save and switch
                final_key = f"Custom:{new_name}"
                st.session_state.engine.custom_exercises[new_name] = st.session_state.engine.custom_exercises["Temp_Custom"]
                
                # Move temp video to permanent name
                if st.session_state.get("temp_video_path"):
                    final_video_path = f"custom_assets/{new_name.replace(' ', '_')}.mp4"
                    if os.path.exists(st.session_state["temp_video_path"]):
                        if os.path.exists(final_video_path): os.remove(final_video_path)
                        os.replace(st.session_state["temp_video_path"], final_video_path)
                        st.session_state.demo_videos[final_key] = final_video_path
                
                # Add to EXERCISE_META list if not present
                st.session_state.exercise_meta[new_name] = {"icon": "ðŸ”¥", "desc": "User Created", "color": "#f87171"}
                st.session_state.selected_exercise = final_key
                st.session_state.engine.calib_stage = "IDLE"
                st.rerun()

elif active_ex and active_ex != "Calibrate_New":
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:1rem;">'
        '<div style="width:28px;height:28px;border-radius:50%;background:#60a5fa;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:800;color:#fff;flex-shrink:0;">2</div>'
        '<p style="font-size:0.72rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:rgba(255,255,255,0.5);margin:0;">Exercise Details</p>'
        '</div>',
        unsafe_allow_html=True
    )
    meta_active = EXERCISE_META.get(active_ex, {"icon": "&#9733;", "desc": "Custom", "color": "#fff"})
    detail_col, demo_col = st.columns([1, 1])

    with detail_col:
        # Active exercise banner
        st.markdown(
            f'<div style="background:rgba(255,255,255,0.04);border:1px solid {meta_active["color"]}40;'
            f'border-radius:14px;padding:1.2rem 1.5rem;margin-bottom:1rem;">'
            f'<div style="font-size:2.2rem;margin-bottom:6px;">{meta_active["icon"]}</div>'
            f'<div style="font-size:1.4rem;font-weight:800;color:#fff;">{active_ex}</div>'
            f'<div style="font-size:0.82rem;color:rgba(255,255,255,0.45);margin-top:4px;">{meta_active["desc"]} &bull; AI Coached</div>'
            f'</div>',
            unsafe_allow_html=True
        )
        # Preparation cues
        if active_ex in EXERCISE_CUES:
            cues = EXERCISE_CUES[active_ex].get("perfect")
            if cues:
                st.markdown(
                    f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);border-radius:14px;padding:1.2rem;">'
                    f'<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:rgba(255,255,255,0.35);margin-bottom:0.8rem;">&#129504; Coaching Cues</div>'
                    f'<div style="background:rgba(96,165,250,0.06);border-radius:8px;padding:0.8rem;border-left:3px solid #60a5fa;margin-bottom:0.6rem;">'
                    f'<div style="font-size:0.68rem;font-weight:700;color:#60a5fa;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4px;">Mind-Muscle</div>'
                    f'<div style="color:#f0f4ff;font-size:0.9rem;line-height:1.5;">{cues["internal"]}</div>'
                    f'</div>'
                    f'<div style="background:rgba(52,211,153,0.06);border-radius:8px;padding:0.8rem;border-left:3px solid #34d399;">'
                    f'<div style="font-size:0.68rem;font-weight:700;color:#34d399;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4px;">External Focus</div>'
                    f'<div style="color:#f0f4ff;font-size:0.9rem;line-height:1.5;">{cues["external"]}</div>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    with demo_col:
        v_file = DEMO_VIDEOS.get(active_ex)
        if v_file and os.path.exists(v_file):
            st.markdown(
                '<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:rgba(255,255,255,0.35);margin-bottom:0.6rem;">&#9654; Exercise Demo</div>',
                unsafe_allow_html=True
            )
            import base64
            with open(v_file, "rb") as f:
                data = base64.b64encode(f.read()).decode()
            
            components.html(
                f"""
                <style>
                    @keyframes border-flow {{
                        0% {{ border-color: rgba(96,165,250,0.2); }}
                        50% {{ border-color: rgba(96,165,250,0.8); box-shadow: 0 0 20px rgba(96,165,250,0.4); }}
                        100% {{ border-color: rgba(96,165,250,0.2); }}
                    }}
                    @keyframes scanline {{
                        0% {{ transform: translateY(-100%); }}
                        100% {{ transform: translateY(100%); }}
                    }}
                    .video-wrapper {{
                        border-radius:24px; 
                        overflow:hidden; 
                        background:#000; 
                        width:100%; 
                        position:relative; 
                        border: 2px solid rgba(96,165,250,0.2);
                        animation: border-flow 4s ease-in-out infinite;
                        transition: all 0.5s ease;
                        margin-bottom: 10px;
                    }}
                </style>
                <div class="video-wrapper">
                    <!-- Digital Grid / Scanline Overlay -->
                    <div style="
                        position:absolute; 
                        inset:0; 
                        background-image: linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px), 
                                          linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
                        background-size: 20px 20px;
                        z-index:4;
                        pointer-events:none;
                    "></div>
                    <div style="
                        position:absolute; 
                        top:0; left:0; right:0; height:2px; 
                        background: rgba(96,165,250,0.3);
                        z-index:5;
                        animation: scanline 3s linear infinite;
                        pointer-events:none;
                    "></div>
                    
                    <!-- Bottom Gradient -->
                    <div style="
                        position:absolute; 
                        inset:0; 
                        background: linear-gradient(to top, rgba(0,0,0,0.9) 0%, transparent 40%);
                        z-index:3;
                        pointer-events:none;
                    "></div>
                    
                    <!-- Telemetry Labels -->
                    <div style="position:absolute; bottom:12px; left:15px; z-index:10; font-family:'Inter', sans-serif; font-size:0.55rem; color:rgba(96,165,250,0.8); font-weight:800; letter-spacing:0.1em;">
                        NEURAL SYNC: 99.4%
                    </div>
                    <div style="position:absolute; bottom:12px; right:15px; z-index:10; font-family:'Inter', sans-serif; font-size:0.55rem; color:rgba(255,255,255,0.4); font-weight:800; letter-spacing:0.1em;">
                        STREAM: AV1 / 60FPS
                    </div>

                    <!-- AI Analyst Badge -->
                    <div style="
                        position:absolute; 
                        top:15px; 
                        left:15px; 
                        z-index:10;
                        background:rgba(0,0,0,0.6);
                        backdrop-filter:blur(10px);
                        border:1px solid rgba(96,165,250,0.5);
                        padding:5px 12px;
                        border-radius:8px;
                        font-family: 'Inter', sans-serif;
                        font-size:0.6rem;
                        font-weight:900;
                        color:#60a5fa;
                        letter-spacing:0.1em;
                        display:flex;
                        align-items:center;
                        gap:8px;
                        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
                    ">
                        <div style="width:6px; height:6px; background:#60a5fa; border-radius:50%; box-shadow:0 0 10px #60a5fa;"></div>
                        AI DIAGNOSTIC
                    </div>

                    <video id="demo-video" width="100%" loop muted playsinline style="display:block; object-fit:cover; filter: contrast(1.1) brightness(1.1);">
                        <source src="data:video/mp4;base64,{data}" type="video/mp4">
                    </video>
                </div>
                <script>
                    const video = document.getElementById('demo-video');
                    const options = {{ root: null, threshold: 0.3 }};
                    const observer = new IntersectionObserver((entries) => {{
                        entries.forEach(entry => {{
                            if (entry.isIntersecting) video.play().catch(e => {{}});
                            else video.pause();
                        }});
                    }}, options);
                    observer.observe(video);
                </script>
                """,
                height=350,
            )
        else:
            st.markdown(
                '<div style="background:rgba(255,255,255,0.03);border:1px dashed rgba(255,255,255,0.1);border-radius:14px;padding:3rem;text-align:center;">'
                '<div style="font-size:2rem;margin-bottom:8px;">&#127916;</div>'
                '<div style="color:rgba(255,255,255,0.3);font-size:0.85rem;">No demo video yet</div>'
                '</div>',
                unsafe_allow_html=True
            )

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
if active_ex:
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STEP 3 â€” CONFIGURE & START
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:1rem;">'
        '<div style="width:28px;height:28px;border-radius:50%;background:#34d399;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:800;color:#111;flex-shrink:0;">3</div>'
        '<p style="font-size:0.72rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:rgba(255,255,255,0.5);margin:0;">Configure & Start</p>'
        '</div>',
        unsafe_allow_html=True
    )

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.2, 1, 1, 1.2])

    with ctrl_col1:
        st.markdown('<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:rgba(255,255,255,0.4);margin-bottom:4px;">&#127919; Target Reps</div>', unsafe_allow_html=True)
        target_val = st.number_input("", min_value=0, value=10, step=1, key="target_reps", label_visibility="collapsed")
        if 'engine' in st.session_state: st.session_state.engine.target_goal = target_val

    with ctrl_col2:
        st.markdown('<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:rgba(255,255,255,0.4);margin-bottom:4px;">&#128247; Camera Mode</div>', unsafe_allow_html=True)
        use_native = st.toggle("Fast Local Camera", value=True, key="use_native")

    with ctrl_col3:
        st.markdown('<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:rgba(255,255,255,0.4);margin-bottom:4px;">&#129465; Skeleton Overlay</div>', unsafe_allow_html=True)
        if 'show_skeleton' not in st.session_state.shared_state: st.session_state.shared_state['show_skeleton'] = True
        st.session_state.shared_state['show_skeleton'] = st.toggle("Show Skeleton", value=st.session_state.shared_state['show_skeleton'], key="show_skel")

    with ctrl_col4:
        st.markdown('<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:rgba(255,255,255,0.4);margin-bottom:4px;">&#127897; AI Calibrator</div>', unsafe_allow_html=True)
        if st.button("Teach AI New Exercise", use_container_width=True, key="calib_btn"):
            st.session_state.selected_exercise = "Calibrate_New"
            if 'engine' in st.session_state: st.session_state.engine.calib_stage = "WAIT_GOOD"
            st.rerun()

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    # STEP 4 â€” LIVE CAMERA TRACKING
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div id="live-camera-anchor" style="height:0px;"></div>'
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:1rem;">'
        '<div style="width:28px;height:28px;border-radius:50%;background:#a78bfa;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:800;color:#fff;flex-shrink:0;">4</div>'
        '<p style="font-size:0.72rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:rgba(255,255,255,0.5);margin:0;">Live Camera Tracking</p>'
        '</div>',
        unsafe_allow_html=True
    )

    if use_native:
        spacer1, cam_col, info_col, spacer2 = st.columns([0.1, 3.2, 1.4, 0.1])
        with info_col:
            stats_placeholder = st.empty()
        with cam_col:
            # Reserve space for the camera to prevent layout jumps
            cam_placeholder = st.empty()
            
            # Show the button only if camera is NOT running
            if "cap_running" not in st.session_state:
                st.session_state.cap_running = False

            if not st.session_state.cap_running:
                st.markdown("""
                    <div style="background:rgba(255,255,255,0.03); border:1px dashed rgba(255,255,255,0.1); border-radius:28px; height:400px; display:flex; flex-direction:column; align-items:center; justify-content:center; margin-bottom:1rem;">
                        <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="rgba(255,255,255,0.25)" stroke-width="1.5" style="margin-bottom:1rem;">
                          <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                          <circle cx="12" cy="13" r="4"/>
                        </svg>
                        <div style="color:rgba(255,255,255,0.3); font-size:0.8rem; font-weight:700; letter-spacing:0.1em;">CAMERA STANDBY</div>
                    </div>
                """, unsafe_allow_html=True)
                
                if st.button("🚀 START CINEMATIC TRAINING SESSION", type="primary", use_container_width=True):
                    st.session_state.cap_running = True
                    st.rerun()
            
            if st.session_state.cap_running:
                st.markdown("""
                    <div class="cam-overlay-container">
                        <div class="live-indicator"><span class="live-dot"></span>LIVE AI ENGINE</div>
                        <div class="tech-label">1080P • NEURAL TRACKING • 60FPS</div>
                    </div>
                """, unsafe_allow_html=True)
                st_frame = st.empty()
                
                # Robust Camera Initialization
                # Robust Camera Initialization
                cap = None
                for idx in [0, 1]:
                    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(idx)
                    if cap.isOpened(): break
                    cap = cv2.VideoCapture(idx) # Try without DSHOW
                    if cap.isOpened(): break
                
                if cap is None or not cap.isOpened():
                    st.error("âŒ Camera Error: Could not access your webcam. Please check if another app is using it.")
                else:
                    status_placeholder = st.empty()
                    status_placeholder.success("âœ… Camera Connected. Initializing AI Engine...")
                    
                    # --- AUTO-SCROLL TO CAMERA ---
                    components.html(
                        """
                        <script>
                            function scrollToCamera() {
                                var element = window.parent.document.getElementById('live-camera-anchor');
                                if (element) {
                                    element.scrollIntoView({behavior: 'smooth', block: 'start'});
                                }
                            }
                            scrollToCamera();
                        </script>
                        """,
                        height=0
                    )
                    
                    time.sleep(0.5)
                    status_placeholder.empty()

                    local_engine = st.session_state.engine
                    local_engine.current_exercise = active_ex
                    local_engine.state_data["session_active"] = False # Enable "Raise Hand to Start"
                    local_engine.target_goal = target_val
                    local_engine.reset_counters()
                    calib_demo_frames = [] # Buffer for custom video demo
                    st.session_state.shared_state["reps"] = 0
                    st.session_state.shared_state["session_active"] = True
                    st.session_state.shared_state["depth_history"] = []
                    st.session_state.shared_state["total_tut"] = 0.0
                    st.session_state.shared_state["session_start_time"] = time.time()
                    
                    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
                    options = vision.PoseLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.VIDEO)
                    native_landmarker = vision.PoseLandmarker.create_from_options(options)
                    
                    smoothed_score_native = 0
                    highest_reps = 0
                    prev_pts_native = None
                    alpha_native = 0.6
                    last_timestamp_ms = 0
                    feedback_expiry_native = 0
                    last_stable_feedback = ""
                    
                    st_frame.image(np.zeros((720, 1280, 3), dtype=np.uint8), caption="Initializing Cinematic Stream...", use_column_width=True)
                    
                    while cap.isOpened() and st.session_state.shared_state.get("session_active", True):
                        try:
                            # Update status (Confirming loop is active)
                            if 'loop_confirmed' not in st.session_state:
                                status_placeholder.info("âš¡ AI Tracking Active. Start moving!")
                                st.session_state.loop_confirmed = True
                            
                            # Update Real-time HUD
                            if active_ex == "Calibrate_New":
                                stats_placeholder.markdown(f"""
<div style="background:rgba(255,255,255,0.05); border:1px solid #ff6b6b; border-radius:28px; padding:2rem; backdrop-filter:blur(30px); box-shadow: 0 30px 60px rgba(0,0,0,0.5);">
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:1.8rem;">
        <div style="width:8px; height:8px; background:#ff6b6b; border-radius:50%; box-shadow:0 0 10px #ff6b6b; animation:pulse-glow 1.5s infinite;"></div>
        <div style="font-size:0.75rem; font-weight:800; letter-spacing:0.18em; text-transform:uppercase; color:rgba(255,255,255,0.4);">Calibration Mode</div>
    </div>
    <div style="margin-bottom:1.5rem;">
        <div style="font-size:0.6rem; color:rgba(255,255,255,0.3); text-transform:uppercase;">Calibration Status</div>
        <div style="font-size:1.4rem; font-weight:900; color:#fff;">{local_engine.calib_stage.replace('RUNNING_', '')} ({st.session_state.engine.calib_phase})</div>
    </div>
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:1rem; margin-bottom:2rem;">
        <div style="background:rgba(255,255,255,0.03); padding:0.8rem; border-radius:12px; border:1px solid rgba(255,255,255,0.05);">
            <div style="font-size:0.55rem; color:rgba(255,255,255,0.3); text-transform:uppercase;">Perfect Reps</div>
            <div style="font-size:1.2rem; font-weight:700; color:#4ade80;">{len(local_engine.calib_frames_good) // 30 if local_engine.calib_frames_good else 0}s</div>
        </div>
        <div style="background:rgba(255,255,255,0.03); padding:0.8rem; border-radius:12px; border:1px solid rgba(255,255,255,0.05);">
            <div style="font-size:0.55rem; color:rgba(255,255,255,0.3); text-transform:uppercase;">Bad Reps</div>
            <div style="font-size:1.2rem; font-weight:700; color:#ff6b6b;">{len(local_engine.calib_frames_bad) // 30 if local_engine.calib_frames_bad else 0}s</div>
        </div>
    </div>
    <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.1); border-radius:18px; padding:1.2rem;">
        <div style="font-size:0.65rem; color:rgba(255,255,255,0.3); text-transform:uppercase; margin-bottom:1rem; letter-spacing:0.1em;">AI Auto-Calibration Workflow</div>
        <div style="display:flex; flex-direction:column; gap:16px;">
            <div style="display:flex; align-items:center; gap:12px;">
                <div style="width:28px; height:28px; background:rgba(255,255,255,0.1); border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:0.7rem; color:#fff; border:1px solid rgba(255,255,255,0.2);">1</div>
                <div>
                    <div style="font-size:0.8rem; font-weight:700; color:#fff;">Prepare (5s)</div>
                    <div style="font-size:0.65rem; color:rgba(255,255,255,0.4);">Get into position</div>
                </div>
            </div>
            <div style="display:flex; align-items:center; gap:12px;">
                <div style="width:28px; height:28px; background:rgba(255,255,255,0.1); border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:0.7rem; color:#fff; border:1px solid rgba(255,255,255,0.2);">2</div>
                <div>
                    <div style="font-size:0.8rem; font-weight:700; color:#fff;">Record (4s)</div>
                    <div style="font-size:0.65rem; color:rgba(255,255,255,0.4);">Perform 1 full rep</div>
                </div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
                            else:
                                with stats_placeholder:
                                    components.html(f"""
<div style="font-family: 'Inter', system-ui, sans-serif; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.12); border-radius:28px; padding:1.5rem; backdrop-filter:blur(30px); box-shadow: 0 20px 40px rgba(0,0,0,0.4); position:relative; overflow:hidden; height:450px;">
    <div style="position:absolute; top:-50px; right:-50px; width:150px; height:150px; background:radial-gradient(circle, rgba(255,107,107,0.08) 0%, transparent 70%);"></div>
    
    <div style="background:rgba(96,165,250,0.1); border:1px solid rgba(96,165,250,0.2); border-radius:16px; padding:1rem; position:relative; overflow:hidden; margin-bottom:1.5rem;">
        <div style="position:absolute; top:0; left:0; width:3px; height:100%; background:#60a5fa;"></div>
        <div style="font-size:0.6rem; color:#60a5fa; font-weight:800; text-transform:uppercase; margin-bottom:0.3rem; letter-spacing:0.05em;">Live AI Coach</div>
        <div style="font-size:1rem; font-weight:700; color:#fff; line-height:1.3;">{last_stable_feedback if (time.time() < feedback_expiry_native and last_stable_feedback) else "Maintain focus..."}</div>
    </div>

    <div style="display:flex; align-items:center; gap:8px; margin-bottom:1rem;">
        <div style="width:8px; height:8px; background:#ff6b6b; border-radius:50%; box-shadow:0 0 10px #ff6b6b; animation:pulse-glow 1.5s infinite;"></div>
        <div style="font-size:0.7rem; font-weight:800; letter-spacing:0.15em; text-transform:uppercase; color:rgba(255,255,255,0.4);">Session Intel</div>
    </div>
    
    <div style="margin-bottom:1.2rem;">
        <div style="font-size:0.65rem; color:rgba(255,255,255,0.3); text-transform:uppercase;">Repetition Count</div>
        <div style="display:flex; align-items:baseline; gap:8px; margin:0.3rem 0;">
            <div style="font-size:4.2rem; font-weight:900; color:#fff; line-height:0.9;">{highest_reps}</div>
            <div style="font-size:1rem; font-weight:600; color:rgba(255,255,255,0.2);">/ {target_val}</div>
        </div>
    </div>
    
    <div style="position:relative; height:8px; background:rgba(255,255,255,0.05); border-radius:10px; margin-bottom:1.8rem; overflow:hidden;">
        <div style="height:100%; background:linear-gradient(90deg, #ff6b6b, #ff4444); width:{min(100, int(highest_reps/max(1,target_val)*100))}%;"></div>
    </div>
    
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:0.8rem; margin-bottom:1.8rem;">
        <div style="background:rgba(255,255,255,0.03); padding:0.8rem; border-radius:14px; border:1px solid rgba(255,255,255,0.05); text-align:center;">
            <div style="font-size:0.55rem; color:rgba(255,255,255,0.3); text-transform:uppercase;">Duration</div>
            <div style="font-size:1.1rem; font-weight:800; color:#fff;">{int(time.time() - st.session_state.shared_state.get('session_start_time', time.time()))}s</div>
        </div>
        <div style="background:rgba(255,255,255,0.03); padding:0.8rem; border-radius:14px; border:1px solid rgba(255,255,255,0.05); text-align:center;">
            <div style="font-size:0.55rem; color:rgba(255,255,255,0.3); text-transform:uppercase;">Precision</div>
            <div style="font-size:1.1rem; font-weight:800; color:#4ade80;">{int(st.session_state.shared_state.get('quality', 100))}%</div>
        </div>
    </div>
    
    <div style="border-top:1px solid rgba(255,255,255,0.08); padding-top:1.2rem; display:flex; align-items:center; gap:10px;">
        <div style="font-size:1.2rem;">ðŸ‹ï¸</div>
        <div>
            <div style="font-size:0.55rem; color:rgba(255,255,255,0.2); text-transform:uppercase;">Active Routine</div>
            <div style="font-size:1rem; font-weight:900; color:#fff;">{active_ex}</div>
        </div>
    </div>
</div>
""", height=500)


                            ret, frame = cap.read()
                            if not ret: 
                                status_placeholder.warning("âš ï¸ Frame Capture Failed. Retrying...")
                                continue
                            
                            img = cv2.flip(frame, 1)
                            h, w = img.shape[:2]
                            current_time_ms = int(time.time() * 1000)
                            if current_time_ms <= last_timestamp_ms: current_time_ms = last_timestamp_ms + 1
                            last_timestamp_ms = current_time_ms

                            # --- CALIBRATION OVERLAY ---
                            if active_ex == "Calibrate_New":
                                cv2.putText(img, "AI AUTO-CALIBRATION: Follow On-Screen Countdown", (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
                                # Capture frames for demo if in recording perfect phase
                                if local_engine.calib_stage == "RUNNING_GOOD" and local_engine.calib_phase == "REC":
                                    calib_demo_frames.append(img.copy())
                            
                            try:
                                ai_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_img)
                                results = native_landmarker.detect_for_video(mp_image, current_time_ms)
                            except Exception as e: 
                                results = None
                            
                            current_errors = []
                            target_score_native = 0
                            if results and hasattr(results, 'pose_landmarks') and results.pose_landmarks:
                                lm = results.pose_landmarks[0]
                                # Skeleton drawing logic...
                                curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
                                if prev_pts_native is None: prev_pts_native = curr_pts
                                else: prev_pts_native = (1 - alpha_native) * prev_pts_native + alpha_native * curr_pts
                                pts = prev_pts_native.astype(int)
                                conn = [(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28),(11,12),(23,24)]
                                for s, e in conn:
                                    if lm[s].visibility > 0.5 and lm[e].visibility > 0.5:
                                        cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (220,220,220), 2, cv2.LINE_AA)
                                for idx, p in enumerate(pts[11:29]):
                                    if lm[idx+11].visibility > 0.5:
                                        cv2.circle(img, (p[0], p[1]), 4, (128,255,128), -1, cv2.LINE_AA)
                                
                                local_engine.current_exercise = active_ex
                                try:
                                    state, feedback, angle, quality_score = local_engine.process(lm)
                                    if active_ex == "Calibrate_New" and st.session_state.engine.calib_stage == "DONE":
                                        status_placeholder.success("âœ… Calibration Processed! Check UI to save.")
                                        break
                                    
                                    target_score_native = quality_score if highest_reps > 0 else 0
                                    current_errors = state.get("errors", []) if state else []
                                    if feedback != last_stable_feedback:
                                        last_stable_feedback = feedback
                                        feedback_expiry_native = time.time() + 2.0
                                    
                                    # Rep counting...
                                    current_reps = 0
                                    if active_ex == "Squats": current_reps = state.get('squat_count', 0)
                                    elif active_ex == "Bicep Curls": current_reps = state.get('bicep_curl_count', 0)
                                    elif active_ex == "Push-ups": current_reps = state.get('pushup_count', 0)
                                    elif active_ex.startswith("Custom:"): current_reps = state.get('custom_count', 0)
                                    
                                    if current_reps > highest_reps: highest_reps = current_reps
                                    st.session_state.shared_state["reps"] = highest_reps
                                    
                                    # --- Sync Advanced Metrics ---
                                    st.session_state.shared_state["symmetry_score"] = int(state.get('symmetry_score', 100))
                                    st.session_state.shared_state["total_tut"] = state.get('total_tut', 0.0)
                                    st.session_state.shared_state["depth_history"] = state.get('depth_history', [])
                                    
                                    if target_val > 0 and highest_reps >= target_val:
                                        st.session_state.shared_state["session_active"] = False
                                        cv2.rectangle(img, (0, h//2 - 40), (w, h//2 + 20), (20,20,20), -1)
                                        cv2.putText(img, "GOAL MET! LOADING DASHBOARD...", (50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (128,255,128), 3, cv2.LINE_AA)
                                        st_frame.image(img, channels="BGR", use_column_width=True)
                                        time.sleep(1.2)
                                        break
                                except Exception: pass
                            
                            smoothed_score_native = max(0, min(100, (0.15 * target_score_native) + (0.85 * smoothed_score_native)))
                            smoothed_score_native = max(0, min(100, (0.15 * target_score_native) + (0.85 * smoothed_score_native)))
                            img = render_modern_hud(img, highest_reps, last_stable_feedback, feedback_expiry_native, current_errors, smoothed_score_native)
                            
                            if st.session_state.shared_state.get("session_active", True):
                                st_frame.image(img, channels="BGR", use_column_width=True)
                                
                        except Exception as e:
                            status_placeholder.error(f"âš ï¸ Loop Error: {str(e)}")
                            break
                if cap is not None: cap.release()
                try: native_landmarker.close()
                except: pass
                
                # Save demo video if frames were captured
                if active_ex == "Calibrate_New" and len(calib_demo_frames) > 0:
                    if not os.path.exists("custom_assets"): os.makedirs("custom_assets")
                    temp_path = f"custom_assets/temp_{int(time.time())}.mp4"
                    h, w = calib_demo_frames[0].shape[:2]
                    
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(temp_path, fourcc, 20.0, (w, h))
                    for f in calib_demo_frames: out.write(f)
                    out.release()
                    st.session_state["temp_video_path"] = temp_path

                st.session_state.cap_running = False
                st.rerun() 

    else:
        s1, c_col, i_col, s2 = st.columns([0.1, 3.2, 1.4, 0.1])
        with i_col:
            highest_reps = st.session_state.shared_state.get('reps', 0)
            target_val = st.session_state.get('target_reps', 10)
            
            st.markdown(f"""
<div style="background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.12); border-radius:28px; padding:2rem; backdrop-filter:blur(30px); box-shadow: 0 30px 60px rgba(0,0,0,0.5); position:relative; overflow:hidden;">
    <div style="position:absolute; top:-50px; right:-50px; width:150px; height:150px; background:radial-gradient(circle, rgba(96,165,250,0.1) 0%, transparent 70%);"></div>
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:1.8rem;">
        <div style="width:8px; height:8px; background:#60a5fa; border-radius:50%; box-shadow:0 0 10px #60a5fa; animation:pulse-glow 1.5s infinite;"></div>
        <div style="font-size:0.75rem; font-weight:800; letter-spacing:0.18em; text-transform:uppercase; color:rgba(255,255,255,0.4);">Cloud Engine Intel</div>
    </div>
    <div style="margin-bottom:2.2rem; position:relative;">
        <div style="font-size:0.68rem; color:rgba(255,255,255,0.3); text-transform:uppercase; letter-spacing:0.12em;">Repetition Count</div>
        <div style="display:flex; align-items:baseline; gap:10px; margin:0.6rem 0;">
            <div style="font-size:5.2rem; font-weight:900; color:#fff; line-height:0.85; letter-spacing:-2px;">{highest_reps}</div>
            <div style="font-size:1.1rem; font-weight:600; color:rgba(255,255,255,0.25);">/ {target_val}</div>
        </div>
    </div>
    <div style="position:relative; height:10px; background:rgba(255,255,255,0.06); border-radius:20px; margin-bottom:2.5rem; overflow:hidden; border:1px solid rgba(255,255,255,0.05);">
        <div style="height:100%; background:linear-gradient(90deg, #60a5fa, #3b82f6, #93c5fd); background-size:200% 100%; animation:shimmer 2s linear infinite; width:{min(100, int(highest_reps/max(1,target_val)*100))}%; box-shadow: 0 0 25px rgba(96,165,250,0.5);"></div>
    </div>
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:1.2rem;">
        <div style="background:rgba(255,255,255,0.03); padding:1rem; border-radius:18px; border:1px solid rgba(255,255,255,0.06); text-align:center;">
            <div style="font-size:1.2rem; margin-bottom:4px;">â±ï¸</div>
            <div style="font-size:0.6rem; color:rgba(255,255,255,0.3); text-transform:uppercase; letter-spacing:0.05em;">Duration</div>
            <div style="font-size:1.3rem; font-weight:800; color:#fff; margin-top:0.2rem;">{int(time.time() - st.session_state.shared_state.get('session_start_time', time.time()))}s</div>
        </div>
        <div style="background:rgba(255,255,255,0.03); padding:1rem; border-radius:18px; border:1px solid rgba(255,255,255,0.06); text-align:center;">
            <div style="font-size:1.2rem; margin-bottom:4px;">ðŸŽ¯</div>
            <div style="font-size:0.6rem; color:rgba(255,255,255,0.3); text-transform:uppercase; letter-spacing:0.05em;">Precision</div>
            <div style="font-size:1.3rem; font-weight:800; color:#4ade80; margin-top:0.2rem;">{int(st.session_state.shared_state.get('quality', 100))}%</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)
        with c_col:
            st.markdown('<div class="cam-wrapper"><div class="live-indicator"><span class="live-dot"></span>Remote AI</div><div class="cam-label">WebRTC • Sync Mode</div>', unsafe_allow_html=True)
            webrtc_ctx = webrtc_streamer(
                key=f"coach-{active_ex}",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}, "frameRate": {"ideal": 30}}, "audio": False},
                video_processor_factory=lambda: VideoProcessor(MODEL_PATH, engine, active_ex, lock, shared_state),
                async_processing=True
            )
            st.markdown('</div>', unsafe_allow_html=True)


# --- PREMIUM POST-WORKOUT DASHBOARD ---
if not st.session_state.shared_state.get("session_active", True) and st.session_state.shared_state.get("reps", 0) > 0:
    st.balloons()
    
    # Auto-Scroll to Summary
    components.html("""
        <script>
            window.parent.document.getElementById('workout-summary-anchor').scrollIntoView({behavior: 'smooth'});
        </script>
    """, height=0)
    
    st.markdown('<div id="workout-summary-anchor" style="padding-top:2rem;"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.1); border-radius:35px; padding:3rem; backdrop-filter:blur(30px); box-shadow: 0 40px 100px rgba(0,0,0,0.6); margin-top:2rem;">
        <div style="text-align:center; margin-bottom:3rem;">
            <div style="width:80px; height:80px; background:linear-gradient(135deg, #4ade80, #34d399); border-radius:50%; display:flex; align-items:center; justify-content:center; margin:0 auto 1.5rem; box-shadow:0 0 30px rgba(74,222,128,0.4);">
                <span style="font-size:2.5rem; color:#fff;">🏆</span>
            </div>
            <h2 style="font-size:3rem; font-weight:900; background:linear-gradient(135deg, #fff, #4ade80); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0;">Session Mastered</h2>
            <p style="color:rgba(255,255,255,0.4); font-size:1.1rem; letter-spacing:0.1em; text-transform:uppercase; margin-top:0.5rem;">Intelligence Report • Neural Analysis Complete</p>
        </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:22px; padding:2rem; text-align:center;">
            <div style="font-size:0.8rem; color:rgba(255,255,255,0.3); text-transform:uppercase; letter-spacing:0.1em; margin-bottom:1rem;">Total Volume</div>
            <div style="font-size:3.5rem; font-weight:900; color:#fff;">{st.session_state.shared_state.get("reps", 0)}</div>
            <div style="font-size:0.9rem; color:#4ade80; font-weight:700; margin-top:0.5rem;">REPS COMPLETED</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        tut = st.session_state.shared_state.get('total_tut', 0)
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:22px; padding:2rem; text-align:center;">
            <div style="font-size:0.8rem; color:rgba(255,255,255,0.3); text-transform:uppercase; letter-spacing:0.1em; margin-bottom:1rem;">Precision TUT</div>
            <div style="font-size:3.5rem; font-weight:900; color:#60a5fa;">{tut:.1f}s</div>
            <div style="font-size:0.9rem; color:#60a5fa; font-weight:700; margin-top:0.5rem;">TIME UNDER TENSION</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        depth_history = st.session_state.shared_state.get("depth_history", [])
        valid_depths = [d for d in depth_history if 0 < d < 180]
        avg_depth = sum(valid_depths)/len(valid_depths) if valid_depths else 0
        st.markdown(f"""
        <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:22px; padding:2rem; text-align:center;">
            <div style="font-size:0.8rem; color:rgba(255,255,255,0.3); text-transform:uppercase; letter-spacing:0.1em; margin-bottom:1rem;">Peak Depth</div>
            <div style="font-size:3.5rem; font-weight:900; color:#fbbf24;">{avg_depth:.1f}°</div>
            <div style="font-size:0.9rem; color:#fbbf24; font-weight:700; margin-top:0.5rem;">AVG MIN ANGLE</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('<div style="height:3rem"></div>', unsafe_allow_html=True)
    
    if st.button("🚀 INITIATE NEW TRAINING PROTOCOL", use_container_width=True, type="primary"):
        st.session_state.shared_state["reps"] = 0
        st.session_state.shared_state["session_active"] = True
        st.session_state.shared_state["depth_history"] = []
        st.session_state.shared_state["total_tut"] = 0.0
        st.session_state.shared_state["symmetry_score"] = 100
        if 'engine' in st.session_state: st.session_state.engine.reset_counters()
        st.rerun()
    
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)

import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import os
from streamlit_webrtc import webrtc_streamer, RTCConfiguration, WebRtcMode

# Explicit imports to prevent Namespace/Import Errors on Windows
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import av, time, threading, urllib.request
import math

def draw_live_accuracy_meter(frame, score, x_center, y_center, radius):
    """Draws a semi-circle RPM gauge on the OpenCV frame."""
    thickness = 12
    
    # 1. Draw the colored zones (OpenCV angles go clockwise: 180 is left, 360 is right)
    # Red: 0-50% -> 180° to 270°
    cv2.ellipse(frame, (x_center, y_center), (radius, radius), 0, 180, 270, (0, 0, 255), thickness)
    # Yellow: 51-80% -> 270° to 324°
    cv2.ellipse(frame, (x_center, y_center), (radius, radius), 0, 270, 324, (0, 255, 255), thickness)
    # Green: 81-100% -> 324° to 360°
    cv2.ellipse(frame, (x_center, y_center), (radius, radius), 0, 324, 360, (0, 255, 0), thickness)
    
    # 2. Draw the Needle (Map score 0-100 to degrees 180-360)
    needle_angle_deg = 180 + (score / 100.0) * 180
    needle_angle_rad = math.radians(needle_angle_deg)
    
    needle_length = radius - 5
    tip_x = int(x_center + needle_length * math.cos(needle_angle_rad))
    tip_y = int(y_center + needle_length * math.sin(needle_angle_rad))
    
    # Draw needle and center pivot
    cv2.line(frame, (x_center, y_center), (tip_x, tip_y), (255, 255, 255), 3)
    cv2.circle(frame, (x_center, y_center), 6, (200, 200, 200), -1)
    
    # 3. Add text label
    cv2.putText(frame, f"{int(score)}%", (x_center - 20, y_center + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

st.set_page_config(page_title="Cureocity AI Trainer Pro", layout="wide", page_icon="🏋️")

def is_user_fully_visible(landmarks):
    """Check if all landmarks are visible within the frame."""
    for lm in landmarks:
        if lm.x < 0 or lm.x > 1 or lm.y < 0 or lm.y > 1:
            return False
    return True

# --- 1. Custom Module Imports ---
from exercise_engine import ExerciseEngine
from privacy_module import PrivacyEngine
from ml_dataset_builder import MLDatasetBuilder
try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False
    print("pyttsx3 not installed")
import queue
from collections import deque, Counter

# --- TTS ENGINE (Thread-Safe) ---
class TextToSpeech:
    def __init__(self):
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._process_queue, daemon=True)
        self.worker.start()
        self.last_spoken = ""
        self.last_time = 0
        self.cooldown = 4.0 # Seconds between SAME message (Longer to avoid nagging)
        self.min_interval = 0.5 # Seconds between ANY message (Short for instant reaction)

    def _process_queue(self):
        try:
            if HAS_TTS:
                import pyttsx3
                import pythoncom
                import win32com.client
                pythoncom.CoInitialize()
                engine = pyttsx3.init()
                st.session_state.engine_ready = True
                
                # Use SAPI.SpVoice directly for robust Windows TTS
                speaker = win32com.client.Dispatch("SAPI.SpVoice")
                speaker.Rate = 2 # Faster speed
            else:
                st.session_state.engine_ready = False
                engine = None
                speaker = None
            
            while True:
                text = self.queue.get()
                if text and HAS_TTS and speaker:
                    try:
                        speaker.Speak(text)
                    except Exception as e:
                        print(f"TTS Error: {e}")
                elif text:
                    print(f"TTS (Console): {text}")
                self.queue.task_done()
        except Exception:
            engine = None
            st.session_state.engine_ready = False

    def clear_queue(self):
        with self.queue.mutex:
            self.queue.queue.clear()

    def speak(self, text):
        current_time = time.time()
        
        # Clean text so the robot sounds human
        clean_text = text.replace("/", " ").replace("(", "").replace(")", "").replace("!", "")
        clean_text = clean_text.replace("°", " degrees")
        
        # Detect if this is an urgent posture correction
        is_correction = ":" in clean_text or "Error" in clean_text or "Valgus" in clean_text
        
        # 1. Stop Nagging: Don't repeat the exact same thing within 10 seconds
        if clean_text == self.last_spoken and (current_time - self.last_time < 10.0):
            return
            
        # 2. Priority Rules: Don't interrupt basic chat if we just spoke
        if not is_correction and (current_time - self.last_time < 3.0):
            return
            
        self.last_spoken = clean_text
        self.last_time = current_time
        
        # 3. Only clear the queue if there is an URGENT form correction
        if is_correction:
            with self.queue.mutex:
                self.queue.queue.clear()
                
        self.queue.put(clean_text)

# Initialize Global TTS Singleton
@st.cache_resource
def get_tts_engine():
    return TextToSpeech()

tts_engine = get_tts_engine()

st.sidebar.markdown("### Participant Logging")
participant_id = st.sidebar.text_input("Participant ID", value="Tester_01")

if 'engine' not in st.session_state:
    try:
        ml_logger = MLDatasetBuilder(participant_id=participant_id)
        engine = ExerciseEngine(logger=ml_logger)
        st.session_state.engine = engine
    except Exception as e:
        st.error(f"Critical Error: Could not initialize engine. {e}")
        st.stop()
else:
    engine = st.session_state.engine

if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

# --- 3. Page Configuration ---
# (Moved to top)

# --- 4. Global Setup & Model Download ---
lock = threading.Lock()

if 'shared_state' not in st.session_state:
    st.session_state.shared_state = {
        "reps": 0, 
        "timer": 0.0, 
        "feedback": "Ready", 
        "quality": 100,
        "active_errors": [],
        "total_tut": 0.0,
        "depth_history": [],
        "symmetry_score": 100
    }
shared_state = st.session_state.shared_state

# Local Video Database (Ensure these .mp4 files are in your project folder)
DEMO_VIDEOS = {
    "Squats": "assets/demos/squat.mp4",
    "Bicep Curls": "assets/demos/bicep_curl.mp4",
    "Push-ups": "assets/demos/pushup.mp4",
    "Plank": "assets/demos/plank.mp4"
}

# Ensure Model Exists
MODEL_PATH = "pose_landmarker.task"
if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task", 
        MODEL_PATH
    )

# --- VIDEO PROCESSOR WITH CLEAN UI ---
class VideoProcessor:
    def __init__(self, model_path, engine, ex_type, lock, shared):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO
        )
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(options)
        
        self.engine = engine
        self.exercise_type = ex_type
        self.lock = lock
        self.shared_state = shared
        self.prev_pts = None
        self.alpha = 0.5  # Increased for less lag
        self.display_feedback = ""
        self.feedback_expiry = 0
        self.feedback_buffer = deque(maxlen=3) 
        
        self.locked_person_id = None
        self.hip_history = {}  
        self.max_history = 10
        self.rep_start_time = None
        self.last_rep_count = 0
        self.last_rep_quality = 100
        self.frame_count = 0
        self.last_results = None
        self.smoothed_score = 100

    def draw_ui_text(self, img, text, pos, font_scale, color, thickness):
        cv2.putText(img, text, (pos[0]+2, pos[1]+2), cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), thickness+1, cv2.LINE_AA)
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness, cv2.LINE_AA)

    def recv(self, frame):
        try:
            self.frame_count += 1
            img = frame.to_ndarray(format="bgr24")
            img = cv2.flip(img, 1)
            h, w = img.shape[:2]

            if self.frame_count % 2 == 0:  
                try:
                    ai_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_img)
                    timestamp_ms = int(time.time() * 1000)
                    self.last_results = self.pose_landmarker.detect_for_video(mp_image, timestamp_ms)
                except Exception as e:
                    print(f"MediaPipe Detection Error: {e}")
            
            results = self.last_results

            if results and results.pose_landmarks:
                candidates = []
                current_person_ids = set()

                for idx, lm in enumerate(results.pose_landmarks):
                    x_coords = [l.x for l in lm]
                    y_coords = [l.y for l in lm]
                    bbox_width = max(x_coords) - min(x_coords)
                    bbox_height = max(y_coords) - min(y_coords)
                    bbox_area = bbox_width * bbox_height

                    hip_x = (lm[23].x + lm[24].x) / 2
                    hip_y = (lm[23].y + lm[24].y) / 2

                    person_id = idx  
                    current_person_ids.add(person_id)
                    if person_id not in self.hip_history:
                        self.hip_history[person_id] = []
                    self.hip_history[person_id].append((hip_x, hip_y))
                    if len(self.hip_history[person_id]) > self.max_history:
                        self.hip_history[person_id].pop(0)

                    if len(self.hip_history[person_id]) >= 3:
                        hip_positions = np.array(self.hip_history[person_id])
                        variance = np.var(hip_positions, axis=0).mean()
                    else:
                        variance = float('inf')  

                    candidates.append({
                        'id': person_id,
                        'landmarks': lm,
                        'bbox_area': bbox_area,
                        'variance': variance,
                        'hip': (hip_x, hip_y)
                    })

                if candidates:
                    if self.locked_person_id is not None and self.locked_person_id in current_person_ids:
                        try:
                            selected = next(c for c in candidates if c['id'] == self.locked_person_id)
                        except:
                            selected = candidates[0]
                            self.locked_person_id = selected['id']
                    else:
                        candidates.sort(key=lambda c: (-c['bbox_area'], c['variance']))
                        selected = candidates[0]
                        self.locked_person_id = selected['id']

                    lm = selected['landmarks']

                    absent_ids = set(self.hip_history.keys()) - current_person_ids
                    for pid in absent_ids:
                        del self.hip_history[pid]
                    if self.locked_person_id not in current_person_ids:
                        self.locked_person_id = None
                else:
                    lm = None 
                
                if lm:
                    if not is_user_fully_visible(lm):
                        self.draw_ui_text(img, "Stand back. Body not fully visible.", (30, 60), 0.6, (0, 0, 255), 1)

                    curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
                    if self.prev_pts is None: self.prev_pts = curr_pts
                    else: self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
                    pts = self.prev_pts.astype(int)

                    if self.shared_state.get('show_skeleton', True):
                        conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
                        for s, e in conn:
                            if lm[s].visibility > 0.5 and lm[e].visibility > 0.5:
                                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)
                        for i, p in enumerate(pts[11:29]):
                            if lm[i+11].visibility > 0.5:
                                cv2.circle(img, (p[0], p[1]), 3, (255, 255, 0), -1)

                    self.engine.current_exercise = self.exercise_type
                    try:
                        state, feedback, angle, quality_score = self.engine.process(lm)
                    except Exception as e:
                        print(f"WebRTC Engine Error: {e}")
                        state, feedback, angle, quality_score = {}, "Error", 0, 0

                    # ---------------- PHASE 3: REP START TRACKING ----------------
                    if feedback and any(x in feedback for x in ["Down", "Lowering", "Start"]):
                        if self.rep_start_time is None:
                            self.rep_start_time = time.time()
                    
                    self.feedback_buffer.append(feedback)
                    if self.feedback_buffer:
                        stable_feedback = Counter(self.feedback_buffer).most_common(1)[0][0]
                    else:
                        stable_feedback = ""

                    # --- NEW: CALCULATE ACTIVE ERRORS & SYMMETRY ---
                    raw_errors = state.get("errors", []) if state else []
                    
                    # Persist errors for 4 seconds so the user can read and hear them!
                    if raw_errors:
                        self.persistent_errors = raw_errors
                        self.error_expiry = time.time() + 4.0
                    elif time.time() > getattr(self, 'error_expiry', 0):
                        self.persistent_errors = []
                        
                    current_errors = getattr(self, 'persistent_errors', [])
                    
                    if lm:
                        left_y = (lm[11].y + lm[23].y) / 2
                        right_y = (lm[12].y + lm[24].y) / 2
                        symmetry = max(0, 100 - (abs(left_y - right_y) * 500))
                    else:
                        symmetry = 100

                

                    # --- UPDATE SHARED STATE FOR MAIN UI ---
                    # --- UPDATE SHARED STATE FOR MAIN UI ---
                    with self.lock:
                        self.shared_state["active_errors"] = current_errors
                        self.shared_state["symmetry_score"] = symmetry
                        
                        # FIX: Tell the UI that the session has ended!
                        self.shared_state["session_active"] = state.get("session_active", True) 
                        
                        if self.exercise_type == "Plank":
                            self.shared_state["timer"] = state.get('plank_timer', 0.0)
                        else:
                            if self.exercise_type == "Squats":
                                self.shared_state["reps"] = state.get('squat_count', 0)
                            elif self.exercise_type == "Bicep Curls":
                                self.shared_state["reps"] = state.get('bicep_curl_count', 0)
                            elif self.exercise_type == "Push-ups":
                                self.shared_state["reps"] = state.get('pushup_count', 0)
                            # --- NEW: Catch Custom Exercises ---
                            elif self.exercise_type.startswith("Custom:"):
                                self.shared_state["reps"] = state.get('custom_count', 0)
                        
                        if stable_feedback:
                             self.shared_state["feedback"] = stable_feedback
                        else:
                             self.shared_state["feedback"] = ""
                        
                        current_reps = self.shared_state.get("reps", 0)

                        if current_reps > self.last_rep_count:
                            rep_end_time = time.time()

                            if self.rep_start_time:
                                rep_duration = rep_end_time - self.rep_start_time
                            else:
                                rep_duration = 1.5 

                            # --- NEW: ACCUMULATE METRICS ---
                            self.shared_state["total_tut"] += rep_duration
                            
                            min_angle = state.get("min_angle", 0)
                            if min_angle > 0:
                                self.shared_state["depth_history"].append(min_angle)

                            max_angle = state.get("max_angle", 0)
                            
                            authenticity_flag = not (rep_duration < 0.4 or rep_duration > 8.0)
                            self.last_rep_quality = quality_score
                            
                            label = "Expert"
                            if quality_score < 50: label = "Cheated"
                            elif quality_score < 85: label = "Partial"
                            
                            if self.engine.logger:
                                try:
                                    self.engine.logger.log_ml_rep(
                                        lm, label, self.exercise_type, current_reps, rep_duration,
                                        state.get("min_angle", 0), state.get("max_angle", 0),
                                        quality_score, 1.0, authenticity_flag
                                    )
                                except Exception as lg_err:
                                    print(f"Logging Error: {lg_err}")
                                
                            self.last_rep_count = current_reps
                            self.rep_start_time = None
                            self.shared_state["quality_score"] = self.last_rep_quality
            else:
                self.prev_pts = None 
                state = {} 
                angle = 0
                quality_score = getattr(self, 'last_rep_quality', 100)
                stable_feedback = ""

            # --- 1. PREPARE BASIC METRICS ---
            ex = self.exercise_type
            if ex == "Plank":
                display_value = f"TIME: {state.get('plank_timer', 0.0):.1f}s" if state else "TIME: 0.0s"
            else:
                if state:
                    if ex == "Squats":
                        count = state.get('squat_count', 0)
                    elif ex == "Bicep Curls":
                        count = state.get('bicep_curl_count', 0)
                    elif ex == "Push-ups":
                        count = state.get('pushup_count', 0)
                    elif ex.startswith("Custom:"): # --- NEW: Catch Custom Exercises ---
                        count = state.get('custom_count', 0)
                    else:
                        count = 0
                else:
                    count = 0
                display_value = f"REPS: {count}"

            if stable_feedback:
                self.display_feedback = stable_feedback
                self.feedback_expiry = time.time() + 2.0 

            # --- 2. SMART AUDIO FILTER ---
            audio_to_speak = ""
            current_errors = getattr(self, 'persistent_errors', state.get("errors", []) if state else [])
            
            if current_errors:
                audio_to_speak = current_errors[0]
            elif "Raise Hand" in stable_feedback:
                audio_to_speak = "Raise hand to start."
            elif "SESSION STARTED" in stable_feedback:
                audio_to_speak = "Session started."
            elif "Start Rep" in stable_feedback:
                audio_to_speak = "Start rep."

            current_reps = self.shared_state.get('reps', 0)
            
            # Flush queue if session ended
            if not self.shared_state.get('session_active', True):
                try: tts_engine.clear_queue()
                except: pass
                
            if audio_to_speak and audio_to_speak != getattr(self, 'last_queued_audio', ''):
                is_repetitive = any(prompt in audio_to_speak for prompt in ["Start rep", "Ready"])
                if not (is_repetitive and current_reps > 0):
                    try: 
                        tts_engine.speak(audio_to_speak)
                        self.last_queued_audio = audio_to_speak
                    except: pass
            if not audio_to_speak:
                self.last_queued_audio = ""


            # ==========================================
            # --- 3. RENDER LIVE HUD ON VIDEO FRAME ---
            # ==========================================

            # EMA Smoothing Calculation - Only update if the engine is feeding an active score
            # Read the locked-in score from the completed rep 
            target_score = state.get("final_score", 100) if state else 100

            # EMA Smoothing - Sweeps smoothly to the new grade when a rep completes
            self.smoothed_score = (0.15 * target_score) + (0.85 * self.smoothed_score)
            self.smoothed_score = max(0, min(100, self.smoothed_score))

            # TOP-RIGHT: Rep Count
            t_size_rep = cv2.getTextSize(display_value, cv2.FONT_HERSHEY_DUPLEX, 1.2, 3)[0]
            rep_x = w - 250
            rep_y = 70
            self.draw_ui_text(img, display_value, (rep_x, rep_y), 1.2, (255, 200, 0), 3)

            # TOP CENTER: Current Feedback Instruction
            if time.time() < self.feedback_expiry:
                f_color = (0, 255, 0) if any(x in self.display_feedback for x in ["GOOD", "COMPLETE"]) else (255, 255, 255)
                t_size = cv2.getTextSize(self.display_feedback, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
                text_x = max(10, (w - t_size[0]) // 2)
                self.draw_ui_text(img, self.display_feedback, (text_x, 40), 0.7, f_color, 2)

            # LEFT SIDE: Active Errors List
            if current_errors:
                self.draw_ui_text(img, "ACTIVE ERRORS:", (30, 80), 0.6, (0, 0, 255), 2)
                y_offset = 110
                for error_text in current_errors:
                    self.draw_ui_text(img, f"- {error_text}", (30, y_offset), 0.5, (0, 165, 255), 1)
                    y_offset += 25
                    
            try:
                # Add Live RPM Gauge (Top-Right, below rep counter)
                draw_live_accuracy_meter(img, self.smoothed_score, w - 120, 190, 70)
            except Exception as e:
                print("Gauge error:", e)

            return av.VideoFrame.from_ndarray(img, format="bgr24")
        
        except Exception as e:
            print(f"WebRTC Recv Error: {e}")
            return frame

# --- 5. MAIN UI LAYOUT ---
# Initialize selected exercise
if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

# Header
st.markdown('<div class="panel"><h1 style="text-align: center; font-size: 2.5rem;">Cureocity AI Fitness Trainer</h1><p style="text-align: center; font-size: 1.2rem; color: #9ca3af;">Your personal AI-powered fitness companion</p></div>', unsafe_allow_html=True)

# Exercise Selection
# --- DYNAMIC EXERCISE SELECTION MENU ---
default_exs = list(DEMO_VIDEOS.keys())
custom_exs = []

# 1. Check for newly calibrated exercise and save it from Temp memory
if 'engine' in st.session_state:
    if "Temp_Custom" in st.session_state.engine.custom_exercises:
        pending_name = st.session_state.get("custom_name_pending", "New Exercise")
        st.session_state.engine.custom_exercises[pending_name] = st.session_state.engine.custom_exercises.pop("Temp_Custom")
    custom_exs = [k for k in st.session_state.engine.custom_exercises.keys() if k != "Temp_Custom"]

all_exs = default_exs + custom_exs

# 2. Display buttons in wrapping rows of 4 so it scales cleanly
for i in range(0, len(all_exs), 4):
    cols = st.columns(4)
    for j in range(4):
        if i + j < len(all_exs):
            ex_name = all_exs[i+j]
            is_custom = ex_name in custom_exs
            
            # DEFAULT EXERCISES (No Delete Button)
            if not is_custom:
                if cols[j].button(ex_name, key=f"main_{ex_name}", use_container_width=True):
                    st.session_state.selected_exercise = ex_name
                    st.rerun()
            
            # CUSTOM EXERCISES (With Delete Button)
            else:
                # Split the column to fit the Delete "X" next to the Play button
                play_col, del_col = cols[j].columns([4, 1])
                if play_col.button(ex_name, key=f"play_{ex_name}", use_container_width=True):
                    st.session_state.selected_exercise = f"Custom:{ex_name}"
                    st.rerun()
                
                # Delete Feature: Removes it and resets the view safely
                if del_col.button("❌", key=f"del_{ex_name}", use_container_width=True, help="Delete Exercise"):
                    del st.session_state.engine.custom_exercises[ex_name]
                    if st.session_state.selected_exercise == f"Custom:{ex_name}":
                        st.session_state.selected_exercise = "Squats" # Safety reset
                    st.rerun()

st.sidebar.markdown("---")
use_native = st.sidebar.checkbox("Run in Native Window (Fastest)", value=False, help="Uses a separate window for zero lag. Press 'q' in that window to quit.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Workout Goal")
# Set to 0 for endless mode, or specify a target
target_val = st.sidebar.number_input(
    "Target Reps (or Plank Seconds)", 
    min_value=0, 
    value=10, 
    step=1, 
    help="Set to 0 to workout endlessly until you quit."
)

# Pass the goal to the backend engine
if 'engine' in st.session_state:
    st.session_state.engine.target_goal = target_val

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ AI Auto-Calibrator")
custom_name = st.sidebar.text_input("Name your exercise", value="Overhead Press")

if st.sidebar.button("🎙️ Teach AI New Exercise", use_container_width=True):
    st.session_state.selected_exercise = "Calibrate_New"
    st.session_state.custom_name_pending = custom_name
    if 'engine' in st.session_state:
        st.session_state.engine.calib_stage = "IDLE"
    st.rerun()
    
# ==========================================
# --- NEW: MANUAL CALIBRATION CONTROLS ---
# ==========================================
if st.session_state.get('selected_exercise') == "Calibrate_New" and 'engine' in st.session_state:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎥 Recording Controls")
    engine = st.session_state.engine
    
    # Buttons for PERFECT Reps
    if engine.calib_stage == "WAIT_GOOD":
        st.sidebar.info(f"Get ready for PERFECT Rep {engine.calib_rep_count + 1}/3")
        if st.sidebar.button(f"▶️ Start PERFECT Rep {engine.calib_rep_count + 1}", use_container_width=True):
            engine.calib_stage = "REC_GOOD"
            st.rerun()
            
    elif engine.calib_stage == "REC_GOOD":
        st.sidebar.error("🔴 RECORDING... Perform the movement!")
        if st.sidebar.button(f"⏹️ Finish PERFECT Rep {engine.calib_rep_count + 1}", use_container_width=True):
            engine.calib_rep_count += 1
            if engine.calib_rep_count >= 3:
                engine.calib_rep_count = 0
                engine.calib_stage = "WAIT_BAD"
            else:
                engine.calib_stage = "WAIT_GOOD"
            st.rerun()

    # Buttons for BAD Reps
    elif engine.calib_stage == "WAIT_BAD":
        st.sidebar.warning(f"Get ready for BAD Rep {engine.calib_rep_count + 1}/3")
        if st.sidebar.button(f"▶️ Start BAD Rep {engine.calib_rep_count + 1}", use_container_width=True):
            engine.calib_stage = "REC_BAD"
            st.rerun()
            
    elif engine.calib_stage == "REC_BAD":
        st.sidebar.error("🔴 RECORDING... Perform a BAD movement!")
        if st.sidebar.button(f"⏹️ Finish BAD Rep {engine.calib_rep_count + 1}", use_container_width=True):
            engine.calib_rep_count += 1
            if engine.calib_rep_count >= 3:
                engine.calib_stage = "PROCESS"
            else:
                engine.calib_stage = "WAIT_BAD"
            st.rerun()


st.sidebar.markdown("---")
# Skeleton Overlay Toggle
if 'show_skeleton' not in st.session_state.shared_state:
    st.session_state.shared_state['show_skeleton'] = True

st.session_state.shared_state['show_skeleton'] = st.sidebar.toggle("Show Skeleton Overlay", value=st.session_state.shared_state['show_skeleton'])

with st.sidebar.expander("Instructions"):
    st.markdown("""
    **Squat Setup:** Stand at a 45-degree angle to the camera for optimal tracking.
    **Lighting:** Test in both bright and low-light conditions.
    * **Form Variation:** Perform both "Expert" ($>105^{\circ}$) and "Partial" reps to help the AI learn the difference. 
    * **Voice Test:** Keep volume up to test the Voice Feedback System cues.
    """)

if 'engine' in st.session_state and hasattr(st.session_state.engine, 'logger') and st.session_state.engine.logger:
    csv_path = st.session_state.engine.logger.filename
    if os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            st.sidebar.download_button(
                label="Download Session CSV",
                data=f,
                file_name=os.path.basename(csv_path),
                mime="text/csv"
            )

active_ex = st.session_state.selected_exercise

if use_native:
    st.info("📷 Native Window Running... Check your taskbar if hidden.")
    st.warning("Press 'q' inside the camera window to stop.")
    
    stop_button = st.button("Stop Native Camera")
    
    if st.button("Start Native Camera"):
        cap = cv2.VideoCapture(0)
        
        # Re-init engine for local session
        local_engine = ExerciseEngine(logger=None)
        local_engine.current_exercise = active_ex
        
        # --- BULLETPROOF FIXES ---
        local_engine.state_data["session_active"] = True 
        local_engine.target_goal = target_val 
        
        # 1. FORCE WIPE ENGINE MEMORY (Kills the "starts at 3" bug)
        local_engine.state_data['squat_count'] = 0
        local_engine.state_data['bicep_curl_count'] = 0
        local_engine.state_data['pushup_count'] = 0
        local_engine.state_data['custom_count'] = 0
        
        # 2. Wipe the Streamlit memory so it starts fresh at 0
        st.session_state.shared_state["reps"] = 0
        st.session_state.shared_state["session_active"] = True
        
        # Load local landmarker for native mode
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO
        )
        native_landmarker = vision.PoseLandmarker.create_from_options(options)

        st_frame = st.empty()
        
        frame_idx = 0
        smoothed_score_native = 100
        highest_reps = 0
        
        while cap.isOpened():
            try:
                ret, frame = cap.read()
                if not ret: break
                
                frame_idx += 1
                img = cv2.flip(frame, 1)
                
                if frame_idx % 2 != 0:
                    cv2.imshow("Trainer Native - Press 'q' to Quit", img)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
                    time.sleep(0.01)
                    continue

                h, w = img.shape[:2]
                
                try:
                    ai_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_img)
                    timestamp_native = int(time.time() * 1000)
                    results = native_landmarker.detect_for_video(mp_image, timestamp_native)
                except Exception as ai_err:
                    print(f"AI Detection Error: {ai_err}")
                    continue
                
                display_txt = "Ready"
                
                if results.pose_landmarks:
                    lm = results.pose_landmarks[0]
                    
                    points = []
                    for l in lm:
                        points.append((int(l.x * w), int(l.y * h)))
                    
                    conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
                    for s, e in conn:
                        if lm[s].visibility > 0.5 and lm[e].visibility > 0.5:
                            cv2.line(img, points[s], points[e], (255, 255, 255), 2)
                    
                    local_engine.current_exercise = active_ex
                    try:
                        state, feedback, angle, quality_score = local_engine.process(lm)
                        display_txt = f"{feedback} | {int(angle)} deg"
                        
                        target_score_native = state.get("final_score", 100) if state else 100
                        smoothed_score_native = (0.15 * target_score_native) + (0.85 * smoothed_score_native)
                        smoothed_score_native = max(0, min(100, smoothed_score_native))
                        
                        draw_live_accuracy_meter(img, smoothed_score_native, img.shape[1] - 120, 190, 70)
                        
                        # Extract Reps explicitly
                        current_reps = 0
                        if active_ex == "Squats": current_reps = state.get('squat_count', 0)
                        elif active_ex == "Bicep Curls": current_reps = state.get('bicep_curl_count', 0)
                        elif active_ex == "Push-ups": current_reps = state.get('pushup_count', 0)
                        elif active_ex.startswith("Custom:"): current_reps = state.get('custom_count', 0)
                        
                        # Never let the engine drag the score back down to 0
                        if current_reps > highest_reps:
                            highest_reps = current_reps
                        
                        # Sync explicitly using our trapped highest number
                        st.session_state.shared_state["reps"] = highest_reps
                        
                        if state.get("min_angle", 0) > 0:
                            st.session_state.shared_state["depth_history"].append(state.get("min_angle", 0))
                            
                        # 3. ZOMBIE WINDOW KILLER: Destroy UI *before* breaking!
                        if target_val > 0 and highest_reps >= target_val:
                            st.session_state.shared_state["session_active"] = False
                            
                            # Force the OS to close the window immediately
                            cv2.destroyAllWindows()
                            for _ in range(5): cv2.waitKey(1) 
                            
                            break 
                            
                    except Exception as e:
                        print(f"Engine Logic Error: {e}")
                        display_txt = "Engine Error"
                
                cv2.putText(img, display_txt, (30, h - 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)
                
                # Check if window was already destroyed by the auto-stop
                if st.session_state.shared_state.get("session_active", True):
                    try:
                        cv2.imshow("Trainer Native - Press 'q' to Quit", img)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except:
                        st_frame.image(img, channels="BGR")
                
                time.sleep(0.01)

            except Exception as loop_crash:
                print(f"Native Loop Crash: {loop_crash}")
                break # Ensure it completely breaks the loop on a crash
        
        # =========================================
        # 4. THE ULTIMATE ZOMBIE WINDOW KILLER
        # =========================================
        print("Workout complete or 'q' pressed. Destroying camera...")
        
        if cap is not None:
            cap.release()
            
        cv2.destroyAllWindows()
        
        # FORCE the operating system to process the close command before Streamlit refreshes
        for _ in range(10): 
            cv2.waitKey(10)
            
        try:
            native_landmarker.close()
        except:
            pass
            
        print("Camera destroyed safely. Checking goal...")
        
        # 5. Pop the balloons!
        if target_val > 0 and st.session_state.shared_state.get("reps", 0) >= target_val:
            print("Goal met! Rerunning Streamlit UI...")
            st.rerun()

else:
    webrtc_ctx = webrtc_streamer(
        key=f"coach-{active_ex}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: VideoProcessor(
            MODEL_PATH, engine, active_ex, lock, shared_state
        ),
        async_processing=True
    )

st.subheader(f"Demo: {active_ex}")
# Display your local demo video
v_file = DEMO_VIDEOS.get(active_ex)
if v_file and os.path.exists(v_file):
    st.video(v_file)
else:
    st.info("No demo video available for this exercise.")
            
# --- POST-WORKOUT DASHBOARD ---
if not st.session_state.shared_state.get("session_active", True) and st.session_state.shared_state.get("reps", 0) > 0:
    @st.dialog("Post-Workout Summary")
    def post_workout_dashboard():
        st.balloons()
        st.subheader("Workout Complete!")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Reps", st.session_state.shared_state.get("reps", 0))
        col2.metric("Total Time under Tension", f"{st.session_state.shared_state.get('total_tut', 0):.1f}s")
        col3.metric("Symmetry Score", f"{st.session_state.shared_state.get('symmetry_score', 100):.0f}%")
        
        depths = st.session_state.shared_state.get("depth_history", [])
        avg_depth = sum(depths)/len(depths) if depths else 0
        st.metric("Avg Depth Angle", f"{avg_depth:.1f}°")
        
        history = st.session_state.shared_state.get("session_history", [])
        if history:
            green_reps = len([r for r in history if r['category'] == 'Green'])
            yellow_reps = len([r for r in history if r['category'] == 'Yellow'])
            red_reps = len([r for r in history if r['category'] == 'Red'])
            
            st.markdown("### Rep Quality Breakdown")
            st.success(f"🟩 Perfect Form (Green): {green_reps}")
            st.warning(f"🟨 Needs Correction (Yellow): {yellow_reps}")
            st.error(f"🟥 Bad Form (Red): {red_reps}")
            
    post_workout_dashboard()
    # Reset so it doesn't pop up infinitely
    st.session_state.shared_state["reps"] = 0
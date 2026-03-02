import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import os
from streamlit_webrtc import webrtc_streamer, RTCConfiguration

# Explicit imports to prevent Namespace/Import Errors on Windows
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import av, time, threading, urllib.request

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

    def speak(self, text):
        current_time = time.time()
        
        # 1. Global Rate Limit: Don't speak too often (calm trainer)
        if current_time - self.last_time < self.min_interval:
            return

        # 2. Debounce: Don't repeat the EXACT same message too soon (handled by min_interval mainly, but kept for logic)
        if text == self.last_spoken and (current_time - self.last_time < self.cooldown):
            return
        
        self.last_spoken = text
        self.last_time = current_time
        
        # 3. Queue Clearing: Remove old pending messages so we only hear the NEWEST feedback
        with self.queue.mutex:
            self.queue.queue.clear()
            
        self.queue.put(text)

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
    st.session_state.shared_state = {"reps": 0, "timer": 0.0, "feedback": "Ready", "quality": 100}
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
def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    # Bare-bones framework for the callback
    try:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        
        # Engine processing logic will need to be adapted or simplified
        # For a nuclear reset, just returning the flipped frame is safest
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")
    except Exception as e:
        print(f"WebRTC Recv Error: {e}")
        return frame
        # Initialize PoseLandmarker INSIDE the class to ensure thread safety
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
        self.feedback_buffer = deque(maxlen=3) # Short history for faster response
        # Multi-person tracking
        self.locked_person_id = None
        self.hip_history = {}  # person_id: list of (x,y) hip midpoints
        self.max_history = 10
        self.rep_start_time = None
        self.last_rep_count = 0
        self.last_rep_quality = 100

        self.frame_count = 0
        self.last_results = None

    def draw_ui_text(self, img, text, pos, font_scale, color, thickness):
        # Draw shadow (black) for high contrast
        cv2.putText(img, text, (pos[0]+2, pos[1]+2), cv2.FONT_HERSHEY_DUPLEX, font_scale, (0, 0, 0), thickness+1, cv2.LINE_AA)
        # Draw main text
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness, cv2.LINE_AA)

    def recv(self, frame):
        try:
            self.frame_count += 1
            img = frame.to_ndarray(format="bgr24")
            img = cv2.flip(img, 1)
            h, w = img.shape[:2]

            # Use original image for pose detection
            if self.frame_count % 2 == 0:  # Process every 2nd frame for better tracking
                try:
                    ai_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_img)
                    timestamp_ms = int(time.time() * 1000)
                    self.last_results = self.pose_landmarker.detect_for_video(mp_image, timestamp_ms)
                except Exception as e:
                    print(f"MediaPipe Detection Error: {e}")
                    # Keep using last results if detection fails
            
            results = self.last_results

            if results and results.pose_landmarks:
                # Multi-person selection logic
                candidates = []
                current_person_ids = set()

                for idx, lm in enumerate(results.pose_landmarks):
                    # Calculate bounding box
                    x_coords = [l.x for l in lm]
                    y_coords = [l.y for l in lm]
                    bbox_width = max(x_coords) - min(x_coords)
                    bbox_height = max(y_coords) - min(y_coords)
                    bbox_area = bbox_width * bbox_height

                    # Calculate hip midpoint (avg of left/right hip: landmarks 23,24)
                    hip_x = (lm[23].x + lm[24].x) / 2
                    hip_y = (lm[23].y + lm[24].y) / 2

                    # Track hip history
                    person_id = idx  # Simple ID based on index, could be improved
                    current_person_ids.add(person_id)
                    if person_id not in self.hip_history:
                        self.hip_history[person_id] = []
                    self.hip_history[person_id].append((hip_x, hip_y))
                    if len(self.hip_history[person_id]) > self.max_history:
                        self.hip_history[person_id].pop(0)

                    # Calculate movement variance (lower is more stable)
                    if len(self.hip_history[person_id]) >= 3:
                        hip_positions = np.array(self.hip_history[person_id])
                        variance = np.var(hip_positions, axis=0).mean()
                    else:
                        variance = float('inf')  # High variance for new/short tracks

                    candidates.append({
                        'id': person_id,
                        'landmarks': lm,
                        'bbox_area': bbox_area,
                        'variance': variance,
                        'hip': (hip_x, hip_y)
                    })

                # Select best person
                if candidates:
                    # Prefer locked person if present and still in frame
                    if self.locked_person_id is not None and self.locked_person_id in current_person_ids:
                        try:
                            selected = next(c for c in candidates if c['id'] == self.locked_person_id)
                        except:
                            selected = candidates[0]
                            self.locked_person_id = selected['id']
                    else:
                        # Sort by bbox_area desc, then variance asc
                        candidates.sort(key=lambda c: (-c['bbox_area'], c['variance']))
                        selected = candidates[0]
                        self.locked_person_id = selected['id']

                    lm = selected['landmarks']

                    # Clean up absent persons
                    absent_ids = set(self.hip_history.keys()) - current_person_ids
                    for pid in absent_ids:
                        del self.hip_history[pid]
                    if self.locked_person_id not in current_person_ids:
                        self.locked_person_id = None
                else:
                    lm = None # Should not happen if results.pose_landmarks is true but just in case
                
                if lm:
                    if not is_user_fully_visible(lm):
                        feedback_line1 = "Stand back. Body not fully visible."
                        self.draw_ui_text(img, feedback_line1, (30, 60), 0.6, (0, 0, 255), 1)
                        # Continue processing anyway so reps can count if mostly visible


                    # --- EMA STABILIZATION ---
                    curr_pts = np.array([[l.x * w, l.y * h] for l in lm])
                    if self.prev_pts is None: self.prev_pts = curr_pts
                    else: self.prev_pts = (1 - self.alpha) * self.prev_pts + self.alpha * curr_pts
                    pts = self.prev_pts.astype(int)

                    # Minimalist Skeleton (Only draw visible parts)
                    conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
                    for s, e in conn:
                        if lm[s].visibility > 0.5 and lm[e].visibility > 0.5:
                            cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)
                    for i, p in enumerate(pts[11:29]):
                        if lm[i+11].visibility > 0.5:
                            cv2.circle(img, (p[0], p[1]), 3, (255, 255, 0), -1)

                    # --- ENGINE PROCESSING ---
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
                    
                    # --- STABILIZE FEEDBACK ---
                    self.feedback_buffer.append(feedback)
                    # Find most common feedback in buffer
                    if self.feedback_buffer:
                        stable_feedback = Counter(self.feedback_buffer).most_common(1)[0][0]
                    else:
                        stable_feedback = ""

                    # --- UPDATE SHARED STATE FOR MAIN UI ---
                    with self.lock:
                        if self.exercise_type == "Plank":
                            self.shared_state["timer"] = state.get('plank_timer', 0.0)
                        else:
                            if self.exercise_type == "Squats":
                                self.shared_state["reps"] = state.get('squat_count', 0)
                            elif self.exercise_type == "Bicep Curls":
                                self.shared_state["reps"] = state.get('bicep_curl_count', 0)
                            elif self.exercise_type == "Push-ups":
                                self.shared_state["reps"] = state.get('pushup_count', 0)
                        
                        # Update feedback if present
                        if stable_feedback:
                             self.shared_state["feedback"] = stable_feedback
                        else:
                             self.shared_state["feedback"] = ""
                        
                        # ---------------- PHASE 3: REP COMPLETION & LOGGING ----------------
                        current_reps = self.shared_state.get("reps", 0)

                        if current_reps > self.last_rep_count:
                            rep_end_time = time.time()

                            if self.rep_start_time:
                                rep_duration = rep_end_time - self.rep_start_time
                            else:
                                rep_duration = 1.5  # fallback safe value

                            min_angle = state.get("min_angle", 0)
                            max_angle = state.get("max_angle", 0)

                            authenticity_flag = not (rep_duration < 0.4 or rep_duration > 8.0)
                            self.last_rep_quality = quality_score
                            
                            label = "Expert"
                            if quality_score < 50: label = "Cheated"
                            elif quality_score < 85: label = "Partial"
                            
                            if self.engine.logger:
                                try:
                                    self.engine.logger.log_ml_rep(
                                        lm, 
                                        label,
                                        self.exercise_type,
                                        current_reps,
                                        rep_duration,
                                        state.get("min_angle", 0),
                                        state.get("max_angle", 0),
                                        quality_score,
                                        1.0,
                                        authenticity_flag
                                    )
                                except Exception as lg_err:
                                    print(f"Logging Error: {lg_err}")
                                
                            self.last_rep_count = current_reps
                            self.rep_start_time = None
                            self.shared_state["quality_score"] = self.last_rep_quality
            else:
                self.prev_pts = None # Reset smoothing if pose lost
                state = {} # Ensure local vars are defined
                angle = 0
                quality_score = 0
                stable_feedback = ""

            # Get Current Count or Time
            ex = self.exercise_type
            if ex == "Plank":
                display_value = f"TIME: {state.get('plank_timer', 0.0):.1f}s" if state else "TIME: 0.0s"
            else:
                if state:
                    count = state.get('squat_count', 0) if ex == "Squats" else \
                            state.get('bicep_curl_count', 0) if ex == "Bicep Curls" else \
                            state.get('pushup_count', 0)
                else:
                    count = 0
                display_value = f"REPS: {count}"

            # Feedback Timer Logic (Steady UI)
            if stable_feedback:
                self.display_feedback = stable_feedback
                self.feedback_expiry = time.time() + 2.0 # Show slightly longer

            # --- RENDER HUD ---
            # REPS or TIME (Top Left)
            self.draw_ui_text(img, display_value, (30, 50), 0.9, (59, 130, 246), 2)

            # QUALITY SCORE (Below REPS/TIME)
            if ex == "Plank":
                quality_display = f"FORM: {quality_score}/100" if state else "FORM: 100/100"
            else:
                q_val = quality_score if state else 100
                quality_display = f"Rep Quality: {q_val:.0f}%"
            self.draw_ui_text(img, quality_display, (30, 80), 0.7, (0, 255, 0) if q_val > 80 else (0, 165, 255), 2)

            # FEEDBACK (Bottom Center)
            if stable_feedback:
                # Trigger TTS
                try:
                    tts_engine.speak(stable_feedback)
                except:
                    pass
            
            if time.time() < self.feedback_expiry:
                # Color code: Green for "GOOD/COMPLETE", Orange for Errors
                f_color = (0, 255, 0) if any(x in self.display_feedback for x in ["GOOD", "COMPLETE"]) else (0, 165, 255)
                # Ensure width 'w' is available or use default
                t_size = cv2.getTextSize(self.display_feedback, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
                text_x = max(10, (w - t_size[0]) // 2)
                self.draw_ui_text(img, self.display_feedback, (text_x, h - 35), 0.7, f_color, 2)

            # --- DEBUG OVERLAY ---
            # Show live angle and state for debugging rep counting issues
            # We get 'angle' from engine but app.py only returns state, feedback, angle, score
            if state:
                angle_val = angle
                rep_state = state.get('rep_state', 'UNK')
            else:
                angle_val = 0
                rep_state = 'UNK'
                
            debug_txt = f"Angle: {angle_val:.1f} | State: {rep_state}"
            self.draw_ui_text(img, debug_txt, (10, h - 10), 0.5, (200, 200, 200), 1)

            return av.VideoFrame.from_ndarray(img, format="bgr24")
        
        except Exception as e:
            # Fatal error handling
            print(f"WebRTC Recv Error: {e}")
            return frame


# --- 5. MAIN UI LAYOUT ---
# Initialize selected exercise
if 'selected_exercise' not in st.session_state:
    st.session_state.selected_exercise = "Squats"

# Header
st.markdown('<div class="panel"><h1 style="text-align: center; font-size: 2.5rem;">Cureocity AI Fitness Trainer</h1><p style="text-align: center; font-size: 1.2rem; color: #9ca3af;">Your personal AI-powered fitness companion</p></div>', unsafe_allow_html=True)

# Exercise Selection
cols = st.columns(4)
for i, ex in enumerate(DEMO_VIDEOS.keys()):
    if cols[i].button(ex, use_container_width=True):
        st.session_state.selected_exercise = ex
        # Verified: Using modern st.rerun() for 1.38+
        st.rerun()

st.sidebar.markdown("---")
use_native = st.sidebar.checkbox("Run in Native Window (Fastest)", value=False, help="Uses a separate window for zero lag. Press 'q' in that window to quit.")

with st.sidebar.expander("Instructions"):
    st.markdown("""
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

left, right = st.columns([3, 1])
active_ex = st.session_state.selected_exercise

if use_native:
    with left:
        st.info("📷 Native Window Running... Check your taskbar if hidden.")
        st.warning("Press 'q' inside the camera window to stop.")
        
        stop_button = st.button("Stop Native Camera")
        
        if st.button("Start Native Camera"):
            cap = cv2.VideoCapture(0)
            
            # Re-init engine for local session
            local_engine = ExerciseEngine(logger=None)
            local_engine.current_exercise = active_ex
            
            # Load local landmarker for native mode
            # Initialize Native Landmarker
            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO
            )
            native_landmarker = vision.PoseLandmarker.create_from_options(options)

            st_frame = st.empty()
            
            frame_idx = 0
            while cap.isOpened():
                try:
                    ret, frame = cap.read()
                    if not ret: break
                    
                    frame_idx += 1
                    
                    # Flip for mirror effect
                    img = cv2.flip(frame, 1)
                    
                    # Skip detection every other frame for performance
                    if frame_idx % 2 != 0:
                        cv2.imshow("Trainer Native - Press 'q' to Quit", img)
                        if cv2.waitKey(1) & 0xFF == ord('q'): break
                        time.sleep(0.01)
                        continue

                    h, w = img.shape[:2]
                    
                    # AI Processing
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
                        
                        # Draw Skeleton (Only if visible)
                        points = []
                        for l in lm:
                            points.append((int(l.x * w), int(l.y * h)))
                        
                        conn = [(11,13), (13,15), (12,14), (14,16), (23,25), (25,27), (24,26), (26,28), (11,12), (23,24)]
                        for s, e in conn:
                            if lm[s].visibility > 0.5 and lm[e].visibility > 0.5:
                                cv2.line(img, points[s], points[e], (255, 255, 255), 2)
                        
                        # Engine
                        local_engine.current_exercise = active_ex
                        try:
                            state, feedback, angle, progress = local_engine.process(lm)
                            display_txt = f"{feedback} | {int(angle)} deg"
                            
                            # Progress Bar
                            cv2.rectangle(img, (50, 100), (50, 400), (200, 200, 200), 2)
                            bar_h = int(300 * (progress / 100))
                            cv2.rectangle(img, (50, 400 - bar_h), (50, 400), (0, 255, 0), -1)
                            
                        except Exception as e:
                            print(f"Engine Logic Error: {e}")
                            display_txt = "Engine Error"
                    
                    # UI Text
                    cv2.putText(img, display_txt, (30, h - 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)
                    
                    try:
                        cv2.imshow("Trainer Native - Press 'q' to Quit", img)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    except:
                        # Fallback
                        st_frame.image(img, channels="BGR")
                    
                    # Yield to UI
                    time.sleep(0.01)

                except Exception as loop_crash:
                    print(f"Native Loop Crash: {loop_crash}")
                    time.sleep(0.5)
            
            cap.release()
            cv2.destroyAllWindows()
            native_landmarker.close()

else:
    with left:
        try:
            RTC_CONFIG = RTCConfiguration({
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]},
                    {
                        "urls": [st.secrets["TURN_URL"]],
                        "username": st.secrets["TURN_USERNAME"],
                        "credential": st.secrets["TURN_PASSWORD"],
                    }
                ]
            })
        except Exception:
            # Fallback to standard STUN if secrets aren't set (Local Mode)
            RTC_CONFIG = RTCConfiguration({
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            })
        
        webrtc_streamer(
            key="cureocity-trainer",
            video_frame_callback=video_frame_callback,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration=RTC_CONFIG
        )

with right:
    st.subheader(f"Demo: {active_ex}")
    # Display your local demo video
    v_file = DEMO_VIDEOS.get(active_ex)
    if os.path.exists(v_file):
        st.video(v_file)
    else:
        st.error(f"Missing: {v_file}")
    
        # The simple video_frame_callback doesn't update shared_state, 
        # but we keep this loop for native mode or future logic
        if not use_native:
            while True:
                # Access shared state safely
                with lock:
                    curr_reps = shared_state.get("reps", 0)
                    curr_timer = shared_state.get("timer", 0.0)
                    curr_quality = shared_state.get("quality_score", 100) 
                    curr_feedback = shared_state.get("feedback", "")
                
                # Update UI
                if active_ex == "Plank":
                    rep_placeholder.metric("Timer", f"{curr_timer:.1f}s")
                else:
                    rep_placeholder.metric("Reps", f"{curr_reps}")
                
                qual_placeholder.metric("Rep Quality", f"{curr_quality:.0f}%")
                
                if curr_feedback:
                    feed_placeholder.info(f"{curr_feedback}")
                else:
                    feed_placeholder.empty()

                time.sleep(0.1) # Update rate 10Hz
        else:
             # Static initial display if not playing
             if active_ex == "Plank":
                 rep_placeholder.metric("Timer", "0.0s")
             else:
                 rep_placeholder.metric("Reps", "0")
             qual_placeholder.metric("Rep Quality", "0%")
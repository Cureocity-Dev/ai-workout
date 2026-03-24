import time
from collections import deque
from exercise_modules import process_squat, process_bicep, process_pushup, process_plank, ExerciseCounter

class FormQuality:
    def __init__(self): 
        self.score = 100
        self.active_errors = []  # NEW: Container for error messages
        
    def penalize(self, val, error_msg=None): 
        self.score = max(0, self.score - val)
        if error_msg and error_msg not in self.active_errors:
            self.active_errors.append(error_msg)

class ExerciseEngine:
    def __init__(self, logger=None):
        self.current_exercise, self.previous_exercise, self.logger = "Squats", None, logger
        self.quality, self.last_rep_quality = FormQuality(), 100
        self.state_data = {
            'squat_count': 0, 'bicep_curl_count': 0, 'pushup_count': 0,
            'plank_timer': 0.0, 'plank_start': None,
            'state': 'up',
            'down_counter': 0, 'up_counter': 0,
            'min_down_frames': 5, 'min_up_frames': 3,
            'rep_state': 'START', 'hold_counter': 0,
            'angle_history': deque(maxlen=5),
            'min_depth': float('inf'),
            'min_angle': float('inf'),
            'min_pushup_angle': 180,
            'last_time': time.time(),
            'last_angle': 0,
            'pose_lost_counter': 0,
            'session_active': False
        }
        self.reset_counters()
        self.gesture_start_time = None
        self.custom_exercises = {} # Stores the learned mechanics
        self.calib_frames_good = []
        self.calib_frames_bad = []
        self.calib_stage = "IDLE" 
        self.calib_rep_count = 0        # NEW: Track calibration reps
        self.calib_rep_state = "START"  # NEW: Track calibration state
        self.target_goal = 0  # NEW: Target Reps or Time to auto-stop

    def reset_counters(self):
        self.state_data['squat_counter'] = ExerciseCounter(0, 100)
        self.state_data['curl_counter'] = ExerciseCounter(160, 50)
        self.state_data['pushup_counter'] = ExerciseCounter(165, 120)
        self.state_data['plank_start'] = None

    def process(self, landmarks):
        # 0. Check for Exercise Switch
        if self.previous_exercise != self.current_exercise:
            self.state_data['session_active'] = False
            self.state_data['rep_state'], self.state_data['plank_start'] = 'START', None
            self.state_data['angle_history'].clear()
            self.reset_counters()
            self.previous_exercise = self.current_exercise

        # Handle Session Start Gesture
        if not self.state_data['session_active']:
            # Check for Hand Raise (Wrist above Nose)
            # Y decreases upwards. So Wrist Y < Nose Y
            nose_y = landmarks[0].y
            l_wrist_y = landmarks[15].y
            r_wrist_y = landmarks[16].y
            
            is_hand_raised = (l_wrist_y < nose_y) or (r_wrist_y < nose_y)
            
            if is_hand_raised:
                if self.gesture_start_time is None:
                    self.gesture_start_time = time.time()
                
                elapsed = time.time() - self.gesture_start_time
                if elapsed >= 2.0:
                    self.state_data['session_active'] = True
                    self.reset_counters() # Reset previous random reps
                    self.gesture_start_time = None
                    # Reset internal counts for display
                    self.state_data['squat_count'] = 0
                    self.state_data['bicep_curl_count'] = 0
                    self.state_data['pushup_count'] = 0
                    return self.state_data, "SESSION STARTED!", 0, 100
                else:
                    return self.state_data, f"Hold Hand Up: {2.0 - elapsed:.1f}s", 0, 0
            else:
                self.gesture_start_time = None
                return self.state_data, "Raise Hand to Start", 0, 0

        # Normal Processing


        # --- 1. NEW: AUTO-CALIBRATION RECORDER (REP-BASED) ---
        # --- 1. NEW: UI-BUTTON CALIBRATION (CTO PRESS/BURPEE FIX) ---
        if self.current_exercise == "Calibrate_New":
            
            if self.calib_stage == "IDLE":
                self.calib_frames_good = []
                self.calib_frames_bad = []
                self.calib_rep_count = 0
                self.calib_stage = "WAIT_GOOD"
                return self.state_data, "Use Sidebar to Start Rep 1", 0, 100

            elif self.calib_stage == "WAIT_GOOD":
                return self.state_data, f"Ready: PERFECT Rep {self.calib_rep_count + 1}/3. Click Start in Sidebar.", 0, 100
                
            elif self.calib_stage == "REC_GOOD":
                self.calib_frames_good.append(landmarks)
                return self.state_data, f"🔴 RECORDING PERFECT Rep {self.calib_rep_count + 1}... Click Finish when done.", 0, 100

            elif self.calib_stage == "WAIT_BAD":
                return self.state_data, f"Ready: BAD Rep {self.calib_rep_count + 1}/3. Click Start in Sidebar.", 0, 100
                
            elif self.calib_stage == "REC_BAD":
                self.calib_frames_bad.append(landmarks)
                return self.state_data, f"🔴 RECORDING BAD Rep {self.calib_rep_count + 1}... Click Finish when done.", 0, 100

            elif self.calib_stage == "PROCESS":
                from exercise_modules import auto_detect_exercise_mechanics
                config = auto_detect_exercise_mechanics(self.calib_frames_good, self.calib_frames_bad)
                self.custom_exercises["Temp_Custom"] = config 
                self.calib_stage = "DONE"
                return self.state_data, f"Learned! Primary Joint: {config['primary_joint']}", 0, 100
                
            elif self.calib_stage == "DONE":
                return self.state_data, "Calibration Complete! Switch exercise.", 0, 100

        # --- 2. NEW: CUSTOM EXERCISE ROUTER ---
        if self.current_exercise.startswith("Custom:"):
            ex_name = self.current_exercise.split("Custom:")[1]
            config = self.custom_exercises.get(ex_name)
            if config:
                from exercise_modules import process_custom_exercise
                res = process_custom_exercise(landmarks, self.state_data, self.quality, config, self.logger)
            else:
                return self.state_data, "Error: Config not found", 0, 0
                
        elif self.current_exercise == "Squats":
            res = process_squat(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Bicep Curls":
            res = process_bicep(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Push-ups":
            res = process_pushup(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Plank":
            state, feedback, angle, _ = process_plank(landmarks, self.state_data, self.quality)
            if self.logger:
                self.logger.log_ml_rep(landmarks, "Expert", self.current_exercise, 0, state.get('plank_timer'), angle, angle, 100, 1.0, True)
            return state, feedback, angle, 100
        else: 
            return self.state_data, "Select Exercise", 0, 0

        state, feedback, angle, depth_score = res
        if depth_score > 0: 
            # Continuous quality monitoring during movement (optional)
            pass

        # Check if count increased
        current_count = 0
        if self.current_exercise == "Squats": current_count = state.get('squat_count', 0)
        elif self.current_exercise == "Bicep Curls": current_count = state.get('bicep_curl_count', 0)
        elif self.current_exercise == "Push-ups": current_count = state.get('pushup_count', 0)
        elif self.current_exercise.startswith("Custom:"): current_count = state.get('custom_count', 0) 
        
        prev_count = self.state_data.get(f"{self.current_exercise}_last_logged", 0)
        
        if current_count > prev_count:
            # REP COMPLETED!
            self.last_rep_quality = self.quality.score 
            
            # --- Categorize Rep Storage ---
            if 'session_history' not in self.state_data:
                self.state_data['session_history'] = []
            
            category = "Red"
            if self.last_rep_quality > 80:
                category = "Green"
            elif self.last_rep_quality > 50:
                category = "Yellow"
                
            self.state_data['session_history'].append({"rep": current_count, "category": category})
            
        # Logging handled in app.py to prevent race conditions
        self.state_data[f"{self.current_exercise}_last_logged"] = current_count
        
        # --- FIX: Reset memory ONLY after a rep completes ---
        if current_count > prev_count:
            self.quality = FormQuality()

        # --- TARGET GOAL AUTO-STOP LOGIC ---
        if self.state_data.get('session_active', False) and self.target_goal > 0:
            current_val = 0
            ex = self.current_exercise
            if ex == "Plank":
                current_val = state.get('plank_timer', 0.0)
            elif ex == "Squats":
                current_val = state.get('squat_count', 0)
            elif ex == "Bicep Curls":
                current_val = state.get('bicep_curl_count', 0)
            elif ex == "Push-ups":
                current_val = state.get('pushup_count', 0)
            elif ex.startswith("Custom:"):
                current_val = state.get('custom_count', 0)
            
            # If they hit the target reps (or plank seconds), kill the session!
            if current_val >= self.target_goal:
                self.state_data['session_active'] = False
                final_score = int(self.last_rep_quality)
                feedback = f"SESSION ENDED. Congratulations! You completed your goal of {int(self.target_goal)} reps. Your final quality score was {final_score} percent."

        # --- PACK ERRORS INTO STATE ---
        if isinstance(state, dict):
            state["errors"] = self.quality.active_errors
            # FIX: Send the locked-in score to the frontend!
            state["final_score"] = getattr(self, 'last_rep_quality', 100)

        return state, feedback, angle, self.quality.score
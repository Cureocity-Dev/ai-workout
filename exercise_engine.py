import time
from collections import deque
from exercise_modules import (
    process_squat, process_bicep, process_pushup, process_plank, 
    ExerciseCounter, calculate_angle_3d, calculate_angle_2d
)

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
        self.target_goal = 0  
        # TIME-BASED CALIB PHASE
        self.calib_timer_start = None
        self.calib_phase = "PREP" # PREP -> REC -> NEXT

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
            
            # --- AUTOMATED TIME-BASED CALIBRATION ---
            if self.calib_stage == "IDLE":
                self.calib_frames_good = []
                self.calib_frames_bad = []
                self.calib_rep_count = 1
                self.calib_phase = "PREP"
                self.calib_timer_start = time.time()
                self.calib_stage = "RUNNING_GOOD"
                return self.state_data, "Calibration Starting...", 0, 100

            now = time.time()
            elapsed = now - self.calib_timer_start
            
            if self.calib_stage == "RUNNING_GOOD":
                if self.calib_phase == "PREP":
                    if elapsed >= 3.0:
                        self.calib_phase = "REC"
                        self.calib_timer_start = now
                    return self.state_data, f"READY: PERFECT Rep {self.calib_rep_count}/3 in {3.0 - elapsed:.1f}s", 0, 100
                
                elif self.calib_phase == "REC":
                    self.calib_frames_good.append(landmarks)
                    if elapsed >= 3.0:
                        if self.calib_rep_count < 3:
                            self.calib_phase = "PREP"
                            self.calib_rep_count += 1
                        else:
                            self.calib_stage = "RUNNING_BAD"
                            self.calib_phase = "PREP"
                            self.calib_rep_count = 1
                        self.calib_timer_start = now
                    return self.state_data, f"🔴 RECORDING PERFECT {self.calib_rep_count}/3... {3.0 - elapsed:.1f}s left", 0, 100

            elif self.calib_stage == "RUNNING_BAD":
                if self.calib_phase == "PREP":
                    if elapsed >= 3.0:
                        self.calib_phase = "REC"
                        self.calib_timer_start = now
                    return self.state_data, f"READY: BAD Rep {self.calib_rep_count}/3 in {3.0 - elapsed:.1f}s", 0, 100
                
                elif self.calib_phase == "REC":
                    self.calib_frames_bad.append(landmarks)
                    if elapsed >= 3.0:
                        if self.calib_rep_count < 3:
                            self.calib_phase = "PREP"
                            self.calib_rep_count += 1
                        else:
                            self.calib_stage = "PROCESS"
                        self.calib_timer_start = now
                    return self.state_data, f"🔴 RECORDING BAD {self.calib_rep_count}/3... {3.0 - elapsed:.1f}s left", 0, 100

            elif self.calib_stage == "PROCESS":
                from exercise_modules import auto_detect_exercise_mechanics
                config = auto_detect_exercise_mechanics(self.calib_frames_good, self.calib_frames_bad)
                self.custom_exercises["Temp_Custom"] = config 
                self.calib_stage = "DONE"
                return self.state_data, "Neural Analysis Complete!", 0, 100
                
            elif self.calib_stage == "DONE":
                return self.state_data, "Calibration Complete! Switch exercise.", 0, 100

        # --- 2. NEW: CUSTOM EXERCISE ROUTER ---
        if self.current_exercise.startswith("Custom:"):
            ex_name = self.current_exercise.split("Custom:")[1]
            config = self.custom_exercises.get(ex_name)
            if config:
                from exercise_modules import process_custom_exercise
                res = process_custom_exercise(landmarks, self.state_data, self.quality, config, self.logger)
                return res
            else:
                return self.state_data, "Error: Config not found", 0, 0
                
        elif self.current_exercise == "Squats":
            res = process_squat(landmarks, self.state_data, self.quality, self.logger)
            return res
        elif self.current_exercise == "Bicep Curls":
            res = process_bicep(landmarks, self.state_data, self.quality, self.logger)
            return res
        elif self.current_exercise == "Push-ups":
            res = process_pushup(landmarks, self.state_data, self.quality, self.logger)
            return res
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
        
        # --- METRIC TRACKING ---
        if current_count > prev_count:
            self.last_rep_quality = self.quality.score 
            
            # --- THE FIX: Use the captured PEAK depth, not the finishing angle ---
            actual_depth = state.get('last_rep_depth', angle)
            if 'depth_history' not in self.state_data: self.state_data['depth_history'] = []
            self.state_data['depth_history'].append(actual_depth)
            
            # --- Symmetry Logic ---
            if self.current_exercise == "Squats":
                l_k = calculate_angle_3d(landmarks[23], landmarks[25], landmarks[27])
                r_k = calculate_angle_3d(landmarks[24], landmarks[26], landmarks[28])
                diff = abs(l_k - r_k)
                symm = max(0, 100 - (diff * 2))
                self.state_data['symmetry_score'] = (0.7 * self.state_data.get('symmetry_score', 100)) + (0.3 * symm)
            elif self.current_exercise == "Bicep Curls":
                l_e = calculate_angle_2d(landmarks[11], landmarks[13], landmarks[15])
                r_e = calculate_angle_2d(landmarks[12], landmarks[14], landmarks[16])
                diff = abs(l_e - r_e)
                symm = max(0, 100 - (diff * 1.5))
                self.state_data['symmetry_score'] = (0.7 * self.state_data.get('symmetry_score', 100)) + (0.3 * symm)
            
            # --- THE FIX: Precise TUT Accumulation ---
            # Instead of total elapsed time, we only add the actual duration of the movement phase
            rep_duration = time.time() - self.state_data.get('rep_start_time', time.time())
            # Cap at 10s per rep to prevent runaway values if AI loses tracking
            rep_duration = min(rep_duration, 10.0) 
            self.state_data['total_tut'] = self.state_data.get('total_tut', 0.0) + rep_duration
            
            # Reset for next rep
            self.state_data['rep_start_time'] = None 
            self.state_data[f"{self.current_exercise}_last_logged"] = current_count

            # --- Categorize Rep Storage ---
            if 'session_history' not in self.state_data:
                self.state_data['session_history'] = []
            
            category = "Red"
            if self.last_rep_quality > 80:
                category = "Green"
            elif self.last_rep_quality > 50:
                category = "Yellow"
                
            self.state_data['session_history'].append({"rep": current_count, "category": category})
            
            self.quality = FormQuality()
        
        # --- THE FIX: Smart Start Trigger ---
        # Start the clock only when the user actually begins moving (leaves the 165+ degree resting zone)
        if self.state_data.get('rep_start_time') is None and angle < 160:
            self.state_data['rep_start_time'] = time.time()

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
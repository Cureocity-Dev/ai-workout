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

        self.quality = FormQuality()

        # --- 1. NEW: AUTO-CALIBRATION RECORDER (REP-BASED) ---
        if self.current_exercise == "Calibrate_New":
            if self.calib_stage == "IDLE":
                self.calib_frames_good, self.calib_frames_bad = [], []
                self.calib_rep_count = 0
                self.calib_rep_state = "START"
                self.calib_stage = "RECORD_GOOD"
                return self.state_data, "Do 3 PERFECT Reps", 0, 100
                
            elif self.calib_stage == "RECORD_GOOD" or self.calib_stage == "RECORD_BAD":
                # Pick the list we are currently recording into
                target_list = self.calib_frames_good if self.calib_stage == "RECORD_GOOD" else self.calib_frames_bad
                target_list.append(landmarks)
                
                current_angle = 0
                
                # We need at least 15 frames (~0.5 seconds) to figure out what joint is moving
                if len(target_list) > 15:
                    from exercise_modules import get_joint_angle, auto_detect_exercise_mechanics
                    
                    # Run a quick check to see what joint is moving the most SO FAR
                    temp_config = auto_detect_exercise_mechanics(target_list, [])
                    active_joint = temp_config["primary_joint"]
                    
                    # We just need Range of motion returned temporarily from the module.
                    j_min = min([get_joint_angle(lm, active_joint) for lm in target_list])
                    j_max = max([get_joint_angle(lm, active_joint) for lm in target_list])
                    rom = j_max - j_min
                    
                    # If they have moved a joint more than 30 degrees, start tracking reps!
                    if rom > 30:
                        current_angle = get_joint_angle(landmarks, active_joint)
                        
                        # Find their current max and min to normalize the rep progress (0.0 to 1.0)
                        progress = (current_angle - j_min) / (j_max - j_min + 1e-6)
                        
                        # Simple cycle detection (Goes past 75%, then returns below 25%)
                        if self.calib_rep_state == "START" and progress > 0.75:
                            self.calib_rep_state = "MID"
                        elif self.calib_rep_state == "MID" and progress < 0.25:
                            self.calib_rep_state = "START"
                            self.calib_rep_count += 1

                # Check if they reached the 3 rep goal
                if self.calib_rep_count >= 3:
                    if self.calib_stage == "RECORD_GOOD":
                        self.calib_stage = "RECORD_BAD"
                        self.calib_rep_count = 0 # Reset counter for the bad reps
                        self.calib_rep_state = "START"
                        return self.state_data, "Now do 3 BAD/SHALLOW Reps", 0, 100
                    else:
                        self.calib_stage = "PROCESS"
                        return self.state_data, "Processing Data...", 0, 100
                
                # UI Display updates dynamically as they do reps
                phase_name = "PERFECT" if self.calib_stage == "RECORD_GOOD" else "BAD/SHALLOW"
                return self.state_data, f"Do 3 {phase_name} Reps (Done: {self.calib_rep_count}/3)", current_angle, 100
                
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
                return process_custom_exercise(landmarks, self.state_data, self.quality, config, self.logger)
            return self.state_data, "Error: Config not found", 0, 0

        if self.current_exercise == "Squats":
            res = process_squat(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Bicep Curls":
            res = process_bicep(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Push-ups":
            res = process_pushup(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Plank":
            state, feedback, angle, _ = process_plank(landmarks, self.state_data, self.quality)
            if self.logger:
                # Plank logging handled differently usually, but let's log attempts
                self.logger.log_ml_rep(landmarks, "Expert", self.current_exercise, 0, state.get('plank_timer'), angle, angle, 100, 1.0, True)
            return state, feedback, angle, 100
        else: return self.state_data, "Select Exercise", 0, 0

        state, feedback, angle, depth_score = res
        if depth_score > 0: 
            # Continuous quality monitoring during movement (optional)
            pass

        # Check if count increased
        current_count = 0
        if self.current_exercise == "Squats": current_count = state.get('squat_count', 0)
        elif self.current_exercise == "Bicep Curls": current_count = state.get('bicep_curl_count', 0)
        elif self.current_exercise == "Push-ups": current_count = state.get('pushup_count', 0)
        
        prev_count = self.state_data.get(f"{self.current_exercise}_last_logged", 0)
        
        if current_count > prev_count:
            # REP COMPLETED!
            # The quality object has just been penalized in 'exercise_modules' 
            # so 'self.quality.score' holds the final score for this rep.
            self.last_rep_quality = self.quality.score 
            
            # Logging handled in app.py to prevent race conditions
            pass
        self.state_data[f"{self.current_exercise}_last_logged"] = current_count

        # --- NEW: TARGET GOAL AUTO-STOP LOGIC ---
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
                feedback = "SESSION ENDED"

        # --- PACK ERRORS INTO STATE ---
        if isinstance(state, dict):
            state["errors"] = self.quality.active_errors

        return state, feedback, angle, self.last_rep_quality
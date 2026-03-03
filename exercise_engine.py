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
            self.last_rep_quality = (depth_score + self.quality.score) / 2
            
            # Label Assignment Logic
            label = "Expert"
            if self.last_rep_quality < 50:
                label = "Cheated"
            elif self.last_rep_quality < 85:
                label = "Partial"
                
            # Log Data if rep completed (which usually happens when depth_score > 0 is returned at end of rep)
            # But process_squat returns depth_score continuously? 
            # No, looking at exercise_modules, it returns `sm_progress`.
            # Wait, `process_squat` returns `reps, fb, sm_progress`.
            # `sm_progress` is NOT depth score. It's 0-100 progress.
            # We need to capture the MOMENT the rep counts to log it once.
            
            # Check if count increased
            current_count = 0
            if self.current_exercise == "Squats": current_count = state.get('squat_count', 0)
            elif self.current_exercise == "Bicep Curls": current_count = state.get('bicep_curl_count', 0)
            elif self.current_exercise == "Push-ups": current_count = state.get('pushup_count', 0)
            
            prev_count = self.state_data.get(f"{self.current_exercise}_last_logged", 0)
            
            if current_count > prev_count:
                # Logging moved to app.py to prevent race conditions
                pass
            self.state_data[f"{self.current_exercise}_last_logged"] = current_count

        # --- NEW: PACK ERRORS INTO STATE ---
        if isinstance(state, dict):
            state["errors"] = self.quality.active_errors

        return state, feedback, angle, self.last_rep_quality
from collections import deque
from exercise_modules import process_squat, process_bicep, process_pushup, process_plank

class FormQuality:
    def __init__(self):
        self.score = 100

    def penalize(self, value):
        self.score = max(0, self.score - value)

class ExerciseEngine:
    def __init__(self, logger=None):
        self.current_exercise = "Squats"
        self.previous_exercise = None
        self.quality = FormQuality()
        self.last_rep_quality = 100
        self.logger = logger
        self.state_data = {
            'squat_count': 0, 'bicep_curl_count': 0, 'pushup_count': 0,
            'plank_timer': 0.0, 'plank_start': None,
            'rep_state': 'START',
            'hold_counter': 0,
            'angle_history': deque(maxlen=5),
            'pose_lost_counter': 0,
            'min_depth': float('inf'),
            'min_angle': float('inf'),
            'min_elbow_angle': float('inf')
        }

    def process(self, landmarks):
        if self.previous_exercise != self.current_exercise:
            self.state_data['rep_state'] = 'START'
            self.state_data['angle_history'].clear()
            self.state_data['plank_start'] = None
            self.previous_exercise = self.current_exercise

        self.quality = FormQuality()

        if self.current_exercise == "Squats":
            state, feedback, angle, depth_score = process_squat(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Bicep Curls":
            state, feedback, angle, depth_score = process_bicep(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Push-ups":
            state, feedback, angle, depth_score = process_pushup(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Plank":
            state, feedback, angle, depth_score = process_plank(landmarks, self.state_data, self.quality)
            return state, feedback, angle, self.quality.score
        else:
            return self.state_data, "Select Exercise", 0, 100

        if depth_score > 0:
            self.last_rep_quality = (depth_score + self.quality.score) / 2
        
        return state, feedback, angle, self.last_rep_quality
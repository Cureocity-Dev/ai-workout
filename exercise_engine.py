from collections import deque
from exercise_modules import process_squat, process_bicep, process_pushup, process_plank

class FormQuality:
    def __init__(self): self.score = 100
    def penalize(self, val): self.score = max(0, self.score - val)

class ExerciseEngine:
    def __init__(self, logger=None):
        self.current_exercise, self.previous_exercise, self.logger = "Squats", None, logger
        self.quality, self.last_rep_quality = FormQuality(), 100
        self.state_data = {
            'squat_count': 0, 'bicep_curl_count': 0, 'pushup_count': 0,
            'plank_timer': 0.0, 'plank_start': None, 'rep_state': 'START',
            'angle_history': deque(maxlen=5), 'min_depth': float('inf')
        }

    def process(self, landmarks):
        if self.previous_exercise != self.current_exercise:
            self.state_data['rep_state'], self.state_data['plank_start'] = 'START', None
            self.state_data['angle_history'].clear()
            self.previous_exercise = self.current_exercise

        self.quality = FormQuality()
        if self.current_exercise == "Squats":
            res = process_squat(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Bicep Curls":
            res = process_bicep(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Push-ups":
            res = process_pushup(landmarks, self.state_data, self.quality, self.logger)
        elif self.current_exercise == "Plank":
            state, feedback, angle, _ = process_plank(landmarks, self.state_data, self.quality)
            return state, feedback, angle, self.quality.score
        else: return self.state_data, "Select Exercise", 0, 100

        state, feedback, angle, depth_score = res
        if depth_score > 0: self.last_rep_quality = (depth_score + self.quality.score) / 2
        return state, feedback, angle, self.last_rep_quality
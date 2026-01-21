from collections import deque
from exercise_modules import process_squat, process_bicep, process_pushup, process_plank

class FormQuality:
    def __init__(self):
        self.score = 100

    def penalize(self, value):
        self.score = max(0, self.score - value)

class ExerciseEngine:
    def __init__(self):
        self.current_exercise = "Squats"
        self.quality = FormQuality()
        self.last_rep_quality = 0  # Store quality of last completed rep
        self.state_data = {
            'squat_count': 0, 'bicep_curl_count': 0, 'pushup_count': 0,
            'plank_timer': 0.0, 'plank_start': None,
            'state': 'up',
            'down_counter': 0, 'up_counter': 0,
            'min_down_frames': 5, 'min_up_frames': 3,
            'rep_state': 'START', 'hold_counter': 0,
            'angle_history': deque(maxlen=5)  # Use a deque for efficient fixed-size storage
        }

    def process(self, landmarks):
        if self.current_exercise == "Squats":
            self.quality = FormQuality()  # Reset quality for each rep or session
            state, feedback, angle, depth_score = process_squat(landmarks, self.state_data, self.quality)
            if depth_score > 0:  # Rep completed
                self.last_rep_quality = (depth_score + self.quality.score) / 2
            self.state_data['quality_score'] = self.last_rep_quality
            self.state_data['warnings'] = feedback
            return state, feedback, angle, self.last_rep_quality
        elif self.current_exercise == "Bicep Curls":
            quality = FormQuality()
            state, feedback, angle, depth_score = process_bicep(landmarks, self.state_data, quality)
            if depth_score > 0:  # Rep completed
                self.last_rep_quality = (depth_score + quality.score) / 2
            self.state_data['quality_score'] = self.last_rep_quality
            self.state_data['warnings'] = feedback
            return state, feedback, angle, self.last_rep_quality
        elif self.current_exercise == "Push-ups":
            quality = FormQuality()
            state, feedback, angle, depth_score = process_pushup(landmarks, self.state_data, quality)
            if depth_score > 0:  # Rep completed
                self.last_rep_quality = (depth_score + quality.score) / 2
            self.state_data['quality_score'] = self.last_rep_quality
            self.state_data['warnings'] = feedback
            return state, feedback, angle, self.last_rep_quality
        elif self.current_exercise == "Plank":
            quality = FormQuality()
            state, feedback, angle, depth_score = process_plank(landmarks, self.state_data, quality)
            # For Plank, use alignment_score (form score) since there's no depth
            self.state_data['quality_score'] = quality.score
            self.state_data['warnings'] = feedback
            return state, feedback, angle, quality.score
        self.state_data['quality_score'] = 100
        self.state_data['warnings'] = ""
        return self.state_data, "", 0, 100

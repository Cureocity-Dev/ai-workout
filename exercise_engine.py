from exercise_modules import process_squat, process_bicep, process_pushup, process_plank

class ExerciseEngine:
    def __init__(self):
        self.current_exercise = "Squats"
        self.state_data = {
            'squat_count': 0, 'bicep_curl_count': 0, 'pushup_count': 0,
            'plank_timer': 0.0, 'plank_start': None,
            'state': 'up',
            'down_counter': 0, 'up_counter': 0,
            'min_down_frames': 5, 'min_up_frames': 3
        }

    def process(self, landmarks):
        if self.current_exercise == "Squats":
            return process_squat(landmarks, self.state_data)
        elif self.current_exercise == "Bicep Curls":
            return process_bicep(landmarks, self.state_data)
        elif self.current_exercise == "Push-ups":
            return process_pushup(landmarks, self.state_data)
        elif self.current_exercise == "Plank":
            return process_plank(landmarks, self.state_data)
        return self.state_data, "", 0

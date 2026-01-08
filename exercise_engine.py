from exercise_modules import process_squat, process_bicep, process_pushup

class ExerciseEngine:
    def __init__(self):
        self.current_exercise = "squat"
        self.state_data = {
            'squat_count': 0,
            'state': 'up',
            'down_counter': 0,
            'min_down_frames': 5,
            'min_up_frames': 3
        }

    def process(self, landmarks):
        if self.current_exercise == "squat":
            return process_squat(landmarks, self.state_data)
        elif self.current_exercise == "bicep":
            return process_bicep(landmarks, self.state_data)
        elif self.current_exercise == "pushup":
            return process_pushup(landmarks, self.state_data)
        else:
            raise ValueError(f"Unsupported exercise: {self.current_exercise}")

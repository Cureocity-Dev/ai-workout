import csv
import os
import time
from phase3_logger import WorkoutLogger

class MLDatasetBuilder(WorkoutLogger):
    def __init__(self, filename="cureocity_ml_dataset.csv"):
        super().__init__(filename)
        self.landmark_headers = []
        for i in range(33):
            self.landmark_headers.extend([f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_v"])

        # Check if file is empty to write full ML headers
        if not os.path.exists(self.filename) or os.path.getsize(self.filename) < 100:
            with open(self.filename, mode="w", newline="") as f:
                writer = csv.writer(f)
                headers = ["timestamp", "exercise", "rep_number", "duration", "min_ang", "max_ang", "quality", "conf", "auth"]
                writer.writerow(headers + self.landmark_headers)

    def log_ml_rep(self, landmarks, *args):
        # Flatten row: timestamp + metrics + landmarks
        row = [round(time.time() - self.start_time, 2)] + list(args)
        for lm in landmarks:
            row.extend([round(lm.x, 4), round(lm.y, 4), round(lm.z, 4), round(lm.visibility, 4)])
        
        with open(self.filename, mode="a", newline="") as f:
            csv.writer(f).writerow(row)
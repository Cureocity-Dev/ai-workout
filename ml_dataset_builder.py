import csv
import os
import time
from phase3_logger import WorkoutLogger

class MLDatasetBuilder(WorkoutLogger):
    def __init__(self, participant_id="Tester_01"):
        os.makedirs("harvested_data", exist_ok=True)
        timestamp = int(time.time())
        filename = f"harvested_data/{participant_id}_{timestamp}.csv"
        super().__init__(filename)
        self.filename = filename
        self.landmark_headers = []
        for i in range(33):
            self.landmark_headers.extend([f"lm{i}_x", f"lm{i}_y", f"lm{i}_z", f"lm{i}_v"])

        # Check if file is empty to write full ML headers
        if not os.path.exists(self.filename) or os.path.getsize(self.filename) < 100:
            with open(self.filename, mode="w", newline="") as f:
                writer = csv.writer(f)
                headers = ["timestamp", "exercise", "rep_number", "duration", "min_ang", "max_ang", "quality", "conf", "auth", "ground_truth_label"]
                writer.writerow(headers + self.landmark_headers)

    def log_ml_rep(self, landmarks, label, *args):
        # 1. Z-Noise & Visibility Filter
        # Reject frames where critical landmarks have low confidence or impossible Z-depth
        # Critical landmarks: Nose(0), Shoulders(11,12), Hips(23,24), Ankles(27,28)
        critical_indices = [0, 11, 12, 23, 24, 27, 28]
        for idx in critical_indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                if lm.visibility < 0.5:
                    print(f"[DATASET] Skipped: Low visibility for LM {idx}")
                    return
                if abs(lm.z) > 2.0: # Impossible depth value (usually noise)
                    print(f"[DATASET] Skipped: High Z-Noise for LM {idx} ({lm.z})")
                    return

        # Flatten row: timestamp + output_label + metrics + landmarks
        row = [round(time.time() - self.start_time, 2)] + list(args) + [label]
        # Wait, the headers were: [timestamp, exercise, rep_number, duration, min_ang, max_ang, quality, conf, auth, label]
        # args usually contains: exercise, rep_number, duration, min_ang, max_ang, quality, conf, auth
        # So structure is: [time] + [*args] + [label] + [landmarks...]
        
        # Let's align args:
        # Caller calls: log_ml_rep(lm, exercise, rep, dur, min, max, qual, conf, auth)
        # So *args is the list of metrics.
        # My row construction: [time] + list(args) + [label]
        
        lm_data = []
        for lm in landmarks:
            lm_data.extend([round(lm.x, 4), round(lm.y, 4), round(lm.z, 4), round(lm.visibility, 4)])
            
        final_row = [round(time.time() - self.start_time, 2)] + list(args) + [label] + lm_data
        
        with open(self.filename, mode="a", newline="") as f:
            csv.writer(f).writerow(final_row)
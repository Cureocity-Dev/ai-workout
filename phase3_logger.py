import csv
import time
import os

class WorkoutLogger:
    def __init__(self, filename="workout_session_log.csv"):
        self.filename = filename
        self.start_time = time.time()

        if not os.path.exists(self.filename):
            with open(self.filename, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "exercise",
                    "rep_number",
                    "rep_duration_sec",
                    "min_joint_angle",
                    "max_joint_angle",
                    "quality_score",
                    "in_frame_confidence",
                    "authenticity_flag"
                ])

    def log_rep(
        self,
        exercise,
        rep_number,
        rep_duration,
        min_angle,
        max_angle,
        quality_score,
        in_frame_confidence,
        authenticity_flag
    ):
        with open(self.filename, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                round(time.time() - self.start_time, 2),
                exercise,
                rep_number,
                round(rep_duration, 2),
                round(min_angle, 1),
                round(max_angle, 1),
                round(quality_score, 2),
                round(in_frame_confidence, 2),
                authenticity_flag
            ])
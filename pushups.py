import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import av

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

class PushupVideoProcessor:
    def __init__(self):
        self.pushup_count = 0
        self.state = "up"
        self.down_counter = 0  # Counter for frames in down position
        self.up_counter = 0    # Counter for frames in up position
        self.min_down_frames = 10  # Minimum frames to be considered a valid down position
        self.min_up_frames = 5    # Minimum frames to be considered back up

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        # Create mp.Image from numpy array
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # Detect pose landmarks (assuming pose_landmarker is initialized elsewhere)
        results = pose_landmarker.detect(mp_image)

        feedback_message = ""
        elbow_angle_display = ""

        if results.pose_landmarks:
            # Draw landmarks
            landmarks = []
            for landmark in results.pose_landmarks[0]:
                x = int(landmark.x * img.shape[1])
                y = int(landmark.y * img.shape[0])
                landmarks.append((x, y))
                cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

            # Draw connections (skeleton)
            pose_connections = [
                (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),  # Left arm
                (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),  # Right arm
                (11, 23), (12, 24), (23, 24),  # Shoulders to hips
                (23, 25), (25, 27), (27, 29), (29, 31),  # Left leg
                (24, 26), (26, 28), (28, 30), (30, 32),  # Right leg
                (23, 24)  # Hips
            ]
            for connection in pose_connections:
                start_idx, end_idx = connection
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    cv2.line(img, landmarks[start_idx], landmarks[end_idx], (255, 255, 255), 2)

            lm = results.pose_landmarks[0]

            # Calculate elbow angles for both arms and average
            left_shoulder = [lm[11].x, lm[11].y]  # LEFT_SHOULDER
            left_elbow = [lm[13].x, lm[13].y]    # LEFT_ELBOW
            left_wrist = [lm[15].x, lm[15].y]    # LEFT_WRIST

            right_shoulder = [lm[12].x, lm[12].y]  # RIGHT_SHOULDER
            right_elbow = [lm[14].x, lm[14].y]    # RIGHT_ELBOW
            right_wrist = [lm[16].x, lm[16].y]    # RIGHT_WRIST

            left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
            elbow_angle = (left_elbow_angle + right_elbow_angle) / 2

            elbow_angle_display = f"Elbow Angle: {elbow_angle:.1f}°"

            # REP COUNTING with stricter thresholds and frame counting
            if elbow_angle < 90:  # Stricter down threshold (arms bent)
                self.down_counter += 1
                self.up_counter = 0
                if self.down_counter >= self.min_down_frames and self.state == "up":
                    self.state = "down"
                    feedback_message = "Good depth!"
            elif elbow_angle > 160:  # Stricter up threshold (arms extended)
                self.up_counter += 1
                self.down_counter = 0
                if self.up_counter >= self.min_up_frames and self.state == "down":
                    self.pushup_count += 1
                    self.state = "up"
                    feedback_message = "Nice push-up!"
            else:
                # Reset counters if angle is in middle range
                self.down_counter = 0
                self.up_counter = 0

        else:
            feedback_message = "No pose detected"
            self.down_counter = 0
            self.up_counter = 0

        # Display info on frame
        cv2.putText(img, f"Push-ups: {self.pushup_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, f"State: {self.state}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(img, elbow_angle_display, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img, feedback_message, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

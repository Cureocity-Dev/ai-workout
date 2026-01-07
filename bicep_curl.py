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

class BicepCurlVideoProcessor:
    def __init__(self, pose_landmarker):
        self.pose_landmarker = pose_landmarker
        self.bicep_curl_count = 0
        self.state = "down"  # Start assuming arms are bent (down position for curls)
        self.down_counter = 0  # Counter for frames in down position (arms bent)
        self.up_counter = 0    # Counter for frames in up position (arms extended)
        self.min_down_frames = 10  # Minimum frames to be considered a valid down position
        self.min_up_frames = 5    # Minimum frames to be considered back up
        self.prev_landmarks = None  # For smoothing
        self.smoothing_factor = 0.9  # Increased smoothing for better stability
        self.landmark_buffer = []  # Buffer for temporal smoothing
        self.buffer_size = 10  # Increased buffer size for better averaging
        self.min_visibility = 0.7  # Minimum landmark visibility threshold

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        # Create mp.Image from numpy array
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # Detect pose landmarks
        results = self.pose_landmarker.detect(mp_image)

        feedback_message = ""
        elbow_angle_display = ""

        if results.pose_landmarks:
            # Get raw landmarks
            raw_landmarks = []
            for landmark in results.pose_landmarks[0]:
                x = landmark.x * img.shape[1]
                y = landmark.y * img.shape[0]
                raw_landmarks.append((x, y))

            # Apply exponential smoothing to reduce shivering
            if self.prev_landmarks is None:
                self.prev_landmarks = raw_landmarks.copy()
            else:
                for i in range(len(raw_landmarks)):
                    prev_x, prev_y = self.prev_landmarks[i]
                    curr_x, curr_y = raw_landmarks[i]
                    smoothed_x = self.smoothing_factor * prev_x + (1 - self.smoothing_factor) * curr_x
                    smoothed_y = self.smoothing_factor * prev_y + (1 - self.smoothing_factor) * curr_y
                    self.prev_landmarks[i] = (smoothed_x, smoothed_y)

            # Add to buffer for temporal averaging
            self.landmark_buffer.append(self.prev_landmarks.copy())
            if len(self.landmark_buffer) > self.buffer_size:
                self.landmark_buffer.pop(0)

            # Use temporal averaging if buffer is full
            if len(self.landmark_buffer) == self.buffer_size:
                averaged_landmarks = []
                for i in range(len(self.prev_landmarks)):
                    avg_x = sum([frame[i][0] for frame in self.landmark_buffer]) / self.buffer_size
                    avg_y = sum([frame[i][1] for frame in self.landmark_buffer]) / self.buffer_size
                    averaged_landmarks.append((avg_x, avg_y))
                landmarks = [(int(x), int(y)) for x, y in averaged_landmarks]
            else:
                landmarks = [(int(x), int(y)) for x, y in self.prev_landmarks]

            # Convert to integer coordinates for drawing
            landmarks = [(int(x), int(y)) for x, y in self.prev_landmarks]

            # Draw landmarks
            for x, y in landmarks:
                cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

            # Draw connections (focus on upper body for bicep curls) - only draw if landmarks are stable
            pose_connections = [
                (11, 12), (11, 13), (13, 15),  # Left arm (main connections)
                (12, 14), (14, 16),  # Right arm (main connections)
                (11, 23), (12, 24), (23, 24),  # Shoulders to hips (torso)
                (9, 10), (9, 11), (10, 12),  # Head and neck
            ]
            for connection in pose_connections:
                start_idx, end_idx = connection
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    # Only draw connection if both points are within reasonable distance (not jumping)
                    start_point = landmarks[start_idx]
                    end_point = landmarks[end_idx]
                    distance = np.sqrt((start_point[0] - end_point[0])**2 + (start_point[1] - end_point[1])**2)
                    if distance < img.shape[1] * 0.5:  # Max reasonable distance
                        cv2.line(img, start_point, end_point, (255, 255, 255), 2)

            # Add visual feedback for stability
            stability_text = "Stable" if len(self.landmark_buffer) == self.buffer_size else "Stabilizing..."
            cv2.putText(img, f"Stability: {stability_text}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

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

            # REP COUNTING for bicep curls: down when arms are bent (low angle), up when extended (high angle)
            if elbow_angle < 85:  # Arms bent (down position) - more relaxed threshold
                self.down_counter += 1
                self.up_counter = 0
                if self.down_counter >= self.min_down_frames and self.state == "up":
                    self.state = "down"
                    feedback_message = "Good contraction!"
            elif elbow_angle > 130:  # Arms extended (up position) - more relaxed threshold
                self.up_counter += 1
                self.down_counter = 0
                if self.up_counter >= self.min_up_frames and self.state == "down":
                    self.bicep_curl_count += 1
                    self.state = "up"
                    feedback_message = "Nice curl!"
            else:
                # Reset counters if angle is in middle range
                self.down_counter = 0
                self.up_counter = 0

        else:
            feedback_message = "No pose detected"
            self.down_counter = 0
            self.up_counter = 0

        # Display info on frame
        # Add background for rep count
        rep_text = f"Reps: {self.bicep_curl_count}"
        (text_width, text_height), _ = cv2.getTextSize(rep_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(img, (5, 5), (15 + text_width, 15 + text_height), (0, 0, 0), -1)  # Black background
        cv2.putText(img, rep_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(img, f"State: {self.state}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(img, elbow_angle_display, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img, feedback_message, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

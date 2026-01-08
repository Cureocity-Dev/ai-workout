import cv2
import numpy as np
import mediapipe as mp
import av
from exercise_modules import process_bicep, calculate_angle

class BicepCurlVideoProcessor:
    def __init__(self, pose_landmarker):
        self.pose_landmarker = pose_landmarker
        self.bicep_curl_count = 0
        self.state = "up"
        self.landmark_buffer = []
        self.buffer_size = 10
        self.smoothing_factor = 0.9
        self.prev_landmarks = None

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        results = self.pose_landmarker.detect(mp_image)

        feedback_message = ""
        if results.pose_landmarks:
            raw_landmarks = []
            for landmark in results.pose_landmarks[0]:
                raw_landmarks.append((landmark.x * img.shape[1], landmark.y * img.shape[0]))

            if self.prev_landmarks is None: self.prev_landmarks = raw_landmarks.copy()
            else:
                for i in range(len(raw_landmarks)):
                    self.prev_landmarks[i] = (self.smoothing_factor * self.prev_landmarks[i][0] + (1 - self.smoothing_factor) * raw_landmarks[i][0],
                                              self.smoothing_factor * self.prev_landmarks[i][1] + (1 - self.smoothing_factor) * raw_landmarks[i][1])

            landmarks = [(int(x), int(y)) for x, y in self.prev_landmarks]

            # REFINED CLINICAL VISUALS
            for x, y in landmarks:
                cv2.circle(img, (x, y), 5, (255, 255, 0), -1) 
            connections = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24)]
            for s, e in connections:
                cv2.line(img, landmarks[s], landmarks[e], (255, 255, 255), 3) 

            state_data = {'bicep_curl_count': self.bicep_curl_count, 'state': self.state, 'down_counter': 0, 'up_counter': 0, 'min_down_frames': 5, 'min_up_frames': 3}
            state_data, feedback_message, _ = process_bicep(results.pose_landmarks[0], state_data)
            self.bicep_curl_count = state_data['bicep_curl_count']
            self.state = state_data['state']

        # HUD Overlay
        cv2.rectangle(img, (0, 0), (240, 75), (59, 130, 246), -1) 
        cv2.putText(img, f"REPS: {self.bicep_curl_count}", (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 3)
        if feedback_message:
             cv2.putText(img, feedback_message, (10, img.shape[0]-35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        return av.VideoFrame.from_ndarray(img, format="bgr24")
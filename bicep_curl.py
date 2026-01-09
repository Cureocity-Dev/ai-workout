import cv2
import numpy as np
import mediapipe as mp
import av
import time
from exercise_modules import calculate_angle

class BicepCurlVideoProcessor:
    def __init__(self, pose_landmarker):
        self.pose_landmarker = pose_landmarker
        self.bicep_curl_count = 0
        self.state = "up"
        self.prev_landmarks = None
        self.smoothing_factor = 0.85
        self.display_feedback = ""
        self.feedback_expiry = 0

    def draw_ui_text(self, img, text, pos, color):
        # Drop shadow for readability
        cv2.putText(img, text, (pos[0]+2, pos[1]+2), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        # Main text
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2, cv2.LINE_AA)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w = img.shape[:2]

        # Process AI on RGB copy
        ai_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_img)
        results = self.pose_landmarker.detect(mp_image)

        if results.pose_landmarks:
            lm_list = results.pose_landmarks[0]
            
            # --- SMOOTHING ---
            raw_pts = np.array([[l.x * w, l.y * h] for l in lm_list])
            if self.prev_landmarks is None: 
                self.prev_landmarks = raw_pts
            else:
                self.prev_landmarks = (self.smoothing_factor * self.prev_landmarks) + ((1 - self.smoothing_factor) * raw_pts)
            
            pts = self.prev_landmarks.astype(int)

            # --- MINIMAL SKELETON (No bulky boxes) ---
            connections = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24)]
            for s, e in connections:
                cv2.line(img, (pts[s][0], pts[s][1]), (pts[e][0], pts[e][1]), (255, 255, 255), 2)
            for p in [11, 12, 13, 14, 15, 16]: # Arm joints focus
                cv2.circle(img, (pts[p][0], pts[p][1]), 4, (255, 255, 0), -1)

            # --- LOGIC ---
            # Using left arm as primary reference for this example
            elbow_angle = calculate_angle([lm_list[11].x, lm_list[11].y], 
                                          [lm_list[13].x, lm_list[13].y], 
                                          [lm_list[15].x, lm_list[15].y])

            # Rep counting logic
            if elbow_angle < 40:
                if self.state == "up":
                    self.state = "down"
                    self.display_feedback = "GOOD SQUEEZE"
                    self.feedback_expiry = time.time() + 1.2
            elif elbow_angle > 160:
                if self.state == "down":
                    self.bicep_curl_count += 1
                    self.state = "up"
                    self.display_feedback = "REP COMPLETE!"
                    self.feedback_expiry = time.time() + 1.2
            
            # Form mistake check
            if self.state == "up" and 70 < elbow_angle < 130:
                self.display_feedback = "EXTEND ARMS FULLY"
                self.feedback_expiry = time.time() + 0.5

        # --- HUD OVERLAY (Steady & Clean) ---
        # Rep Count (Top Left)
        self.draw_ui_text(img, f"REPS: {self.bicep_curl_count}", (30, 50), (59, 130, 246))

        # Feedback (Bottom Center)
        if time.time() < self.feedback_expiry:
            # Color logic: Green for success, Orange for mistake
            color = (0, 255, 0) if "GOOD" in self.display_feedback or "COMPLETE" in self.display_feedback else (0, 165, 255)
            # Center the text
            t_size = cv2.getTextSize(self.display_feedback, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)[0]
            self.draw_ui_text(img, self.display_feedback, ((w - t_size[0]) // 2, h - 40), color)

        return av.VideoFrame.from_ndarray(img, format="bgr24")
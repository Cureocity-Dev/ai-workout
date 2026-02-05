import cv2
import mediapipe as mp
import numpy as np

class PrivacyEngine:
    def __init__(self):
        self.mp_selfie = mp.solutions.selfie_segmentation
        self.segmenter = self.mp_selfie.SelfieSegmentation(model_selection=1)

    def get_isolated_user(self, frame):
        """Removes background for hidden AI processing to improve landmark stability."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.segmenter.process(rgb_frame)
        mask = results.segmentation_mask > 0.5
        mask = mask.astype(np.uint8) * 255
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        return cv2.bitwise_and(frame, frame, mask=mask)
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
import os
import urllib.request
import time
import threading
from bicep_curl import BicepCurlVideoProcessor

st.set_page_config(
    page_title="Workout AI Demo",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state for live stats
if 'live_stats' not in st.session_state:
    st.session_state.live_stats = {'squat_count': 0, 'bicep_curl_count': 0, 'state': 'up'}

# Custom CSS for mobile responsiveness
st.markdown("""
<style>
    .main {
        padding: 1rem;
    }
    .stVideo {
        width: 100%;
        max-width: 100%;
    }
    .metric-container {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        color: white;
        text-align: center;
        flex: 1;
        min-width: 120px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .instructions {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    @media (max-width: 768px) {
        .main {
            padding: 0.5rem;
        }
        .metric-card {
            min-width: 100px;
            padding: 0.75rem;
        }
    }
</style>
""", unsafe_allow_html=True)

st.title("🏋️ Workout AI Demo")
st.markdown("**Real-time pose detection + exercise rep counting**")
st.markdown("---")

# Exercise selection
exercise = st.selectbox(
    "Choose your exercise:",
    ["Select an exercise", "Squats", "Bicep Curls"],
    index=0
)

if exercise == "Select an exercise":
    st.info("Please select an exercise to start.")
    st.stop()

st.markdown(f"**Selected Exercise: {exercise}**")
st.markdown("---")

# Initialize pose landmarker with default model
model_path = "pose_landmarker.task"
if not os.path.exists(model_path):
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(url, model_path)

options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    output_segmentation_masks=True)
pose_landmarker = vision.PoseLandmarker.create_from_options(options)

RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

# Global variables for rep counting
squat_count = 0
state = "up"

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

class VideoProcessor:
    def __init__(self, pose_landmarker):
        self.pose_landmarker = pose_landmarker
        self.squat_count = 0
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

        # Detect pose landmarks
        results = pose_landmarker.detect(mp_image)

        feedback_message = ""
        knee_angle_display = ""
        back_angle_display = ""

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

            # Calculate angles for both sides and average
            left_hip = [lm[23].x, lm[23].y]  # LEFT_HIP
            left_knee = [lm[25].x, lm[25].y]  # LEFT_KNEE
            left_ankle = [lm[27].x, lm[27].y]  # LEFT_ANKLE

            right_hip = [lm[24].x, lm[24].y]  # RIGHT_HIP
            right_knee = [lm[26].x, lm[26].y]  # RIGHT_KNEE
            right_ankle = [lm[28].x, lm[28].y]  # RIGHT_ANKLE

            left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
            knee_angle = (left_knee_angle + right_knee_angle) / 2

            knee_angle_display = f"Knee Angle: {knee_angle:.1f}°"

            # REP COUNTING with stricter thresholds and frame counting
            if knee_angle < 85:  # Stricter down threshold
                self.down_counter += 1
                self.up_counter = 0
                if self.down_counter >= self.min_down_frames and self.state == "up":
                    self.state = "down"
                    feedback_message = "Good depth!"
            elif knee_angle > 160:  # Stricter up threshold
                self.up_counter += 1
                self.down_counter = 0
                if self.up_counter >= self.min_up_frames and self.state == "down":
                    self.squat_count += 1
                    self.state = "up"
                    feedback_message = "Nice rep!"
            else:
                # Reset counters if angle is in middle range
                self.down_counter = 0
                self.up_counter = 0

            # POSTURE CHECK
            left_shoulder = [lm[11].x, lm[11].y]  # LEFT_SHOULDER
            back_angle = calculate_angle(left_shoulder, left_hip, left_knee)
            back_angle_display = f"Back Angle: {back_angle:.1f}°"

            if back_angle < 150:  # Adjusted back angle threshold
                feedback_message = "Keep your back straighter!"
        else:
            feedback_message = "No pose detected"
            self.down_counter = 0
            self.up_counter = 0

        # Display info on frame
        # Add background for rep count
        rep_text = f"Reps: {self.squat_count}"
        (text_width, text_height), _ = cv2.getTextSize(rep_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.rectangle(img, (5, 5), (15 + text_width, 15 + text_height), (0, 0, 0), -1)  # Black background
        cv2.putText(img, rep_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(img, f"State: {self.state}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(img, knee_angle_display, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img, back_angle_display, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img, feedback_message, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# Video streamer
col1, col2 = st.columns([2, 1])

with col1:
    if exercise == "Squats":
        processor_factory = lambda: VideoProcessor(pose_landmarker)
    elif exercise == "Bicep Curls":
        processor_factory = lambda: BicepCurlVideoProcessor(pose_landmarker)

    webrtc_ctx = webrtc_streamer(
        key="workout-ai",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=processor_factory,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col2:
    st.markdown("### 📊 Live Stats")

    # Create empty placeholders for live updates
    rep_placeholder = st.empty()
    state_placeholder = st.empty()

    # Function to update live stats
    def update_live_stats():
        while True:
            if webrtc_ctx.video_processor:
                processor = webrtc_ctx.video_processor
                state_placeholder.metric("Current State", processor.state.title())
            time.sleep(0.5)  # Update every 0.5 seconds

    # Start the update thread if not already running
    if 'stats_thread' not in st.session_state or not st.session_state.stats_thread.is_alive():
        st.session_state.stats_thread = threading.Thread(target=update_live_stats, daemon=True)
        st.session_state.stats_thread.start()

    st.markdown("### 💡 Tips")
    st.info("• Ensure good lighting\n• Stand 6-8 feet from camera\n• Wear form-fitting clothes\n• Full body should be visible")

# Instructions section
st.markdown("---")
with st.expander("📋 How to Use", expanded=True):
    if exercise == "Squats":
        st.markdown("""
        **Getting Started:**
        1. **Allow Camera Access** - Click 'START' to enable your camera
        2. **Position Yourself** - Stand with your full body visible in frame
        3. **Start Squatting** - Perform proper squats for accurate counting

        **Proper Form:**
        - Keep your back straight and chest up
        - Go down until thighs are parallel to ground
        - Push through heels to stand up
        - Keep knees aligned with toes

        **Features:**
        - Real-time pose detection with skeleton overlay
        - Automatic rep counting with voice feedback
        - Posture correction alerts
        - Angle measurements for form analysis
        """)
    elif exercise == "Bicep Curls":
        st.markdown("""
        **Getting Started:**
        1. **Allow Camera Access** - Click 'START' to enable your camera
        2. **Position Yourself** - Stand with your full upper body visible in frame
        3. **Start Curling** - Perform bicep curls with proper form for accurate counting

        **Proper Form for Rep Counting:**
        - **Starting Position (Arms Extended)**: Stand straight with arms fully extended down by your sides (elbow angle > 160°)
        - **Curl Up**: Bend your elbows to bring weights/dumbbells up toward your shoulders (elbow angle < 60°)
        - **Lower Down**: Slowly lower the weights back to starting position with arms fully extended
        - **Rep Counting**: Each complete cycle from extended arms → bent arms → extended arms counts as 1 rep
        - Keep elbows close to your body throughout the movement
        - Avoid swinging or using momentum - use controlled movements

        **Tips for Accurate Counting:**
        - Make sure your full range of motion is visible to the camera
        - Start with arms fully extended (straight down)
        - Complete the curl by bringing weights to shoulder height
        - Return to fully extended position to complete the rep

        **Features:**
        - Real-time pose detection with upper body skeleton overlay
        - Automatic rep counting based on elbow angle changes
        - Visual feedback and angle measurements
        """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit, MediaPipe & WebRTC")
st.markdown("*For best experience, use on desktop with webcam or mobile with good camera*")

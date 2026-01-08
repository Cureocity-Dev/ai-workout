# Workout AI Demo

An AI-powered fitness tracking application that performs real-time pose detection and counts exercise repetitions such as squats and bicep curls using computer vision.

## Features
- Real-time human pose detection
- Exercise repetition counting for squats, bicep curls, and push-ups
- Skeleton overlay on live video
- Posture feedback using joint angle analysis
- Modular Exercise Engine for easy extension
- Web-based interface using Streamlit

## Exercise Engine

The Exercise Engine is a modular system that handles different types of exercises through a unified interface. It processes pose landmarks and tracks exercise state, repetition counts, and provides feedback.

### Supported Exercises
- **Squats**: Tracks knee and back angles to count proper squat repetitions
- **Bicep Curls**: Monitors elbow angles for bicep curl form and counting
- **Push-ups**: Analyzes elbow angles and body positioning for push-up detection

### How to Add a New Exercise

1. **Create a process function** in `exercise_modules.py`:
   ```python
   def process_new_exercise(lm, state_data):
       # Process landmarks and update state_data
       # Return: state_data, feedback_message, angles
   ```

2. **Import the function** in `exercise_engine.py`:
   ```python
   from exercise_modules import process_new_exercise
   ```

3. **Add a case** in the `ExerciseEngine.process()` method:
   ```python
   elif self.current_exercise == "new_exercise":
       return process_new_exercise(landmarks, self.state_data)
   ```

4. **Update the UI** in `app.py` to include the new exercise option in the selectbox.

5. **Initialize state data** in `ExerciseEngine.__init__()` if needed for the new exercise.

## Technology Stack
- Python
- MediaPipe Pose (Deep Learning)
- OpenCV
- Streamlit
- WebRTC
- NumPy

## How It Works
The system detects human body landmarks using a deep learning pose estimation model.  
Joint angles are calculated between key body points.  
Based on angle thresholds and movement state transitions, the application identifies correct exercise repetitions and posture.

## How to Run Locally
1. Install dependencies  
2. Run:streamlit run app.py

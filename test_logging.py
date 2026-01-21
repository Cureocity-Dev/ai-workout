import sys
import time
from exercise_modules import process_squat, process_pushup, process_plank
from exercise_engine import FormQuality

# Mock landmarks for testing
mock_lm = [
    [0, 0],  # 0
    [0, 0],  # 1
    [0, 0],  # 2
    [0, 0],  # 3
    [0, 0],  # 4
    [0, 0],  # 5
    [0, 0],  # 6
    [0, 0],  # 7
    [0, 0],  # 8
    [0, 0],  # 9
    [0, 0],  # 10
    [0.5, 0.2],  # 11 shoulder left
    [0.5, 0.2],  # 12 shoulder right
    [0.4, 0.4],  # 13 elbow left
    [0.6, 0.4],  # 14 elbow right
    [0.3, 0.6],  # 15 wrist left
    [0.7, 0.6],  # 16 wrist right
    [0, 0],  # 17
    [0, 0],  # 18
    [0, 0],  # 19
    [0, 0],  # 20
    [0, 0],  # 21
    [0, 0],  # 22
    [0.5, 0.5],  # 23 hip left
    [0.5, 0.5],  # 24 hip right
    [0.4, 0.7],  # 25 knee left
    [0.6, 0.7],  # 26 knee right
    [0.3, 0.9],  # 27 ankle left
    [0.7, 0.9],  # 28 ankle right
    [0, 0],  # 29
    [0, 0],  # 30
    [0, 0],  # 31
    [0, 0],  # 32
]

# Convert to objects with x, y
class MockLM:
    def __init__(self, x, y):
        self.x = x
        self.y = y

mock_landmarks = [MockLM(x, y) for x, y in mock_lm]

def test_squats():
    print("Testing 3 Squats...")
    state_data = {
        'squat_count': 0,
        'angle_history': [],
        'rep_state': 'START',
        'min_depth': float('inf'),
        'hold_counter': 0,
        'pose_lost_counter': 0
    }
    quality = FormQuality()

    # Simulate squat motion: start high, go low, come up
    angles = [170, 160, 140, 100, 90, 100, 140, 170]  # Simulate angles for one rep
    for i in range(3):  # 3 reps
        for angle in angles:
            # Adjust knee angle
            mock_landmarks[25].y = 0.7 + (180 - angle) / 180 * 0.2  # Simulate knee bend
            mock_landmarks[26].y = 0.7 + (180 - angle) / 180 * 0.2
            state_data, feedback, smoothed_angle, depth_score = process_squat(mock_landmarks, state_data, quality)
            time.sleep(0.1)  # Simulate frame rate

def test_pushups():
    print("Testing 3 Push-ups...")
    state_data = {
        'pushup_count': 0,
        'angle_history': [],
        'rep_state': 'START',
        'min_elbow_angle': float('inf'),
        'hold_counter': 0,
        'pose_lost_counter': 0
    }
    quality = FormQuality()

    # Simulate pushup motion: start high, go low, come up
    angles = [170, 150, 130, 90, 80, 90, 130, 170]
    for i in range(3):
        for angle in angles:
            # Adjust elbow angle
            mock_landmarks[13].x = 0.4 + (180 - angle) / 180 * 0.1
            mock_landmarks[14].x = 0.6 - (180 - angle) / 180 * 0.1
            state_data, feedback, smoothed_angle, depth_score = process_pushup(mock_landmarks, state_data, quality)
            time.sleep(0.1)

def test_plank():
    print("Testing 10-second Plank...")
    state_data = {
        'plank_timer': 0.0,
        'plank_start': None,
        'angle_history': []
    }
    quality = FormQuality()

    # Simulate plank: good form for 10 seconds
    start_time = time.time()
    while time.time() - start_time < 10:
        state_data, feedback, hip_angle, depth_score = process_plank(mock_landmarks, state_data, quality)
        time.sleep(0.1)

if __name__ == "__main__":
    test_squats()
    test_pushups()
    test_plank()
    print("Testing complete. Check logs above for consistency, no spam, no lag.")

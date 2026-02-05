import time
import numpy as np
from exercise_engine import ExerciseEngine

class MockLandmark:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z, self.visibility = x, y, z, 1.0

def run_test(ex_name, motion_profile, joint_map):
    engine = ExerciseEngine()
    engine.current_exercise = ex_name
    print(f"\n--- Testing {ex_name} Logic ---")
    
    for val in motion_profile:
        lms = [MockLandmark(0.5, 0.5) for _ in range(33)]
        
        # Apply Static Points
        for idx, pos in joint_map['static'].items():
            lms[idx] = MockLandmark(pos[0], pos[1])
        
        # Apply Moving Point (X or Y)
        m_idx = joint_map['moving']
        if joint_map['axis'] == 'x':
            lms[m_idx] = MockLandmark(val, joint_map['fixed_val'])
        else:
            lms[m_idx] = MockLandmark(joint_map['fixed_val'], val)
            
        state, feedback, angle, quality = engine.process(lms)
        
        # Get correct progress metric
        if ex_name == "Plank":
            prog = f"{state.get('plank_timer', 0.0):.1f}s"
        else:
            key = f"{ex_name.lower().replace(' ', '_').replace('-','').rstrip('s')}_count"
            prog = f"Reps: {state.get(key, 0)}"

        print(f"Val: {val:.2f} | Angle: {angle:.1f} | Feedback: {feedback} | {prog}")
        time.sleep(0.02)

# --- CONFIGURATIONS ---

# 1. SQUATS: Hip(24), Ankle(28). Move Knee(26) X horizontally to bend.
squat_cfg = {
    'static': {24: (0.5, 0.4), 28: (0.5, 0.9)},
    'moving': 26, 'axis': 'x', 'fixed_val': 0.65
}
squat_motion = [0.5, 0.7, 1.1, 1.1, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5]

# 2. BICEP CURLS: Shoulder(12), Elbow(14). Move Wrist(16) Y up to shoulder.
# Wrist moving from y=0.9 (full extension) to y=0.3 (tight squeeze)
bicep_cfg = {
    'static': {12: (0.5, 0.4), 14: (0.5, 0.7)}, # Shoulder at 0.4, Elbow at 0.7
    'moving': 16, 'axis': 'y', 'fixed_val': 0.52 # Slightly off-center for a better angle
}
# Update only this part in test_logic.py
bicep_motion = [0.9, 0.7, 0.2, 0.2, 0.2, 0.2, 0.7, 0.9, 0.9, 0.9, 0.9, 0.9]

# 3. PUSH-UPS: Shoulder(12), Wrist(16). Move Elbow(14) X outward to bend.
pushup_cfg = {
    'static': {12: (0.4, 0.4), 16: (0.4, 0.8)},
    'moving': 14, 'axis': 'x', 'fixed_val': 0.6
}
pushup_motion = [0.4, 0.6, 0.8, 0.8, 0.6, 0.4, 0.4, 0.4, 0.4, 0.4]

# 4. PLANK: Shoulder(12), Ankle(28). Hold Hip(24) in straight line.
plank_cfg = {
    'static': {12: (0.2, 0.5), 28: (0.8, 0.5)},
    'moving': 24, 'axis': 'y', 'fixed_val': 0.5 # Perfect 180 degree line
}
plank_motion = [0.5] * 10

if __name__ == "__main__":
    run_test("Squats", squat_motion, squat_cfg)
    run_test("Bicep Curls", bicep_motion, bicep_cfg)
    run_test("Push-ups", pushup_motion, pushup_cfg)
    run_test("Plank", plank_motion, plank_cfg)
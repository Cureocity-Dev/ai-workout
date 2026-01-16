import numpy as np
import time

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def process_squat(lm, state_data):
    # Use both knees for more accurate detection
    l_knee_angle = calculate_angle([lm[23].x, lm[23].y], [lm[25].x, lm[25].y], [lm[27].x, lm[27].y])
    r_knee_angle = calculate_angle([lm[24].x, lm[24].y], [lm[26].x, lm[26].y], [lm[28].x, lm[28].y])
    knee_angle = (l_knee_angle + r_knee_angle) / 2
    feedback = ""

    # More lenient thresholds for better accuracy
    if knee_angle < 110:  # Increased from 95 to 110 for more tolerance
        state_data['down_counter'] += 1
        if state_data['down_counter'] >= 3 and state_data['state'] == "up":  # Reduced frames from 5 to 3
            state_data['state'] = "down"
            feedback = "GOOD DEPTH"
    elif knee_angle > 150:  # Decreased from 160 to 150
        state_data['up_counter'] += 1
        if state_data['up_counter'] >= 3 and state_data['state'] == "down":  # Added up_counter for stability
            state_data['squat_count'] += 1
            state_data['state'] = "up"
            feedback = "GOOD REP!"
            state_data['down_counter'] = 0
            state_data['up_counter'] = 0
    else:
        state_data['down_counter'] = 0
        state_data['up_counter'] = 0

    # Improved feedback
    if state_data['state'] == "up" and 120 < knee_angle < 140:
        feedback = "LOWER YOUR HIPS MORE"
    elif state_data['state'] == "down" and knee_angle > 120:
        feedback = "STAND UP SLOWLY"
    return state_data, feedback, knee_angle

def process_bicep(lm, state_data):
    l_angle = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_angle = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_angle + r_angle) / 2
    feedback = ""

    if elbow_angle < 45:
        if state_data['state'] == "up":
            state_data['state'] = "down"
            feedback = "GOOD SQUEEZE"
    elif elbow_angle > 155:
        if state_data['state'] == "down":
            state_data['bicep_curl_count'] += 1
            state_data['state'] = "up"
            feedback = "GOOD REP!"
    
    if state_data['state'] == "up" and 50 < elbow_angle < 140:
        feedback = "CURL ALL THE WAY"
    return state_data, feedback, elbow_angle

def process_pushup(lm, state_data):
    l_elbow = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_elbow = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_elbow + r_elbow) / 2
    
    feedback = ""
    if elbow_angle < 90:
        state_data['down_counter'] += 1
        if state_data['down_counter'] >= 5 and state_data['state'] == "up":
            state_data['state'] = "down"
            feedback = "GOOD DEPTH"
    elif elbow_angle > 160:
        if state_data['state'] == "down":
            state_data['pushup_count'] += 1
            state_data['state'] = "up"
            feedback = "GOOD REP!"
        state_data['down_counter'] = 0
    
    # Simple form check for plank
    hip_angle = calculate_angle([lm[11].x, lm[11].y], [lm[23].x, lm[23].y], [lm[25].x, lm[25].y])
    if hip_angle < 150:
        feedback = "KEEP BACK STRAIGHT"

    return state_data, feedback, elbow_angle

def process_plank(lm, state_data):
    # Calculate angles
    hip_angle = calculate_angle([lm[11].x, lm[11].y], [lm[23].x, lm[23].y], [lm[25].x, lm[25].y])
    l_elbow = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_elbow = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_elbow + r_elbow) / 2
    feedback = ""

    # Check if in plank position: back straight AND elbows bent (on forearms)
    in_plank_position = hip_angle > 160 and elbow_angle < 90

    if in_plank_position:
        if state_data['plank_start'] is None:
            state_data['plank_start'] = time.time()
            feedback = "PLANK STARTED"
        else:
            state_data['plank_timer'] = time.time() - state_data['plank_start']
    else:
        if state_data['plank_start'] is not None:
            feedback = f"PLANK HELD FOR {state_data['plank_timer']:.1f} SECONDS"
            state_data['plank_start'] = None

    # Form checks
    if hip_angle < 150:
        feedback = "KEEP BACK STRAIGHT"
    elif elbow_angle > 120:
        feedback = "GET ON YOUR FOREARMS"

    return state_data, feedback, hip_angle

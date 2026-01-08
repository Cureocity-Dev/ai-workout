import numpy as np

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def process_squat(lm, state_data):
    knee_angle = calculate_angle([lm[23].x, lm[23].y], [lm[25].x, lm[25].y], [lm[27].x, lm[27].y])
    feedback = ""
    if knee_angle < 95: state_data['state'] = "down"
    elif knee_angle > 155 and state_data['state'] == "down":
        state_data['squat_count'] += 1
        state_data['state'] = "up"
        feedback = "REP COMPLETE"
    if state_data['state'] == "up" and 100 < knee_angle < 140:
        feedback = "LOWER YOUR HIPS"
    return state_data, feedback, {"Knee": knee_angle}

def process_bicep(lm, state_data):
    l_angle = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_angle = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_angle + r_angle) / 2
    feedback = ""
    if elbow_angle < 40: state_data['state'] = "contracted"
    elif elbow_angle > 155 and state_data['state'] == "contracted":
        state_data['bicep_curl_count'] += 1
        state_data['state'] = "extended"
        feedback = "GOOD CURL"
    if state_data['state'] == "extended" and elbow_angle < 145:
        feedback = "EXTEND ARM FULLY"
    return state_data, feedback, elbow_angle

# --- ADDED PUSHUP LOGIC ---
def process_pushup(lm, state_data):
    l_angle = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    feedback = ""
    if l_angle < 90: # Target depth
        state_data['state'] = "down"
    elif l_angle > 160 and state_data['state'] == "down": # Full extension
        state_data['pushup_count'] = state_data.get('pushup_count', 0) + 1
        state_data['state'] = "up"
        feedback = "NICE PUSH-UP"
    return state_data, feedback, l_angle
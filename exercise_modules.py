import numpy as np

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def process_squat(lm, state_data):
    """
    Process squat detection logic.
    lm: pose landmarks
    state_data: dict with keys 'squat_count', 'state', 'down_counter', 'min_down_frames', 'min_up_frames'
    Returns: updated state_data, feedback_message, angles
    """
    l_hip = [lm[23].x, lm[23].y]
    l_knee = [lm[25].x, lm[25].y]
    l_ankle = [lm[27].x, lm[27].y]
    knee_angle = calculate_angle(l_hip, l_knee, l_ankle)

    l_shldr = [lm[11].x, lm[11].y]
    back_angle = calculate_angle(l_shldr, l_hip, l_knee)
    angles = {"Knee": knee_angle, "Back": back_angle}

    feedback_message = ""
    if knee_angle < 140:  # More relaxed threshold for down position
        state_data['down_counter'] += 1
        if state_data['down_counter'] >= state_data['min_down_frames'] and state_data['state'] == "up":
            state_data['state'] = "down"
    elif knee_angle > 120:  # More relaxed threshold for up position
        if state_data['state'] == "down":
            state_data['squat_count'] += 1
            state_data['state'] = "up"
        state_data['down_counter'] = 0

    if back_angle < 150:
        feedback_message = "KEEP BACK STRAIGHT"

    return state_data, feedback_message, angles

def process_bicep(lm, state_data):
    """
    Process bicep curl detection logic.
    lm: pose landmarks
    state_data: dict with keys 'bicep_curl_count', 'state', 'down_counter', 'up_counter', 'min_down_frames', 'min_up_frames'
    Returns: updated state_data, feedback_message, elbow_angle
    """
    left_shoulder = [lm[11].x, lm[11].y]
    left_elbow = [lm[13].x, lm[13].y]
    left_wrist = [lm[15].x, lm[15].y]

    right_shoulder = [lm[12].x, lm[12].y]
    right_elbow = [lm[14].x, lm[14].y]
    right_wrist = [lm[16].x, lm[16].y]

    left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
    right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
    elbow_angle = (left_elbow_angle + right_elbow_angle) / 2

    feedback_message = ""
    if elbow_angle < 85:
        state_data['down_counter'] += 1
        state_data['up_counter'] = 0
        if state_data['down_counter'] >= state_data['min_down_frames'] and state_data['state'] == "up":
            state_data['state'] = "down"
            feedback_message = "Good contraction!"
    elif elbow_angle > 130:
        state_data['up_counter'] += 1
        state_data['down_counter'] = 0
        if state_data['up_counter'] >= state_data['min_up_frames'] and state_data['state'] == "down":
            state_data['bicep_curl_count'] += 1
            state_data['state'] = "up"
            feedback_message = "Nice curl!"
    else:
        state_data['down_counter'] = 0
        state_data['up_counter'] = 0

    return state_data, feedback_message, elbow_angle

def process_pushup(lm, state_data):
    """
    Process push-up detection logic.
    lm: pose landmarks
    state_data: dict with keys 'pushup_count', 'state', 'down_counter', 'up_counter', 'min_down_frames', 'min_up_frames'
    Returns: updated state_data, feedback_message, elbow_angle
    """
    left_shoulder = [lm[11].x, lm[11].y]
    left_elbow = [lm[13].x, lm[13].y]
    left_wrist = [lm[15].x, lm[15].y]

    right_shoulder = [lm[12].x, lm[12].y]
    right_elbow = [lm[14].x, lm[14].y]
    right_wrist = [lm[16].x, lm[16].y]

    left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
    right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
    elbow_angle = (left_elbow_angle + right_elbow_angle) / 2

    feedback_message = ""
    if elbow_angle < 90:
        state_data['down_counter'] += 1
        state_data['up_counter'] = 0
        if state_data['down_counter'] >= state_data['min_down_frames'] and state_data['state'] == "up":
            state_data['state'] = "down"
            feedback_message = "Good depth!"
    elif elbow_angle > 160:
        state_data['up_counter'] += 1
        state_data['down_counter'] = 0
        if state_data['up_counter'] >= state_data['min_up_frames'] and state_data['state'] == "down":
            state_data['pushup_count'] += 1
            state_data['state'] = "up"
            feedback_message = "Nice push-up!"
    else:
        state_data['down_counter'] = 0
        state_data['up_counter'] = 0

    return state_data, feedback_message, elbow_angle

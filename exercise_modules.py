import numpy as np

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def process_squat(lm, state_data):
    knee_angle = calculate_angle([lm[23].x, lm[23].y], [lm[25].x, lm[25].y], [lm[27].x, lm[27].y])
    feedback = ""
    if knee_angle < 95:
        state_data['down_counter'] += 1
        state_data['up_counter'] = 0
        if state_data['down_counter'] >= state_data['min_down_frames'] and state_data['state'] == "up":
            state_data['state'] = "down"
            feedback = "GOOD DEPTH"
    elif knee_angle > 155:
        state_data['up_counter'] += 1
        state_data['down_counter'] = 0
        if state_data['up_counter'] >= state_data['min_up_frames'] and state_data['state'] == "down":
            state_data['squat_count'] += 1
            state_data['state'] = "up"
            feedback = "REP COMPLETE"
    else:
        state_data['down_counter'] = 0
        state_data['up_counter'] = 0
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
    # Calculate elbow angles for both arms
    l_angle = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_angle = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_angle + r_angle) / 2

    # Calculate body angle to ensure plank position (straight body)
    left_shoulder = [lm[11].x, lm[11].y]
    left_hip = [lm[23].x, lm[23].y]
    left_knee = [lm[25].x, lm[25].y]
    body_angle = calculate_angle(left_shoulder, left_hip, left_knee)

    # Additional checks for proper push-up position
    # Body should be horizontal (shoulder and hip y-coordinates close)
    body_horizontal = abs(left_shoulder[1] - left_hip[1]) < 0.05  # Threshold for horizontal body

    # Wrists should be below shoulders (hands on ground)
    left_wrist = [lm[15].x, lm[15].y]
    right_wrist = [lm[16].x, lm[16].y]
    wrists_below = left_wrist[1] > left_shoulder[1] and right_wrist[1] > left_shoulder[1]  # Using left shoulder as reference

    feedback = ""
    # Only count if body is in plank position, horizontal, and wrists below shoulders
    if elbow_angle < 90 and state_data['state'] == "up" and body_angle > 150 and body_horizontal and wrists_below:
        state_data['down_counter'] += 1
        state_data['up_counter'] = 0
        if state_data['down_counter'] >= state_data['min_down_frames']:
            state_data['state'] = "down"
            feedback = "GOOD DEPTH"
    elif elbow_angle > 160 and state_data['state'] == "down" and body_angle > 150 and body_horizontal and wrists_below:
        state_data['up_counter'] += 1
        state_data['down_counter'] = 0
        if state_data['up_counter'] >= state_data['min_up_frames']:
            state_data['pushup_count'] += 1
            state_data['state'] = "up"
            feedback = "REP COMPLETE"
    else:
        state_data['down_counter'] = 0
        state_data['up_counter'] = 0
    if not body_horizontal:
        feedback = "Keep body horizontal"
    elif not wrists_below:
        feedback = "Place hands on ground"
    elif body_angle <= 150:
        feedback = "Get into plank position"
    return state_data, feedback, {"Elbow": elbow_angle, "Body": body_angle}

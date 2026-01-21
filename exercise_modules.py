import numpy as np
import time

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

def process_squat(lm, state_data, quality):
    # Use both knees for more accurate detection
    l_knee_angle = calculate_angle([lm[23].x, lm[23].y], [lm[25].x, lm[25].y], [lm[27].x, lm[27].y])
    r_knee_angle = calculate_angle([lm[24].x, lm[24].y], [lm[26].x, lm[26].y], [lm[28].x, lm[28].y])
    knee_angle = (l_knee_angle + r_knee_angle) / 2
    
    # Update angle history and calculate smoothed angle
    state_data['angle_history'].append(knee_angle)
    smoothed_angle = np.mean(state_data['angle_history'])

    feedback = ""
    depth_score = 0  # Initialize depth_score

    # Rep State Machine
    if 'rep_state' not in state_data:
        state_data['rep_state'] = 'START'
        state_data['hold_counter'] = 0
        state_data['min_depth'] = float('inf')
        state_data['pose_lost_counter'] = 0

    # Handle pose loss
    if not lm:
        state_data['pose_lost_counter'] += 1
        if state_data['pose_lost_counter'] > 10:  # Reset after 10 frames of pose loss
            state_data['rep_state'] = 'START'
            feedback = "POSE LOST - RESETTING"
        return state_data, "Pose lost", smoothed_angle, 0
    
    state_data['pose_lost_counter'] = 0

    if state_data['rep_state'] == 'START':
        if smoothed_angle < 160:
            state_data['rep_state'] = 'DESCENDING'
            state_data['min_depth'] = smoothed_angle  # Initialize min_depth
            feedback = "STARTING DESCENT"
    elif state_data['rep_state'] == 'DESCENDING':
        state_data['min_depth'] = min(state_data['min_depth'], smoothed_angle)  # Track min depth
        if smoothed_angle < 100:
            state_data['rep_state'] = 'BOTTOM'
            state_data['hold_counter'] = 0
            feedback = "AT BOTTOM"
        elif smoothed_angle > 170:
            # Count partial reps that went low enough
            if state_data['min_depth'] < 140:
                state_data['squat_count'] += 1
                feedback = "Partial Rep Counted - Go Lower"
                print(f"[LOG] rep_completed exercise=squat rep={state_data['squat_count']} quality=0")
            state_data['rep_state'] = 'START'  # Reset
    elif state_data['rep_state'] == 'BOTTOM':
        if smoothed_angle < 100:
            state_data['hold_counter'] += 1
            if state_data['hold_counter'] >= 5:  # Hold for 5 frames
                state_data['rep_state'] = 'ASCENDING'
                feedback = "GOOD DEPTH HELD"
        else:
            state_data['rep_state'] = 'DESCENDING'  # Went back up too early
    elif state_data['rep_state'] == 'ASCENDING':
        if smoothed_angle > 170:
            # Calculate depth_score for the completed rep
            depth_score = max(0, min(100, ((180 - state_data['min_depth']) / 90) * 100))
            print(f"[LOG] quality_calculated exercise=squat quality={depth_score:.2f}")
            state_data['squat_count'] += 1  # Count all reps that reach ascending
            print(f"[LOG] rep_completed exercise=squat rep={state_data['squat_count']} quality={depth_score:.2f}")
            if state_data['min_depth'] < 90:
                feedback = "GOOD REP!"
            else:
                feedback = "Partial Rep - Go Lower"
            state_data['rep_state'] = 'START'
        elif smoothed_angle < 100:
            state_data['rep_state'] = 'BOTTOM'  # Went back down

    # Form quality checks
    back_angle = calculate_angle([lm[11].x, lm[11].y], [lm[23].x, lm[23].y], [lm[25].x, lm[25].y])
    if back_angle < 150:
        quality.penalize(10)
        feedback = "Keep your back straight"
        print(f"[LOG] correction_triggered exercise=squat correction=back_straight")

    # Knee valgus detection: check if knees are inside ankles
    l_knee_valgus = lm[25].x < lm[27].x  # left knee x < left ankle x
    r_knee_valgus = lm[26].x > lm[28].x  # right knee x > right ankle x (since mirrored)
    knee_valgus_detected = l_knee_valgus or r_knee_valgus
    if knee_valgus_detected:
        quality.penalize(15)
        feedback = "Knees collapsing inward"
        print(f"[LOG] correction_triggered exercise=squat correction=knees_collapsing")

    return state_data, feedback, smoothed_angle, depth_score

def process_bicep(lm, state_data, quality):
    l_angle = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_angle = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_angle + r_angle) / 2

    # Update angle history and calculate smoothed angle
    state_data['angle_history'].append(elbow_angle)
    smoothed_angle = np.mean(state_data['angle_history'])

    feedback = ""
    depth_score = 0  # Initialize depth_score

    # Initialize state machine and counters if not present
    if 'rep_state' not in state_data:
        state_data['rep_state'] = 'START'
        state_data['min_angle'] = float('inf')
        state_data['hold_counter'] = 0
        state_data['pose_lost_counter'] = 0

    # Handle pose loss
    if not lm:
        state_data['pose_lost_counter'] += 1
        if state_data['pose_lost_counter'] > 10:  # Reset after 10 frames of pose loss
            state_data['rep_state'] = 'START'
            feedback = "POSE LOST - RESETTING"
        return state_data, "Pose lost", smoothed_angle, 0
        
    state_data['pose_lost_counter'] = 0

    if state_data['rep_state'] == 'START':
        if smoothed_angle > 155:
            state_data['rep_state'] = 'DESCENDING'
            state_data['min_angle'] = smoothed_angle
            feedback = "STARTING DESCENT"
    elif state_data['rep_state'] == 'DESCENDING':
        state_data['min_angle'] = min(state_data['min_angle'], smoothed_angle)
        if smoothed_angle < 45:
            state_data['rep_state'] = 'BOTTOM'
            state_data['hold_counter'] = 0
            feedback = "AT BOTTOM"
        elif smoothed_angle < 155:
            if state_data['min_angle'] < 100:
                state_data['bicep_curl_count'] += 1
                feedback = "PARTIAL REP - GO LOWER"
                print(f"[LOG] rep_completed exercise=bicep_curl rep={state_data['bicep_curl_count']} quality=0")
            state_data['rep_state'] = 'START'
    elif state_data['rep_state'] == 'BOTTOM':
        if smoothed_angle < 45:
            state_data['hold_counter'] += 1
            if state_data['hold_counter'] >= 3:
                state_data['rep_state'] = 'ASCENDING'
                feedback = "GOOD SQUEEZE"
        else:
            state_data['rep_state'] = 'DESCENDING'
    elif state_data['rep_state'] == 'ASCENDING':
        if smoothed_angle > 155:
            depth_score = max(0, min(100, ((155 - state_data['min_angle']) / 110) * 100))
            state_data['bicep_curl_count'] += 1
            if state_data['min_angle'] < 50:
                feedback = "GOOD REP!"
            else:
                feedback = "PARTIAL REP - CURL LOWER"
            state_data['rep_state'] = 'START'
        elif smoothed_angle < 45:
            state_data['rep_state'] = 'BOTTOM'

    # Form check: elbows should not flare out too much
    shoulder_width = abs(lm[11].x - lm[12].x)
    if shoulder_width > 0:
        l_elbow_deviation = abs(lm[13].x - lm[11].x) / shoulder_width
        r_elbow_deviation = abs(lm[14].x - lm[12].x) / shoulder_width
        if l_elbow_deviation > 0.5 or r_elbow_deviation > 0.5:
            quality.penalize(10)
            feedback = "Keep elbows close to body"

    return state_data, feedback, smoothed_angle, depth_score

def process_pushup(lm, state_data, quality):
    # Calculate raw elbow angle
    l_elbow = calculate_angle([lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y])
    r_elbow = calculate_angle([lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y])
    elbow_angle = (l_elbow + r_elbow) / 2

    # Update angle history and calculate smoothed angle
    state_data['angle_history'].append(elbow_angle)
    smoothed_angle = np.mean(state_data['angle_history'])

    feedback = ""
    depth_score = 0

    # Initialize state machine and counters if not present
    if 'rep_state' not in state_data:
        state_data['rep_state'] = 'START'
        state_data['min_elbow_angle'] = float('inf')
        state_data['hold_counter'] = 0
        state_data['pose_lost_counter'] = 0

    # Handle pose loss
    if not lm:
        state_data['pose_lost_counter'] += 1
        if state_data['pose_lost_counter'] > 10:  # Reset after 10 frames of pose loss
            state_data['rep_state'] = 'START'
            feedback = "POSE LOST - RESETTING"
        return state_data, "Pose lost", smoothed_angle, 0
    
    state_data['pose_lost_counter'] = 0

    # Repetition State Machine
    if state_data['rep_state'] == 'START':
        if smoothed_angle < 150:
            state_data['rep_state'] = 'DESCENDING'
            state_data['min_elbow_angle'] = smoothed_angle
            feedback = "STARTING DESCENT"
    elif state_data['rep_state'] == 'DESCENDING':
        state_data['min_elbow_angle'] = min(state_data['min_elbow_angle'], smoothed_angle)
        if smoothed_angle < 90:
            state_data['rep_state'] = 'BOTTOM'
            state_data['hold_counter'] = 0
            feedback = "AT BOTTOM"
        elif smoothed_angle > 160:
            if state_data['min_elbow_angle'] < 130:
                state_data['pushup_count'] += 1
                feedback = "PARTIAL REP - GO LOWER"
                print(f"[LOG] rep_completed exercise=pushup rep={state_data['pushup_count']} quality=0")
            state_data['rep_state'] = 'START'
    elif state_data['rep_state'] == 'BOTTOM':
        if smoothed_angle < 90:
            state_data['hold_counter'] += 1
            if state_data['hold_counter'] >= 3:  # Hold for 3 frames
                state_data['rep_state'] = 'ASCENDING'
                feedback = "GOOD DEPTH HELD"
        else:
            state_data['rep_state'] = 'DESCENDING'
    elif state_data['rep_state'] == 'ASCENDING':
        if smoothed_angle > 160:
            depth_score = max(0, min(100, ((160 - state_data['min_elbow_angle']) / 70) * 100))
            state_data['pushup_count'] += 1
            if state_data['min_elbow_angle'] < 90:
                feedback = "GOOD REP!"
            else:
                feedback = "PARTIAL REP - GO LOWER"
            state_data['rep_state'] = 'START'
        elif smoothed_angle < 90:
            state_data['rep_state'] = 'BOTTOM'

    # Form checks
    hip_angle = calculate_angle([lm[11].x, lm[11].y], [lm[23].x, lm[23].y], [lm[25].x, lm[25].y])
    if hip_angle < 150:
        quality.penalize(10)
        feedback = "KEEP BACK STRAIGHT"

    shoulder_width = abs(lm[11].x - lm[12].x)
    if shoulder_width > 0:
        l_elbow_deviation = abs(lm[13].x - lm[11].x) / shoulder_width
        r_elbow_deviation = abs(lm[14].x - lm[12].x) / shoulder_width
        if l_elbow_deviation > 0.5 or r_elbow_deviation > 0.5:
            quality.penalize(10)
            feedback = "KEEP ELBOWS IN"

    return state_data, feedback, smoothed_angle, depth_score

def process_plank(lm, state_data, quality):
    # Clear angle history to avoid interference with other exercises
    state_data['angle_history'].clear()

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
        quality.penalize(10)
        feedback = "KEEP BACK STRAIGHT"
        print(f"[LOG] correction_triggered exercise=plank correction=back_straight")
    elif elbow_angle > 120:
        quality.penalize(10)
        feedback = "GET ON YOUR FOREARMS"
        print(f"[LOG] correction_triggered exercise=plank correction=get_on_forearms")

    return state_data, feedback, hip_angle, 0 # Return 0 for depth_score


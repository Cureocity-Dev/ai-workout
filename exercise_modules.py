import numpy as np
import time

def calculate_angle(a, b, c):
    """Calculates the 3D angle at joint vertex b."""
    a, b, c = np.array([a.x, a.y, a.z]), np.array([b.x, b.y, b.z]), np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def process_squat(lm, state, quality, logger=None):
    # Hip: 24, Knee: 26, Ankle: 28
    angle = calculate_angle(lm[24], lm[26], lm[28])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    
    rep_complete = 0

    # 1. START -> DOWN (User starts bending)
    if state['rep_state'] == 'START':
        if smooth_angle < 140:
            state['rep_state'] = 'DOWN'
            state['min_depth'] = smooth_angle
            feedback = "Lowering..."
        else:
            feedback = "Stand straight"

    # 2. DOWN -> UP (User hits target depth and locks into the rise)
    elif state['rep_state'] == 'DOWN':
        state['min_depth'] = min(state['min_depth'], smooth_angle)
        if smooth_angle < 100:
            state['rep_state'] = 'UP'
            feedback = "Good depth! Now rise."
        else:
            feedback = "Go lower"

    # 3. UP -> START (User rising to finish)
    elif state['rep_state'] == 'UP':
        if smooth_angle > 160:
            state['squat_count'] += 1
            state['rep_state'] = 'START'
            feedback = "REP COMPLETE!"
            rep_complete = 100
            if logger:
                logger.log_rep("Squats", state['squat_count'], 1.0, state['min_depth'], 180, quality.score, 1.0, True)
        else:
            feedback = "Rising... keep going"

    return state, feedback, smooth_angle, rep_complete

def process_bicep(lm, state, quality, logger=None):
    # Shoulder: 12, Elbow: 14, Wrist: 16
    angle = calculate_angle(lm[12], lm[14], lm[16])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    
    # We initialize feedback based on the current state so it doesn't "flicker"
    feedback = "Curl up"
    depth_score = 0

    if state['rep_state'] == 'START':
        if smooth_angle > 160:
            state['rep_state'] = 'ACTION'
            feedback = "Starting curl..."
        else:
            feedback = "Straighten arm"

    elif state['rep_state'] == 'ACTION':
        if smooth_angle < 60: # Threshold for the squeeze
            state['rep_state'] = 'FINISH'
            feedback = "Great squeeze! Lower down."
        else:
            feedback = "Curl higher"

    elif state['rep_state'] == 'FINISH':
        if smooth_angle > 160: # Threshold for the completion
            state['bicep_curl_count'] += 1
            state['rep_state'] = 'START'
            feedback = "CURL COMPLETE!"
            depth_score = 100
            if logger:
                logger.log_rep("Bicep Curls", state['bicep_curl_count'], 1.0, smooth_angle, angle, quality.score, 1.0, True)
        else:
            feedback = "Lowering... almost there"

    return state, feedback, smooth_angle, depth_score

def process_pushup(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    feedback, depth_score = "Push up", 0

    if state['rep_state'] == 'START' and angle > 160:
        state['rep_state'], feedback = 'ACTION', "Ready! Lower down."
    elif state['rep_state'] == 'ACTION' and angle < 90:
        state['rep_state'], feedback = 'FINISH', "Good depth! Push up."
    elif state['rep_state'] == 'FINISH' and angle > 160:
        state['pushup_count'] += 1
        state['rep_state'], feedback, depth_score = 'START', "PUSH-UP COMPLETE!", 100
        if logger: logger.log_rep("Push-ups", state['pushup_count'], 1.0, angle, angle, quality.score, 1.0, True)
    return state, feedback, angle, depth_score

def process_plank(lm, state, quality):
    alignment = calculate_angle(lm[12], lm[24], lm[28]) # Shoulder, Hip, Ankle
    feedback = "Hold steady"
    if 170 < alignment < 190:
        if state['plank_start'] is None: state['plank_start'] = time.time()
        state['plank_timer'] = time.time() - state['plank_start']
        feedback = "Holding strong"
    else:
        state['plank_start'] = None
        feedback = "Fix back alignment"
        quality.penalize(5)
    return state, feedback, alignment, 0
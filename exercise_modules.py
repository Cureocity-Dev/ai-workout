import numpy as np
import time

def calculate_angle(a, b, c):
    """Calculates the 3D angle at vertex b."""
    a, b, c = np.array([a.x, a.y, a.z]), np.array([b.x, b.y, b.z]), np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def process_squat(lm, state, quality, logger=None):
    # Hip: 24, Knee: 26, Ankle: 28
    angle = calculate_angle(lm[24], lm[26], lm[28])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    feedback = "Stand straight"
    depth_score = 0

    # FSM Logic for Biomechanical Integrity
    if state['rep_state'] == 'START' and smooth_angle < 140:
        state['rep_state'] = 'DOWN'
        state['min_depth'] = smooth_angle
    elif state['rep_state'] == 'DOWN':
        state['min_depth'] = min(state['min_depth'], smooth_angle)
        if smooth_angle < 100: # Requirement: Target depth reached
            state['rep_state'] = 'UP'
            feedback = "Good depth!"
        else:
            feedback = "Go lower"
            quality.penalize(1)
    elif state['rep_state'] == 'UP' and smooth_angle > 160:
        state['squat_count'] += 1
        state['rep_state'] = 'START'
        # Quality calculation based on actual depth reached
        depth_score = max(0, min(100, ((140 - state['min_depth']) / 50) * 100))
        feedback = "REP COMPLETE"
        if logger:
            logger.log_rep("Squats", state['squat_count'], 1.5, state['min_depth'], 180, quality.score, 1.0, True)

    return state, feedback, smooth_angle, depth_score

def process_bicep(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    depth_score = 0

    if state['rep_state'] == 'START' and smooth_angle > 160:
        state['rep_state'] = 'ACTION'
    elif state['rep_state'] == 'ACTION' and smooth_angle < 45:
        state['rep_state'] = 'FINISH'
    elif state['rep_state'] == 'FINISH' and smooth_angle > 160:
        state['bicep_curl_count'] += 1
        state['rep_state'] = 'START'
        depth_score = 100
        feedback = "CURL COMPLETE"
        if logger:
            logger.log_rep("Bicep Curls", state['bicep_curl_count'], 1.0, smooth_angle, angle, quality.score, 1.0, True)
            
    return state, "Curl up", smooth_angle, depth_score

def process_pushup(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    depth_score = 0
    feedback = "Push up"

    if state['rep_state'] == 'START' and angle > 160:
        state['rep_state'] = 'ACTION'
        feedback = "Lower down"
    elif state['rep_state'] == 'ACTION' and angle < 90:
        state['rep_state'] = 'FINISH'
        feedback = "Good depth! Push up"
    elif state['rep_state'] == 'FINISH' and angle > 160:
        state['pushup_count'] += 1
        state['rep_state'] = 'START'
        depth_score = 100
        feedback = "PUSH-UP COMPLETE"
        if logger:
            logger.log_rep("Push-ups", state['pushup_count'], 1.0, angle, angle, quality.score, 1.0, True)

    return state, feedback, angle, depth_score

def process_plank(lm, state, quality):
    alignment = calculate_angle(lm[12], lm[24], lm[28])
    if 170 < alignment < 190:
        if state['plank_start'] is None: state['plank_start'] = time.time()
        state['plank_timer'] = time.time() - state['plank_start']
        feedback = "Holding strong"
    else:
        state['plank_start'] = None
        feedback = "Fix your back"
        quality.penalize(5)
    return state, feedback, alignment, 0
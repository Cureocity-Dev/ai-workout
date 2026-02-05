import numpy as np
import time

def calculate_angle(a, b, c):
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
    rep_complete = 0

    # FSM: START -> DOWN -> UP -> COMPLETE
    if state['rep_state'] == 'START' and smooth_angle < 140:
        state['rep_state'] = 'DOWN'
    elif state['rep_state'] == 'DOWN':
        if smooth_angle < 100: # Depth Target
            state['rep_state'] = 'UP'
            feedback = "Good depth!"
        else:
            feedback = "Go lower"
            quality.penalize(1)
    elif state['rep_state'] == 'UP' and smooth_angle > 160: # Completion Target
        state['squat_count'] += 1
        state['rep_state'] = 'START'
        feedback = "EXCELLENT REP"
        rep_complete = 100
        if logger:
            logger.log_rep("Squats", state['squat_count'], 1.5, smooth_angle, angle, quality.score, 1.0, True)

    return state, feedback, smooth_angle, rep_complete

# Similar FSM logic for Bicep Curls and Push-ups follows the same START->ACTION->END pattern
def process_bicep(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    rep_complete = 0

    if state['rep_state'] == 'START' and smooth_angle > 160:
        state['rep_state'] = 'ACTION'
    elif state['rep_state'] == 'ACTION' and smooth_angle < 45:
        state['rep_state'] = 'FINISH'
    elif state['rep_state'] == 'FINISH' and smooth_angle > 160:
        state['bicep_curl_count'] += 1
        state['rep_state'] = 'START'
        rep_complete = 100
        if logger:
            logger.log_rep("Bicep Curls", state['bicep_curl_count'], 1.0, smooth_angle, angle, quality.score, 1.0, True)

    return state, "Curl up", smooth_angle, rep_complete

def process_pushup(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    rep_complete = 0
    if state['rep_state'] == 'START' and angle > 160:
        state['rep_state'] = 'ACTION'
    elif state['rep_state'] == 'ACTION' and angle < 90:
        state['rep_state'] = 'FINISH'
    elif state['rep_state'] == 'FINISH' and angle > 160:
        state['pushup_count'] += 1
        state['rep_state'] = 'START'
        rep_complete = 100
        if logger:
            logger.log_rep("Push-ups", state['pushup_count'], 1.0, angle, angle, quality.score, 1.0, True)
    return state, "Push up", angle, rep_complete

def process_plank(lm, state, quality):
    # Shoulder: 12, Hip: 24, Ankle: 28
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
import numpy as np
import time

def calculate_angle(a, b, c):
    """Calculates the 3D angle at joint vertex b."""
    a, b, c = np.array([a.x, a.y, a.z]), np.array([b.x, b.y, b.z]), np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

def process_squat(lm, state, quality, logger=None):
    angle = calculate_angle(lm[24], lm[26], lm[28])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    
    rep_complete, feedback = 0, "Stand straight"

    if state['rep_state'] == 'START':
        if smooth_angle < 140:
            state['rep_state'] = 'DOWN'
            state['min_depth'] = smooth_angle
            state['rep_start_time'] = time.time()
            feedback = "Lowering..."
    
    elif state['rep_state'] == 'DOWN':
        state['min_depth'] = min(state['min_depth'], smooth_angle)
        if smooth_angle < 100:
            state['rep_state'] = 'UP'
            feedback = "Good depth! Now rise."
        else:
            feedback = "Go lower"

    elif state['rep_state'] == 'UP':
        if smooth_angle > 160:
            duration = time.time() - state.get('rep_start_time', time.time())
            state['last_rep_duration'] = duration
            
            # --- DYNAMIC QUALITY LOGIC ---
            # If min_depth > 105, they didn't go deep enough.
            current_quality = 100 if state['min_depth'] < 105 else 60
            
            state['squat_count'] += 1
            state['rep_state'] = 'START'
            feedback = "REP COMPLETE!" if current_quality == 100 else "SHALLOW REP!"
            rep_complete = current_quality # Return the actual score
        else:
            feedback = "Rising..."

    return state, feedback, smooth_angle, rep_complete

def process_bicep(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    rep_complete, feedback = 0, "Curl up"

    if state['rep_state'] == 'START':
        if smooth_angle > 160:
            state['rep_state'] = 'ACTION'
            state['rep_start_time'] = time.time()
    elif state['rep_state'] == 'ACTION':
        if smooth_angle < 60:
            state['rep_state'] = 'FINISH'
    elif state['rep_state'] == 'FINISH':
        if smooth_angle > 160:
            state['last_rep_duration'] = time.time() - state.get('rep_start_time', time.time())
            state['bicep_curl_count'] += 1
            state['rep_state'] = 'START'
            feedback = "CURL COMPLETE!"
            rep_complete = 100
    return state, feedback, smooth_angle, rep_complete

def process_pushup(lm, state, quality, logger=None):
    angle = calculate_angle(lm[12], lm[14], lm[16])
    state['angle_history'].append(angle)
    smooth_angle = np.mean(state['angle_history'])
    rep_complete, feedback = 0, "Lower chest"

    if state['rep_state'] == 'START' and smooth_angle > 160:
        state['rep_state'] = 'ACTION'
        state['rep_start_time'] = time.time()
    elif state['rep_state'] == 'ACTION' and smooth_angle < 90:
        state['rep_state'] = 'FINISH'
    elif state['rep_state'] == 'FINISH' and smooth_angle > 160:
        state['last_rep_duration'] = time.time() - state.get('rep_start_time', time.time())
        state['pushup_count'] += 1
        state['rep_state'] = 'START'
        feedback = "PUSHUP COMPLETE!"
        rep_complete = 100
    return state, feedback, smooth_angle, rep_complete

def process_plank(lm, state, quality, logger=None):
    alignment = calculate_angle(lm[12], lm[24], lm[28])
    rep_complete, feedback = 0, "Align back"
    
    if 165 < alignment < 195:
        if state['plank_start'] is None: state['plank_start'] = time.time()
        state['plank_timer'] = time.time() - state['plank_start']
        feedback = "Hold steady"
    else:
        if state['plank_start'] is not None:
            state['last_rep_duration'] = time.time() - state['plank_start']
            rep_complete = 50 
            state['plank_start'] = None
    return state, feedback, alignment, rep_complete
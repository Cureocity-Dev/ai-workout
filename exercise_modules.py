import numpy as np
import time

def calculate_angle_3d(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

def calculate_angle_2d(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

class ExerciseCounter:
    def __init__(self, start_threshold, end_threshold):
        self.start_thresh = start_threshold
        self.end_thresh = end_threshold
        self.state = "START" 
        self.reps = 0
        self.feedback = "Ready"
        self.progress = 0
        self.time_in_state = 0
        self.required_frames = 1 # FIXED: Catch fast reps instantly!
        self.last_state = "START"
        
    def update(self, metric):
        span = abs(self.start_thresh - self.end_thresh)
        current_dist = abs(metric - self.start_thresh)
        
        self.progress = min(100, max(0, int((current_dist / span) * 100)))
        
        if self.state == "START":
            if self.progress < 20: self.feedback = "Ready"
            elif self.progress < 50: self.feedback = "Start Rep..."
            elif self.progress < 80: self.feedback = "Go Further..."
            
            if self.progress >= 75:
                self.time_in_state += 1
                if self.time_in_state >= self.required_frames:
                    self.state = "MID"
                    self.feedback = "Good! Now Return"
                    self.time_in_state = 0 
            else:
                self.time_in_state = 0 
        
        elif self.state == "MID":
            if self.progress >= 75: self.feedback = "Hold / Good Depth"
            elif self.progress > 25: self.feedback = "Returning..."
            
            if self.progress <= 20:
                self.time_in_state += 1
                if self.time_in_state >= self.required_frames:
                    self.reps += 1
                    self.state = "START"
                    self.feedback = "Rep Counted!"
                    self.time_in_state = 0
            else:
                self.time_in_state = 0

        return self.reps, self.feedback, self.progress

def get_dist_2d(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

def process_squat(lm, state_data, quality, logger=None):
    squat_counter = state_data['squat_counter']

    angle = calculate_angle_3d(lm[24], lm[26], lm[28]) 
    
    hip_y = (lm[23].y + lm[24].y) / 2
    knee_y = (lm[25].y + lm[26].y) / 2
    
    l_shin = get_dist_2d(lm[25], lm[27])
    r_shin = get_dist_2d(lm[26], lm[28])
    shin_len = (l_shin + r_shin) / 2
    
    ratio_progress = 0
    if shin_len > 0.05: 
        vert_dist = knee_y - hip_y
        ratio = vert_dist / shin_len
        ratio_progress = max(0, min(100, int((0.8 - ratio) / (0.8 - 0.1) * 100)))
    
    angle_progress = max(0, min(100, int((165 - angle) / (165 - 110) * 100)))
    best_progress = max(angle_progress, ratio_progress)
    
    current_min = state_data.get('min_depth', 180)
    if angle < current_min:
        state_data['min_depth'] = angle
        
    reps, fb, sm_progress = squat_counter.update(best_progress)
    
    if reps > state_data.get('squat_count', 0):
        final_depth = state_data.get('min_depth', 180)
        
        # CLINICAL MATH: True Range of Motion %
        actual_rom = 170.0 - final_depth
        raw_accuracy = (actual_rom / 80.0) * 100
        quality.score = max(0, min(100, raw_accuracy))
        
        left_knee, right_knee = lm[25], lm[26]
        left_ankle, right_ankle = lm[27], lm[28]
        if abs(left_knee.x - right_knee.x) < (abs(left_ankle.x - right_ankle.x) * 0.7):
            quality.penalize(15, "Knee Valgus: Push knees outward.")

        state_data['min_depth'] = 180
    
    state_data['squat_count'] = reps
    # FIXED: Returns quality.score to gauge
    return state_data, f"{fb}", angle, quality.score

def process_bicep(lm, state_data, quality, logger=None):
    curl_counter = state_data['curl_counter']
    
    l_angle = calculate_angle_2d(lm[11], lm[13], lm[15])
    r_angle = calculate_angle_2d(lm[12], lm[14], lm[16])
    
    # FIXED: Track moving arm (no averaging)
    angle = min(l_angle, r_angle)
    
    current_time = time.time()
    angle_history = state_data.setdefault('bicep_angle_hist', [])
    angle_history.append((current_time, angle))
    angle_history = [x for x in angle_history if current_time - x[0] <= 0.2]
    state_data['bicep_angle_hist'] = angle_history
    
    if len(angle_history) >= 2:
        dt = current_time - angle_history[0][0]
        if dt > 0.05: 
            speed = abs(angle - angle_history[0][1]) / dt
            is_lifting = angle < angle_history[0][1] 
            if is_lifting and speed > 250:
                quality.penalize(10, "Momentum Error: Control the weight, don't swing.")

    if 'current_rep_min_angle' not in state_data:
        state_data['current_rep_min_angle'] = 180
    state_data['current_rep_min_angle'] = min(state_data['current_rep_min_angle'], angle)

    # FIXED: No Deadlock! 
    prev_count = state_data.get('bicep_curl_count', 0)
    reps, fb, prog = curl_counter.update(angle)

    if reps > prev_count:
        # CLINICAL MATH
        actual_rom = 160.0 - state_data['current_rep_min_angle']
        raw_accuracy = (actual_rom / 120.0) * 100
        quality.score = max(0, min(100, raw_accuracy))
        state_data['current_rep_min_angle'] = 180

    state_data['bicep_curl_count'] = reps
    # FIXED: Returns quality.score to gauge
    return state_data, f"{fb} ({int(angle)}°)", angle, quality.score

def process_pushup(lm, state_data, quality, logger=None):
    pushup_counter = state_data['pushup_counter']
    
    l_angle = calculate_angle_2d(lm[11], lm[13], lm[15])
    r_angle = calculate_angle_2d(lm[12], lm[14], lm[16])
    
    # FIXED: Track moving arm
    angle = min(l_angle, r_angle)
    
    if angle < state_data.get('min_pushup_angle', 180):
        state_data['min_pushup_angle'] = angle
        
    reps, fb, prog = pushup_counter.update(angle)
    
    if reps > state_data.get('pushup_count', 0):
        min_ang = state_data.get('min_pushup_angle', 180)
        
        # CLINICAL MATH
        actual_rom = 170.0 - min_ang
        raw_accuracy = (actual_rom / 90.0) * 100
        quality.score = max(0, min(100, raw_accuracy))
        
        state_data['min_pushup_angle'] = 180

    state_data['pushup_count'] = reps
    # FIXED: Returns quality.score to gauge
    return state_data, f"{fb} ({int(angle)}°)", angle, quality.score

def process_plank(lm, state_data, quality, logger=None):
    hip = calculate_angle_2d(lm[11], lm[23], lm[25])
    
    if hip > 160:
        if state_data.get('plank_start') is None:
            state_data['plank_start'] = time.time()
        
        duration = time.time() - state_data['plank_start']
        state_data['plank_timer'] = duration
        quality.score = 100
        return state_data, "Holding Plank", hip, quality.score
    else:
        quality.penalize(10, "Sagging Hips: Squeeze core and glutes.")
        return state_data, "Straighten Hips, push heels back", hip, quality.score

# ==========================================
# --- DYNAMIC AUTO-CALIBRATION ENGINE ---
# ==========================================

def get_joint_angle(lm, joint_name):
    if joint_name == "Elbow":
        return min(calculate_angle_2d(lm[11], lm[13], lm[15]), calculate_angle_2d(lm[12], lm[14], lm[16]))
    elif joint_name == "Shoulder":
        return min(calculate_angle_2d(lm[23], lm[11], lm[13]), calculate_angle_2d(lm[24], lm[12], lm[14]))
    elif joint_name == "Hip":
        return min(calculate_angle_2d(lm[11], lm[23], lm[25]), calculate_angle_2d(lm[12], lm[24], lm[26]))
    elif joint_name == "Knee":
        return min(calculate_angle_2d(lm[23], lm[25], lm[27]), calculate_angle_2d(lm[24], lm[26], lm[28]))
    return 180

def auto_detect_exercise_mechanics(good_frames, bad_frames):
    angle_history = {"Elbow": [], "Shoulder": [], "Hip": [], "Knee": []}
    
    for lm in good_frames:
        for joint in angle_history.keys():
            angle_history[joint].append(get_joint_angle(lm, joint))
            
    max_range = 0
    primary_joint = "Elbow"
    start_angle, end_angle = 0, 0
    
    for joint, angles in angle_history.items():
        if not angles: continue
        j_min, j_max = min(angles), max(angles)
        rom = j_max - j_min
        
        if rom > max_range:
            max_range = rom
            primary_joint = joint
            start_angle = angles[0] 
            end_angle = j_min if start_angle > (j_max + j_min)/2 else j_max

    bad_penalty_thresh = end_angle 
    if bad_frames:
        bad_angles = [get_joint_angle(lm, primary_joint) for lm in bad_frames]
        bad_penalty_thresh = sum(bad_angles) / len(bad_angles) if bad_angles else end_angle

    return {
        "primary_joint": primary_joint,
        "start_threshold": int(start_angle),
        "end_threshold": int(end_angle),
        "bad_threshold": int(bad_penalty_thresh)
    }

def process_custom_exercise(lm, state_data, quality, config, logger=None):
    if 'custom_counter' not in state_data:
        state_data['custom_counter'] = ExerciseCounter(config['start_threshold'], config['end_threshold'])
    
    angle = get_joint_angle(lm, config['primary_joint'])
    reps, fb, prog = state_data['custom_counter'].update(angle)
    
    current_extreme = state_data.get('custom_extreme_angle', angle)
    if config['start_threshold'] > config['end_threshold']: 
        if angle < current_extreme: state_data['custom_extreme_angle'] = angle
    else: 
        if angle > current_extreme: state_data['custom_extreme_angle'] = angle
        
    if reps > state_data.get('custom_count', 0):
        achieved = state_data.get('custom_extreme_angle', angle)
        end_th = config['end_threshold']
        bad_th = config['bad_threshold']
        
        if abs(achieved - end_th) > abs(bad_th - end_th) * 0.5:
            quality.penalize(30, f"Incomplete ROM: Target is {end_th}°, you hit {int(achieved)}°")
            fb = "Rep Counted (Go Further!)"
            
        state_data['custom_extreme_angle'] = angle 
        
    state_data['custom_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, quality.score
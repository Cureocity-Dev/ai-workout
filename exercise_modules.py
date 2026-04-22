import numpy as np
import time
import random

# Upgraded Dictionary linking Biomechanical Errors to Internal/External Cues
EXERCISE_CUES = {
    "Squats": {
        "shallow_depth": {
            "internal": "Drop your hips lower, squeeze your core.",
            "external": "Sit backward into an invisible chair."
        },
        "knee_valgus": {
            "internal": "Squeeze your glutes to pull knees out.",
            "external": "Push the floor apart with your feet."
        },
        "perfect": {
            "internal": "Brace core tightly, squeeze glutes at the top.",
            "external": "Drive the floor away aggressively."
        }
    },
    "Bicep Curls": {
        "momentum": {
            "internal": "Pin your elbows to your ribs, strict isolation.",
            "external": "Control the weight, don't let it swing you."
        },
        "half_rep": {
            "internal": "Squeeze biceps fully at the top, extend fully at the bottom.",
            "external": "Drive the weight all the way to your shoulders."
        },
        "perfect": {
            "internal": "Squeeze biceps at the top, control the descent.",
            "external": "Imagine your arms are hinges, only move the forearms."
        }
    },
    "Push-ups": {
        "shallow": {
            "internal": "Brace core, keep a straight line from head to heels.",
            "external": "Imagine pushing the floor away from you."
        },
        "perfect": {
            "internal": "Tighten your glutes and core, lead with your chest.",
            "external": "Touch your chest to an invisible target on the floor."
        }
    },
    "Plank": {
        "sagging": {
            "internal": "Squeeze your glutes and draw your navel to spine.",
            "external": "Push your heels back to create a straight line."
        },
        "perfect": {
            "internal": "Engage every muscle, maintain a neutral spine.",
            "external": "Imagine you are a solid bridge from head to toe."
        }
    }
}

def get_smart_cue(exercise, error_type):
    """Returns both Internal and External cues so the user can see both coaching styles."""
    try:
        cues = EXERCISE_CUES[exercise][error_type]
        return f"INTERNAL: {cues['internal']} EXTERNAL: {cues['external']}"
    except KeyError:
        return "Check your form."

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
        # Safety catch: If calibration span is dangerously small, force it wider
        span = abs(start_threshold - end_threshold)
        if span < 40: 
            if start_threshold > end_threshold:
                end_threshold = start_threshold - 60
            else:
                end_threshold = start_threshold + 60
                
        self.start_thresh = start_threshold
        self.end_thresh = end_threshold
        
        # --- THE FIX: Start in an INIT setup state ---
        self.state = "INIT" 
        self.reps = 0
        self.feedback = "Get in starting position..."
        self.progress = 0
        
    def update(self, metric):
        span = abs(self.start_thresh - self.end_thresh)
        current_dist = abs(metric - self.start_thresh)
        
        self.progress = min(100, max(0, int((current_dist / span) * 100)))
        
        # ==========================================
        # THE IRON GATE LOGIC (Stops Fake Reps)
        # ==========================================
        
        # 1. THE SETUP GATE: Force the user to be fully relaxed (0-20%) before starting!
        if self.state == "INIT":
            if self.progress <= 20:
                self.state = "START"
                self.feedback = "Ready! Start Rep."
            else:
                self.feedback = "Return to start position..."
                
        # 2. THE UPWARD GATE
        elif self.state == "START":
            if self.progress < 20: self.feedback = "Ready"
            elif self.progress < 85: self.feedback = "Go Further..."
            
            # MUST hit 85% of the movement to trigger the "MID" phase.
            if self.progress >= 85:
                self.state = "MID"
                self.feedback = "Good! Now Return"
        
        # 3. THE DOWNWARD GATE
        elif self.state == "MID":
            if self.progress >= 80: self.feedback = "Hold / Good Depth"
            elif self.progress > 15: self.feedback = "Returning..."
            
            # MUST return all the way to 15% to get the point!
            if self.progress <= 15: 
                self.reps += 1
                self.state = "START"
                self.feedback = "Rep Counted!"

        return self.reps, self.feedback

def get_dist_2d(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

def process_squat(lm, state_data, quality, logger=None):
    squat_counter = state_data['squat_counter']
    
    l_angle = calculate_angle_3d(lm[23], lm[25], lm[27]) 
    r_angle = calculate_angle_3d(lm[24], lm[26], lm[28])
    raw_angle = (l_angle + r_angle) / 2
    
    # Smooth output
    angle = (0.6 * raw_angle) + (0.4 * state_data.get('smoothed_squat_angle', raw_angle))
    state_data['smoothed_squat_angle'] = angle
    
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
    if squat_counter.state == "MID" or best_progress > 30:
        if angle < current_min:
            state_data['min_depth'] = angle
        
    reps, fb = squat_counter.update(best_progress)
    
    prev_count = state_data.get('squat_count', 0)
    if reps > prev_count:
        final_depth = state_data.get('min_depth', 180)
        actual_rom = 170.0 - final_depth
        raw_accuracy = (actual_rom / 80.0) * 100
        
        if raw_accuracy < 40: 
            reps = prev_count 
            squat_counter.reps = prev_count
            squat_counter.state = "START" 
            
            # AI COACH FETCHES CUE
            coach_cue = get_smart_cue("Squats", "shallow_depth")
            
            fb = "Too Shallow! Rep Ignored."
            quality.penalize(50, coach_cue) # Send the smart cue to the UI and Audio!
            quality.score = int(raw_accuracy) 
        else:
            quality.score = max(0, min(100, raw_accuracy))
            left_knee, right_knee = lm[25], lm[26]
            left_ankle, right_ankle = lm[27], lm[28]
            if abs(left_knee.x - right_knee.x) < (abs(left_ankle.x - right_ankle.x) * 0.7):
                coach_cue = get_smart_cue("Squats", "knee_valgus")
                quality.penalize(15, coach_cue) 
            
            # --- THE FIX: Save the true depth angle for reporting ---
            state_data['last_rep_depth'] = final_depth

        state_data['min_depth'] = 180
    
    state_data['squat_count'] = reps
    return state_data, f"{fb}", angle, quality.score

def process_bicep(lm, state_data, quality, logger=None):
    curl_counter = state_data['curl_counter']
    
    valid_angles = []
    if lm[11].visibility > 0.3 and lm[13].visibility > 0.3 and lm[15].visibility > 0.3:
        valid_angles.append(calculate_angle_2d(lm[11], lm[13], lm[15]))
    if lm[12].visibility > 0.3 and lm[14].visibility > 0.3 and lm[16].visibility > 0.3:
        valid_angles.append(calculate_angle_2d(lm[12], lm[14], lm[16]))
        
    if valid_angles:
        raw_angle = min(valid_angles)
        state_data['last_valid_bicep'] = raw_angle
    else:
        raw_angle = state_data.get('last_valid_bicep', 160)
        
    angle = (0.6 * raw_angle) + (0.4 * state_data.get('smoothed_bicep_angle', raw_angle))
    state_data['smoothed_bicep_angle'] = angle
    
    current_time = time.time()
    angle_history = state_data.setdefault('bicep_angle_hist', [])
    angle_history.append((current_time, angle))
    angle_history = [x for x in angle_history if current_time - x[0] <= 0.2]
    state_data['bicep_angle_hist'] = angle_history
    
    if len(angle_history) >= 2:
        dt = current_time - angle_history[0][0]
        # Wait a minimum of 0.1 seconds to get a stable speed, preventing extreme jumps from micro-jitter
        if dt > 0.1: 
            speed = abs(angle - angle_history[0][1]) / dt
            is_lifting = angle < angle_history[0][1] 
            
            # THE FIX: Massively increased threshold to 1000 so it ignores AI tracking jitter entirely
            if is_lifting and speed > 1000:
                # AI COACH FETCHES CUE
                coach_cue = get_smart_cue("Bicep Curls", "momentum")
                quality.penalize(10, coach_cue)

    if 'current_rep_min_angle' not in state_data:
        state_data['current_rep_min_angle'] = 180
    
    if curl_counter.state == "MID" or angle < 140:
        state_data['current_rep_min_angle'] = min(state_data['current_rep_min_angle'], angle)

    reps, fb = curl_counter.update(angle)

    prev_count = state_data.get('bicep_curl_count', 0)
    if reps > prev_count:
        actual_rom = 160.0 - state_data['current_rep_min_angle']
        raw_accuracy = (actual_rom / 110.0) * 100
        
        if raw_accuracy < 40:
            reps = prev_count 
            curl_counter.reps = prev_count
            curl_counter.state = "START" 
            
            # AI COACH FETCHES CUE
            coach_cue = get_smart_cue("Bicep Curls", "half_rep")
            
            fb = "Half-Rep Ignored!"
            quality.penalize(50, coach_cue)
            quality.score = int(raw_accuracy)
        else:
            quality.score = max(0, min(100, raw_accuracy))
            # --- THE FIX: Save the true depth angle for reporting ---
            state_data['last_rep_depth'] = state_data['current_rep_min_angle']
            
        state_data['current_rep_min_angle'] = 180

    state_data['bicep_curl_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, quality.score

def process_pushup(lm, state_data, quality, logger=None):
    pushup_counter = state_data['pushup_counter']
    
    valid_angles = []
    if lm[11].visibility > 0.3 and lm[13].visibility > 0.3 and lm[15].visibility > 0.3:
        valid_angles.append(calculate_angle_2d(lm[11], lm[13], lm[15]))
    if lm[12].visibility > 0.3 and lm[14].visibility > 0.3 and lm[16].visibility > 0.3:
        valid_angles.append(calculate_angle_2d(lm[12], lm[14], lm[16]))
        
    if valid_angles:
        raw_angle = min(valid_angles)
        state_data['last_valid_pushup'] = raw_angle
    else:
        raw_angle = state_data.get('last_valid_pushup', 180)
        
    angle = (0.6 * raw_angle) + (0.4 * state_data.get('smoothed_pushup_angle', raw_angle))
    state_data['smoothed_pushup_angle'] = angle
    
    if 'min_pushup_angle' not in state_data:
        state_data['min_pushup_angle'] = 180
        
    if pushup_counter.state == "MID" or angle < 150:
        state_data['min_pushup_angle'] = min(state_data['min_pushup_angle'], angle)
        
    reps, fb = pushup_counter.update(angle)
    
    prev_count = state_data.get('pushup_count', 0)
    if reps > prev_count:
        min_ang = state_data.get('min_pushup_angle', 180)
        actual_rom = 170.0 - min_ang
        raw_accuracy = (actual_rom / 90.0) * 100
        
        if raw_accuracy < 40:
            reps = prev_count 
            pushup_counter.reps = prev_count
            pushup_counter.state = "START"
            fb = "Too Shallow! Rep Ignored."
            quality.penalize(50, "Rep Ignored: Chest must touch the floor.")
            quality.score = int(raw_accuracy)
        else:
            quality.score = max(0, min(100, raw_accuracy))
            # --- THE FIX: Save the true depth angle for reporting ---
            state_data['last_rep_depth'] = min_ang
            
        state_data['min_pushup_angle'] = 180

    state_data['pushup_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, quality.score

def process_plank(lm, state_data, quality, logger=None):
    raw_hip = calculate_angle_2d(lm[11], lm[23], lm[25])
    hip = (0.6 * raw_hip) + (0.4 * state_data.get('smoothed_plank_angle', raw_hip))
    state_data['smoothed_plank_angle'] = hip
    
    if hip > 160:
        if state_data.get('plank_start') is None:
            state_data['plank_start'] = time.time()
        state_data['plank_timer'] = time.time() - state_data['plank_start']
        quality.score = 100
        return state_data, "Holding Plank", hip, quality.score
    else:
        quality.penalize(10, "Sagging Hips: Squeeze core and glutes.")
        return state_data, "Straighten Hips, push heels back", hip, quality.score

def get_joint_angle(lm, joint_name):
    if joint_name == "Elbow": return min(calculate_angle_3d(lm[11], lm[13], lm[15]), calculate_angle_3d(lm[12], lm[14], lm[16]))
    elif joint_name == "Shoulder": return min(calculate_angle_3d(lm[23], lm[11], lm[13]), calculate_angle_3d(lm[24], lm[12], lm[14]))
    elif joint_name == "Hip": return min(calculate_angle_3d(lm[11], lm[23], lm[25]), calculate_angle_3d(lm[12], lm[24], lm[26]))
    elif joint_name == "Knee": return min(calculate_angle_3d(lm[23], lm[25], lm[27]), calculate_angle_3d(lm[24], lm[26], lm[28]))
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

    if max_range < 15: # Safety fallback if no movement detected
        return {"primary_joint": "Elbow", "start_threshold": 160, "end_threshold": 60, "bad_threshold": 80}

    bad_penalty_thresh = end_angle 
    if bad_frames:
        bad_angles = [get_joint_angle(lm, primary_joint) for lm in bad_frames]
        bad_penalty_thresh = sum(bad_angles) / len(bad_angles) if bad_angles else end_angle

    return {"primary_joint": primary_joint, "start_threshold": int(start_angle), "end_threshold": int(end_angle), "bad_threshold": int(bad_penalty_thresh)}

def process_custom_exercise(lm, state_data, quality, config, logger=None):
    if 'custom_counter' not in state_data:
        state_data['custom_counter'] = ExerciseCounter(config['start_threshold'], config['end_threshold'])
    
    raw_angle = get_joint_angle(lm, config['primary_joint'])
    angle = (0.6 * raw_angle) + (0.4 * state_data.get('smoothed_custom_angle', raw_angle))
    state_data['smoothed_custom_angle'] = angle
    
    reps, fb = state_data['custom_counter'].update(angle)
    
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
        
        # --- THE FIX: Save the true depth angle for reporting ---
        state_data['last_rep_depth'] = achieved
        state_data['custom_extreme_angle'] = angle
            
        state_data['custom_extreme_angle'] = angle 
        
    state_data['custom_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, quality.score
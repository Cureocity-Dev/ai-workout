import numpy as np
import time

def calculate_angle_3d(a, b, c):
    """Calculates the 3D angle at joint vertex b (good for side views)."""
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

def calculate_angle_2d(a, b, c):
    """Calculates the 2D angle (ignoring depth) at joint vertex b (good for front views)."""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

class ExerciseCounter:
    def __init__(self, start_threshold, end_threshold):
        self.start_thresh = start_threshold
        self.end_thresh = end_threshold
        self.state = "START" 
        self.reps = 0
        self.feedback = "Ready"
        self.progress = 0
        
        # Debounce logic to prevent "first frame" count or noise reps
        self.time_in_state = 0
        self.required_frames = 3 # Must hold position for 3 frames to trigger
        self.last_state = "START"
        
    def update(self, metric):
        # Calculate Progress (0 to 100%)
        # Metric can be Angle OR Normalized Height Diff
        span = abs(self.start_thresh - self.end_thresh)
        current_dist = abs(metric - self.start_thresh)
        
        # Clamp progress
        self.progress = min(100, max(0, int((current_dist / span) * 100)))
        
        # State Transition buffer
        current_state_candidate = self.state
        
        # TRIGGER LOGIC (Going Down/Engaging)
        if self.state == "START":
            if self.progress < 20:
                self.feedback = "Ready"
            elif self.progress < 50:
                self.feedback = "Start Rep..."
            elif self.progress < 80:
                self.feedback = "Go Further..."
            
            # Require 75% ROM to trigger "MID"
            if self.progress >= 75:
                # Debounce: Ensure we are really here
                self.time_in_state += 1
                if self.time_in_state >= self.required_frames:
                    self.state = "MID"
                    self.feedback = "Good! Now Return"
                    self.time_in_state = 0 # Reset for next phase
            else:
                self.time_in_state = 0 # Reset if we dipped but didn't hold
        
        # RETURN LOGIC (Coming Up/Releasing)
        elif self.state == "MID":
            if self.progress >= 75:
                self.feedback = "Hold / Good Depth"
            elif self.progress > 25:
                self.feedback = "Returning..."
            
            # Require Return to 20% ROM to count rep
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

# --- CONFIGURATION (Moved to Engine State) ---

# Helper
def get_dist_2d(a, b):
    return np.linalg.norm(np.array([a.x, a.y]) - np.array([b.x, b.y]))

def process_squat(lm, state_data, quality, logger=None):
    # Retrieve Counter from State
    squat_counter = state_data['squat_counter']

    # 1. 3D Angle Check (Side view)
    angle = calculate_angle_3d(lm[24], lm[26], lm[28]) # Hip-Knee-Ankle
    
    # 2. Scale-Invariant Vertical Ratio Check (Front view robust)
    hip_y = (lm[23].y + lm[24].y) / 2
    knee_y = (lm[25].y + lm[26].y) / 2
    
    # Shin Length (Avg of L/R)
    l_shin = get_dist_2d(lm[25], lm[27])
    r_shin = get_dist_2d(lm[26], lm[28])
    shin_len = (l_shin + r_shin) / 2
    
    ratio_progress = 0
    if shin_len > 0.05: # Only run if shins are visible/valid
        vert_dist = knee_y - hip_y
        ratio = vert_dist / shin_len
        # Map Ratio: Standing (0.8) -> 0%, Squat (0.1) -> 100%
        ratio_progress = max(0, min(100, int((0.8 - ratio) / (0.8 - 0.1) * 100)))
    
    # Angle Progress: 165 (0%) -> 110 (100%)
    angle_progress = max(0, min(100, int((165 - angle) / (165 - 110) * 100)))
    
    # Fuse metrics
    best_progress = max(angle_progress, ratio_progress)
    
    # Quality: Track Depth (Min Angle)
    current_min = state_data.get('min_depth', 180)
    if angle < current_min:
        state_data['min_depth'] = angle
        
    # Updates
    reps, fb, sm_progress = squat_counter.update(best_progress)
    
    if reps > state_data.get('squat_count', 0):
        # Rep Completed - Check Quality
        final_depth = state_data.get('min_depth', 180)
        # --- NEW: ADD FORM ERROR TEXT ---
        if final_depth > 120:
            quality.penalize(50, "Cheated (Barely squatted)")
            fb = "Too shallow! Push hips back to the wall, bend knees deeper."
        elif final_depth > 105:
            # Check for deeper but not full depth
            quality.penalize(20, "Shallow Squat: Hips must drop below knees.")
            fb = "Push hips down further!"
            
        # Optional: Add a Knee Valgus Check (Knees caving inward)
        left_knee = lm[25]
        right_knee = lm[26]
        left_ankle = lm[27]
        right_ankle = lm[28]
        # If knees are significantly closer than ankles = Valgus
        if abs(left_knee.x - right_knee.x) < (abs(left_ankle.x - right_ankle.x) * 0.7):
            quality.penalize(20, "Knee Valgus: Push knees outward. Stand at a 45-degree angle to the camera.")

        state_data['min_depth'] = 180
    
    state_data['squat_count'] = reps
    return state_data, f"{fb}", angle, sm_progress

def process_bicep(lm, state_data, quality, logger=None):
    curl_counter = state_data['curl_counter']
    
    l_angle = calculate_angle_2d(lm[11], lm[13], lm[15])
    r_angle = calculate_angle_2d(lm[12], lm[14], lm[16])
    angle = (l_angle + r_angle) / 2
    
    # Speed Check (Execute prior to gating logic to ensure current frame penalty applies)
    current_time = time.time()
    
    # Robust Speed Calculation over a 0.2s window to avoid noise jitter instantly resetting reps
    angle_history = state_data.setdefault('bicep_angle_hist', [])
    angle_history.append((current_time, angle))
    angle_history = [x for x in angle_history if current_time - x[0] <= 0.2]
    state_data['bicep_angle_hist'] = angle_history
    
    if len(angle_history) >= 2:
        dt = current_time - angle_history[0][0]
        if dt > 0.05: # Only evaluate if window is wide enough
            speed = abs(angle - angle_history[0][1]) / dt
            is_lifting = angle < angle_history[0][1] # Angle decreases from 160(down) to 50(up)
            
            # Only penalize severe momentum (swinging) on the way up.
            if is_lifting and speed > 250:
                quality.penalize(10, "Momentum Error: Control the weight, don't swing.")

    # Determine if a critical error is currently happening (e.g., Shoulder Sway/Momentum)
    # Using the existing "Momentum Error" string that this script pushes to quality
    is_cheating = quality.score < 60 or "Momentum Error: Control the weight, don't swing." in quality.active_errors

    # ONLY update the rep counter if they are not cheating
    if not is_cheating:
        # Allow the counter state machine to progress
        reps, fb, prog = curl_counter.update(angle)
    else:
        # Force the counter state machine to reset so they have to start the rep over
        curl_counter.state = "START" 
        reps = curl_counter.reps
        fb = "Form Error: Rep Reset (Slow down!)"
        prog = 0

    state_data['bicep_curl_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, prog

def process_pushup(lm, state_data, quality, logger=None):
    pushup_counter = state_data['pushup_counter']
    
    l_angle = calculate_angle_2d(lm[11], lm[13], lm[15])
    r_angle = calculate_angle_2d(lm[12], lm[14], lm[16])
    angle = (l_angle + r_angle) / 2
    
    if angle < state_data.get('min_pushup_angle', 180):
        state_data['min_pushup_angle'] = angle
        
    reps, fb, prog = pushup_counter.update(angle)
    
    if reps > state_data.get('pushup_count', 0):
        min_ang = state_data.get('min_pushup_angle', 90)
        if min_ang > 120:
             quality.penalize(50, "Incomplete ROM: Lower your chest towards the floor.")
        elif min_ang > 100:
            # --- NEW: ADD FORM ERROR TEXT ---
            quality.penalize(20, "Incomplete ROM: Chest must touch the floor, push the ground away.")
        state_data['min_pushup_angle'] = 180

    state_data['pushup_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, prog

def process_plank(lm, state_data, quality, logger=None):
    hip = calculate_angle_2d(lm[11], lm[23], lm[25])
    
    if hip > 160:
        if state_data.get('plank_start') is None:
            state_data['plank_start'] = time.time()
        
        duration = time.time() - state_data['plank_start']
        state_data['plank_timer'] = duration
        return state_data, "Holding Plank", hip, 100
    else:
        # --- NEW: ADD FORM ERROR TEXT ---
        quality.penalize(10, "Sagging Hips: Squeeze core and glutes to straighten back.")
        return state_data, "Straighten Hips, push heels back", hip, 0

# ==========================================
# --- DYNAMIC AUTO-CALIBRATION ENGINE ---
# ==========================================

def get_joint_angle(lm, joint_name):
    """Dynamically fetches the 2D angle of a requested joint (Averaging Left and Right)"""
    if joint_name == "Elbow":
        return (calculate_angle_2d(lm[11], lm[13], lm[15]) + calculate_angle_2d(lm[12], lm[14], lm[16])) / 2
    elif joint_name == "Shoulder":
        return (calculate_angle_2d(lm[23], lm[11], lm[13]) + calculate_angle_2d(lm[24], lm[12], lm[14])) / 2
    elif joint_name == "Hip":
        return (calculate_angle_2d(lm[11], lm[23], lm[25]) + calculate_angle_2d(lm[12], lm[24], lm[26])) / 2
    elif joint_name == "Knee":
        return (calculate_angle_2d(lm[23], lm[25], lm[27]) + calculate_angle_2d(lm[24], lm[26], lm[28])) / 2
    return 180

def auto_detect_exercise_mechanics(good_frames, bad_frames):
    """Analyzes demonstration frames to deduce the primary joint and thresholds."""
    angle_history = {"Elbow": [], "Shoulder": [], "Hip": [], "Knee": []}
    
    # 1. Map out every joint angle for every frame
    for lm in good_frames:
        for joint in angle_history.keys():
            angle_history[joint].append(get_joint_angle(lm, joint))
            
    max_range = 0
    primary_joint = "Elbow"
    start_angle, end_angle = 0, 0
    
    # 2. Find the joint with the highest Kinematic Variance (The one doing the work)
    for joint, angles in angle_history.items():
        if not angles: continue
        j_min, j_max = min(angles), max(angles)
        rom = j_max - j_min
        
        if rom > max_range:
            max_range = rom
            primary_joint = joint
            start_angle = angles[0] # Angle at the beginning of the recording
            # Determine if exercise is a Flexion (angle decreases) or Extension (angle increases)
            end_angle = j_min if start_angle > (j_max + j_min)/2 else j_max

    # 3. Analyze bad frames to set the penalty threshold
    bad_penalty_thresh = end_angle # Default fallback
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
    """Generic processor that tracks any custom exercise based on its auto-config."""
    # Initialize the dynamic counter if it doesn't exist
    if 'custom_counter' not in state_data:
        state_data['custom_counter'] = ExerciseCounter(config['start_threshold'], config['end_threshold'])
    
    angle = get_joint_angle(lm, config['primary_joint'])
    reps, fb, prog = state_data['custom_counter'].update(angle)
    
    # Track depth/extension for penalties
    current_extreme = state_data.get('custom_extreme_angle', angle)
    if config['start_threshold'] > config['end_threshold']: # Flexion (e.g., Curl)
        if angle < current_extreme: state_data['custom_extreme_angle'] = angle
    else: # Extension (e.g., Extension)
        if angle > current_extreme: state_data['custom_extreme_angle'] = angle
        
    # Check form when a rep is completed
    if reps > state_data.get('custom_count', 0):
        achieved = state_data.get('custom_extreme_angle', angle)
        end_th = config['end_threshold']
        bad_th = config['bad_threshold']
        
        # Did they stop closer to the 'bad' threshold than the 'end' threshold?
        if abs(achieved - end_th) > abs(bad_th - end_th) * 0.5:
            quality.penalize(30, f"Incomplete ROM: Target is {end_th}°, you hit {int(achieved)}°")
            fb = "Rep Counted (Go Further!)"
            
        state_data['custom_extreme_angle'] = angle # Reset
        
    state_data['custom_count'] = reps
    return state_data, f"{fb} ({int(angle)}°)", angle, prog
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
            fb = "Too Shallow! (Cheated)"
        elif final_depth > 105:
            # Check for deeper but not full depth
            quality.penalize(20, "Shallow Squat: Hips must drop below knees.")
            fb = "Go Deeper!"
            
        # Optional: Add a Knee Valgus Check (Knees caving inward)
        left_knee = lm[25]
        right_knee = lm[26]
        left_ankle = lm[27]
        right_ankle = lm[28]
        # If knees are significantly closer than ankles = Valgus
        if abs(left_knee.x - right_knee.x) < (abs(left_ankle.x - right_ankle.x) * 0.7):
            quality.penalize(20, "Knee Valgus: Push your knees outward.")

        state_data['min_depth'] = 180
    
    state_data['squat_count'] = reps
    return state_data, f"{fb}", angle, sm_progress

def process_bicep(lm, state_data, quality, logger=None):
    curl_counter = state_data['curl_counter']
    
    l_angle = calculate_angle_2d(lm[11], lm[13], lm[15])
    r_angle = calculate_angle_2d(lm[12], lm[14], lm[16])
    angle = (l_angle + r_angle) / 2
    
    # Updates
    reps, fb, prog = curl_counter.update(angle)
    
    # Speed Check
    current_time = time.time()
    last_time = state_data.get('last_time', current_time)
    last_angle = state_data.get('last_angle', angle)
    
    if current_time - last_time > 0:
        speed = abs(angle - last_angle) / (current_time - last_time)
        if speed > 200:
            # --- NEW: ADD FORM ERROR TEXT ---
            quality.penalize(10, "Momentum Error: Control the weight, don't swing.")
            fb += " (Slow Down!)"
            
    state_data['last_time'] = current_time
    state_data['last_angle'] = angle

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
             quality.penalize(50, "Incomplete ROM: Barely bent arms.")
        elif min_ang > 100:
            # --- NEW: ADD FORM ERROR TEXT ---
            quality.penalize(20, "Incomplete ROM: Chest must touch the floor.")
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
        quality.penalize(10, "Sagging Hips: Squeeze core to straighten back.")
        return state_data, "Straighten Hips", hip, 0
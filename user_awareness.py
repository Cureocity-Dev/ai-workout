def user_in_frame(landmarks, margin=0.05):
    for lm in landmarks:
        if lm.x < margin or lm.x > 1 - margin:
            return False
        if lm.y < margin or lm.y > 1 - margin:
            return False
    return True

def is_user_fully_visible(landmarks):
    required_points = [0, 11, 12, 23, 24, 27, 28]  # head, shoulders, hips, ankles
    
    for p in required_points:
        if landmarks[p].visibility < 0.5:
            return False
    return True

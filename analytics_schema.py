# Analytics Schema: Defines what the system should observe
# This is a simple dictionary structure for observations (no storage yet)

analytics_observation = {
    "timestamp": None,  # Timestamp of the observation (e.g., datetime object or ISO string)
    "exercise_name": "",  # Name of the exercise (e.g., "Squats", "Bicep Curls")
    "rep_number": 0,  # Current rep number in the set
    "joint_angles": {},  # Dictionary of joint angles used (e.g., {"elbow": 90, "knee": 120})
    "quality_score": 0,  # Quality score of the rep (0-100)
    "correction_triggered": None,  # Any correction triggered (e.g., "Lower your elbows" or None)
    "in_frame_status": True  # Boolean indicating if user is fully in frame
}

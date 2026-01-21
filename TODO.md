# TODO: Add Quality Score Feature

## Step 1: Modify exercise_modules.py
- [ ] Update process_squat to calculate and return depth_score based on min_depth
- [ ] Update process_bicep to calculate and return depth_score based on min_angle
- [ ] Update process_pushup to calculate and return depth_score based on min_elbow_angle
- [ ] Update process_plank to return depth_score=0

## Step 2: Update ExerciseEngine.process
- [x] Modify process method to calculate rep_quality = (depth_score + alignment_score) / 2 for rep exercises
- [x] Keep alignment_score for Plank

## Step 3: Update app.py display
- [x] Change display to "Rep Quality: score%" for rep exercises
- [x] Keep "FORM: score/100" for Plank

## Step 4: Test the implementation
- [x] Run the app and verify the quality score displays correctly
- [x] Fixed bug where quality score was always 50% - now only updates when rep is completed
- [x] Fixed bug where partial reps were not counting - now counts partial reps that went low enough

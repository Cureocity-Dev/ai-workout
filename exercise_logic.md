# Exercise Detection Logic

## Squat Detection
- Uses hip, knee, ankle landmarks
- Calculates knee angle
- Down state: knee angle < 85°
- Up state: knee angle > 160°
- Valid repetition requires stable down and up transitions

## Bicep Curl Detection
- Uses shoulder, elbow, wrist landmarks
- Elbow angle thresholding
- Detects curl completion using angular state transitions

## Noise Filtering
- Uses frame-based counters
- Prevents false positives due to jitter

## Accuracy Strategy
- Multi-frame confirmation
- Movement state machine
- Angle smoothing

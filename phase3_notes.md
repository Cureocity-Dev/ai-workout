# Phase 3 Data Boundaries

## What Data Will Be Logged

- **Rep Completion Events**: Logs for when a repetition is completed, including exercise type, rep number, and quality score (e.g., `[LOG] rep_completed exercise=squat rep=5 quality=0.82`).
- **Quality Score Calculations**: Logs when quality scores are calculated for reps, capturing the numerical score (e.g., `[LOG] quality_calculated exercise=squat quality=0.82`).
- **Correction Triggered Events**: Logs for form corrections detected, including exercise type and correction type (e.g., `[LOG] correction_triggered exercise=squat correction=back_straight`).

All logs are printed to the console only and include:
- Timestamp (implicit via console output)
- Exercise name
- Rep number (for rep events)
- Quality score (for rep and quality events)
- Correction type (for correction events)

## What Will NOT Be Logged

- **Video or Image Data**: No raw video frames, images, or pose landmark coordinates are logged or stored.
- **Personal Identifiable Information (PII)**: No user names, IDs, or other identifying data.
- **Full Pose Data**: Only aggregated metrics like angles and scores are derived; raw landmark data is not persisted.
- **Audio Data**: No microphone input or audio recordings.
- **Location Data**: No GPS or device location information.
- **Device Metadata**: No device IDs, OS versions, or hardware details.

## Why This Data Helps Accuracy Later

- **Rep Completion Logs**: Provide ground truth for training models to detect rep boundaries accurately, improving exercise counting reliability.
- **Quality Score Logs**: Enable supervised learning for form quality assessment, allowing models to predict and score form in real-time.
- **Correction Logs**: Support anomaly detection and feedback systems, helping to identify common errors and suggest improvements, enhancing user experience and safety.
- **Privacy Alignment**: By logging only aggregated, non-sensitive metrics, we maintain user privacy while collecting actionable data for AI improvement.
- **Performance**: Console-only logging ensures no storage overhead, allowing for high-frequency data collection without impacting app performance.

This approach balances data utility for AI development with strict privacy and performance requirements.

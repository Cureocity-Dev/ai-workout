import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cv2.namedWindow("Workout AI Demo")

print("Camera opened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame")
        break

    print("Frame captured, processing...")

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(img_rgb)

    if result.pose_landmarks:
        mp_draw.draw_landmarks(
            frame, 
            result.pose_landmarks, 
            mp_pose.POSE_CONNECTIONS
        )
        print("Pose landmarks detected")
    else:
        print("No pose landmarks detected")

    cv2.imshow("Workout AI Demo", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

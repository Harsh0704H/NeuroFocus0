import cv2
import mediapipe as mp
import numpy as np
import time

print("Starting program...")

def eye_aspect_ratio(eye):
    A = np.linalg.norm(np.array(eye[1]) - np.array(eye[5]))
    B = np.linalg.norm(np.array(eye[2]) - np.array(eye[4]))
    C = np.linalg.norm(np.array(eye[0]) - np.array(eye[3]))
    return (A + B) / (2.0 * C)

LEFT_EYE = [33, 160, 158, 133, 153, 144]


blink_count = 0
frames_closed = 0
ear_history = []


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

print("Opening camera...")


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2)

if not cap.isOpened():
    print("ERROR: Camera not opening")
    exit()

print("Camera opened successfully")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Failed to grab frame")
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            h, w, _ = frame.shape

            
            nose = face_landmarks.landmark[1]
            nx, ny = int(nose.x * w), int(nose.y * h)
            cv2.circle(frame, (nx, ny), 5, (255, 0, 0), -1)

            
            frame_center_x = w // 2

            
            if abs(nx - frame_center_x) > 100:
                status = "LOOKING AWAY!"
                color = (0, 0, 255)
            else:
                status = "ATTENTIVE"
                color = (0, 255, 0)

            cv2.putText(frame, status, (50, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            
            eye_points = []
            for idx in LEFT_EYE:
                landmark = face_landmarks.landmark[idx]
                x, y = int(landmark.x * w), int(landmark.y * h)
                eye_points.append((x, y))
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            if len(eye_points) == 6:
                ear = eye_aspect_ratio(eye_points)

                
                ear_history.append(ear)
                if len(ear_history) > 5:
                    ear_history.pop(0)

                avg_ear = sum(ear_history) / len(ear_history)

                
                if avg_ear < 0.23:
                    frames_closed += 1
                else:
                    if 1 <= frames_closed <= 4:
                        blink_count += 1
                    frames_closed = 0

                # Status text
                if avg_ear < 0.23:
                    cv2.putText(frame, "BLINKING", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    cv2.putText(frame, "FOCUSED", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    
    cv2.putText(frame, f"Blinks: {blink_count}", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)


    if frames_closed > 15:
        cv2.putText(frame, "YOU ARE DROWSY!", (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("NeuroFocus AI", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
import sys
import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import pygame

from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QVBoxLayout, QLabel


ai_running = False
music_on = False
dimming_on = False

blink_count = 0
frames_closed = 0
ear_history = []
focus_score = 100

pygame.mixer.init()

def toggle_music_func():
    global music_on
    if not music_on:
        pygame.mixer.music.load("music.mp3") 
        pygame.mixer.music.play(-1)
        music_on = True
    else:
        pygame.mixer.music.stop()
        music_on = False

 
def run_ai():
    global ai_running, blink_count, frames_closed, ear_history, focus_score

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    time.sleep(2)

    if not cap.isOpened():
        print("Camera not working")
        return

    while ai_running:
        ret, frame = cap.read()
        if not ret:
            continue

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        status = "ATTENTIVE"

        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:

                
                nose = face_landmarks.landmark[1]
                nx, ny = int(nose.x * w), int(nose.y * h)
                cv2.circle(frame, (nx, ny), 5, (255, 0, 0), -1)

                if abs(nx - (w // 2)) > 100:
                    status = "LOOKING AWAY"
                    color = (0, 0, 255)
                else:
                    status = "ATTENTIVE"
                    color = (0, 255, 0)

                cv2.putText(frame, status, (50, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

                
                LEFT_EYE = [33, 160, 158, 133, 153, 144]
                eye_points = []

                for idx in LEFT_EYE:
                    lm = face_landmarks.landmark[idx]
                    x, y = int(lm.x * w), int(lm.y * h)
                    eye_points.append((x, y))
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                if len(eye_points) == 6:
                    A = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
                    B = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))
                    C = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))
                    ear = (A + B) / (2.0 * C)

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

                    if avg_ear < 0.23:
                        cv2.putText(frame, "BLINKING", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    else:
                        cv2.putText(frame, "FOCUSED", (50, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        
        if status == "ATTENTIVE":
            focus_score += 0.2
        else:
            focus_score -= 0.5

        if frames_closed > 15:
            focus_score -= 1

        focus_score = max(0, min(100, focus_score))

        cv2.putText(frame, f"Focus: {int(focus_score)}%", (50, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        
        if frames_closed > 15:
            cv2.putText(frame, "TAKE A BREAK!", (50, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        
        if dimming_on:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

        cv2.imshow("NeuroFocus AI", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


class App(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Neuro-Focus")
        self.setGeometry(200, 200, 400, 300)

        layout = QVBoxLayout()

        self.label = QLabel("AI Status: OFF")
        layout.addWidget(self.label)

        btn_start = QPushButton("Start AI")
        btn_start.clicked.connect(self.start_ai)
        layout.addWidget(btn_start)

        btn_stop = QPushButton("Stop AI")
        btn_stop.clicked.connect(self.stop_ai)
        layout.addWidget(btn_stop)

        btn_music = QPushButton("Toggle Music")
        btn_music.clicked.connect(toggle_music_func)
        layout.addWidget(btn_music)

        btn_dim = QPushButton("Toggle Dimming")
        btn_dim.clicked.connect(self.toggle_dim)
        layout.addWidget(btn_dim)

        self.setLayout(layout)

    def start_ai(self):
        global ai_running
        ai_running = True
        self.label.setText("AI Status: ON")
        threading.Thread(target=run_ai).start()

    def stop_ai(self):
        global ai_running
        ai_running = False
        self.label.setText("AI Status: OFF")

    def toggle_dim(self):
        global dimming_on
        dimming_on = not dimming_on


app = QApplication(sys.argv)
window = App()
window.show()
sys.exit(app.exec_())
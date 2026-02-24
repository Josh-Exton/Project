import pandas as pd
import cv2
from FaceFeatureExtractor import FaceFeatureExtractor
from DrowsinessModel import DrowsinessModel
from collections import deque
import numpy as np

class DrowsinessWebcam:
    def __init__(self):
        self.model = DrowsinessModel().get_best_model()
        self.extractor = FaceFeatureExtractor()

        # Rolling window buffers (≈1 second at 30 FPS)
        self.window_size = 30
        self.ear_buffer = deque(maxlen=self.window_size)
        self.mar_buffer = deque(maxlen=self.window_size)

        # EAR threshold used for PERCLOS (must match training)
        self.ear_threshold = 0.25

    def run(self):
        cap = cv2.VideoCapture(0)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))

            # ---- Feature extraction (per frame) ----
            frame_features = self.extractor.extract_frame_features(frame)

            if frame_features is not None:
                ear = frame_features["ear"]
                mar = frame_features["mar"]

                self.ear_buffer.append(ear)
                self.mar_buffer.append(mar)

                # ---- Only predict once buffer is full ----
                if len(self.ear_buffer) == self.window_size:
                    X = pd.DataFrame([{
                        "ear_mean": np.mean(self.ear_buffer),
                        "ear_std": np.std(self.ear_buffer),
                        "mar_mean": np.mean(self.mar_buffer),
                        "mar_std": np.std(self.mar_buffer),
                        "perclos": np.mean(
                            np.array(self.ear_buffer) < self.ear_threshold
                        )
                    }])

                    pred = self.model.predict(X)[0]

                    if pred == 0:
                        text = "NOT DROWSY"
                        color = (0, 255, 0)
                    else:
                        text = "DROWSY"
                        color = (0, 0, 255)

                    cv2.putText(
                        frame,
                        text,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        color,
                        3
                    )

                else:
                    # Warm-up message
                    cv2.putText(
                        frame,
                        "Calibrating...",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (255, 255, 0),
                        3
                    )

            cv2.imshow("Drowsiness Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
import mediapipe as mp
import numpy as np
import cv2

class FaceFeatureExtractor:
    def __init__(self):
        # Initialize MediaPipe Face Mesh for landmark detection
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def preprocess(self, frame):
        """
        Optional image enhancement: apply histogram equalization on the Y (brightness) channel
        to normalize illumination:contentReference[oaicite:11]{index=11}.
        """
        img_yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        # Equalize the Y channel histogram (lighting normalization)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

    def extract_frame_features(self, frame):
        # Extract drowsiness-related features from a single image/frame. Returns a dict.

        # (Optional) Preprocess the image for better landmark stability
        frame_proc = self.preprocess(frame)

        # Convert BGR to RGB as MediaPipe expects RGB images
        rgb_frame = cv2.cvtColor(frame_proc, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return {}  # No face detected
        
        # Use the first detected face
        face_landmarks = results.multi_face_landmarks[0].landmark
        h, w, _ = frame_proc.shape

        # Helper to convert normalized landmarks to pixel coords
        def lm_to_px(idx):
            lm = face_landmarks[idx]
            return np.array([int(lm.x * w), int(lm.y * h)], dtype=np.float32)

        # Compute Eye Aspect Ratio (EAR) for left and right eyes:contentReference[oaicite:12]{index=12}
        # Using landmark indices from MediaPipe FaceMesh (6 points per eye):contentReference[oaicite:13]{index=13}:contentReference[oaicite:14]{index=14}
        le = [lm_to_px(i) for i in (33, 160, 158, 133, 153, 144)]  # left eye points
        re = [lm_to_px(i) for i in (362, 385, 387, 263, 373, 380)]  # right eye points
        # Verticals and horizontals for EAR formula
        le_vert1 = np.linalg.norm(le[1] - le[4])
        le_vert2 = np.linalg.norm(le[2] - le[5])
        le_horiz = np.linalg.norm(le[0] - le[3])
        re_vert1 = np.linalg.norm(re[1] - re[4])
        re_vert2 = np.linalg.norm(re[2] - re[5])
        re_horiz = np.linalg.norm(re[0] - re[3])
        # EAR = (sum of vertical distances) / (2 * horizontal distance)
        EAR_left = (le_vert1 + le_vert2) / (2.0 * le_horiz) if le_horiz != 0 else 0
        EAR_right = (re_vert1 + re_vert2) / (2.0 * re_horiz) if re_horiz != 0 else 0
        EAR = (EAR_left + EAR_right) / 2.0

        # Compute Mouth Aspect Ratio (MAR)
        # Using approximate landmark indices: 
        # corners of mouth (61, 291) and inner-mouth points (13, 14, 308, 402)
        left_corner = lm_to_px(61)
        right_corner = lm_to_px(291)
        mouth_vert1 = np.linalg.norm(lm_to_px(13) - lm_to_px(14))
        mouth_vert2 = np.linalg.norm(lm_to_px(308) - lm_to_px(402))
        mouth_horiz = np.linalg.norm(left_corner - right_corner)
        MAR = (mouth_vert1 + mouth_vert2) / (2.0 * mouth_horiz) if mouth_horiz != 0 else 0

        # Estimate head tilt (roll) angle from eye-centers (simple approximation)
        left_eye_center = (lm_to_px(33) + lm_to_px(133)) / 2.0
        right_eye_center = (lm_to_px(362) + lm_to_px(263)) / 2.0
        dx = right_eye_center[0] - left_eye_center[0]
        dy = right_eye_center[1] - left_eye_center[1]
        head_tilt = np.degrees(np.arctan2(dy, dx))  # roll in degrees

        # Simple binary indicators
        features = {}
        features['EAR_left'] = float(EAR_left)
        features['EAR_right'] = float(EAR_right)
        features['EAR'] = float(EAR)
        features['MAR'] = float(MAR)
        # Flag closed eyes if EAR is very low (blink or prolonged closure):contentReference[oaicite:15]{index=15}
        features['eye_closed'] = int(EAR < 0.37)
        # Flag mouth open (yawning) if MAR exceeds a threshold (tunable)
        features['yawn'] = int(MAR > 0.5)
        features['head_tilt'] = float(head_tilt)
        return features

    def extract_video_features(self, video_path, target_fps):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30

        skip = int(round(fps / target_fps))
        if skip < 1:
            skip = 1

        feature_list = []
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % skip == 0:
                feature = self.extract_frame_features(frame)
                if feature:
                    feature_list.append(feature)

            frame_id += 1

        cap.release()
        return feature_list
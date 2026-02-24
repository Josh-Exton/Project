import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from FaceFeatureExtractor import FaceFeatureExtractor

class DatasetCreator:
    def __init__(self):
        self.base_path = os.path.dirname(os.path.abspath(__file__))
        self.csv_path = os.path.join(self.base_path, "drowsiness_features.csv")
        self.extractor = FaceFeatureExtractor()
        self.meta_keys = ["source_path", "source_file"]

        # Unified feature order (VERY important for ML)
        self.feature_keys = [
            'EAR_left', 'EAR_right', 'EAR',
            'MAR', 'eye_closed', 'yawn', 'head_tilt'
        ]

    def _features_to_vector(self, feature_dict):
        """Convert dict to fixed-size numeric vector"""
        return np.array([feature_dict[k] for k in self.feature_keys], dtype=np.float32)

    def load_uta_dataset(self):
        uta_path = os.path.join(self.base_path, "UTA Real-Life Drowsiness Dataset")

        X, y = [], []

        print("Loading UTA video dataset...")

        for subject in tqdm(sorted(os.listdir(uta_path))):
            subject_path = os.path.join(uta_path, subject)
            if not os.path.isdir(subject_path):
                continue

            for video_name, label in [("0.mov", 0), ("10.mov", 1)]:
                video_path = os.path.join(subject_path, video_name)
                if not os.path.exists(video_path):
                    continue

                features = self.extractor.extract_video_features(video_path, target_fps = 0.5)

                for f in features:
                    if not f:
                        continue  # skip frames where no face detected
                    X.append({
                        "features": self._features_to_vector(f),
                        "label": label,
                        "source_path": video_path,
                        "source_file": video_name
                    })
                    y.append(label)

        return np.array(X), np.array(y)

    def load_ddd_dataset(self):
        ddd_path = os.path.join(self.base_path, "Driver Drowsiness Dataset (DDD)")

        X, y = [], []

        print("Loading DDD image dataset...")

        class_map = {
            "Non Drowsy": 0,
            "Drowsy": 1
        }

        for folder, label in class_map.items():
            folder_path = os.path.join(ddd_path, folder)

            for img_name in tqdm(os.listdir(folder_path)):
                img_path = os.path.join(folder_path, img_name)

                frame = cv2.imread(img_path)
                if frame is None:
                    continue

                f = self.extractor.extract_frame_features(frame)
                if not f:
                    continue

                X.append({
                    "features": self._features_to_vector(f),
                    "label": label,
                    "source_path": img_path,
                    "source_file": img_name
                })
                y.append(label)

        return np.array(X), np.array(y)

    def _save_dataset(self, X, filename):
        data = []

        for item in X:
            row = dict(zip(self.feature_keys, item["features"]))
            row["label"] = item["label"]
            row["source_path"] = item["source_path"]
            row["source_file"] = item["source_file"]
            data.append(row)

        df = pd.DataFrame(data)
        path = os.path.join(self.base_path, filename)
        df.to_csv(path, index=False)
        print(f"Saved: {path}")

    def build_dataset(self):
        # Load separately
        X_uta, y_uta = self.load_uta_dataset()
        X_ddd, y_ddd = self.load_ddd_dataset()

        # Save individual CSVs
        self._save_dataset(X_uta, "uta_features.csv")
        self._save_dataset(X_ddd, "ddd_features.csv")

        # Combine
        X_combined = list(X_uta) + list(X_ddd)
        self._save_dataset(X_combined, "drowsiness_features_combined.csv")
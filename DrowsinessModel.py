import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV, RandomizedSearchCV, HalvingRandomSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import  StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from scipy import stats
import os
import joblib

class DrowsinessModel:
    def __init__(self, retune_model=False):
        self.base_path = os.path.dirname(os.path.abspath(__file__))
        self.csv_path = os.path.join(self.base_path, "ddd_features.csv")
        self.model_dir = os.path.join(self.base_path, "saved_models")
        os.makedirs(self.model_dir, exist_ok=True)

        self.retune = retune_model
        self.stratified_k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        self._load_data()
        self._split_data()
        self._define_param_grids()

    def set_retune(self, retune_model=False):
        self.retune = retune_model

    # Data
    def _load_data(self):
        self.df = pd.read_csv(self.csv_path)
        self.X = self.df.drop(columns=["label", "source_path", "source_file"])
        self.y = self.df["label"]

    def _split_data(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=42
        )

    # Parameter Grids
    def _define_param_grids(self):
        self.logistic_param_grid = [
            {
                'logistic__solver': ['liblinear'],
                'logistic__penalty': ['l1', 'l2'],
                'logistic__C': [1, 10, 100, 1000, 10000],
                'logistic__class_weight': [None, 'balanced']
            },

            {
                'logistic__solver': ['saga'],
                'logistic__penalty': ['elasticnet'],
                'logistic__l1_ratio': [0.1, 0.5, 0.9],
                'logistic__C': [1, 10, 100, 1000, 10000],
                'logistic__class_weight': [None, 'balanced']
            },

            {
                'logistic__solver': ['saga'],
                'logistic__penalty': ['l1', 'l2', None],
                'logistic__C': [1, 10, 100, 1000, 10000],
                'logistic__class_weight': [None, 'balanced']

            },

            {
                'logistic__solver': ['lbfgs', 'newton-cg'],
                'logistic__penalty': ['l2', None],
                'logistic__C': [1, 10, 100, 1000, 10000],
                'logistic__class_weight': [None, 'balanced']
            }
        ]

        self.rf_param_grid = {
            "n_estimators": [200, 500],
            "max_depth": [None, 10, 50],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "max_features": [None, "sqrt", "log2", 0.3, 0.5, 0.7],
            "bootstrap": [True, False],
            "criterion": ["gini", "entropy", "log_loss"],
            "ccp_alpha": [0.0, 0.001, 0.01, 0.05],
            "class_weight": [None, "balanced"]
        }
        
        self.knn_param_grid = {
            'knn__n_neighbors': [3, 5, 7, 9, 11 ,13, 15, 17, 19, 21, 23, 25, 27, 29],
            'knn__weights': ['uniform', 'distance'],
            'knn__metric': ['euclidean', 'manhattan', 'minkowski', 'chebyshev'],
            "knn__algorithm": ['auto', "ball_tree", "kd_tree", "brute"],  
            'knn__leaf_size': [5, 10, 20, 30, 40, 50, 60],
            'knn__p': [1, 2, 3]
        }

        self.dt_param_grid = {
            'max_depth': [None, 5, 10, 20, 30, 40,50],
            'min_samples_split': [2, 5, 10, 15, 20, 25],
            'min_samples_leaf': [1, 2, 4, 8, 16],
            'min_weight_fraction_leaf': [0.0, 0.01, 0.05, 0.1],
            'criterion': ['gini', 'entropy', 'log_loss'],
            'splitter': ['best', 'random'],
            'class_weight': [None, 'balanced'],
            'max_features': [None, 'sqrt', 'log2'],
            'ccp_alpha': [0.0, 0.01, 0.05, 0.1],
            'max_leaf_nodes': [None, 10, 20, 50, 100],
            'min_impurity_decrease': [0, 0.01, 0.05]
        }

        self.svm_param_grid = [{
            'svc__C': [0.01, 0.1, 1, 10, 50, 100],
            'svc__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 0.5, 1],
            'svc__kernel': ['rbf', 'sigmoid', 'poly'],
            'svc__shrinking': [True, False], 
            'svc__probability': [False],
            'svc__class_weight': [None, 'balanced']
            },

            {
            'svc__C': [0.01, 0.1, 1, 10, 50, 100],
            'svc__kernel': ['linear'],
            'svc__shrinking': [True, False], 
            'svc__probability': [False],
            'svc__class_weight': [None, 'balanced']
            }
        ]

    # Utils
    def save_model(self, model, name):
        path = os.path.join(self.model_dir, f"{name}.joblib")
        joblib.dump(model, path)

    def load_model(self, name):
        path = os.path.join(self.model_dir, f"{name}.joblib")
        return joblib.load(path)

    def model_exists(self, name):
        return os.path.exists(os.path.join(self.model_dir, f"{name}.joblib"))

    def evaluate(self, model, x_test, y_test, x_train=None, y_train=None):
        if isinstance(model, Pipeline):
            model_name = model.steps[-1][1].__class__.__name__
        else:
            model_name = model.__class__.__name__

        if x_train is None and y_train is None:
            evaluation_type = "validation"
        else:
            cv_scores = cross_val_score(
                model, x_train, y_train, cv=self.stratified_k_fold
            )
            model.fit(x_train, y_train)
            print(f"Cross-Validation Mean Accuracy: {np.mean(cv_scores) * 100:.2f}%")
            print(f"Cross-Validation Std: {np.std(cv_scores):.2f}")
            evaluation_type = "train / test"

        predictions = model.predict(x_test)
        print(f"\nClassification Report for {model_name} ({evaluation_type} set):")
        print("Classification Report:\n", classification_report(y_test, predictions))

        cm = confusion_matrix(y_test, predictions)
        display = ConfusionMatrixDisplay(confusion_matrix=cm)
        display.plot(cmap=plt.cm.Blues)
        plt.title(f"Confusion Matrix for {model_name}")
        plt.tight_layout()
        plt.show()
        plt.close()

    # Tune
    def tune_model(self, pipeline, grid, name):

        print(f"\nTuning {name}...")

        search = HalvingRandomSearchCV(
            pipeline,
            grid,
            scoring="recall_macro",
            cv=self.stratified_k_fold,
            factor=3,
            n_jobs=-1,
            verbose=1
        )

        search.fit(self.X_train, self.y_train)

        print(f"\nBest {name} parameters:")
        for k, v in search.best_params_.items():
            print(f"{k}: {v}")

        best_model = search.best_estimator_
        self.save_model(best_model, name)

        return best_model

    # Run
    def run(self):
        model_map = {
            "2": ("Logistic Regression",
                  Pipeline([("scaler", StandardScaler()),
                            ("logistic", LogisticRegression(max_iter=1000))]),
                  self.logistic_param_grid,
                  "logistic"),

            "3": ("KNN",
                  Pipeline([("scaler", StandardScaler()),
                            ("knn", KNeighborsClassifier())]),
                  self.knn_param_grid,
                  "knn"),

            "4": ("Decision Tree",
                  DecisionTreeClassifier(random_state=42),
                  self.dt_param_grid,
                  "decision_tree"),

            "5": ("Random Forest",
                  RandomForestClassifier(random_state=42),
                  self.rf_param_grid,
                  "random_forest"),

            "6": ("SVM",
                  Pipeline([("scaler", StandardScaler()),
                            ("svc", SVC())]),
                  self.svm_param_grid,
                  "svm")
        }

        # Menu
        while True:
            print("\nSelect models to use:")
            print("0 - Exit")
            print("1 - All models")

            for k, (name, _, _, _) in model_map.items():
                print(f"{k} - {name}")

            # selection = input("\nEnter choices: ").strip()

            selection = "1"  # For testing, automatically select all models

            if selection == "0":
                return

            choices = [c.strip() for c in selection.split(",")]

            if "1" in choices:
                selected = list(model_map.keys())
                break

            selected = [c for c in choices if c in model_map]

            if selected:
                break

            print("Invalid choice.")

        # Train/Load models
        trained_models = []

        for key in selected:

            name, pipeline, grid, save_key = model_map[key]

            print(f"\n--- {name} ---")

            if self.retune:
                print("Retuning model as retune_model is set to True")
                model = self.tune_model(pipeline, grid, save_key)

            elif not self.model_exists(save_key):
                print("No saved model found. Tuning new model")
                model = self.tune_model(pipeline, grid, save_key)
            else:
                print("Loading saved model...")
                model = self.load_model(save_key)

            trained_models.append((name, model))
            #self.evaluate(model, self.X_test, self.y_test, self.X_train, self.y_train)

        self.best_model = trained_models[-1][1]

        return trained_models
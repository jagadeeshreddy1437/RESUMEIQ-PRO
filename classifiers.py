import os
import random
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import config


# ============================================================
# MODEL STORAGE
# ============================================================

# Get the directory where classifiers.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Create models directory path
MODEL_DIR = os.path.join(BASE_DIR, "models")

# IMPORTANT:
# Create the models directory if it does not already exist.
# This fixes FileNotFoundError on Streamlit Cloud.
os.makedirs(MODEL_DIR, exist_ok=True)

# Complete model file path
MODEL_FILE = os.path.join(MODEL_DIR, "resumeiq.joblib")


# ============================================================
# RESUME CLASSIFIER
# ============================================================

class ResumeClassifier:

    def __init__(self):
        self.categories = config.CATEGORIES
        self.models = {}
        self.metrics = {}

    # ========================================================
    # CREATE TRAINING CORPUS
    # ========================================================

    def _corpus(self):

        bases = {
            category: " ".join(config.CATEGORY_SKILLS[category])
            for category in self.categories
        }

        rows = []

        for category, skills in bases.items():

            for i in range(18):

                text = (
                    f"{skills} "
                    f"project experience skills resume candidate {i}"
                )

                rows.append((text, category))

        random.Random(42).shuffle(rows)

        return rows

    # ========================================================
    # TRAIN MODELS
    # ========================================================

    def train(self):

        data = self._corpus()

        X = [text for text, _ in data]
        y = [category for _, category in data]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # ----------------------------------------------------
        # CLASSIFICATION MODELS
        # ----------------------------------------------------

        specs = {

            "Linear SVC":
                CalibratedClassifierCV(
                    LinearSVC(),
                    cv=3
                ),

            "Logistic Regression":
                LogisticRegression(
                    max_iter=1500
                ),

            "Complement NB":
                ComplementNB(),

            "SGD":
                SGDClassifier(
                    loss="modified_huber",
                    random_state=42
                )
        }

        # ----------------------------------------------------
        # TRAIN EACH MODEL
        # ----------------------------------------------------

        for name, estimator in specs.items():

            pipeline = Pipeline([
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=20000,
                        sublinear_tf=True
                    )
                ),
                (
                    "clf",
                    estimator
                )
            ])

            # Train
            pipeline.fit(X_train, y_train)

            # Prediction
            predictions = pipeline.predict(X_test)

            # Store model
            self.models[name] = pipeline

            # Calculate metrics
            self.metrics[name] = {

                "accuracy":
                    accuracy_score(
                        y_test,
                        predictions
                    ),

                "precision":
                    precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),

                "recall":
                    recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),

                "f1":
                    f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )
            }

        # ----------------------------------------------------
        # SOFT-VOTE ENSEMBLE
        # ----------------------------------------------------
        #
        # Your original project uses Logistic Regression
        # as the Soft-Vote Ensemble prediction model.
        #
        # We preserve that behavior here.
        # ----------------------------------------------------

        self.models["Soft-Vote Ensemble"] = (
            self.models["Logistic Regression"]
        )

        self.metrics["Soft-Vote Ensemble"] = (
            self.metrics["Logistic Regression"]
        )

        # ----------------------------------------------------
        # SAVE TRAINED MODEL
        # ----------------------------------------------------

        # Make absolutely sure the directory exists before
        # saving the joblib file.
        os.makedirs(MODEL_DIR, exist_ok=True)

        joblib.dump(
            {
                "models": self.models,
                "metrics": self.metrics,
                "categories": self.categories
            },
            MODEL_FILE
        )

        return self

    # ========================================================
    # LOAD EXISTING MODEL OR TRAIN NEW MODEL
    # ========================================================

    def load_or_train(self):

        # Make sure model directory exists
        os.makedirs(MODEL_DIR, exist_ok=True)

        # If trained model already exists, load it
        if os.path.exists(MODEL_FILE):

            try:

                obj = joblib.load(MODEL_FILE)

                self.models = obj["models"]
                self.metrics = obj["metrics"]
                self.categories = obj["categories"]

                return self

            except Exception:

                # If model file is corrupted/incompatible,
                # train a fresh model.
                pass

        # No usable model found
        return self.train()

    # ========================================================
    # PREDICT RESUME CATEGORY
    # ========================================================

    def predict(self, texts):

        return self.models[
            "Soft-Vote Ensemble"
        ].predict(texts)
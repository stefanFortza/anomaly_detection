# %%
import numpy as np
import scipy
import sklearn.datasets
import sklearn.pipeline
import sklearn.preprocessing
from numpy.typing import NDArray
from pyod.models.base import BaseDetector
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import OneClassSVM


# %% Funcții ajutătoare
def fit_and_get_scores(
    model: BaseDetector, X: NDArray[np.float64], y: NDArray[np.int_]
) -> NDArray[np.float64]:
    model.fit(X, y)
    return model.decision_function(X)


# %% Încărcarea și pregătirea datelor
def load_data():
    data = scipy.io.loadmat("src/anomaly_detection/lab2/cardio.mat")
    X = data["X"]
    y = data["y"].ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.6, random_state=42
    )

    contamination = np.sum(y_train == 1) / len(y_train)

    y_train = np.where(y_train == 0, 1, -1)
    y_test = np.where(y_test == 0, 1, -1)

    return X_train, X_test, y_train, y_test, contamination


# %% Definirea modelului
def build_model(contamination):
    pipe = sklearn.pipeline.Pipeline(
        [
            ("scaler", sklearn.preprocessing.StandardScaler()),
            ("svm", OneClassSVM()),
        ]
    )

    return GridSearchCV(
        estimator=pipe,
        param_grid=[
            {
                "svm__kernel": ["rbf", "poly", "sigmoid"],
                "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1],
                "svm__nu": [0.01, 0.05, contamination, 0.1, 0.2, 0.5],
            },
            {
                "svm__kernel": ["linear"],
                "svm__nu": [0.01, 0.05, contamination, 0.1, 0.2, 0.5],
            },
        ],
        scoring="balanced_accuracy",
    )


# %% Antrenarea modelului
def train_model(clf, X_train, y_train):
    return clf.fit(X_train, y_train)


# %% Evaluarea rezultatelor
def print_results(clf, X_test, y_test):
    y_test_pred: np.ndarray = clf.predict(X_test)

    ba_test: np.float64 = balanced_accuracy_score(y_test, y_test_pred)

    print("Best parameters:", clf.best_params_)
    print(f"Best CV Balanced Accuracy:   {clf.best_score_:.4f}")
    print(f"Test Balanced Accuracy:      {ba_test:.4f}")


# %% Rulare completă
def run():
    X_train, X_test, y_train, y_test, contamination = load_data()
    clf = build_model(contamination)
    clf = train_model(clf, X_train, y_train)
    print_results(clf, X_test, y_test)


# %% Celule interactive: încarcă datele
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, contamination = load_data()


# %% Celule interactive: construiește modelul
if __name__ == "__main__":
    clf = build_model(contamination)


# %% Celule interactive: antrenează modelul
if __name__ == "__main__":
    clf = train_model(clf, X_train, y_train)


# %% Celule interactive: afișează rezultatele
if __name__ == "__main__":
    print_results(clf, X_test, y_test)

# %%
import matplotlib.pyplot as pyplot
import numpy as np
import pyod
import scipy
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pyod.models.kpca import KPCA
from pyod.models.pca import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

# %%

data = scipy.io.loadmat("shuttle.mat")
X = data["X"]
y = data["y"].ravel()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.6, random_state=42
)

# around 7% of the data is anomalous
contamination = np.sum(y_train) / len(y_train)

X_norm, X_test_norm = pyod.utils.standardizer(X_train, X_test)
# y_train = np.where(y_train == 0, 1, -1)
# y_test = np.where(y_test == 0, 1, -1)


clf = PCA(contamination=contamination)
clf.fit(X_norm)


# %%
def plot_cum_var_step(cum_var: NDArray[np.float64], fig: Figure):
    ax = fig.add_subplot(1, 1, 1)
    ax.step(range(1, len(cum_var) + 1), cum_var, where="mid", color="blue")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance Ratio")
    ax.set_title("Cumulative Explained Variance by PCA")
    ax.grid()


cum_var: np.ndarray = np.cumsum(clf.explained_variance_) / np.sum(
    clf.explained_variance_
)

fig = pyplot.figure(figsize=(10, 5))
plot_cum_var_step(cum_var, fig)
pyplot.show()

# %%

y_pred = clf.predict(X_test_norm)

ba_train = balanced_accuracy_score(y_train, clf.labels_)
ba_test = balanced_accuracy_score(y_test, y_pred)

balanced_accuracy_scores = {"train": ba_train, "test": ba_test}
print(f"Balanced Accuracy Score: {balanced_accuracy_scores}")
# %%

X_train_kpca, _, y_train_kpca, _ = train_test_split(
    X_norm,
    y_train,
    train_size=3000,
    stratify=y_train,
    random_state=42,
)


X_norm, X_test_norm = pyod.utils.standardizer(X_train_kpca, X_test)

clf_kpca = KPCA(contamination=contamination)
clf_kpca.fit(X_norm)

# %%
y_pred_kpca = clf_kpca.predict(X_test_norm)

# %%
ba_train_kpca = balanced_accuracy_score(y_train_kpca, clf_kpca.labels_)
ba_test_kpca = balanced_accuracy_score(y_test, y_pred_kpca)

balanced_accuracy_scores_kpca = {"train": ba_train_kpca, "test": ba_test_kpca}
print(f"Balanced Accuracy Score: {balanced_accuracy_scores_kpca}")

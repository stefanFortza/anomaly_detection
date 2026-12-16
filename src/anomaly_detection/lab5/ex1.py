from typing import cast

import numpy as np
import numpy.random
import sklearn
import sklearn.datasets
from matplotlib import pyplot
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.ocsvm import OCSVM
from pyod.utils.data import generate_data
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def plot_3d_scatter(data: NDArray[np.float64], fig: Figure):
    ax = fig.add_subplot(2, 2, 1, projection="3d")

    ax.scatter(data[:, 0], data[:, 1], data[:, 2], c="blue", alpha=0.5)
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    ax.set_title("3D Scatter Plot of Multivariate Normal Distribution")
    ax.legend(["Data Points"])


def plot_cum_var_step(cum_var: NDArray[np.float64], fig: Figure):
    ax = fig.add_subplot(2, 2, 2)
    ax.step(range(1, len(cum_var) + 1), cum_var, where="mid", color="blue")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance Ratio")
    ax.set_title("Cumulative Explained Variance by PCA")
    ax.grid()


def plot_eign_variances_bar(eigenvalues: NDArray[np.float64], fig: Figure):
    ax = fig.add_subplot(2, 2, 3)
    ax.bar(range(1, len(eigenvalues) + 1), eigenvalues, color="blue")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("Eigenvalues of Covariance Matrix")
    ax.grid()


def run():
    mean_vector = np.array([5, 10, 2])
    cov_matrix = np.array([[3, 2, 2], [2, 10, 1], [2, 1, 2]])
    data = np.random.multivariate_normal(mean_vector, cov_matrix, size=500)
    data = data - np.mean(data, axis=0)  # Center the data

    fig = pyplot.figure(figsize=(14, 8))

    plot_3d_scatter(data, fig)

    # Perform PCA

    covariance_matrix = np.cov(data, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    eigenvalues = eigenvalues[::-1]
    cum_var = np.cumsum(eigenvalues) / np.sum(eigenvalues)

    plot_cum_var_step(cum_var, fig)
    plot_eign_variances_bar(eigenvalues, fig)

    data_transformed = data @ eigenvalues.reshape(-1, 1)

    delta_inv_sqrt_eigenvalues = np.diag(np.sqrt(eigenvalues ** (-1)))
    data_normalized = data_transformed @ delta_inv_sqrt_eigenvalues
    print("Normalized Data Shape:", data_normalized)

    # pyplot.show()


if __name__ == "__main__":
    run()

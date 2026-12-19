# %%
import numpy as np
import pyod
import scipy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# %%
data = scipy.io.loadmat("shuttle.mat")
X = data["X"]
y = data["y"].ravel()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# around 7% of the data is anomalous
contamination = np.sum(y_train) / len(y_train)

scaler = MinMaxScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# %%

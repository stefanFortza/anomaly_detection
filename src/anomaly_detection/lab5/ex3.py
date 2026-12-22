# %%
import keras
import matplotlib.pyplot as plt
import numpy as np
import scipy
from sklearn.metrics import balanced_accuracy_score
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


class Autoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential(
            [
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(5, activation="relu"),
                keras.layers.Dense(3, activation="relu"),
            ]
        )
        self.decoder = keras.Sequential(
            [
                keras.layers.Dense(5, activation="relu"),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(9, activation="sigmoid"),
            ]
        )

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# %%
autoencoder = Autoencoder()
autoencoder.compile(optimizer="adam", loss="mse")
history = autoencoder.fit(
    X_train,
    X_train,
    epochs=100,
    batch_size=1024,
    shuffle=True,
    validation_data=(X_test, X_test),
)

# %%
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Autoencoder Training vs. Validation Loss")
plt.legend()
plt.grid(True)
plt.show()

# %%
X_train_pred = autoencoder.predict(X_train)
X_test_pred = autoencoder.predict(X_test)

train_scores = np.mean(np.square(X_train - X_train_pred), axis=1)
test_scores = np.mean(np.square(X_test - X_test_pred), axis=1)

threshold = np.quantile(train_scores, 1 - contamination)

y_train_pred = np.where(train_scores > threshold, 1, 0)
y_test_pred = np.where(test_scores > threshold, 1, 0)

train_bacc = balanced_accuracy_score(y_train, y_train_pred)
test_bacc = balanced_accuracy_score(y_test, y_test_pred)

print(f"Training Balanced Accuracy: {train_bacc:.4f}")
print(f"Test Balanced Accuracy: {test_bacc:.4f}")

# %%
import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.metrics import balanced_accuracy_score

# %%
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train.astype(np.float32) / 255.0
x_test = x_test.astype(np.float32) / 255.0
x_train = np.reshape(x_train, (len(x_train), 28, 28, 1))
x_test = np.reshape(x_test, (len(x_test), 28, 28, 1))

noise_factor = 0.35

noise = tf.random.normal(shape=x_train.shape, mean=0.0, stddev=1.0)
x_train_noisy = x_train + noise_factor * noise
noise = tf.random.normal(shape=x_test.shape, mean=0.0, stddev=1.0)
x_test_noisy = x_test + noise_factor * noise

x_train_noisy = tf.clip_by_value(x_train_noisy, clip_value_min=0.0, clip_value_max=1.0)
x_test_noisy = tf.clip_by_value(x_test_noisy, clip_value_min=0.0, clip_value_max=1.0)

# %%


class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential(
            [
                layers.Conv2D(
                    filters=8,
                    kernel_size=(3, 3),
                    activation="relu",
                    strides=2,
                    padding="same",
                ),
                layers.Conv2D(
                    filters=4,
                    kernel_size=(3, 3),
                    activation="relu",
                    strides=2,
                    padding="same",
                ),
            ]
        )

        self.decoder = keras.Sequential(
            [
                layers.Conv2DTranspose(
                    filters=4,
                    kernel_size=(3, 3),
                    activation="relu",
                    strides=2,
                    padding="same",
                ),
                layers.Conv2DTranspose(
                    filters=8,
                    kernel_size=(3, 3),
                    activation="relu",
                    strides=2,
                    padding="same",
                ),
                layers.Conv2D(
                    filters=1,
                    kernel_size=(3, 3),
                    activation="sigmoid",
                    padding="same",
                ),
            ]
        )

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


# %%

autoencoder = ConvAutoencoder()
autoencoder.compile(optimizer="adam", loss="mse")
autoencoder.fit(
    x_train,
    x_train,
    epochs=10,
    batch_size=64,
    shuffle=True,
    validation_data=(x_test, x_test),
)

# %%
x_train_pred = autoencoder.predict(x_train)
x_test_pred = autoencoder.predict(x_test)
x_test_noisy_pred = autoencoder.predict(x_test_noisy)

# %%
train_loss = np.mean(
    keras.losses.mean_squared_error(x_train, x_train_pred), axis=(1, 2)
)

threshold = np.mean(train_loss) + np.std(train_loss)

train_scores = train_loss
test_scores = np.mean(keras.losses.mean_squared_error(x_test, x_test_pred), axis=(1, 2))
test_scores_noisy = np.mean(
    keras.losses.mean_squared_error(x_test_noisy, x_test_noisy_pred), axis=(1, 2)
)

# %%
y_test_pred = np.where(test_scores > threshold, 1, 0)
y_test_noisy_pred = np.where(test_scores_noisy > threshold, 1, 0)

# %%
acc_original = np.mean(y_test_pred == 0)
acc_noisy = np.mean(y_test_noisy_pred == 1)

print(f"Accuracy on original test images: {acc_original:.4f}")
print(f"Accuracy on noisy test images: {acc_noisy:.4f}")

# %%
n = 5
plt.figure(figsize=(10, 8))

rows = [
    ("Original", x_test),
    ("Noisy", x_test_noisy),
    ("Reconstructed (Original)", x_test_pred),
    ("Reconstructed (Noisy)", x_test_noisy_pred),
]

for row_idx, (title, images) in enumerate(rows):
    for col_idx in range(n):
        ax = plt.subplot(4, n, row_idx * n + col_idx + 1)
        img = images[col_idx]
        if hasattr(img, "numpy"):
            img = img.numpy()
        plt.imshow(img.squeeze(), cmap="gray")
        if col_idx == 0:
            ax.set_ylabel(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()
plt.show()

# %%
denoising_autoencoder = ConvAutoencoder()
denoising_autoencoder.compile(optimizer="adam", loss="mse")

# %%
denoising_autoencoder.fit(
    x_train_noisy,
    x_train,
    epochs=10,
    batch_size=64,
    shuffle=True,
    validation_data=(x_test_noisy, x_test),
)

# %%
x_test_pred_d = denoising_autoencoder.predict(x_test)
x_test_noisy_pred_d = denoising_autoencoder.predict(x_test_noisy)

# %%
n = 5
plt.figure(figsize=(10, 8))

rows = [
    ("Original", x_test),
    ("Noisy", x_test_noisy),
    ("Reconstructed (Original)", x_test_pred_d),
    ("Reconstructed (Noisy)", x_test_noisy_pred_d),
]

for row_idx, (title, images) in enumerate(rows):
    for col_idx in range(n):
        ax = plt.subplot(4, n, row_idx * n + col_idx + 1)
        img = images[col_idx]
        if hasattr(img, "numpy"):
            img = img.numpy()
        plt.imshow(img.squeeze(), cmap="gray")
        if col_idx == 0:
            ax.set_ylabel(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

plt.tight_layout()
plt.show()

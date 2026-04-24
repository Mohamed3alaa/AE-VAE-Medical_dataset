import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.train import train_autoencoder

# Train model
model, encoder, dataset, _ = train_autoencoder("data/raw", target_label=0, epochs=3)

# Collect latent features
features = []

for images, _ in dataset.take(10):
    latent = encoder.predict(images)
    latent = latent.reshape(latent.shape[0], -1)
    features.append(latent)

features = np.concatenate(features, axis=0)

# PCA to 2D
pca = PCA(n_components=2)
reduced = pca.fit_transform(features)

# Plot
plt.figure(figsize=(6, 6))
plt.scatter(reduced[:, 0], reduced[:, 1], s=5)
plt.title("Latent Space (PCA)")
plt.show()
import numpy as np
import matplotlib.pyplot as plt

from src.train import train_vae

# Train VAE
vae, encoder, decoder, dataset, _ = train_vae(
    "data/raw",
    target_label=0,
    epochs=3
)

# Generate random latent vectors
latent_dim = 128
z = np.random.normal(size=(10, latent_dim))

# Generate images
generated_images = decoder.predict(z)

# Plot
plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(generated_images[i])
    plt.axis("off")

plt.suptitle("Generated Images (VAE)")
plt.show()
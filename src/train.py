import tensorflow as tf
import matplotlib.pyplot as plt

from src.data_processing import load_dataset, filter_by_label
from src.model import build_autoencoder, build_vae


# =========================
# Autoencoder Training
# =========================
def train_autoencoder(data_dir: str, target_label: int = 0, epochs: int = 5):
    """
    Train Autoencoder on a specific class.
    """

    # Load dataset
    dataset = load_dataset(data_dir)

    # Filter class
    dataset = filter_by_label(dataset, target_label)

    # Reconstruction task
    dataset = dataset.map(lambda x, y: (x, x))

    # Build model
    model, encoder = build_autoencoder()

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Train
    history = model.fit(dataset, epochs=epochs)

    return model, encoder, dataset, history


# =========================
# VAE Training
# =========================
def train_vae(data_dir: str, target_label: int = 0, epochs: int = 5):
    """
    Train Variational Autoencoder
    """

    # Load dataset
    dataset = load_dataset(data_dir)

    # Filter class
    dataset = filter_by_label(dataset, target_label)

    # Reconstruction task
    dataset = dataset.map(lambda x, y: (x, x))

    # Build VAE
    vae, encoder, decoder = build_vae()

    vae.compile(
        optimizer='adam',
        loss='mse'   # reconstruction loss
    )

    # Train
    history = vae.fit(dataset, epochs=epochs)

    return vae, encoder, decoder, dataset, history


# =========================
# Reconstruction Visualization
# =========================
def show_reconstruction(model, dataset, num_images=5):
    """
    Show original vs reconstructed images.
    """

    for images, _ in dataset.take(1):
        reconstructed = model.predict(images)

        plt.figure(figsize=(12, 4))

        for i in range(num_images):
            # Original
            plt.subplot(2, num_images, i + 1)
            plt.imshow(images[i])
            plt.title("Original")
            plt.axis("off")

            # Reconstructed
            plt.subplot(2, num_images, i + 1 + num_images)
            plt.imshow(reconstructed[i])
            plt.title("Reconstructed")
            plt.axis("off")

        plt.tight_layout()
        plt.show()
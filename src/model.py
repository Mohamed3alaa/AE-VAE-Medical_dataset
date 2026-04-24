
import tensorflow as tf
from tensorflow.keras import layers, models


# =========================
# Autoencoder 
# =========================
def build_autoencoder(input_shape=(64, 64, 3)):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D(2, padding='same')(x)

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2, padding='same')(x)

    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)

    encoder = models.Model(inputs, x, name="encoder")

    # Decoder
    encoded_input = layers.Input(shape=(16, 16, 128))

    x = layers.UpSampling2D(2)(encoded_input)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)

    outputs = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)

    decoder = models.Model(encoded_input, outputs, name="decoder")

    autoencoder = models.Model(inputs, decoder(encoder(inputs)), name="autoencoder")

    return autoencoder, encoder


# =========================
# VAE
# =========================

class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def build_vae(input_shape=(64, 64, 3), latent_dim=128):

    # Encoder
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D(2, padding='same')(x)

    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2, padding='same')(x)

    x = layers.Flatten()(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

    z = Sampling()([z_mean, z_log_var])

    encoder = models.Model(inputs, [z_mean, z_log_var, z], name="vae_encoder")

    # Decoder
    latent_inputs = layers.Input(shape=(latent_dim,))

    x = layers.Dense(16 * 16 * 64, activation='relu')(latent_inputs)
    x = layers.Reshape((16, 16, 64))(x)

    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)

    outputs = layers.Conv2D(3, 3, activation='sigmoid', padding='same')(x)

    decoder = models.Model(latent_inputs, outputs, name="vae_decoder")

    # VAE Model
    outputs = decoder(z)
    vae = models.Model(inputs, outputs, name="vae")

    kl_loss = -0.5 * tf.reduce_mean(
        1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
    )

    vae.add_loss(kl_loss)

    return vae, encoder, decoder
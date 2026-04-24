from src.train import train_vae

vae, encoder, decoder, dataset, _ = train_vae(
    "data/raw",
    target_label=0,
    epochs=3
)

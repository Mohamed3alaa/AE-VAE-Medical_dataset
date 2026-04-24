from src.train import train_autoencoder, show_reconstruction

# Train model على class 0
model, dataset, _ = train_autoencoder("data/raw", target_label=0, epochs=3)

# Show results
show_reconstruction(model, dataset)
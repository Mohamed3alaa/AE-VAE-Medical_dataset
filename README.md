# AE & VAE for Medical Image Representation Learning

## 📌 Overview

This project implements **Autoencoder (AE)** and **Variational Autoencoder (VAE)** models for learning compact representations of medical images.
The goal is to analyze reconstruction quality, explore latent space behavior, and generate new samples.

---

## 🧠 Objectives

* Train an Autoencoder (AE) for image reconstruction
* Implement a Variational Autoencoder (VAE) with probabilistic latent space
* Visualize latent representations using PCA
* Compare AE and VAE performance
* Explore applications such as denoising and image generation

---

## ⚙️ Project Structure

```
AE_VAE_MEDICAL/
│
├── src/
│   ├── model.py          # AE & VAE architectures
│   ├── train.py          # Training pipelines
│   ├── data_processing.py # Dataset loading & preprocessing
│
├── notebooks/
│   └── final.ipynb       # Experiments & visualizations
│
├── requirements.txt
├── README.md
```

---

## 🚀 Features

* ✔ Autoencoder (AE) for reconstruction
* ✔ Variational Autoencoder (VAE) with latent sampling
* ✔ Latent space visualization (PCA)
* ✔ Reconstruction comparison (AE vs VAE)
* ✔ Image generation using VAE
* ✔ Denoising capability

---

## 📊 Results

* AE achieves lower reconstruction loss
* VAE produces smoother but blurrier images
* VAE enables realistic sample generation
* Latent space shows meaningful structure

---

## 🖼️ Visualizations

The notebook includes:

* Reconstruction results (Original vs AE vs VAE)
* Latent space plots
* Generated samples
* Loss comparison curves

---

## ▶️ How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run training:

```bash
python src/train.py
```

3. Open the notebook:

```
notebooks/final.ipynb
```

---

## 📌 Notes

* Dataset is not included in this repository
* Uses TensorFlow and tf.data pipeline
* Designed following modular code structure

---

## 🎯 Conclusion

This project demonstrates how AE and VAE learn representations differently.
AE focuses on accurate reconstruction, while VAE provides a structured latent space enabling generation.

---

# Conditional GAN for MNIST Digit Generation

## Overview

This project implements a **Conditional Generative Adversarial Network (CGAN)** using PyTorch to generate handwritten MNIST digits conditioned on class labels (0–9). The generator receives both random noise and digit labels, enabling controlled digit generation.

## Features

- Conditional image generation using class labels
- PyTorch-based implementation
- MNIST handwritten digit dataset
- GPU (CUDA) support
- Automatic saving of generated samples after each epoch

## Dataset

- **Dataset:** MNIST
- **Classes:** 10 (Digits 0–9)
- **Image Size:** 28 × 28 grayscale

## Model Architecture

### Generator

- Input: Random noise vector (100-D) + Label embedding
- Fully connected layers:
  - 256 → ReLU
  - 512 → ReLU
  - 1024 → ReLU
  - 784 → Tanh
- Output: 28×28 generated digit image

### Discriminator

- Input: Image + Label embedding
- Fully connected layers:
  - 512 → LeakyReLU
  - 256 → LeakyReLU
  - 1 → Sigmoid
- Output: Real/Fake probability

## Training Configuration

| Parameter | Value |
|------------|--------|
| Epochs | 20 |
| Batch Size | 128 |
| Latent Dimension | 100 |
| Learning Rate | 0.0002 |
| Optimizer | Adam |
| Loss Function | BCE Loss |

## Installation

```bash
pip install torch torchvision
```

## Run Training

```bash
python cgan_mnist.py
```

## Output

Generated images are saved after every epoch in:

```text
generated_digits/
├── epoch_0.png
├── epoch_1.png
├── ...
└── epoch_19.png
```

## Project Structure

```text
.
├── cgan_mnist.py
├── data/
├── generated_digits/
└── README.md
```

## Results

The CGAN learns the distribution of handwritten digits and generates realistic digit samples conditioned on the specified class labels. Generated image quality improves progressively during training.

## License

This project is intended for educational and research purposes.

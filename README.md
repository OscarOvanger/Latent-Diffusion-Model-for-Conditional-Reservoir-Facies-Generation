# Latent Diffusion Model for Conditional Reservoir Facies Generation

Reference implementation for conditional geological facies generation with both a U-Net GAN baseline and a latent diffusion pipeline.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-diffusion-ee4c2c?logo=pytorch&logoColor=white)
![Research](https://img.shields.io/badge/status-research%20code-6C8E5E)

```mermaid
flowchart LR
    A["CSV facies realizations"] --> B["Dataset importer"]
    B --> C["U-Net GAN"]
    B --> D["VQ-VAE stage"]
    D --> E["Latent diffusion stage"]
    C --> F["Conditional samples"]
    E --> F
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Expected Data Layout

The training code expects facies realizations stored as CSV files under `dataset/<dirname>/`, where `<dirname>` is configured in the YAML files:

- `configs/unet_gan.yaml`
- `configs/ldm.yaml`

For the default U-Net GAN setup, the code uses `dataset/facies_200/`.

For the default LDM setup, the code uses `dataset/facies_5000/`.

Each CSV file should contain a single facies realization on a regular grid.

## Training

### U-Net GAN baseline

```bash
python train.py --method unet_gan
```

Sampling:

```bash
python sample.py --method unet_gan
```

Configuration lives in `configs/unet_gan.yaml`.

### Latent Diffusion Model

Stage 1 trains the VQ-VAE encoder and decoder:

```bash
python train.py --method ldm_stage1
```

Stage 2 trains diffusion in the learned latent space:

```bash
python train.py --method ldm_stage2
```

To run both stages in sequence:

```bash
python train.py --method ldm
```

LDM settings live in `configs/ldm.yaml`.

## Repository Layout

- `train.py`: top-level training launcher.
- `sample.py`: top-level sampling launcher for the U-Net GAN baseline.
- `configs/`: experiment configuration files.
- `methods/unet_gan/`: pix2pix-style conditional GAN implementation.
- `methods/ldm/`: VQ-VAE and latent diffusion implementation.
- `preprocessing/`: dataset loading and conditioning utilities.
- `.docker/Dockerfile`: container starting point.

## Reproducibility Notes

- Set dataset paths in the YAML configs before running training.
- Stage 2 diffusion expects the Stage 1 checkpoint in `methods/ldm/saved_models/`.
- W&B logging is enabled by the training scripts.
- Install a CUDA-compatible PyTorch build if you plan to train on GPU.

# Denoising Microscopic Images with Noise2Void (U-Net)

## Overview
This repository contains a small project on denoising microscopic images using a self-supervised Noise2Void approach based on a U-Net architecture. The key idea is to learn denoising from a single noisy image (or a small set of noisy images) by masking (creating a blind-spot) during training, so the network cannot trivially copy the target pixel.

The project includes:
- Preprocessing and patch extraction
- Classical denoising baselines (for comparison)
- Training and inference using a Noise2Void-style U-Net model

## Files
- `01_data_preparation_grayscale_denoising.ipynb`
  Loads microscopy images, prepares grayscale/noisy samples, and creates patches for training/validation.

- `02_opencv_preprocessing_and_filters.ipynb`
  OpenCV-based preprocessing and classical denoising methods (example: median filtering) for baseline comparison.

- `03_train_noise2void_unet.py`
  End-to-end training and inference script for Noise2Void (U-Net). Includes:
  - loading TIFF images from a directory
  - patch generation and train/val split
  - model configuration and training
  - prediction (denoising) and saving output TIFF

## Method (short)
1. Load microscopy images (TIFF) and remove alpha channel if present.
2. Extract non-overlapping patches and split into train/validation sets.
3. Train a Noise2Void model (U-Net) using masked pixels (blind-spot idea).
4. Run inference on a noisy image and save the denoised output.

## Requirements
Typical dependencies:
- Python 3.8+
- numpy
- matplotlib
- tensorflow
- n2v (Noise2Void)
- csbdeep
- imageio / tifffile (depending on your TIFF I/O)

Install example:
pip install numpy matplotlib tensorflow csbdeep n2v

## Data
Place your TIFF images inside a folder (example):
- `n2v/`
  - `*.tiff`

The training script expects a directory of TIFF images and will extract patches from them.

## How to Run

### Option A: Notebooks
1. Open `01_data_preparation_grayscale_denoising.ipynb` and run cells to prepare patches and inspect data.
2. Open `02_opencv_preprocessing_and_filters.ipynb` to run classical denoising baselines.

### Option B: Training Script
1. Ensure your TIFF images are placed in `n2v/`.
2. Run:
python 03_train_noise2void_unet.py

Outputs:
- trained model folder under `models/` (depending on your configuration)
- denoised prediction saved as a TIFF file (example: `pred_train.tiff`)

## Notes
- Patch size, batch size, and epochs can be adjusted in the training script.
- For large images, tiling can be enabled during prediction to reduce memory usage.

## References
- Krull, A., Buchholz, T. O., & Jug, F. (2019). Noise2Void: Learning Denoising from Single Noisy Images.
- Xie, Y., Xie, Y., & Ji, S. (2020). Noise2Same: Optimizing A Self-Supervised Bound for Image Denoising.
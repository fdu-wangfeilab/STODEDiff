# STODEDiff

## Motivation

Spatial transcriptomics enables the profiling of gene expression while preserving spatial context, providing a powerful approach for studying tissue organization and spatially coordinated biological processes. However, most spatial transcriptomics datasets are collected as discrete tissue sections, leaving gaps between slices and limiting continuous three-dimensional (3D) reconstruction.

Many existing spatial transcriptomics reconstruction methods rely on spatial coordinates, slice indices, or neighboring slices to generate intermediate sections, without explicitly modeling global cross-slice variation. This limits their performance in slice prediction and 3D reconstruction tasks.

## Results

We propose STODEDiff, a generative framework for continuous spatial transcriptomics slice reconstruction.

STODEDiff first embeds spatial gene expression profiles into latent representations using variational autoencoders, and then models cross-slice evolution with a Neural Ordinary Differential Equation (Neural ODE). The predicted latent states are used to condition a latent diffusion model, enabling the generation of spatially coherent and biologically meaningful gene expression patterns at unobserved slice positions.

By learning continuous latent trajectories, STODEDiff supports both interpolation between observed slices and extrapolation beyond the observed range.

Across multiple spatial transcriptomics datasets, STODEDiff improves or matches competing methods in:
- interpolation
- extrapolation
- marker-gene recovery
- clustering consistency
- differential expression analysis

The framework also enables dense intermediate-slice generation for 3D visualization.

## Framework

![Framework](framework.png)

## Overview

STODEDiff models spatial transcriptomics slice progression as a continuous latent dynamical process.

STODEDiff models spatial transcriptomics slice progression as a continuous latent dynamical process.

The framework combines:

- Variational autoencoder
- Neural ODE
- Diffusion reconstruction
- Continuous slice interpolation

## Environment

```bash
conda create -n stodediff python=3.8
conda activate stodediff

pip install -r requirements.txt
```

## Dataset

Dataset:

[Google Drive](https://drive.google.com/drive/folders/1-MDyj9ZNgjjnMz8MUVUUo--dTISUeQ--?usp=sharing)


## Running

Single slice reconstruction:

```bash
python test_STODEDiff.py
```

Multi-slice reconstruction:

```bash
python test_STODEDiff_multiSlice.py
```

# STODEDiff

## Motivation

Spatial transcriptomics enables the profiling of gene expression while preserving spatial context, providing a powerful approach for studying tissue organization and spatially coordinated biological processes. However, most spatial transcriptomics datasets are collected as discrete tissue sections, leaving gaps between slices and limiting continuous three-dimensional (3D) reconstruction.

Many existing spatial transcriptomics reconstruction methods rely on spatial coordinates, slice indices, or neighboring slices to generate intermediate sections, without explicitly modeling global cross-slice variation, which may limit their performance in reconstructing unobserved slices.

## Results

We propose STODEDiff, a generative framework for continuous spatial transcriptomics slice reconstruction.

STODEDiff first embeds spatial gene expression profiles into latent representations using variational autoencoders, and then models cross-slice evolution with a Neural Ordinary Differential Equation (Neural ODE). The predicted latent states are used to condition a latent diffusion model, enabling the generation of spatially coherent and biologically meaningful gene expression patterns at unobserved slice positions.

By learning continuous latent trajectories, STODEDiff supports both interpolation between observed slices and extrapolation beyond the observed range.

Across multiple spatial transcriptomics datasets, STODEDiff achieves higher reconstruction accuracy than competing methods in most interpolation and extrapolation settings, preserves marker-gene expression patterns, and supports downstream clustering and differential expression analyses, while enabling dense intermediate-slice generation for 3D visualization.

## Framework

![Framework](framework.png)

## Overview

STODEDiff models spatial transcriptomics slice progression as a continuous latent dynamical process.

The framework combines:

- Variational autoencoders
- Neural ODE-based latent dynamics
- Latent diffusion model
- Continuous slice interpolation and extrapolation

## Environment

```bash
conda create -n stodediff python=3.8
conda activate stodediff

pip install -r requirements.txt
```

## Dataset

Dataset: [Zenodo](https://doi.org/10.5281/zenodo.25411951)

Place the downloaded files (`Data1_processed.h5ad`–`Data4_processed.h5ad`) in the `dataset/` folder.

The processed data are mapped to shared reference locations; the code for constructing the reference locations is in `process/grid.py`.


## Running

Create the folders for checkpoints and results before the first run:

```bash
mkdir -p ckpt/vae ckpt/diff ckpt/ode result
```

Single-slice reconstruction: set `dataset` and `split_type` at the top of `test_STODEDiff.py`; the ODE-stage batch size and iterations for each task are given in the comments.

```bash
python test_STODEDiff.py
```

Consecutive multi-slice reconstruction (Dataset 1):

```bash
python test_STODEDiff_multiSlice.py
```

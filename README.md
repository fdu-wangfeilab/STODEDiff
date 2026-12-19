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

Dataset: [Google Drive](https://drive.google.com/drive/folders/1-MDyj9ZNgjjnMz8MUVUUo--dTISUeQ--?usp=sharing)

Place the downloaded files (`Data1_processed.h5ad`–`Data4_processed.h5ad`) in the `dataset/` folder.

- Dataset 1: mouse olfactory bulb (Slide-seqV2), 8 sections (0–7)
- Dataset 2: human DLPFC (10x Visium), 12 sections from three donors, indexed 0–11 in the code (0–3: Br5292, 4–7: Br5595, 8–11: Br8100); the paper uses the within-donor index 0–3. The test sections are 6 (Br5595, Slice 2; sample 151671) for interpolation and 11 (Br8100, Slice 3; sample 151676) for extrapolation.
- Dataset 3: DLPFC donor Br5292, 4 sections (0–3), preprocessed separately
- Dataset 4: *Drosophila* embryo E16-18h_a (Stereo-seq), 13 sections (0–12)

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

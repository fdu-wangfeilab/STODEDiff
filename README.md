# STODEDiff

STODEDiff enables continuous reconstruction of spatial transcriptomics slices via latent dynamical modeling.

---

## Overview

STODEDiff models spatial transcriptomics slice progression as a continuous latent dynamical process.

The framework combines:

- Variational autoencoder
- Neural ODE
- Diffusion reconstruction
- Continuous slice interpolation

---

## Environment

```bash
conda create -n stodediff python=3.8
conda activate stodediff

pip install -r requirements.txt
```

---

## Dataset

Dataset:

[Google Drive](https://drive.google.com/drive/folders/1-MDyj9ZNgjjnMz8MUVUUo--dTISUeQ--?usp=sharing)

---

## Running

Single slice reconstruction:

```bash
python test_STODEDiff.py
```

Multi-slice reconstruction:

```bash
python test_STODEDiff_multiSlice.py
```

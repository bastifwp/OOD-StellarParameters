# OCEANS

<p align="center">
  <img height="90" alt="OCEANS logo" src="https://github.com/user-attachments/assets/8586cdff-21cf-4feb-8e9a-7253995c6e32" />
  &nbsp;&nbsp;
  <img height="90" alt="Funded by the European Union" src="https://github.com/user-attachments/assets/1df5e268-3782-481e-82c6-f4ec6d84f7cc" />
</p>

<p align="center">
  <em>Master's thesis "Distribution Shift Detection in Massive Star Spectra Applied to Stellar Parameter Prediction" (Universidad Técnica Federico Santa María, 2026), developed within the OCEANS (HORIZON Europe) project.</em>
</p>

---
## Overview
**Summary**: Detection, measurement and reduction of the **synthetic gap** between synthetic and observed spectra of massive stars, using denoising diffusion models.

Neural networks trained on synthetic stellar spectra often perform worse on observed spectra, because both domains differ: observations include noise, continuum normalization errors and other effects that synthetic models do not reproduce. This difference is known as the **synthetic gap**.

This project addresses it with a single diffusion model trained **only on synthetic spectra** ([ISOSCELES](https://doi.org/10.1051/0004-6361/202555509)):

1. **Detection and measurement.** The reconstruction error of the diffusion model, after adding a small amount of noise, is used as an anomaly score. The score is standardized against synthetic spectra and averaged over the three lowest noise levels. It detects out-of-distribution spectra and scales with the magnitude of the distribution shift.
2. **Domain adaptation.** Observed spectra are *projected* to the synthetic domain: noise is added up to a step `t_start` and removed with the reverse diffusion process, averaging `M` reconstructions. A CNN trained on synthetic spectra then estimates the stellar parameters.
3. **Label-free selection of `t_start`.** The projection level is chosen using only the detector, as the smallest `t_start` for which the fraction of projected spectra above the threshold is compatible with the detector's false-positive rate (one-sided binomial test). No observed spectra with known parameters are needed.

Stellar rotation is included as on-the-fly data augmentation: every synthetic spectrum is convolved with a random rotational profile (`v sin i` from 0 to 450 km/s) in each epoch.

> **Note:** Spanish thesis title: "Detección de cambios de distribución en espectros de estrellas masivas aplicado a predicción de parámetros estelares".


## Main results

Evaluated on 329 observed spectra from the IACOB survey:

| Data | MAE T<sub>eff</sub> [K] | MAE log g [dex] | MAE v sin i [km/s] |
|---|---|---|---|
| ISOSCELES (synthetic test) | 188 | 0.024 | 2.1 |
| IACOB, raw | 1302 | 0.267 | 23.3 |
| IACOB, gaussian filter | 1279 | 0.226 | 24.7 |
| IACOB, projected (`t_start = 8`, `M = 100`) | **768** | **0.128** | 29.6 |

- All IACOB spectra are detected as out-of-distribution before projection.
- The projection reduces the error of T<sub>eff</sub> by 41% and of log g by 52%.
- The `t_start` selected without labels matches the one that minimizes the T<sub>eff</sub> error.

## Repository structure
```
.
├── Diffusion/
│   ├── functions/
│   │   ├── blocks.py            # Residual and attention blocks, time embedding
│   │   ├── models.py            # 1D U-Net and DiscreteDiffusionModel (DDPM)
│   │   ├── trainer.py           # Training loop (noise-prediction MSE)
│   │   ├── samplers.py          # DDPM / PNDM reverse process
│   │   └── utils.py             # Spectra <-> lines, SNR <-> timestep, reconstruction error
│   ├── models/                  # Trained weights and loss curve
│   └── S3_diffConv.ipynb        # Training of the diffusion model with rotational broadening
│
├── Prediction/
│   ├── models/                  # Trained weights and training curves
│   ├── 01_cnn.ipynb             # Baseline CNN (Teff, log g)
│   └── 04_cnnv_conv.ipynb       # CNN used in the thesis (Teff, log g, v sin i) with rotational broadening
│
├── SynGap/
│   ├── OOD/                     # Detection and measurement of the synthetic gap
│   │   ├── config.py            # Models, noise levels, regimes and OOD datasets
│   │   ├── data.py              # ID selection, broadening and IACOB loading
│   │   ├── scores.py            # Reconstruction-error matrices
│   │   ├── analysis.py          # z-scores, threshold, metrics and plots
│   │   ├── 01_calcular.ipynb    # Computes the reconstruction errors
│   │   ├── 02_analizar.ipynb    # Detection, synthetic gap and selection of t_start
│   │   └── 03_test.ipynb
│   ├── Perturbations/
│   │   ├── mod_functions.py     # Controlled perturbations (photon noise, continuum polynomial)
│   │   └── mod_generator.ipynb  # Visual check of the perturbations
│   └── Adaptation/
│       └── 04_evaluation.ipynb  # Parameter estimation: raw, gaussian filter and projection
│
├── umap_projection.ipynb        # UMAP of ISOSCELES (with and without rotation) and IACOB
```
## Data

The data is **not included** in this repository.

- **ISOSCELES**: grid of synthetic spectra of massive stars ([Araya et al. 2025](https://doi.org/10.1051/0004-6361/202555509)).
- **IACOB**: observed spectra of Galactic OB stars ([Simón-Díaz et al. 2015](https://ui.adsabs.harvard.edu/abs/2015hsa8.conf..576S)).

Each spectrum is represented as 11 windows of 200 pixels centered on diagnostic lines (Si IV, H, He I, He II, Si III), giving an input of shape `(200, 11)`. Paths to the data are set in `OOD/config.py`.

> **Note:** the notebooks were developed with a different folder layout, so some relative paths may need to be adjusted


## Acknowledgments

This work was carried out in collaboration with:
* CCTVal (Centro Científico Tecnológico de Valparaíso)
* IFA-UV (Instituto de Física y Astronomía de la Universidad de Valparaíso).


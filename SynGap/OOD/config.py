'''
 Defines:
 - modelos 
 - datos,
 - datasets OOD 
- t_starts
'''

import numpy as np

# ------------------
#   paths
# ------------------

PATHS = {
    "functions": "../../Diffusion/functions",     # utils.py, models.py, broadening.py
    "perturbations": "../Perturbations/",                                  # mod_functions.py
    "recon":     "../../dDffusion/functions",     # recon_pndnm, ...
    "convol":    "../../",                                    # convol.py have funcitons to broad
    "iso":       "../../../Data/ISOSCELES2/",                    # flux.npy, wavelength.npy, split/idx_test.npy
    "iacob":     "../../../Data/IACOB Felipe/",                  # flux_interpolated.npy, parameters_IACOB.csv
    "results":   "results",                                      # reasults for each model
}


# ---------------------
#   Diffusion models
# ---------------------
#Path and metadata for each model
MODELS = {
    "S1_diff": {"weights": "../../Diffusion/models/S1_diff.weights.h5", "broaden_id": False},
    "S3_diff": {"weights": "../../Diffusion/models/S3_diffConv.weights.h5", "broaden_id": True},
}

#Model configuraitions -> both trained with same config
TIMESTEPS = 1000
SCHEDULER = "linear"


# ------------------
#   SNR noises
# -----------------
#SNR_DIFF = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0]
SNR_DIFF = [4000,2500, 2000, 1500, 1200, 1000, 800, 600, 500, 450, 400, 350, 300, 280, 260]
# SNR DIFF -> from 1 to 15

N_LOW = 9
SAMPLER = "ddpm"          # "pndm" o "ddpm"
BATCH_SIZE = 500

# -------------------
# Datos
# --------------------
N_ID = 30000              # spectra from test from ISOSCELES2  used
CALIB_FRACK = 0.5          # frac of N_ID to calibrate -> (μ, σ and tau); rest is for eval
SEED = 0                  # seed for: spectra selection, vsini, perturbations and diffusion

#Possible vsini values to broaden
VSINI_VALUES = np.arange(0, 451, 10)
VMACRO = 10


#OOD datasets and arguments for perturb() -> which generates the perturbed  version ofspectrum 
OOD_DATASETS = {
    "snr_50":            {"snr": 50},
    "snr_100":           {"snr": 100},
    #"corr_doppler":      {"doppler": True}, -> in jcc told me this wasn't quite good
    "poly":              {"poly": True},
    "poly_snr_50":       {"poly": True, "snr": 50},
    "poly_snr_100":      {"poly": True, "snr": 100},
}

#Regimes -> were calculate S score (mean_z_t)
REGIMES = {
    "todos":  list(range(len(SNR_DIFF))),   #all levels
    "t_bajo": [0, 1, 2],                    #SNR 4000, 2500, 2000  less noise
}
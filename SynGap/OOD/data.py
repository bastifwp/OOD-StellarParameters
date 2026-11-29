import sys 
import numpy as np 
import pandas as pd
import config as cfg


#Import configurations 
for p in (cfg.PATHS["functions"], cfg.PATHS["convol"], cfg.PATHS["perturbations"]):
    if p not in sys.path:
        sys.path.append(p)



from utils import spectra_to_lines
from mod_functions import perturb
from convol import broaden_sample


#Función para cargar las longitudes de onda
def load_wave_lines():
    wave = np.load(cfg.PATHS["iso"] + "wavelength.npy")
    return spectra_to_lines(wave[np.newaxis, :])[0]


# --------------------------------
# ID
# --------------------------------
def select_id_indices():
    #Choose N_ID for experimetns
    n, seed = cfg.N_ID, cfg.SEED
    idx_test = np.load(cfg.PATHS["iso"]+"split/idx_test.npy")
    rng = np.random.default_rng([seed, 100])

    #Sort is for optimization in disk search
    return np.sort(rng.choice(idx_test, size=n, replace=False))


#Load iso but in lines form -> (n,200,11)
def load_iso_lines(idx_global):
    flux = np.load(cfg.PATHS["iso"] + "flux.npy", mmap_mode="r")  
    return spectra_to_lines(np.asarray(flux[idx_global])).astype(np.float32)

#Fixed vsini value for each spectrum 
# uses global index and seed so its repetible
_VSINI = 4 # random generator id
def fixed_vsini(idx_global):
    vsini = np.empty(len(idx_global), dtype=cfg.VSINI_VALUES.dtype)
    
    #Generate a random value for each spectra
    for k, i in enumerate(idx_global):
        rng = np.random.default_rng([cfg.SEED, int(i), _VSINI])
        vsini[k] = rng.choice(cfg.VSINI_VALUES)
    
    return vsini


#Borad each line
def broaden_lines(lines, wave_lines, vsini):
    out = np.empty_like(lines)
    for k in range(len(lines)):
        out[k] = broaden_sample(wave_lines, lines[k], vsini[k], VMACRO=cfg.VMACRO, RESOL=0)
    return out


#Functions to load id with boradening or without it
#uses fixed_vsini values as this is used in testing 
def load_id_base(idx_global, wave_lines, broaden):
    lines = load_iso_lines(idx_global)
    if broaden:
        lines = broaden_lines(lines, wave_lines, fixed_vsini(idx_global))
    return lines


# ------------------------------------
# make datasets
# ------------------------------------
def make_dataset(base_lines, idx_global, wave_lines, name):
    if name=="ID":
        x=base_lines
    else:

        #Perturb applies each perturbation acording to dataset name in config
        x = perturb(base_lines, idx=idx_global, seed=cfg.SEED, wave_lines=wave_lines,
                    **cfg.OOD_DATASETS[name])
        
    return np.asarray(x, dtype=np.float32).astype(np.float32)


# -----------
# IACOB
# -----------
def load_iacob():
    flux = np.transpose(np.load(cfg.PATHS["iacob"] + "flux_interpolated.npy"), (0, 2, 1))
    params = pd.read_csv(cfg.PATHS["iacob"] + "parameters_IACOB.csv")
    x = flux.astype(np.float32)
    return x, params
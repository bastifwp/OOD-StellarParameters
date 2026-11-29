"""
Functions to calculate reconstruction errors

Results are saved in results/<model> 
    mse_<dataset>.npy   matrix (n_prectra, n_snr_diff) with mse of reconstruction
    meta.json           json to see how values were calcualted 

"""

import os
import sys
import json
import time
import numpy as np
import tensorflow as tf

import config as cfg
import data

#Cargamos funciones personalizadas
for p in (cfg.PATHS["functions"], cfg.PATHS["recon"]):
    if p not in sys.path:
        sys.path.append(p)


from utils import get_timestep_from_snr, recon_mse
from models import base_arch, DiscreteDiffusionModel
from samplers import reconstruct_pndm, reconstruct_ddpm


SAMPLERS = {"pndm": reconstruct_pndm,  "ddpm": reconstruct_ddpm}

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
def load_diffusion_model(weights_path):
    unet = base_arch(input_shape=(200, 11))
    model = DiscreteDiffusionModel(unet_model=unet, timesteps=cfg.TIMESTEPS, scheduler=cfg.SCHEDULER)
    unet.load_weights(weights_path)
    return model


#Calculate timesteps based on pndm accelerator (jumps by 10 )
# -> it calculates the efective t_starts :)
# -> pndm is not used in thesis
def effective_timesteps(t_starts, sampler):
    timesteps = []

    for t in t_starts:
        if sampler == "pndm":
            t_rounded = int(np.round(t/10.0))*10
            t_effective = max(10,t_rounded)
        else:
            t_effective = int(t)

    timesteps.append(t_effective)
    return timesteps

# ---------------------------------------------------------------------
# Calculate mse error on a dataset on all noise levels
# ---------------------------------------------------------------------

#random seed for forward process: 
#seed = SEED + k -> equal noise for OOd and ID => comparable
def compute_mse_matrix(model, x, t_starts):
    f_sampler = SAMPLERS[cfg.SAMPLER]
    errors_per_level = []


    for k in range(len(t_starts)):
        t_start = int(t_starts[k])

        #Same seed
        tf.random.set_seed(cfg.SEED + k)

        #calculate mse for spectra reconstructed from t_start
        errors = recon_mse(
            model,
            x,
            t_start=t_start,
            batch_size=cfg.BATCH_SIZE,
            print_progress=False,
            f_sampler=f_sampler
        )
        errors_per_level.append(errors)

    #Join all k vectors -> matrix (n,k)
    mse_matrix = np.stack(errors_per_level, axis=1)
    return mse_matrix.astype(np.float32)


# ---------------------------------------------------------------------
# Full run (exec from jupyternotebook)
# ---------------------------------------------------------------------

#List of all the names of the datasets
def default_datasets():
    datasets = ["ID"]
    for name in cfg.OOD_DATASETS:
        datasets.append(name)
    datasets.append("IACOB")
    return datasets




#Calculate mse: ID, all OOD and IACOB
# IF a file already exists then ommit -> save time 
def run_model(model_name, datasets=None, overwrite=False):

    #Config save folder
    out_dir = os.path.join(cfg.PATHS["results"], model_name)
    os.makedirs(out_dir, exist_ok=True)

    #Load dataset names
    if datasets is None:
        datasets = default_datasets()


    #Model loading 
    model_cfg = cfg.MODELS[model_name]
    model = load_diffusion_model(model_cfg["weights"])
    t_starts = []
    for t in get_timestep_from_snr(model.alphas_cumprod, cfg.SNR_DIFF):
        t_starts.append(int(t))    
    
    #Calculate effective t_starts acording to sampler
    t_eff = effective_timesteps(t_starts, cfg.SAMPLER)

    #ID data loading
    wave_lines = data.load_wave_lines() #Wavelegth (200, 11)
    idx_id = data.select_id_indices()   #get 30.000 spectra idxs from idx_test (always the same)
    print(f"Loading {len(idx_id)} spectra ID (boradening: {model_cfg['broaden_id']}...")
    
    #Load the spectra convoled acording to configuration
    base = data.load_id_base(idx_id, wave_lines, broaden=model_cfg["broaden_id"])

    #Search if we already made this run
    #Running configuration
    meta = {
        "model": model_name,
        "weights": model_cfg["weights"],
        "broaden_id": model_cfg["broaden_id"],
        "sampler": cfg.SAMPLER,
        "seed": cfg.SEED,
        "snr_diff": cfg.SNR_DIFF,
        "n_low": cfg.N_LOW,
        "t_starts": t_starts,
        "t_effective": t_eff,
        "n_id": len(idx_id),
        "ood_datasets": cfg.OOD_DATASETS,
        "numpy": np.__version__,
    }
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path) and not overwrite:
        with open(meta_path) as f:
            old = json.load(f)
        diff = [k for k in meta if k != "ood_datasets" and old.get(k) != meta[k]]
        if diff:
            raise ValueError(f"Diferent configuraiton in {diff}. Use overwrite=True or another folder .")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    np.save(os.path.join(out_dir, "idx_id.npy"), idx_id)


    #create a file for each dataset 
    for name in datasets:
        path = os.path.join(out_dir, f"mse_{name}.npy")
        if os.path.exists(path) and not overwrite:
            print(f"  {name:<18} already exists, omitting")
            continue

        #Execute calculations
        s = time.time()
        if name=="IACOB":
            x, _ = data.load_iacob()
        else:
            x = data.make_dataset(base, idx_id, wave_lines, name)
        mse = compute_mse_matrix(model, x, t_starts)
        np.save(path, mse)
        print(f"  {name:<18} {mse.shape}  {(time.time() - s) / 60:.1f} min")

    print(f"Ready: {out_dir}")
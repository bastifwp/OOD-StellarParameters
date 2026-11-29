"""
Analysis of z-scores 


reads results/<modelo>/mse_*.npy and calculates:
* z-scores,
* S-score per regime 
* Metrics
"""

import os 
import json 
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt 
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, roc_curve, auc
import config as cfg


# ================================
# 1. Load results -> mse
# ================================
#returns_
# meta -> config used
# mse -> dict name -> (n_espectros, n_snr_diff)
def load_results(model_name):
    folder = os.path.join(cfg.PATHS["results"], model_name)

    #Load meta
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)

    #Load mse dic (name, matrix )
    mse = {}
    for name in ["ID"] + list(meta["ood_datasets"]) + ["IACOB"]:
        path = os.path.join(folder, f"mse_{name}.npy")
        if os.path.exists(path):
            mse[name] = np.load(path)
        else:
            print(f"Missing {path}")
    return meta, mse

# =====================================================================
# 2. Obtain calibration spectra
# =====================================================================

#Return mask of spectra that are use for calibration
def split_calib_eval(n):
    rng = np.random.default_rng([cfg.SEED, 200])

    #how many calibration spectra
    n_calib = int(round(cfg.CALIB_FRACK * n))

    #Random idxs
    calib_idxs = rng.choice(n, size=n_calib, replace=False)

    #Create mask
    is_calib = np.zeros(n, dtype=bool)
    is_calib[calib_idxs] = True

    return is_calib


# =====================================================================
# 3. Z-scores
# =====================================================================

#obtain z_score = (mse - µ_ID) / sigma_ID for each level of noise in dictionary
# -> dict  is {dataset_name: matrix (N, K)}
def compute_zscores(mse, is_calib):

    mse_calib = mse["ID"][is_calib]
    
    #Obtain mu and sigma for each noise with calibration
    mu = mse_calib.mean(axis=0)
    sigma = mse_calib.std(axis=0)

    #Avoid zero division
    sigma[sigma==0] = 1e-8

    #Obtain zscores 
    zscores = {}
    for name in mse:
        zscores[name] = (mse[name] - mu) / sigma

    return zscores


#obtain mean z-score per regime (S-score) (LOWSNR or ALLTIMESTEPS)
def regime_means(z, regimes):
    scores = {}

    #regime is a list of columns that we should average 
    for regime in regimes:
        cols = regimes[regime]
        scores[regime] = {}

        #do it for each dataset
        for name in z:
            scores[regime][name] = z[name][:, cols].mean(axis=1)

    return scores


# =====================================================================
# 4. tau and metrics analysis
# =====================================================================

#Concates labels and scores 
# ID (label 0) and OOD (label 1) 
def _labels_scores(z_id, z_ood):
    y = np.concatenate([np.zeros(len(z_id)), np.ones(len(z_ood))])
    s = np.concatenate([z_id, z_ood])
    return y, s



#función que calcula precision, recall, accuracy y f1
def metrics_table(zr, ood_names, mask, threshold):
    rows = []

    for name in ood_names:
        y, s = _labels_scores(zr["ID"][mask], zr[name][mask])

        #Make prediction
        pred = (s > threshold).astype(int)

        #Add results
        rows.append({
            "dataset": name,
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "F1": f1_score(y, pred, zero_division=0),
        })

    #Return as dataframe to print
    df = pd.DataFrame(rows).set_index("dataset")
    return df.round(3)




# =====================================================================
# 5. Gráficos
# =====================================================================
#Plot histogram of S-score for ID against all OOD dataset
#Row of the plot for each dataset OOD
def plot_histograms(zr_by_regime, ood_names, mask, threshold=None, bins=100):
    """
        zr_by_regime: dict {regimen: {dataset: score (N,)}} -> en realidad son los S_score
        threshold:    dict {regimen: umbral} or None -> do not draw threshold
    """
    
    #Obtain regimes
    regimes = list(zr_by_regime.keys()) #Obtain names of regimes
    n_rows = len(ood_names)
    n_cols = len(regimes)

    #Create the plot and figures
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(6.5 * n_cols, 2.8 * n_rows),
        squeeze=False,  #always axes are matrix
    )

    #Iterate though all ood datasets and regimes
    for i, name in enumerate(ood_names):
        for j, regime in enumerate(regimes):
            
            #choose current ax
            ax = axes[i][j]

            #obtain ID and OOD S-scores in each regime
            s_id = zr_by_regime[regime]["ID"][mask]
            s_ood = zr_by_regime[regime][name][mask]

            #Ranges of the plot
            x_min = min(s_id.min(), s_ood.min())
            x_max = max(np.percentile(s_id, 99), np.percentile(s_ood, 99))
            x_range = (x_min, x_max)

            #create histograms
            ax.hist(s_id, bins=bins, range=x_range, density=True, alpha=0.6, color="royalblue", label="ID")
            ax.hist(s_ood, bins=bins, range=x_range, density=True, alpha=0.6, color="crimson", label="OOD")

            #Add threshold line
            if threshold is not None:
                th = threshold[regime]
                ax.axvline(th, color="k", ls="--", lw=1.2, label=f"umbral = {th:.1f}")

            #Configuration
            ax.set_title(f"{name} | régimen {regime}", fontsize=10, fontweight="bold")
            ax.legend(fontsize=8)

            #Label on fisrt column
            if j == 0:
                ax.set_ylabel("Densidad")

    #Label for last row
    for ax in axes[-1]:
        ax.set_xlabel("S_score")

    plt.tight_layout()
    plt.show()


#Thesis names of each OOD dataset (also defines the order of the panels)
THESIS_NAMES = {
    "snr_100":      "Ruido, SNR = 100",
    "snr_50":       "Ruido, SNR = 50",
    "poly":         "Polinomio",
    "poly_snr_100": "Polinomio + ruido, SNR = 100",
    "poly_snr_50":  "Polinomio + ruido, SNR = 50",
}


#Histogram of S for D_S vs each perturbation, for one regime (thesis figure)
def plot_histograms_thesis(zr_by_regime, mask, threshold, regime="t_bajo", bins=100, save_path=None):
    s_id = zr_by_regime[regime]["ID"][mask]
    tau = threshold[regime]

    #Grid of 2 x 3: five perturbations and one panel for the legend
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    axes = axes.ravel()

    for i, (name, title) in enumerate(THESIS_NAMES.items()):
        ax = axes[i]
        s_ood = zr_by_regime[regime][name][mask]

        #Same range for both sets (up to percentile 99, to cut long tails)
        x_min = min(s_id.min(), s_ood.min())
        x_max = max(np.percentile(s_id, 99), np.percentile(s_ood, 99))
        x_range = (x_min, x_max)

        ax.hist(s_id, bins=bins, range=x_range, density=True, alpha=0.6, color="royalblue", label=r"$D_S$")
        ax.hist(s_ood, bins=bins, range=x_range, density=True, alpha=0.6, color="crimson", label="Perturbado")
        ax.axvline(tau, color="k", ls="--", lw=1.2, label=r"$\tau$")

        ax.set_title(title, fontsize=11)
        ax.set_xlabel(r"$S(\mathbf{x}_0)$")

    #Y label only on the first column
    axes[0].set_ylabel("Densidad")
    axes[3].set_ylabel("Densidad")

    #Last panel: only the legend
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].axis("off")
    axes[-1].legend(handles, labels, loc="center", fontsize=12, frameon=False)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()



# Z-score mean vs t_start
def plot_trajectories(z, ood_names, mask, snr_diff, t_starts):

    #obtain id values
    z_id = z["ID"][mask]
    z_ood = np.mean([z[name][mask] for name in ood_names], axis=0)   #Mean overall OOD datasets
    x = np.arange(len(snr_diff))                                   

    fig, ax = plt.subplots(figsize=(9, 4.5))

    #ID and OD plots 
    for arr, color, label in [(z_id, "royalblue", "ID"), (z_ood, "crimson", "OOD (promedio)")]:
        ax.fill_between(x, np.percentile(arr, 5, axis=0), np.percentile(arr, 95, axis=0), color=color, alpha=0.15)
        ax.plot(x, arr.mean(axis=0), color=color, lw=2.2, marker="o", ms=4, label=label)

    #Config x_axis labels
    tick_labels = []
    for snr, t in zip(snr_diff, t_starts):
        tick_labels.append(f"{snr:g}\n(t={t})")

    #Config labels 
    ax.set_xticks(x) #Equidistant
    ax.set_xticklabels(tick_labels)     #Name of each xlabel
    ax.set(xlabel=r"SNR de difusión (paso inicial $t$)", ylabel="z-score")
    #show plot 
    ax.legend()
    plt.tight_layout()
    plt.show()




# =====================================================================
# 6. Synthetic gap: ID vs IACOB
# =====================================================================
#obtan stadistics for syn gap
#   zr_by_regime: dict {regime: {dataset: S-score (N,)}}
#   mask:         spectra ID evaluation (~is_calib)
#   threshold:    dict {regime: threshold} or None


def synthetic_gap_table(zr_by_regime, mask, threshold):
    rows = []
    for regime in zr_by_regime:
        #obtain s-scores
        s_id = zr_by_regime[regime]["ID"][mask]
        s_obs = zr_by_regime[regime]["IACOB"]

        #ks test
        ks = stats.ks_2samp(s_id, s_obs)

        #Mann-whitey -> ID < IACOB
        mw = stats.mannwhitneyu(s_id, s_obs, alternative="less")

        #Calcualte percentage over threshold
        pct_over = 100* np.mean(s_obs > threshold[regime]) #True / total

        #Add values to table
        rows.append({
            "régimen": regime,
            "KS": ks.statistic,
            "p KS": ks.pvalue,
            "U": mw.statistic,
            "p MW": mw.pvalue,
            "S medio ID": np.mean(s_id),
            "S medio IACOB": np.mean(s_obs),
            "ΔS": np.mean(s_obs) - np.mean(s_id),
            "S mediana ID": np.median(s_id),
            "S mediana IACOB": np.median(s_obs),
            "% IACOB sobre umbral": pct_over,
        })

    #Return as pd
    return pd.DataFrame(rows).set_index("régimen")



#Plot histogram distribution
def plot_synthetic_gap(zr_by_regime, mask, threshold=None, bins=60):

    regimes = list(zr_by_regime.keys())

    fig, axes = plt.subplots(
        1, len(regimes),
        figsize=(6.5*len(regimes), 4),
        squeeze=False,
    )

    for j, regime in enumerate(regimes):
        ax = axes[0][j]

        #obtain s-scores
        s_id = zr_by_regime[regime]["ID"][mask]
        s_obs = zr_by_regime[regime]["IACOB"]

        #Ranges of xaxis
        x_min = min(s_id.min(), s_obs.min())
        x_max = max(np.percentile(s_id, 99), np.percentile(s_obs, 99))
        x_range = (x_min, x_max)

        #plot histograms
        ax.hist(s_id, bins=bins, range=x_range, density=True, alpha=0.6, color='royalblue', label="ISOSCELES (ID)")
        ax.hist(s_obs, bins=bins, range=x_range, density=True, alpha=0.6, color='forestgreen', label="IACOB")

        if threshold is not None:
            th = threshold[regime]
            ax.axvline(th, color="k", ls="--", label=f"umbral = {th:.1f}")

        ax.set(xlabel=r"$S(x_0)$", ylabel="Densidad")
        ax.legend()

    plt.tight_layout()
    plt.show()




#Histogram of S for D_S vs IACOB, for one regime (thesis figure)
def plot_synthetic_gap_thesis(zr_by_regime, mask, threshold, regime="t_bajo", bins=100, save_path=None):
    s_id = zr_by_regime[regime]["ID"][mask]
    s_obs = zr_by_regime[regime]["IACOB"]
    tau = threshold[regime]

    #Same range for both sets, covering the full IACOB range (no percentile cut)
    x_min = min(s_id.min(), s_obs.min())
    x_max = max(s_id.max(), s_obs.max())
    x_range = (x_min, x_max)

    fig, ax = plt.subplots(figsize=(8, 3.5))

    ax.hist(s_id, bins=bins, range=x_range, density=True, alpha=0.6, color="royalblue", label=r"$D_S$")
    ax.hist(s_obs, bins=bins, range=x_range, density=True, alpha=0.6, color="forestgreen", label="IACOB")
    ax.axvline(tau, color="k", ls="--", lw=1.2, label=r"$\tau$")

    ax.set_xlabel(r"$S(\mathbf{x}_0)$")
    ax.set_ylabel("Densidad")
    ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()



'''
==================================================
    NOT USED 
==================================================

# F1 de cada dataset OOD para cada umbral, se usa solo los de calibración
# Returns: df (umbral x dataset) y columna promedio
def f1_vs_threshold(zr, ood_names, mask, thresholds):
    rows = []
    for th in thresholds:
        row = {"umbral": th}
        for name in ood_names:
            y, s = _labels_scores(zr["ID"][mask], zr[name][mask]) #etiquetas, zscores
            row[name] = f1_score(y, (s > th).astype(int), zero_division=0)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("umbral")
    df["promedio"] = df[ood_names].mean(axis=1)
    return df

#Rock table -> pq no usa threshold
def roc_auc_table(zr, ood_names, mask):
    out = {}
    for name in ood_names:
        y, s = _labels_scores(zr["ID"][mask], zr[name][mask])
        fpr, tpr, _ = roc_curve(y, s)
        out[name] = auc(fpr, tpr)
    return pd.Series(out, name="AUC").round(3)


def plot_f1_curves(f1_tables):
    """F1 promedio vs umbral para cada régimen (líneas finas = cada dataset)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colores = _colores(f1_tables)
    for regime, df in f1_tables.items():
        for name in df.columns.drop("promedio"):
            ax.plot(df.index, df[name], color=colores[regime], alpha=0.15, lw=1)
        best = df["promedio"].idxmax()
        ax.plot(df.index, df["promedio"], color=colores[regime], lw=2.5, marker="o", ms=4,
                label=f"{regime}: mejor F1 = {df['promedio'].max():.3f} en umbral = {best:.1f}")
        ax.axvline(best, color=colores[regime], ls=":", lw=1)
    ax.set(xlabel="umbral de z-score", ylabel="F1 (promedio de los datasets OOD)", ylim=(0, 1.05))
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_roc(zr_by_regime, ood_names, mask):
    """Curva ROC de ID vs todos los OOD juntos, para cada régimen."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for regime, color in _colores(zr_by_regime).items():
        zr = zr_by_regime[regime]
        z_ood = np.concatenate([zr[name][mask] for name in ood_names])
        y, s = _labels_scores(zr["ID"][mask], z_ood)
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{regime} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", label="azar")
    ax.set(xlabel="FPR", ylabel="TPR", title="ID vs todos los OOD")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
    
'''
    
    

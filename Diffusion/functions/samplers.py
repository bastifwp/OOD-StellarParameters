import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf


#Apply a ddim step acording to the mathematical formula
def ddim_step(difusion_model, xt, eps_pred, i_actual, i_prev):

    #extract diffusion parameters
    alphas_bar = difusion_model.alphas_cumprod
    a_t_bar = alphas_bar[i_actual]
    a_t_bar_prev = alphas_bar[i_prev] if i_prev >= 0 else 1.0 

    #Cast the to float32
    a_t_bar = tf.cast(a_t_bar, tf.float32)
    a_t_bar_prev = tf.cast(a_t_bar_prev, tf.float32)

    #Use the formula 
    x_0_pred = (xt - tf.sqrt(1.0 - a_t_bar) * eps_pred) / tf.sqrt(a_t_bar)
    x_0_pred = tf.clip_by_value(x_0_pred, -20, 20) 
    
    dir_xt = tf.sqrt(1.0 - a_t_bar_prev) * eps_pred

    if i_prev == 0:
        print("Dir_xt sum at final step:", tf.reduce_sum(dir_xt).numpy())

    return tf.sqrt(a_t_bar_prev) * x_0_pred + dir_xt


#Use pndm sampler to noise to t_start and then reconstruct x0 again
def reconstruct_pndm(diffusion_model, x_noisy, t_start):
    batch_size = tf.shape(x_noisy)[0]
    
    #Round t to the closest 10th
    t_rounded = int(np.round(t_start / 10.0)) * 10
    t_rounded = max(10, t_rounded)

    pasos = np.arange(10, t_rounded + 1, 10)[::-1] - 1 
    xt_prev = x_noisy
    eps_history = [] 

    #Iterate through pndm steps from t_start to 0
    for idx, t in enumerate(pasos):
        i_prev = pasos[idx+1] if idx < len(pasos)-1 else -1 

        #Pred noise with diffusion
        t_input = tf.cast(t, tf.float32)
        t_input = tf.fill([batch_size], t_input)
        eps_pred = diffusion_model.unet([xt_prev, t_input], training=False, verbose=0)
        
        #PNDM forula
        if len(eps_history) == 0:
            eps_prime = eps_pred
        elif len(eps_history) == 1:
            eps_prime = (3 * eps_pred - eps_history[-1]) / 2.0
        elif len(eps_history) == 2:
            eps_prime = (23 * eps_pred - 16 * eps_history[-1] + 5 * eps_history[-2]) / 12.0
        else:
            eps_prime = (55 * eps_pred - 59 * eps_history[-1] + 37 * eps_history[-2] - 9 * eps_history[-3]) / 24.0

        eps_history.append(eps_pred) 
        if len(eps_history) > 3:
            eps_history.pop(0) 

        #One step back
        xt_prev = ddim_step(diffusion_model, xt_prev, eps_prime, t, i_prev)

    return xt_prev


# ------ STANDARD SAMPLERS -------
def ddpm_step(diffusion_model, xt, eps_pred, t):
    
    #Exctract diffusion constants
    alphas_bar = diffusion_model.alphas_cumprod
    a_t_bar = alphas_bar[t]
    a_t_bar_prev = alphas_bar[t-1] if t > 0 else 1.0 
    
    #Cast to float32
    a_t_bar = tf.cast(a_t_bar, tf.float32)
    a_t_bar_prev = tf.cast(a_t_bar_prev, tf.float32)
    
  
    alpha_t = a_t_bar / a_t_bar_prev
    beta_t = 1.0 - alpha_t
    
    #Obtain mean acording to ddpm formula
    # x_{t-1} = (1 / sqrt(alpha_t)) * (xt - ((1 - alpha_t) / sqrt(1 - a_t_bar)) * eps_pred)
    coef_1 = 1.0 / tf.sqrt(alpha_t)
    coef_2 = beta_t / tf.sqrt(1.0 - a_t_bar)
    
    mean = coef_1 * (xt - coef_2 * eps_pred)
    
    #If t>0 we add noise to generate a new sample
    if t > 0:
        noise = tf.random.normal(shape=tf.shape(xt), dtype=tf.float32)
        sigma_t = tf.sqrt(beta_t)
        return mean + sigma_t * noise
    else:
        #In last step we dont add any noise
        return mean

    
def reconstruct_ddpm(diffusion_model, x_noisy, t_start):

    #Convert x_noisy to tensor
    xt_prev = tf.convert_to_tensor(x_noisy, dtype=tf.float32)
    batch_size = tf.shape(xt_prev)[0]
    
    #Iterate thorugh al the steps
    pasos = reversed(range(0, t_start))
    
    for t in pasos:
        t_input = tf.cast(t, tf.float32)
        t_input = tf.fill([batch_size], t_input)
        
        #Predict noise with model
        eps_pred = diffusion_model.unet([xt_prev, t_input], training=False, verbose=0)
        
        #Apply step
        xt_prev = ddpm_step(diffusion_model, xt_prev, eps_pred, t)
        
    return xt_prev


# ==========================================================
#   Trayectories -> plot intermidiate states
# ==========================================================

def add_noise(diffusion_model, x0, t_idx, seed=None):
    """Proceso forward con el método del modelo: corrompe x0 hasta el índice t_idx."""
    if seed is not None:
        tf.random.set_seed(seed)
    x0 = tf.convert_to_tensor(x0, dtype=tf.float32)
    t = tf.fill([tf.shape(x0)[0]], t_idx)             #un timestep por espectro (todos iguales)
    return diffusion_model.forward_pass(x0, t)

def predict_x0(diffusion_model, xt, eps_pred, t_idx):
    """Espectro limpio que predice el modelo en el paso t: x0 = (x_t - sqrt(1-a)·eps) / sqrt(a)"""
    a = tf.cast(diffusion_model.alphas_cumprod[t_idx], tf.float32)
    return (xt - tf.sqrt(1.0 - a) * eps_pred) / tf.sqrt(a)


def trajectory_ddpm(diffusion_model, x0, t_start, every=10, seed=0):
    """
    Corrompe x0 hasta t_start y lo reconstruye con DDPM, guardando el estado cada 'every' timesteps.
    Devuelve una lista de diccionarios {"t", "xt", "x0_pred"} (arrays de numpy, misma forma que x0).
    """
    xt = add_noise(diffusion_model, x0, t_start - 1, seed)        #mismo índice que usa el primer paso de reconstruct_ddpm
    batch_size = tf.shape(xt)[0]
    historia = []

    for t in reversed(range(0, t_start)):
        t_input = tf.fill([batch_size], tf.cast(t, tf.float32))
        eps_pred = diffusion_model.unet([xt, t_input], training=False)

        #Guardar el estado antes de dar el paso
        if t == t_start - 1 or t % every == 0:
            historia.append({"t": t, "xt": xt.numpy(),
                             "x0_pred": predict_x0(diffusion_model, xt, eps_pred, t).numpy()})

        xt = ddpm_step(diffusion_model, xt, eps_pred, t)

    historia.append({"t": "final", "xt": xt.numpy(), "x0_pred": xt.numpy()})      #resultado de la reconstrucción
    return historia

#saves states of reconstruction on every
def trajectory_pndm(diffusion_model, x0, t_start, every=1, seed=0):
    t_rounded = max(10, int(np.round(t_start / 10.0)) * 10)
    pasos = np.arange(10, t_rounded + 1, 10)[::-1] - 1
    xt = add_noise(diffusion_model, x0, pasos[0], seed)            #mismo índice que usa el primer paso de reconstruct_pndm
    batch_size = tf.shape(xt)[0]
    eps_history = []
    historia = []

    for idx, t in enumerate(pasos):
        i_prev = pasos[idx + 1] if idx < len(pasos) - 1 else -1

        t_input = tf.fill([batch_size], tf.cast(t, tf.float32))
        eps_pred = diffusion_model.unet([xt, t_input], training=False)

        #Fórmula PNDM (igual que reconstruct_pndm)
        if len(eps_history) == 0:
            eps_prime = eps_pred
        elif len(eps_history) == 1:
            eps_prime = (3 * eps_pred - eps_history[-1]) / 2.0
        elif len(eps_history) == 2:
            eps_prime = (23 * eps_pred - 16 * eps_history[-1] + 5 * eps_history[-2]) / 12.0
        else:
            eps_prime = (55 * eps_pred - 59 * eps_history[-1] + 37 * eps_history[-2] - 9 * eps_history[-3]) / 24.0
        eps_history.append(eps_pred)
        if len(eps_history) > 3:
            eps_history.pop(0)

        #Guardar el estado antes de dar el paso
        if idx % every == 0:
            historia.append({"t": int(t), "xt": xt.numpy(),
                             "x0_pred": predict_x0(diffusion_model, xt, eps_prime, t).numpy()})

        xt = ddim_step(diffusion_model, xt, eps_prime, t, i_prev)

    historia.append({"t": "final", "xt": xt.numpy(), "x0_pred": xt.numpy()})
    return historia



# =====================================================================
# Gráficos
# =====================================================================

def plot_trajectory(historia, x_original, wave_lines, k=0, linea=4, n_paneles=8, titulo=""):
    """
    Un panel por paso: espectro original (gris), x_t con ruido (azul) y predicción x̂0 (rojo).
    k: espectro dentro del batch | linea: ventana a mostrar (4 = He I 4471)
    """
    #Elegir n_paneles pasos repartidos de forma pareja (siempre incluye el primero y el final)
    sel = np.unique(np.linspace(0, len(historia) - 1, min(n_paneles, len(historia))).astype(int))
    n_cols = 4
    n_filas = int(np.ceil(len(sel) / n_cols))

    w = wave_lines[:, linea]
    orig = x_original[k, :, linea]
    margen = 0.3 * (orig.max() - orig.min() + 1e-3)

    fig, axes = plt.subplots(n_filas, n_cols, figsize=(4 * n_cols, 3 * n_filas), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, i in zip(axes, sel):
        h = historia[i]
        ax.plot(w, h["xt"][k, :, linea], color="C0", lw=0.6, alpha=0.5, label="$x_t$")
        ax.plot(w, orig, color="0.4", lw=1.2, label="original")
        ax.plot(w, h["x0_pred"][k, :, linea], color="crimson", lw=1.2, label=r"$\hat{x}_0$")
        ax.set_title(f"t = {h['t']}", fontsize=10)
        #ax.set_ylim(orig.min() - margen, orig.max() + margen)       #x_t puede salirse mucho del rango
        ax.grid(alpha=0.3)

    for ax in axes[len(sel):]:
        ax.set_visible(False)
    axes[0].legend(fontsize=8)
    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_x0_evolution(historia, x_original, wave_lines, k=0, linea=4, titulo=""):
    """Todas las predicciones x̂0 superpuestas, coloreadas por paso (oscuro = ruidoso, claro = final)."""
    w = wave_lines[:, linea]
    colores = plt.cm.viridis(np.linspace(0, 1, len(historia)))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for h, c in zip(historia, colores):
        ax.plot(w, h["x0_pred"][k, :, linea], color=c, lw=1)
    ax.plot(w, x_original[k, :, linea], "k--", lw=1.5, label="original")

    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, len(historia) - 1))
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("paso (0 = inicio, ruidoso)")
    ax.set(xlabel="λ [Å]", ylabel="Flujo", title=titulo)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
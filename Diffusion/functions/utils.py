import numpy as np
import tensorflow as tf

'''
utils.py contains several functions that may be used by different notebooks 
by: Bastián Wohwlend
'''

#Transofrms spectra with shape (n_data, 2200) -> (n_data, 200, 11)
def spectra_to_lines(x):
    if(len(x.shape) > 2):
        print("WRONG: spectrum_to_lines was called with input shape:", x.shape)
        return None

    lines = np.zeros(shape=(x.shape[0], 200, 11))
    for i in range(11):
        lines[:, :, i] = x[:, i*200:i*200+200]

    return lines


#Transforms lines with shape (n_muestras, 200, 11) -> (n_muestras, 2200)
def lines_to_spectra(x):
    if(len(x.shape) < 3):
        print("WRONG: lines_to_spectra was called with input shape:", x.shape)
        return None
    elif( x.shape[1] != 200):
        print("WRONG: input shape should be (n_muestras, 200, 11)")
    
    lines_trans = np.transpose(x,(0,2,1))
    spectrum = np.reshape(lines_trans, (x.shape[0], 2200))

    return spectrum



#From a list of target_snr returns its corresponding timesteps
def get_timestep_from_snr(alphas_cumprod, target_snrs):
    alphas = tf.cast(alphas_cumprod, tf.float32)
    snr_all_t = alphas / (1.0 - alphas + 1e-8)

    #Find closest t_start (alpha_cumprod) for each snr
    timesteps = []
    for target in target_snrs:
        diffs = tf.abs(snr_all_t - target)
        best_t = tf.argmin(diffs).numpy()
        timesteps.append(best_t)
    return timesteps


#From a list of timesteps returns its corresponding SNR
def get_snr_from_timestep(alphas_cumprod, timesteps):
    alphas = tf.cast(alphas_cumprod, tf.float32)
    #Use standard diffusion formula to find snr
    snr_all_t = alphas / (1.0 - alphas + 1e-8)
    snrs = []
    for t in timesteps:
        snrs.append(float(snr_all_t[t].numpy()))

    return snrs


#Return reconstruction error of a dataset partially corrupting the input until t_start
# f_sampler shoud be a functions that calls ddpm_recon or pndm_recon
def recon_mse(modelo, datos, t_start, batch_size, print_progress=False, f_sampler=None):
    datos = tf.cast(datos, tf.float32)
    dataset = tf.data.Dataset.from_tensor_slices(datos).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    mse_all_data = []

    for i, batch_x in enumerate(dataset):
        batch_recon = f_sampler(modelo, batch_x, t_start)
        mse_batch = tf.reduce_mean(tf.square(batch_x - batch_recon), axis=[1,2]) #mse over all lines and fluxpoints
        mse_all_data.extend(mse_batch.numpy())
        
        if print_progress:
            print(f"processed: {min((i+1)*batch_size, datos.shape[0])}/{datos.shape[0]}")

    return np.array(mse_all_data)



'''
====================================================================================
Un useed functions:

#Min max normalization -> spectra values to range [-1,1]
def local_norm(data):
    min_vals = np.min(data, axis=1, keepdims=True)
    max_vals = np.max(data, axis=1, keepdims=True)

    max_minus_min = max_vals - min_vals
    max_minus_min[max_minus_min == 0] = 1e-8 # Evitar division por 0

    data_norm = 2.0 * ((data - min_vals) / max_minus_min) - 1
    return data_norm

#inverse min max normalization -> [-1,1] to spectra values
def inverse_local_norm(data_norm, min_vals, max_vals):
    max_minus_min = max_vals - min_vals
    max_minus_min[max_minus_min == 0] = 1e-8 #Avoid division by zero

    original_data = ((data_norm + 1.0) / 2.0) * max_minus_min + min_vals
    return original_data



'''
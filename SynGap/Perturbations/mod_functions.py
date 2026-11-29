import numpy as np
import pandas as pd

#Light speed
C_KMS = 299792.458

#Identifier of each random generator
_POLY, _NOISE, _DOPPLER = 1, 2, 3

#generator for spectrum i for each perturbation and seed
def _rng(seed,i,kind):
    return np.random.default_rng([int(seed), int(i), kind])


#gloabl index of each spectrum -> defines random seed
def _as_index(idx, n_spectra):
    #Without idx, each spectrum is identified by its position
    if idx is None:
        return np.arange(n_spectra)

    idx = np.asarray(idx)

    #One index per spectrum
    if len(idx) != n_spectra:
        raise ValueError(f"idx tiene {len(idx)} elementos y flux tiene {n_spectra} espectros")
    return idx


# ---------------------------------------------------------------------
# Polynomial
# ---------------------------------------------------------------------
#Polynomial P(z) = c0 + c1*z + c2*z^2 of each spectrum -> array (len(idx), 3)
def polynomial_coeffs(idx, seed, min_dev=0.02, max_dev=0.04):
    coeffs = np.empty((len(idx), 3))

    for k, i in enumerate(idx):
        rng = _rng(seed, i, _POLY)

        #Vertical shift: close to 1
        c0 = rng.uniform(0.99, 1.01)

        #Slope: magnitude in [min_dev, max_dev], random sign
        c1_size = rng.uniform(min_dev, max_dev)
        c1_sign = rng.choice([-1.0, 1.0])
        c1 = c1_size * c1_sign

        #Curvature: same as the slope
        c2_size = rng.uniform(min_dev, max_dev)
        c2_sign = rng.choice([-1.0, 1.0])
        c2 = c2_size * c2_sign

        coeffs[k] = (c0, c1, c2)

    return coeffs


#Continuum normalization error: multiplies each line by P(z) = c0 + c1*z + c2*z^2
#The same polynomial is applied to all the lines of a spectrum
#flux: (N, 200) or (N, 200, n_lines)
def add_polynomial(flux, idx=None, seed=0, min_dev=0.02, max_dev=0.04):
    idx = _as_index(idx, len(flux))
    flux = np.asarray(flux, dtype=np.float32)

    #Coefficients of each spectrum, as columns (N, 1)
    coeffs = polynomial_coeffs(idx, seed, min_dev, max_dev)
    c0 = coeffs[:, 0][:, None]
    c1 = coeffs[:, 1][:, None]
    c2 = coeffs[:, 2][:, None]

    #Position along the window: from -1 (first pixel) to 1 (last pixel)
    z = np.linspace(-1.0, 1.0, flux.shape[1])          #(200,)

    #Polynomial of each spectrum evaluated on the window
    polys = c0 + c1 * z + c2 * z**2                    #(N, 200)
    polys = polys.astype(np.float32)

    #With several lines, repeat the same polynomial on every line
    if flux.ndim == 3:
        polys = polys[:, :, None]                      #(N, 200, 1)

    return flux * polys


# ---------------------------------------------------------------------
#  noise
# ---------------------------------------------------------------------

#Photon noise (gaussian approximation of Poisson), with S/N = snr in the continuum
#The noise pattern of each spectrum does not depend on snr: snr only changes its amplitude
def add_noise(flux, snr, idx=None, seed=0):
    idx = _as_index(idx, len(flux))             #Global idx
    flux = np.asarray(flux, dtype=np.float32)   
    out = np.empty(flux.shape, dtype=np.float32)

    for k, i in enumerate(idx):
        #Noise pattern of spectrum i: N(0, 1), same shape as the spectrum
        rng = _rng(seed, i, _NOISE) #Obtain random generator for the spectrum i
        eps = rng.normal(0.0, 1.0, size=flux.shape[1:]) #Generate noise

        #Standard deviation at each pixel: sigma = sqrt(f) / snr
        f = np.maximum(flux[k], 0)        #avoid sqrt of negative flux
        sigma = np.sqrt(f) / snr

        out[k] = flux[k] + eps * sigma  #add noise

    return out
 

# ---------------------------------------------------------------------
# Doppler shift (not used)
# ---------------------------------------------------------------------
def radial_velocities(idx, seed, v_min=-80, v_max=80, v_excl=40):
    """Velocidad radial de cada espectro, uniforme en [v_min, -v_excl] U [v_excl, v_max] km/s."""
    rango_neg = -v_excl - v_min
    rango_pos = v_max - v_excl
    rv = np.empty(len(idx))
    for k, i in enumerate(idx):
        u = _rng(seed, i, _DOPPLER).uniform(0, rango_neg + rango_pos)
        rv[k] = v_min + u if u < rango_neg else v_excl + (u - rango_neg)
    return rv


def aplicar_doppler(flux, wave_lines, idx=None, seed=0, v_min=-80, v_max=80, v_excl=40):
    """
    Desplaza cada espectro según su velocidad radial, VENTANA POR VENTANA.
    flux: (N, 200, n_lineas) | wave_lines: (200, n_lineas)
    Fuera de la ventana se repite el valor del borde.
    """
    if flux.ndim != 3 or np.ndim(wave_lines) != 2:
        raise ValueError("flux debe ser (N, 200, n_lineas) y wave_lines (200, n_lineas)")
    idx = _as_index(idx, len(flux))
    flux = np.asarray(flux, dtype=np.float32)
    rv = radial_velocities(idx, seed, v_min, v_max, v_excl)
    out = np.empty(flux.shape, dtype=np.float32)
    for k in range(len(flux)):
        factor = 1.0 + rv[k] / C_KMS
        for j in range(flux.shape[2]):
            w = wave_lines[:, j]
            f = flux[k, :, j]
            out[k, :, j] = np.interp(w, w * factor, f, left=f[0], right=f[-1])
    return out



# ---------------------------------------------------------------------
# Apply any combination of perturbations
# ---------------------------------------------------------------------

#Order: Doppler -> polynomial -> noise. snr=None turns off the noise
def perturb(flux, idx=None, seed=0, snr=None, poly=False, doppler=False, wave_lines=None,
            poly_kw=None, doppler_kw=None):

    #Optional arguments of each perturbation (empty -> default values)
    if poly_kw is None:
        poly_kw = {}
    if doppler_kw is None:
        doppler_kw = {}

    #Apply each perturbation
    idx = _as_index(idx, len(flux))
    out = np.asarray(flux, dtype=np.float32)

    if doppler:
        out = aplicar_doppler(out, wave_lines, idx, seed, **doppler_kw)

    if poly:
        out = add_polynomial(out, idx, seed, **poly_kw)

    if snr is not None:
        out = add_noise(out, snr, idx, seed)

    return out


#Parameters used on each spectrum (to save or plot), without generating spectra
def perturbation_params(idx, seed=0, poly_kw=None, doppler_kw=None):
    if poly_kw is None:
        poly_kw = {}
    if doppler_kw is None:
        doppler_kw = {}

    coeffs = polynomial_coeffs(idx, seed, **poly_kw)
    rv = radial_velocities(idx, seed, **doppler_kw)

    return pd.DataFrame({
        "idx": idx,
        "c0": coeffs[:, 0],
        "c1": coeffs[:, 1],
        "c2": coeffs[:, 2],
        "rv_kms": rv,
    })
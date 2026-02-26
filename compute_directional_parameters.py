import numpy as np


def compute_directional_parameters(insig_spec, dirac_struct):
    """
    Computes DOA (Azimuth, Elevation) and Diffuseness from B-format STFT frames.

    Parameters:
        insig_spec   : np.ndarray [bins x 4] (W, X, Y, Z in frequency domain)
        dirac_struct : dict containing smoothing states and alpha coefficients
    """
    # 1. Extract W (omni) and XYZ (velocity)
    w = insig_spec[:, 0]
    # In B-format processing, X, Y, Z are often scaled by 1/sqrt(2)
    # to match the pressure-to-velocity relationship
    xyz = insig_spec[:, 1:4] / np.sqrt(2)

    # 2. Instantaneous Active Intensity Vector (Real part of p* * v)
    # MATLAB: real(conj(w) * ones(1,3) .* X)
    intensity = np.real(np.conj(w)[:, np.newaxis] * xyz)

    # 3. Instantaneous Energy Density
    # (Square of pressure + sum of squares of velocity components)
    energy = (np.abs(w) ** 2 + np.sum(np.abs(xyz) ** 2, axis=1)) / 2.0

    # 4. Smoothing for DOA estimation (Short time constant)
    alpha_dir = dirac_struct['alpha_dir']

    # Update short-term smoothed intensity
    # Using np.atleast_1d and handling the initialization from 0
    intensity_short_smooth = (alpha_dir[:,np.newaxis] * dirac_struct['Intensity_short_smooth'] +
                              (1 - alpha_dir[:,np.newaxis]) * intensity)

    # 5. Calculate Azimuth and Elevation (Degrees)
    # Intensity components: [0]=X, [1]=Y, [2]=Z
    azi = np.arctan2(intensity_short_smooth[:, 1], intensity_short_smooth[:, 0]) * 180 / np.pi

    # Elevation: atan2(Z, sqrt(X^2 + Y^2))
    horiz_dist = np.sqrt(np.sum(intensity_short_smooth[:, 0:2] ** 2, axis=1))
    elev = np.arctan2(intensity_short_smooth[:, 2], horiz_dist) * 180 / np.pi

    # 6. Diffuseness estimation (Longer time constant smoothing)
    alpha_diff = dirac_struct['alpha_diff']

    # Long-term smoothed intensity
    intensity_smooth = (alpha_diff[:,np.newaxis] * dirac_struct['Intensity_smooth'] +
                        (1 - alpha_diff[:,np.newaxis]) * intensity)

    # Long-term smoothed energy
    energy_smooth = (alpha_diff[:,np.newaxis] * dirac_struct['energy_smooth'] +
                     (1 - alpha_diff[:,np.newaxis]) *  energy[:,np.newaxis])

    # Diffuseness = 1 - (Magnitude of Mean Intensity / Mean Energy)
    intensity_norm = np.sqrt(np.sum(intensity_smooth ** 2, axis=1))

    # Avoid division by zero with a tiny epsilon
    eps = 1e-12
    diffuseness = 1.0 - (intensity_norm[:,np.newaxis] / (energy_smooth + eps))

    # Clamp diffuseness between 0 and 1
    diffuseness = np.clip(diffuseness, eps, 1.0 - eps)

    # 7. Package output [bins x 4]
    # Note: energy and diffuseness are 1D arrays, so we column_stack them
    pars = np.column_stack((azi, elev, energy, diffuseness))

    # 8. Update smoothing states in the struct
    dirac_struct['Intensity_short_smooth'] = intensity_short_smooth
    dirac_struct['Intensity_smooth'] = intensity_smooth
    dirac_struct['energy_smooth'] = energy_smooth

    return pars, dirac_struct
import numpy as np

# Only applies to direct path
def update_hrtf_filters(pars, dirac_struct,binauralizer):
    """
    Computes the frequency-domain HRTF filters for the direct part of the DirAC synthesis.

    Parameters:
        pars         : np.ndarray [bins x 4] (azi, elev, energy, diffuseness)
        dirac_struct : dict containing VBAP table, smoothing states, and constants
    """
    azi = pars[:, 0]
    elev = pars[:, 1]
    energy = pars[:, 2]
    diffuseness = pars[:, 3]
    # Gain factors based on diffuseness
    ndiff_sqrt = np.sqrt(1.0 - diffuseness)
    ndiff_energy = energy * (1.0 - diffuseness)
    alpha = dirac_struct['alpha_gain']

    #set doa and find the complex array
    binauralizer.set_doa(azi,elev)
    #smooth with alpha
    binauralizer.smooth(alpha) # Normalization?
    #weight by directions
    binauralizer.direction(ndiff_sqrt)
    #interpolate
    binauralizer.interpolateFilterSpec_freqdomain()



    # # 1. Lookup VBAP gains from the precomputed table
    # if dirac_struct['dimension'] == 3:
    #     # Mapping: Azimuth [-180, 180] -> [0, 180] index (2 degree steps)
    #     # Elevation [-90, 90] -> [0, 36] index (5 degree steps)
    #     azi_index = np.round(((azi + 180) % 360) / 2.0).astype(int)
    #     elev_index = np.round((elev + 90) / 5.0).astype(int)
    #
    #     # Flattened index for the 3D grid
    #     idx_3d = (elev_index * 181 + azi_index)
    #     gains = dirac_struct['VBAPtable'][idx_3d, :]
    # else:
    #     # 2D mapping: Azimuth [0, 360] -> [0, 360] index (1 degree steps)
    #     idx_2d = np.round((azi + 180) % 360).astype(int)
    #     gains = dirac_struct['VBAPtable'][idx_2d, :]
    #
    # # 2. Smooth gains (energy-weighted recursive average)
    # # MATLAB: (ndiff_energy * ones(1,nOutChan)) .* gains
    # current_weighted_gains = ndiff_energy[:, np.newaxis] * gains
    #
    # gains_smooth = (alpha * dirac_struct['gains_smooth'] +
    #                 (1.0 - alpha) * current_weighted_gains)
    #
    # # Update the persistent state in the struct
    # dirac_struct['gains_smooth'] = gains_smooth
    #
    # # 3. Normalize smoothed gains (Energy normalization)
    # eps = 1e-12
    # norm_factor = np.sqrt(1.0 / (np.sum(gains_smooth ** 2, axis=1) + eps))
    # gains_smooth_norm = gains_smooth * norm_factor[:, np.newaxis]
    #
    # # 4. Direct filter with correction factor
    # # dirCorrection accounts for the directivity of the loudspeaker setup (invQ)
    # inv_q_factor = 1.0 + diffuseness * (dirac_struct['inv_q'] - 1.0)
    # dir_correction = 1.0 / np.sqrt(inv_q_factor)
    #
    # # Final filter calculation: Gains * non-diffuse-mask * correction
    # # ndiff_sqrt ensures only the non-diffuse part of the signal is panned
    # direct_filterspec = (gains_smooth_norm * ndiff_sqrt[:, np.newaxis] * dir_correction[:, np.newaxis])
    #
    # return direct_filterspec

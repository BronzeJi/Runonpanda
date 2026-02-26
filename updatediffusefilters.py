import numpy as np


def update_diffuse_filters(pars, dirac_struct):
    """
    Calculates the frequency-domain filters for the diffuse part of the DirAC synthesis.

    Parameters:
        pars         : np.ndarray [bins x 4] - The parameters [azi, elev, energy, diffuseness]
        dirac_struct : dict - Must contain 'diffCorrection' and 'lsDiffCoeff'

    Returns:
        diffuse_filter_spec : np.ndarray [bins x n_out_channels]
        dirac_struct        : dict (returned for consistency with MATLAB signature)
    """
    # 1. Extract diffuseness (the 4th column, index 3)
    # diff is a vector of [n_bins]
    diffuseness = pars[:, 3]

    # 2. Calculate the diffuse gain per bin
    # Use sqrt(diffuseness) as the gain factor
    diff_gain = np.sqrt(diffuseness)

    # 3. Apply correction and loudspeaker coefficients
    # MATLAB: sqrt(diff) * (diffCorrection .* lsDiffCoeff)
    # In Python, we use broadcasting: [bins x 1] * [bins x n_out_channels]
    # This assumes diffCorrection and lsDiffCoeff are already aligned with n_bins

    correction_term = dirac_struct['diffCorrection'] * dirac_struct['lsDiffCoeff']

    # Ensure diff_gain is a column vector for proper broadcasting across channels
    diffuse_filter_spec = diff_gain[:, np.newaxis] * correction_term

    return diffuse_filter_spec
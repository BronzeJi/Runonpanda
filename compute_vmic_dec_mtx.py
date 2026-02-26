import numpy as np


def compute_vmic_dec_mtx(ls_dirs, dir_coeff):
    """
    VMIC decoding matrix for horizontal DirAC.

    Parameters:
        ls_dirs: numpy array [N] or [N x 1] of azimuth angles in degrees
        dir_coeff: scalar alpha (0...1) mixing parameter

    Returns:
        dec_mtx: [N x 4] matrix mapping FOA B-format to LS signals
    """
    # Ensure ls_dirs is a 1D array for easy calculation
    ls_dirs = np.array(ls_dirs).flatten()
    n_ls = len(ls_dirs)

    # Convert azimuth to radians
    az = np.deg2rad(ls_dirs)

    # Loudspeaker unit vectors (Horizontal plane)
    ux = np.cos(az)
    uy = np.sin(az)

    # VMIC directional weighting
    g_lf = ux  # LF (velocity matching)
    g_hf = np.abs(ux)  # HF (intensity/cardioid matching)

    # Mixed gain
    g = (1 - dir_coeff) * g_lf + dir_coeff * g_hf

    # Build decoding matrix [N x 4]
    # Columns: W, X, Y, Z
    dec_mtx = np.zeros((n_ls, 4))

    dec_mtx[:, 0] = 1.0 / np.sqrt(2)  # W channel (Omni)
    dec_mtx[:, 1] = g * ux  # X channel (Front/Back)
    dec_mtx[:, 2] = g * uy  # Y channel (Left/Right)
    dec_mtx[:, 3] = 0.0  # Z channel (Up/Down - 2D only)

    return dec_mtx
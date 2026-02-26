import numpy as np

def compute_vmic_dec_mtx(ls_dirs, dir_coeff):
    """
    3D VMIC decoding matrix from Azimuth/Elevation pairs.

    Parameters:
        ls_dirs: numpy array [N x 2] -> Column 0: Azi (deg), Column 1: Ele (deg)
        dir_coeff: scalar alpha (0...1) mixing parameter

    Returns:
        dec_mtx: [N x 4] matrix mapping FOA (W, X, Y, Z) to LS signals
    """
    # 1. Extract and convert to Radians
    # Assuming ls_dirs[:, 0] is Azi and ls_dirs[:, 1] is Ele
    azi_rad = np.deg2rad(ls_dirs[:, 0])
    ele_rad = np.deg2rad(ls_dirs[:, 1])

    # 2. Calculate 3D Unit Vectors (Cartesian)
    cos_ele = np.cos(ele_rad)
    ux = cos_ele * np.cos(azi_rad)
    uy = cos_ele * np.sin(azi_rad)
    uz = np.sin(ele_rad)

    # 3. VMIC directional weighting
    # Standard DirAC VMIC uses the X-axis (front) as the primary reference
    # for the dipole/cardioid gain transition.
    g_lf = ux
    g_hf = np.abs(ux)
    g = (1 - dir_coeff) * g_lf + dir_coeff * g_hf

    # 4. Build [N x 4] Decoding Matrix
    n_ls = ls_dirs.shape[0]
    dec_mtx = np.zeros((n_ls, 4))

    dec_mtx[:, 0] = 1.0 / np.sqrt(2) # W (Omni)
    dec_mtx[:, 1] = g * ux           # X (Front-Back)
    dec_mtx[:, 2] = g * uy           # Y (Left-Right)
    dec_mtx[:, 3] = g * uz           # Z (Up-Down)

    return dec_mtx
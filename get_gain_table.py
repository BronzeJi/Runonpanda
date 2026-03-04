import numpy as np


def get_gain_table(ls_dirs):
    """
    Generate VBAP gain lookup table for 2D or 3D loudspeaker array.
    ls_dirs: numpy array [N x 2] (azi, ele) in degrees
    """
    ls_dirs = np.array(ls_dirs, dtype=float)
    n_ls = ls_dirs.shape[0]

    # Determine if 2D or 3D
    # is2D if it's a single vector or all elevations are 0
    is2D = (ls_dirs.ndim == 1) or np.all(ls_dirs[:, 1] == 0)

    if is2D:
        # =============================
        # 2D VBAP TABLE
        # =============================
        az_step = 1
        azi_grid = np.arange(0, 361, az_step)
        vbap_table = np.zeros((len(azi_grid), n_ls))

        # Sort loudspeakers by angle (0-360)
        az_ls = ls_dirs[:,0] % 360
        idx_sort = np.argsort(az_ls)
        ls_sorted = az_ls[idx_sort]

        for i, a in enumerate(azi_grid):
            # Direction vector in radians
            a_rad = np.deg2rad(a)
            d = np.array([np.cos(a_rad), np.sin(a_rad)])

            # Find closest LS (finding the pair that brackets 'a')
            # This logic mimics the MATLAB search for adjacent speakers
            diffs = (a - ls_sorted) % 360
            k1 = np.argmin(np.abs(diffs))

            # Cyclic next speaker
            k2 = (k1 + 1) % n_ls

            # Basis matrix
            ang1 = np.deg2rad(ls_sorted[k1])
            ang2 = np.deg2rad(ls_sorted[k2])
            G = np.array([[np.cos(ang1), np.cos(ang2)],
                          [np.sin(ang1), np.sin(ang2)]])

            # Solve gains (G * gains = d) -> gains = inv(G) * d
            try:
                gains = np.linalg.solve(G, d)
            except np.linalg.LinAlgError:
                gains = np.array([1.0, 0.0])  # Fallback for collinear vectors

            gains[gains < 0] = 0
            gains /= (np.linalg.norm(gains) + 1e-10)

            # Place into table using the original indices
            gtemp = np.zeros(n_ls)
            gtemp[idx_sort[k1]] = gains[0]
            gtemp[idx_sort[k2]] = gains[1]
            vbap_table[i, :] = gtemp

    else:
        # =============================
        # 3D VBAP TABLE
        # =============================
        az_step = 2
        el_step = 5
        azi_grid = np.arange(-180, 181, az_step)
        elev_grid = np.arange(-90, 91, el_step)
        n_azi = len(azi_grid)
        n_el = len(elev_grid)
        vbap_table = np.zeros((n_azi * n_el, n_ls))

        # Convert LS directions to unit vectors [N x 3]
        # Using the logic from your previous sph2cart
        az_rad = np.deg2rad(ls_dirs[:, 0])
        el_rad = np.deg2rad(ls_dirs[:, 1])
        lx = np.cos(el_rad) * np.cos(az_rad)
        ly = np.cos(el_rad) * np.sin(az_rad)
        lz = np.sin(el_rad)
        LS = np.column_stack((lx, ly, lz))

        for ei in range(n_el):
            for ai in range(n_azi):
                row_idx = ei * n_azi + ai

                # Desired direction vector
                da = np.deg2rad(azi_grid[ai])
                de = np.deg2rad(elev_grid[ei])
                dx = np.cos(de) * np.cos(da)
                dy = np.cos(de) * np.sin(da)
                dz = np.sin(de)
                d = np.array([dx, dy, dz])

                # Find 3 closest speakers (Dot Product)
                dot_products = LS @ d
                trip_indices = np.argsort(dot_products)[-3:][::-1]  # indices of top 3

                # Basis Matrix [3 x 3]
                G = LS[trip_indices].T

                # Solve gains
                try:
                    gains = np.linalg.solve(G, d)
                except np.linalg.LinAlgError:
                    gains = np.array([1, 0, 0])

                gains[gains < 0] = 0
                try:
                    gains = gains / (np.linalg.norm(gains) + 1e-10)
                except TypeError as e:
                    print("Normalization failed:", e)
                    print("gains dtype:", gains.dtype)
                    print("gains type:", type(gains))
                    print("gains shape:", getattr(gains, "shape", None))
                    print("gains min/max:", np.min(gains), np.max(gains))
                    denom = (np.linalg.norm(gains) + 1e-10)
                    print("denom:", denom, "type:", type(denom))
                    raise

                gtemp = np.zeros(n_ls)
                gtemp[trip_indices] = gains
                vbap_table[row_idx, :] = gtemp

    return vbap_table
import numpy as np

def headphone_itd_ild_simulation(ls_sig, dirac_struct):
    fs = dirac_struct['fs']
    ls_dirs = np.array(dirac_struct['ls_dirs'])
    n_samples, n_ls = ls_sig.shape

    hp_sig = np.zeros((n_samples, 2))

    # Increase padding to exceed the maximum possible delay (init_delay * 2)
    init_delay = 0.00035 * fs
    pad_len = int(np.ceil(init_delay * 2)) + 10
    ls_sig_padded = np.vstack((ls_sig, np.zeros((pad_len, n_ls))))

    for i in range(n_ls):
        # FIX 1: Access only the first column (Azimuth)
        azi_deg = ls_dirs[i, 0]
        azi_rad = np.deg2rad(azi_deg)

        # FIX 2: Standard ITD model
        # For a sound on the Left (azi > 0), delay_l should be smaller than delay_r
        delay_l = int(np.round((1 - np.sin(azi_rad)) * init_delay))
        delay_r = int(np.round((1 + np.sin(azi_rad)) * init_delay))

        # 3. Simple ILD (Cardioid shadowing)
        # Sound from the left (azi +90) should be louder in left ear
        gain_l = (1 + np.sin(azi_rad)) / 2.0
        gain_r = (1 - np.sin(azi_rad)) / 2.0

        # 4. Summing into the stereo buffer
        hp_sig[:, 0] += ls_sig_padded[delay_l: delay_l + n_samples, i] * gain_l
        hp_sig[:, 1] += ls_sig_padded[delay_r: delay_r + n_samples, i] * gain_r

    return hp_sig
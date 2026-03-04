import numpy as np
import pyfar as pf
from scipy.signal import butter, lfilter, firwin
import matplotlib.pyplot as plt
from IPython.display import Audio, display
import soundfile as sfile
import sounddevice as sd
import time
from matplotlib.animation import FuncAnimation
from config import Config
import config
from DirAC_run_stft import dirac_run_stft, cart2sph_vec
from dirac_init_stft import dirac_init_stft
from headphone_itd_ild_simulation import headphone_itd_ild_simulation


def matlab_transfer():
    # 1. Setup Parameters
    fs = 48000

    siglen = 12 * fs
    t = np.arange(siglen)

    # 2. Generate Sawtooth Signals with Exp-decaying Envelopes
    # sig1 calculation
    env1 = (10 ** (((siglen - 1 - t) % (fs // 5)) / (fs // 10)) - 1) / 10
    sig1 = ((t % 200) / 200 - 0.5) * env1

    # sig2 calculation
    env2 = (10 ** (((siglen - 1 - t) % (fs // 2)) / (fs // 4)) - 1) / 10
    sig2 = ((t % 321) / 321 - 0.5) * env2

    # 3. Simulate Source Trajectories (Azimuth/Elevation)
    # Convert degrees to radians for calculations
    azi1 = (t / siglen) * 3 * 360 * (np.pi / 180)
    ele1 = np.zeros(siglen)

    azi2 = (np.round(t / siglen) * 180 - 90) * (np.pi / 180)
    # Triangle wave for elevation
    half_len = siglen // 2
    ele2_ramp = np.concatenate([np.arange(1, half_len + 1), np.arange(half_len, 0, -1)])
    ele2 = (ele2_ramp / siglen) * 180 * (np.pi / 180)

    # 4. Generate B-Format Signals (W, X, Y, Z)
    bw = (sig1 + sig2) / np.sqrt(2)
    bx = sig1 * np.cos(azi1) * np.cos(ele1) + sig2 * np.cos(azi2) * np.cos(ele2)
    by = sig1 * np.sin(azi1) * np.cos(ele1) + sig2 * np.sin(azi2) * np.cos(ele2)
    bz = sig1 * np.sin(ele1) + sig2 * np.sin(ele2)

    """# 5. Add Diffuse Low-passed Noise
    b, a = butter(1, 500 / (fs / 2))

    # Loop for noise (simplified for efficiency)
    for azi_deg in range(0, 1440, 10):
        azi_rad = np.deg2rad(azi_deg)
        ele_rad = np.arcsin(np.random.rand() * 2 - 1)

        noise_base = 5 * (np.random.rand(siglen) - 0.5)
        fade_env = 10 ** (((t / siglen) - 1) * 2)
        noise = lfilter(b, a, noise_base) * fade_env

        bw += noise / np.sqrt(2)
        bx += noise * np.cos(azi_rad) * np.cos(ele_rad)
        by += noise * np.sin(azi_rad) * np.cos(ele_rad)
        bz += noise * np.sin(ele_rad)"""

    # 6. Organize into Pyfar Signal
    # Pyfar expects (channels, samples)
    bfsig_raw = np.vstack([bw, bx, by, bz*0])
    # Normalize and apply fade-out (last 501 samples)
    bfsig_raw /= (np.max(np.abs(bfsig_raw)) * 3)
    fade = np.linspace(1, 0, 501)
    bfsig_raw[:, -501:] *= fade

    # Create Pyfar Signal Object
    bf_signal = pf.Signal(bfsig_raw, fs)

    # 7. Define Loudspeaker Directions (7.1 Surround)
    #ls_azimuths = np.array([[-30., 0.], [0., 0.], [30., 0.], [-110., 0.], [110., 0.], [-150., 0.], [150., 0.]])
    #config= Config()
    #lsPositions=config.lsPositions
    #ls_azimuths=cart2sph_vec(lsPositions)[:,0:2]
    ls_azimuths = np.array(
        [[-30, 0], [0, 0], [30, 0], [-110, 0], [110, 0], [-150, 0], [150, 0], [-45, 45], [45, 45], [-135, 45],
         [135, 45], [0, -90]])

    print(f"B-format signal generated: {bf_signal.n_samples} samples.")
    print(f"Loudspeaker setup defined for {ls_azimuths.size} channels.")

    DirAC_struct = dirac_init_stft(ls_azimuths, fs)
    # 1. Compute the linear decoding
    lin_data = (bf_signal.time.T @ DirAC_struct['decodingMtx'].T) / np.sqrt(7)
    # 2. Create PyFar Signal (expects Channels x Samples)
    lin_sig_2d = pf.Signal(lin_data.T, fs)
    hp_output = headphone_itd_ild_simulation(lin_sig_2d.time.T, DirAC_struct)
    # 3. Save (soundfile wants Samples x Channels)
    #sfile.write('Bi_rotatingBand.wav', hp_output, fs)

    [LSsig_2D, dir_outsig_bi, DIRsig_2D, DIFFsig_2D, DirAC_struct] = dirac_run_stft(bf_signal.time.T, DirAC_struct)# diffuse has been changed to dir bi
    dirsig = pf.Signal(LSsig_2D.T, fs)
    dirAC_hp_output = headphone_itd_ild_simulation(dirsig.time.T, DirAC_struct)
    #sfile.write('DirAC_Bi_rotatingBand.wav', dirAC_hp_output, fs)
    #sfile.write('DirAC_ls_rotatingBand.wav', LSsig_2D, fs)
    # 4. Play
    #display(Audio(lin_sig_2d.time, rate=fs))
    norm_sig = hp_output / (np.max(np.abs(hp_output)) + 1e-10)
    dirAC_norm_sig = dirAC_hp_output / (np.max(np.abs(dirAC_hp_output)) + 1e-10)

    plt.plot(dirAC_hp_output)
    plt.show()

    plt.plot(DIFFsig_2D)
    plt.show()

    sd.play(dir_outsig_bi, fs)
    sd.wait()
    sd.play(dirAC_norm_sig, fs)
    sd.wait()

    #ax=pf.plot.time(dirAC_norm_sig)
    #ax.legend(loc="lower center")
    #plt.show()
    return dirAC_norm_sig,DirAC_struct



print("start debug")
dirAC_norm_sig,DirAC_struct=matlab_transfer()




azi = DirAC_struct["parhistory"][:,:,0]
ele = DirAC_struct["parhistory"][:,:,1]

# convert to unit sphere
x = np.cos(np.deg2rad(ele)) * np.cos(np.deg2rad(azi))
y = np.cos(np.deg2rad(ele)) * np.sin(np.deg2rad(azi))
z = np.sin(np.deg2rad(ele))

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.set_xlim(-1,1)
ax.set_ylim(-1,1)
ax.set_zlim(-1,1)

scat = ax.scatter([], [], [], s=10)

def update(t):
    scat._offsets3d = (x[t], y[t], z[t])
    ax.set_title(f"time {t}")
    return scat,

ani = FuncAnimation(fig, update, frames=x.shape[0], interval=50)
plt.show()
#ani.save("python_dirac_motion_nonoise.mp4", fps=20)
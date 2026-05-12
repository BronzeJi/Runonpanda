import numpy as np
import pyfar as pf
import matplotlib.pyplot as plt
import sounddevice as sd
from matplotlib.animation import FuncAnimation
from DirAC_run_stft import dirac_run_stft, cart2sph_vec
from config import Config
from dirac_init_stft import dirac_init_stft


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
    # bw = (sig2 ) / np.sqrt(2)
    # bx = sig2 * np.cos(azi2) * np.cos(ele2)
    # by = sig2 * np.sin(azi2) * np.cos(ele2)
    # bz = sig2 * np.sin(ele2)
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
    bfsig_raw = np.vstack([bw, bx, by, bz])
    # Normalize and apply fade-out (last 501 samples)
    bfsig_raw /= (np.max(np.abs(bfsig_raw)) * 3)
    fade = np.linspace(1, 0, 501)
    bfsig_raw[:, -501:] *= fade

    # Create Pyfar Signal Object
    bf_signal = pf.Signal(bfsig_raw, fs)
    print(f"B-format signal generated: {bf_signal.n_samples} samples.")

    config=Config()
    config.recording_fs = fs
    config.slow_n = 1
    DirAC_struct,binauralizer = dirac_init_stft(config)
    [DIRsig_bi, DirAC_struct] = dirac_run_stft(bf_signal.time.T, binauralizer, DirAC_struct)# diffuse has been changed to dir bi
    plt.plot(DIRsig_bi)
    plt.show()
    sd.play(DIRsig_bi, fs)
    sd.wait()

    #ax=pf.plot.time(dirAC_norm_sig)
    #ax.legend(loc="lower center")
    #plt.show()
    return DIRsig_bi,DirAC_struct



print("start debug")
dirAC_norm_sig,DirAC_struct=matlab_transfer()


# Assuming DirAC_struct.parhistory is a NumPy array with shape (time_frames, freq_bins, params)
parhistory = DirAC_struct['parhistory']  # or DirAC_struct.parhistory depending on your structure

# Azimuth
plt.figure()
plt.imshow(parhistory[:, :, 0].T, aspect='auto', origin='lower')
plt.colorbar()
plt.title('Azimuth / 3D case')
plt.xlabel('Time frame')
plt.ylabel('Freq bin')

# Elevation
plt.figure()
plt.imshow(parhistory[:, :, 1].T, aspect='auto', origin='lower')
plt.colorbar()
plt.title('Elevation / 3D case')
plt.xlabel('Time frame')
plt.ylabel('Freq bin')

# Diffuseness
plt.figure()
plt.imshow(parhistory[:, :, 3].T, aspect='auto', origin='lower')
plt.colorbar()
plt.title('Diffuseness / 3D case')
plt.xlabel('Time frame')
plt.ylabel('Freq bin')

plt.show()

parhistory = np.asarray(DirAC_struct["parhistory"])
print(f"parhistory shape: {parhistory.shape}")
print(f"Total frames: {parhistory.shape[0]}")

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
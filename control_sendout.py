import numpy as np
import pyfar as pf
from scipy.signal import butter, lfilter, firwin
import matplotlib.pyplot as plt
from IPython.display import Audio, display
import soundfile as sfile
import sounddevice as sd
import time

from DirAC_run_stft import dirac_run_stft
from dirac_init_stft import dirac_init_stft
from headphone_itd_ild_simulation import headphone_itd_ild_simulation



# 1. Setup Parameters
fs = 48000
siglen = 12 * fs
t = np.arange(siglen)

# 2. Generate chirp using pyfar and record it




# 3. Source Trajectories (Azimuth/Elevation)
# Convert degrees to radians for calculations
azi1 = (t / siglen) * 3 * 360 * (np.pi / 180)
ele1 = np.zeros(siglen)


# 4. Generate B-Format Signals (W, X, Y, Z) or do i actually get this??  but in block
bw = (sig1) / np.sqrt(2)
bx = sig1 * np.cos(azi1) * np.cos(ele1)
by = sig1 * np.sin(azi1) * np.cos(ele1)
bz = sig1 * np.sin(ele1)


# 6. Organize into Pyfar Signal
# Pyfar expects (channels, samples)
bfsig_raw = np.vstack([bw, bx, by, bz])
# Normalize and apply fade-out (last 501 samples)
bfsig_raw /= (np.max(np.abs(bfsig_raw)) * 3)
fade = np.linspace(1, 0, 501)
bfsig_raw[:, -501:] *= fade

# Create Pyfar Signal Object
bf_signal = pf.Signal(bfsig_raw, fs)

# 7. Define Loudspeaker Directions (7.1 Surround)
ls_azimuths = np.array([-30, 0, 30, -110, 110, -150, 150])

print(f"B-format signal generated: {bf_signal.n_samples} samples.")
print(f"Loudspeaker setup defined for {ls_azimuths.size} channels.")

DirAC_struct = dirac_init_stft(ls_azimuths, fs)
# 1. Compute the linear decoding
lin_data = (bf_signal.time.T @ DirAC_struct['decodingMtx'].T) / np.sqrt(7)
# 2. Create PyFar Signal (expects Channels x Samples)
lin_sig_2d = pf.Signal(lin_data.T, fs)
hp_output = headphone_itd_ild_simulation(lin_sig_2d.time.T, DirAC_struct)
# 3. Save (soundfile wants Samples x Channels)
sfile.write('Bi_rotatingBand.wav', hp_output, fs)

[LSsig_2D, DIRsig_2D, DIFFsig_2D, DirAC_struct] = dirac_run_stft(bf_signal.time.T, DirAC_struct)
dirsig = pf.Signal(LSsig_2D.T, fs)
dirAC_hp_output = headphone_itd_ild_simulation(dirsig.time.T, DirAC_struct)
sfile.write('DirAC_Bi_rotatingBand.wav', dirAC_hp_output, fs)
# 4. Play
#display(Audio(lin_sig_2d.time, rate=fs))
norm_sig = hp_output / (np.max(np.abs(hp_output)) + 1e-10)
dirAC_norm_sig = dirAC_hp_output / (np.max(np.abs(dirAC_hp_output)) + 1e-10)


sd.play(norm_sig, fs)
sd.wait()
sd.play(dirAC_norm_sig, fs)
sd.wait()

ax=pf.plot.time(dirAC_norm_sig)
ax.legend(loc="lower center")
plt.show()





#pf.plot.time(bf_signal)
#plt.show()
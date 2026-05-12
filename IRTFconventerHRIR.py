import sofar as sf
import numpy as np
from scipy.signal import resample_poly
from config import Config

# === 1. Load the HRIR SOFA file ===
sofa_hrir = sf.read_sofa('FABIAN_HRIR_measured_HATO_0.sofa')   # your file

# === 2. Extract data ===
hrir = sofa_hrir.Data_IR                        # shape (M, R, N), real

#resample
fs_hrir = float(sofa_hrir.Data_SamplingRate)       # e.g., 44100
config=Config()
fs_target = config.fs                                   # your DirAC fs

# Resample HRIR to the target sample rate FIRST (in time domain)
if fs_hrir != fs_target:
    hrir = resample_poly(hrir, fs_target, int(fs_hrir), axis=-1)
    fs_hrir = fs_target

source_pos = sofa_hrir.SourcePosition           # (M, 3), (az, el, r)

# === 3. FFT to get HRTF ===
N = hrir.shape[-1]
hrtf = np.fft.rfft(hrir, axis=-1)               # (M, R, N//2+1), complex
freqs = np.fft.rfftfreq(N, d=1.0/fs_hrir)            # (N//2+1,)

# === 4. Create new SOFA object with HRTF convention ===
sofa_hrtf = sf.Sofa("SimpleFreeFieldHRTF")

# --- Acoustic data ---
sofa_hrtf.Data_Real = hrtf.real                 # (M, R, N//2+1)
sofa_hrtf.Data_Imag = hrtf.imag                 # (M, R, N//2+1)
sofa_hrtf.N = freqs                             # frequency vector (Hz)
sofa_hrtf.N_LongName = "frequency"
sofa_hrtf.N_Units = "hertz"

# --- Copy position/geometry metadata (the important ones) ---
sofa_hrtf.SourcePosition = source_pos
sofa_hrtf.SourcePosition_Type = sofa_hrir.SourcePosition_Type
sofa_hrtf.SourcePosition_Units = sofa_hrir.SourcePosition_Units
sofa_hrtf.ReceiverPosition = sofa_hrir.ReceiverPosition
sofa_hrtf.ReceiverPosition_Type = sofa_hrir.ReceiverPosition_Type
sofa_hrtf.ReceiverPosition_Units = sofa_hrir.ReceiverPosition_Units
sofa_hrtf.ListenerPosition = sofa_hrir.ListenerPosition
sofa_hrtf.ListenerPosition_Type = sofa_hrir.ListenerPosition_Type
sofa_hrtf.ListenerPosition_Units = sofa_hrir.ListenerPosition_Units

# Copy ListenerView / ListenerUp if present
if hasattr(sofa_hrir, "ListenerView"):
    sofa_hrtf.ListenerView = sofa_hrir.ListenerView
    sofa_hrtf.ListenerView_Type = sofa_hrir.ListenerView_Type
    sofa_hrtf.ListenerView_Units = sofa_hrir.ListenerView_Units
if hasattr(sofa_hrir, "ListenerUp"):
    sofa_hrtf.ListenerUp = sofa_hrir.ListenerUp

# --- Copy descriptive metadata ---
sofa_hrtf.GLOBAL_AuthorContact = sofa_hrir.GLOBAL_AuthorContact
sofa_hrtf.GLOBAL_Organization = sofa_hrir.GLOBAL_Organization
sofa_hrtf.GLOBAL_License = sofa_hrir.GLOBAL_License
sofa_hrtf.GLOBAL_References = sofa_hrir.GLOBAL_References
sofa_hrtf.GLOBAL_RoomType = sofa_hrir.GLOBAL_RoomType
sofa_hrtf.GLOBAL_Origin = sofa_hrir.GLOBAL_Origin
sofa_hrtf.GLOBAL_DatabaseName = sofa_hrir.GLOBAL_DatabaseName
sofa_hrtf.GLOBAL_ListenerShortName = sofa_hrir.GLOBAL_ListenerShortName
sofa_hrtf.GLOBAL_Title = sofa_hrir.GLOBAL_Title + " (converted to TF)"
sofa_hrtf.Data_SamplingRate=fs_hrir

sofa_hrtf.GLOBAL_Comment = (
    sofa_hrir.GLOBAL_Comment +
    " | Converted from SimpleFreeFieldHRIR to SimpleFreeFieldHRTF via np.fft.rfft."
)
sofa_hrtf.GLOBAL_History = (
    sofa_hrir.GLOBAL_History +
    " | Converted to TF form on " + np.datetime64('now').astype(str)
)

# === 5. Save ===
sf.write_sofa("fabian_hato0_hrtf.sofa", sofa_hrtf)

# === 6. Verify ===
sofa_check = sf.read_sofa("fabian_hato0_hrtf.sofa")
sofa_check.inspect()

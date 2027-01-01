import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

# --- Configuration ---
CUTOFFS_HZ = (25, 50, 75, 100, 200)
FILTER_ORDER = 4
DYNAMIC_RANGE = 30

# --- Load beamformed IQ data ---
data = np.load("ufus_data/flow_frames_rcg.npz")
IQb = data["iq_bf"]
X = data["x"]
Z = data["z"]
PRF = float(data["PRF"])
extent = [X.min() * 1e3, X.max() * 1e3, Z.max() * 1e3, Z.min() * 1e3]

# --- Temporal wall filtering & visualization per cutoff ---
for cutoff_hz in CUTOFFS_HZ:
    sos = butter(FILTER_ORDER, cutoff_hz, btype="highpass", fs=PRF, output="sos")

    # Process in depth strips to reduce memory usage.
    PD = np.empty(IQb.shape[:2], dtype=np.float32)
    for i in range(0, IQb.shape[0], 50):
        filtered = sosfiltfilt(sos, IQb[i:i+50], axis=-1)
        PD[i:i+50] = np.sum(np.abs(filtered)**2, axis=-1)

    PD_dB = 10 * np.log10(PD / max(PD.max(), 1e-12) + 1e-12)

    plt.figure(figsize=(7, 5))
    plt.imshow(PD_dB, cmap="hot", vmin=-DYNAMIC_RANGE, vmax=0, extent=extent, aspect="equal")
    plt.colorbar(label="power (dB)")
    plt.title(f"Power Doppler — Wall Filter ({cutoff_hz} Hz)")
    plt.xlabel("x (mm)")
    plt.ylabel("z (mm)")
    plt.tight_layout()

    plt.savefig(f"pd_wall_filter_{cutoff_hz}Hz.png", dpi=300, bbox_inches="tight")
    #np.save(f"pd_wall_filter_{cutoff_hz}Hz.npy", PD)
    #plt.close()
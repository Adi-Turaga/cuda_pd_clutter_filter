import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

# --- Configuration ---
CUTOFFS_HZ = (250, 240, 260)
FILTER_ORDER = 4
DYNAMIC_RANGE = 30

# --- Load beamformed IQ data ---
data = np.load("../ufus_data/flow_frames_rcg2.npz")
IQb = data["iq_bf"]
X = data["x"]
Z = data["z"]
PRF = float(data["PRF"])
extent = [X.min() * 1e3, X.max() * 1e3, Z.max() * 1e3, Z.min() * 1e3]

# --- CNR masks ---
vessels = [
    (22.0e-3, 2.5e-3, 10),
    (15.5e-3, 0.6e-3,  8),
    (18.0e-3, 0.4e-3, 12),
    (25.8e-3, 0.5e-3,  8),
]

valid = np.abs(X) < 8e-3
clean_background = valid.copy()

for z0, R, tilt in vessels:
    theta = np.deg2rad(tilt)
    distance = np.abs(-X*np.sin(theta) + (Z-z0)*np.cos(theta))
    clean_background &= distance > (R + 0.3e-3)

# --- Temporal wall filtering & visualization per cutoff ---
for cutoff_hz in CUTOFFS_HZ:
    sos = butter(FILTER_ORDER, cutoff_hz, btype="highpass", fs=PRF, output="sos")

    # Process in depth strips to reduce memory usage.
    PD = np.empty(IQb.shape[:2], dtype=np.float32)
    for i in range(0, IQb.shape[0], 50):
        filtered = sosfiltfilt(sos, IQb[i:i+50], axis=-1)
        PD[i:i+50] = np.sum(np.abs(filtered)**2, axis=-1)

    # --- CNR calculation ---
    cnr_values = []
    signed_cnr_values = []
    vbr_values = []

    print(f"\nWall Filter ({cutoff_hz} Hz)")
    print(f"{'vessel':<10}{'CNR':>10}{'signed CNR':>14}{'VBR (dB)':>12}")

    for i, (z0, R, tilt) in enumerate(vessels):
        theta = np.deg2rad(tilt)
        distance = np.abs(-X*np.sin(theta) + (Z-z0)*np.cos(theta))

        signal_mask = (distance <= 0.8*R) & valid
        background_mask = (
            (distance > R + 0.3e-3)
            & (distance < R + 1.2e-3)
            & clean_background
        )

        signal = PD[signal_mask].astype(np.float64)
        background = PD[background_mask].astype(np.float64)

        if signal.size == 0 or background.size == 0:
            raise ValueError(f"Empty ROI for vessel {i+1}")

        mu_s, mu_b = signal.mean(), background.mean()
        std_s, std_b = signal.std(), background.std()

        signed_cnr = (mu_s - mu_b) / max(np.sqrt(std_s**2 + std_b**2), 1e-30)
        cnr = abs(signed_cnr)
        vbr = 10*np.log10(max(mu_s, 1e-30)/max(mu_b, 1e-30))

        cnr_values.append(cnr)
        signed_cnr_values.append(signed_cnr)
        vbr_values.append(vbr)

        print(f"{i+1:<10}{cnr:>10.3f}{signed_cnr:>14.3f}{vbr:>12.3f}")

    print(f"{'mean':<10}{np.mean(cnr_values):>10.3f}{np.mean(signed_cnr_values):>14.3f}{np.mean(vbr_values):>12.3f}")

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
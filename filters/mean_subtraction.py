import numpy as np
import matplotlib.pyplot as plt

# --- Load beamformed IQ data ---
data = np.load("ufus_data/flow_frames_rcg2.npz")

IQb = data["iq_bf"]
X = data["x"]
Z = data["z"]

# --- Temporal mean subtraction ---
IQ_filtered = IQb - np.mean(IQb, axis=-1, keepdims=True)

# --- Power Doppler ---
PD = np.sum(np.abs(IQ_filtered)**2, axis=-1)

# --- Log compression ---
PD_dB = 10 * np.log10(PD / PD.max() + 1e-12)

# --- Visualization ---
plt.figure(figsize=(7, 5))

plt.imshow(
    PD_dB,
    cmap="hot",
    vmin=-30,
    vmax=0,
    extent=[
        X.min() * 1e3,
        X.max() * 1e3,
        Z.max() * 1e3,
        Z.min() * 1e3
    ],
    aspect="equal"
)

plt.colorbar(label="power (dB)")
plt.title("Power Doppler — Temporal Mean Subtraction")
plt.xlabel("x (mm)")
plt.ylabel("z (mm)")
plt.tight_layout()

plt.savefig("pd_mean_subtraction.png", dpi=300, bbox_inches="tight")
plt.show()

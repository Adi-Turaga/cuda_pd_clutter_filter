import matplotlib.pyplot as plt
import numpy as np
import pymust

rng = np.random.default_rng(0)
noise_rng = np.random.default_rng(1)

# ============================================================
# Simulation configuration
# ============================================================

N_FRAMES = 200
PRF = 4000

# Scatterer amplitudes
TISSUE_AMP = 1.0
BLOOD_AMP = 0.05

# Electronic noise (relative to clean RF RMS)
RF_SNR_DB = 35

# Bulk axial motion
AXIAL_MOTION_AMP = 100e-6
AXIAL_MOTION_FREQ = 8.0

# Bulk lateral motion
LATERAL_MOTION_AMP = 40e-6
LATERAL_MOTION_FREQ = 3.0

# Nonuniform tissue deformation
DEFORMATION_AMP = 50e-6
DEFORMATION_FREQ = 10.0

# ============================================================
# Probe and sequence
# ============================================================

param = pymust.getparam("L11-5v")
param.c = 1540
param.fs = 4 * param.fc
param.PRF = PRF
delays = pymust.txdelay(param, 0)

# ============================================================
# Vessel geometry
# ============================================================

# (depth, radius, tilt, peak velocity)
vessels = [
    (22.0e-3, 2.5e-3, 10,  0.15),
    (15.5e-3, 0.6e-3,  8, -0.025),
    (18.0e-3, 0.4e-3, 12,  0.010),
    (25.8e-3, 0.5e-3,  8, -0.015),
]

L = 24e-3
density = 17e6

def distance_from_axis(x, z, z0, tilt):
    return -x * np.sin(tilt) + (z - z0) * np.cos(tilt)


# ============================================================
# Blood scatterers
# ============================================================

blood = []
for z0, R, tilt_deg, vmax in vessels:
    nb = int(density * L * 2 * R)
    s = rng.uniform(-L / 2, L / 2, nb)
    r = rng.uniform(-R, R, nb)
    v = vmax * (1 - (r / R)**2)  # Poiseuille velocity profile
    rc = BLOOD_AMP * rng.standard_normal(nb)
    blood.append((z0, np.deg2rad(tilt_deg), s, r, v, rc))

rc_blood = np.concatenate([b[-1] for b in blood])

# ============================================================
# Tissue scatterers
# ============================================================

nt = 5000
xt = rng.uniform(-13e-3, 13e-3, nt)
zt = rng.uniform(12e-3, 28e-3, nt)

outside = np.ones(nt, dtype=bool)
for z0, R, tilt_deg, _ in vessels:
    outside &= np.abs(distance_from_axis(xt, zt, z0, np.deg2rad(tilt_deg))) > R

xt = xt[outside]
zt = zt[outside]
rc_tissue = TISSUE_AMP * rng.standard_normal(xt.size)
rc = np.r_[rc_tissue, rc_blood]

# ============================================================
# Motion model
# ============================================================

def apply_motion(x, z, t):
    dz_bulk = AXIAL_MOTION_AMP * np.sin(2 * np.pi * AXIAL_MOTION_FREQ * t)
    dx_bulk = LATERAL_MOTION_AMP * np.sin(2 * np.pi * LATERAL_MOTION_FREQ * t)
    spatial_phase = 2 * np.pi * x / 15e-3 + 2 * np.pi * z / 20e-3
    dz_local = DEFORMATION_AMP * (np.sin(2 * np.pi * DEFORMATION_FREQ * t + spatial_phase) - np.sin(spatial_phase))
    return x + dx_bulk, z + dz_bulk + dz_local


# ============================================================
# RF simulation
# ============================================================

frames = []
for k in range(N_FRAMES):
    t = k / PRF
    x, z = [xt], [zt]
    for z0, tilt, s, r, v, _ in blood:
        sk = (s + v * t + L / 2) % L - L / 2
        x.append(sk * np.cos(tilt) - r * np.sin(tilt))
        z.append(z0 + sk * np.sin(tilt) + r * np.cos(tilt))
    x, z = apply_motion(np.concatenate(x), np.concatenate(z), t)
    RF, _ = pymust.simus(x, z, rc, delays, param)
    frames.append(RF)
    print(f"Simulating frame {k+1}/{N_FRAMES}", end="\r")

# ============================================================
# Zero-pad and stack RF frames
# ============================================================

nmax = max(f.shape[0] for f in frames)
RF = np.stack([np.pad(f, ((0, nmax - f.shape[0]), (0, 0))) for f in frames], axis=2).astype(np.float32)
del frames

# ============================================================
# Add electronic noise
# ============================================================

# Calculate clean RF RMS without allocating a large RF**2 array.
signal_power = np.mean([np.mean(RF[:, :, k]**2, dtype=np.float64) for k in range(N_FRAMES)])
signal_rms = np.sqrt(signal_power)
noise_std = signal_rms * 10**(-RF_SNR_DB / 20)

for k in range(N_FRAMES):
    noise = noise_rng.standard_normal(RF[:, :, k].shape, dtype=np.float32)
    RF[:, :, k] += noise_std * noise

print(f"\nRF SNR: {RF_SNR_DB} dB")
print(f"Signal RMS: {signal_rms:.6e}")
print(f"Noise STD:  {noise_std:.6e}")

# ============================================================
# Demodulation
# ============================================================

IQ = np.stack([pymust.rf2iq(RF[:, :, k], param) for k in range(N_FRAMES)], axis=2).astype(np.complex64)
del RF

# ============================================================
# Beamforming
# ============================================================

X, Z = np.meshgrid(np.linspace(-10e-3, 10e-3, 389), np.linspace(13e-3, 27e-3, 498))
IQb = np.empty(X.shape + (N_FRAMES,), dtype=np.complex64)
S = IQ.reshape(-1, N_FRAMES, order="F")

for i in range(0, X.shape[0], 50):
    Xs, Zs = X[i:i+50], Z[i:i+50]
    M = pymust.dasmtx(1j * np.array(IQ.shape[:2]), Xs, Zs, delays, param, 1.5)
    IQb[i:i+50] = (M @ S).reshape(Xs.shape + (N_FRAMES,), order="F")
    print(f"Beamforming rows {i}/{X.shape[0]}", end="\r")

# ============================================================
# B-mode visualization
# ============================================================

B = np.abs(IQb[:, :, 0])
B_dB = 20 * np.log10(B / B.max() + 1e-12)

plt.figure(figsize=(7, 5))
plt.imshow(B_dB, cmap="gray", vmin=-45, vmax=0, extent=[-10, 10, 27, 13])
plt.colorbar(label="dB")
plt.title("B-mode — Moving Tissue + RF Noise")
plt.xlabel("x (mm)")
plt.ylabel("z (mm)")
plt.tight_layout()
plt.savefig("bmode_moving_tissue.png", dpi=300, bbox_inches="tight")
plt.show()

# ============================================================
# Save dataset
# ============================================================

np.savez(
    "flow_frames_rcg2.npz",
    iq=IQ, iq_bf=IQb, x=X, z=Z, delays=delays, fs=param.fs, fc=param.fc, c=param.c, PRF=param.PRF,
    pitch=param.pitch, rf_snr_db=RF_SNR_DB, axial_motion_amp=AXIAL_MOTION_AMP,
    lateral_motion_amp=LATERAL_MOTION_AMP, deformation_amp=DEFORMATION_AMP,
)

print("\nChannel IQ:", IQ.shape)
print("Beamformed IQ:", IQb.shape)
import argparse

parser = argparse.ArgumentParser(description="Clutter filter benchmark and power Doppler image")
parser.add_argument("filename", help="output image file, e.g. power_doppler.png")
args = parser.parse_args()            # exits here if no filename is given

import numpy as np
import matplotlib.pyplot as plt
from clutter_filter_fp32 import ClutterFilterContext
import time

TISSUE_MODES = 18
NOISE_MODES = 5

data = np.load("ufus_data/flow_frames_rcg2.npz")
ufus_data = data["iq_bf"]

casorati = ufus_data.reshape(-1, ufus_data.shape[-1])
casorati_c = np.asfortranarray(casorati, dtype=np.complex64)
print(casorati.dtype)

def run_filter():
    t = [time.perf_counter()]
    ctx = ClutterFilterContext()
    ctx.init(casorati_c)
    t.append(time.perf_counter())
    ctx.process()
    t.append(time.perf_counter())
    out = ctx.filter(tissue_modes=TISSUE_MODES, noise_modes=NOISE_MODES)
    t.append(time.perf_counter())
    out = np.array(out, copy=True)     # keep the result after destroy
    ctx.destroy()
    return out, np.diff(t) * 1000      # ms

N_WARMUP, N_RUNS = 5, 50
for _ in range(N_WARMUP):              # exclude one-time GPU startup costs
    run_filter()

times = []
for _ in range(N_RUNS):
    filtered, t = run_filter()
    times.append(t)
times = np.array(times)
total = times.sum(axis=1)

print(f"{'stage':<10}{'median':>10}{'p95':>10}{'min':>10}   (ms)")
for name, col in zip(['init', 'process', 'filter', 'total'], [*times.T, total]):
    print(f"{name:<10}{np.median(col):>10.3f}{np.percentile(col, 95):>10.3f}{col.min():>10.3f}")

pixels, n_frames = casorati_c.shape
med = np.median(total) / 1000          # s
print(f"\nThroughput: {n_frames/med:.0f} frames/s, {pixels*n_frames/med/1e6:.1f} Mpixels/s")
acq_ms = n_frames / 4000 * 1000        # PRF = 4000 Hz
print(f"Acquisition time: {acq_ms:.2f} ms, real-time factor: {acq_ms/(med*1000):.2f}x")
print(filtered.shape, filtered.dtype)

# The filter output is already power per pixel
power = np.asarray(filtered).real.reshape(ufus_data.shape[:2])   # (498, 389)

# --- CNR calculation ---
X = data["x"]
Z = data["z"]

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

cnr_values = []
signed_cnr_values = []
vbr_values = []

print(f"\n{'vessel':<10}{'CNR':>10}{'signed CNR':>14}{'VBR (dB)':>12}")

for i, (z0, R, tilt) in enumerate(vessels):
    theta = np.deg2rad(tilt)
    distance = np.abs(-X*np.sin(theta) + (Z-z0)*np.cos(theta))

    signal_mask = (distance <= 0.8*R) & valid
    background_mask = (
        (distance > R + 0.3e-3)
        & (distance < R + 1.2e-3)
        & clean_background
    )

    signal = power[signal_mask].astype(np.float64)
    background = power[background_mask].astype(np.float64)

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

PD_db = 10*np.log10(power/power.max() + 1e-12)

ext = [-10, 10, 27, 13]
plt.figure(figsize=(6, 5))
plt.imshow(PD_db, cmap='hot', vmin=-30, vmax=0, extent=ext)
plt.colorbar(label='power (dB)')
plt.title('Power Doppler'); plt.xlabel('x (mm)'); plt.ylabel('z (mm)')
plt.tight_layout()
plt.savefig(args.filename, dpi=300, bbox_inches='tight')
print(f"Saved image to {args.filename}")
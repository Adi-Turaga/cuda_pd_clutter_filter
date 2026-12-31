import argparse

parser = argparse.ArgumentParser(description="Streaming clutter filter benchmark and power Doppler image")
parser.add_argument("filename", help="output image file, e.g. power_doppler.png")
parser.add_argument("--window", type=int, help="frames per ensemble (default: all frames)")
parser.add_argument("--hop", type=int, help="new frames per update (default: window)")
parser.add_argument("--slots", type=int, default=3, help="ring buffer slots (default: 3)")
args = parser.parse_args()            # exits here if no filename is given

import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from clutter_filter_stream import StreamingClutterFilter

TISSUE_MODES, NOISE_MODES = 20, 5
N_WARMUP, N_RUNS = 5, 50
PRF = 4000                            # Hz

data = np.load("ufus_data/flow_frames_200frames.npz")
ufus_data = data["iq_bf"]
# Fortran order, so each window of columns is one contiguous block
casorati = np.asfortranarray(ufus_data.reshape(-1, ufus_data.shape[-1]), dtype=np.complex64)
pixels, n_frames = casorati.shape

window = n_frames if args.window is None else args.window
hop = window if args.hop is None else args.hop
if not 0 < window <= n_frames or hop <= 0 or args.slots <= 0:
    parser.error(f"need 0 < window <= {n_frames}, hop > 0 and slots > 0")
starts = range(0, n_frames - window + 1, hop)   # replayed cyclically

ctx = StreamingClutterFilter(pixels, window, TISSUE_MODES, NOISE_MODES, slots=args.slots)
in_flight = deque()                   # submit start time of each pending ensemble
submitted = 0

def submit():
    global submitted
    start = starts[submitted % len(starts)]
    t0 = time.perf_counter()
    np.copyto(ctx.next_buffer(), casorati[:, start:start + window])
    ctx.submit()
    in_flight.append(t0)
    submitted += 1

for _ in range(args.slots):           # fill the ring
    submit()

done, latency = [], []
for i in range(N_WARMUP + N_RUNS):
    result = ctx.collect()
    done.append(time.perf_counter())
    latency.append(done[-1] - in_flight.popleft())
    if i == 0:
        power = result                # image of the window starting at frame 0
    submit()                          # keep the ring full
ctx.destroy()                         # waits for any queued uploads

period = np.diff(done)[N_WARMUP - 1:] * 1000    # ms between results
latency = np.array(latency[N_WARMUP:]) * 1000   # ms from submit to result

print(f"window={window}, hop={hop}, slots={args.slots}")
print(f"{'metric':<10}{'median':>10}{'p95':>10}{'min':>10}   (ms)")
for name, col in (("period", period), ("latency", latency)):
    print(f"{name:<10}{np.median(col):>10.3f}{np.percentile(col, 95):>10.3f}{col.min():>10.3f}")

med = np.median(period) / 1000        # s
budget_ms = hop / PRF * 1000
print(f"\nThroughput: {1/med:.1f} updates/s, {pixels*window/med/1e6:.1f} Mpixels/s")
print(f"Time budget per update: {budget_ms:.2f} ms, real-time factor: {budget_ms/(med*1000):.2f}x")

PD_db = 10*np.log10(power.reshape(ufus_data.shape[:2])/power.max() + 1e-12)

ext = [-10, 10, 27, 13]
plt.figure(figsize=(6, 5))
plt.imshow(PD_db, cmap='hot', vmin=-30, vmax=0, extent=ext)
plt.colorbar(label='power (dB)')
plt.title('Power Doppler'); plt.xlabel('x (mm)'); plt.ylabel('z (mm)')
plt.tight_layout()
plt.savefig(args.filename, dpi=300, bbox_inches='tight')
print(f"Saved image to {args.filename}")
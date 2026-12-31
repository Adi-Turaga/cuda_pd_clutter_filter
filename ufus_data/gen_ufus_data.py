import numpy as np
import matplotlib.pyplot as plt
import pymust

rng = np.random.default_rng(0)

# --- Probe and sequence ---
param = pymust.getparam('L11-5v')
param.c = 1540
param.fs = 4 * param.fc
param.PRF = 4000                              # Hz
delays = pymust.txdelay(param, 0)             # 0 rad plane wave
n_frames = 200                                # slow-time ensemble

# --- Vessels: (depth at x=0, radius, tilt in deg, peak speed in m/s) ---
# Positive speed flows toward +x, negative speed toward -x
vessels = [
    (22.0e-3, 2.5e-3, 10,  0.15),             # big artery
    (15.5e-3, 0.6e-3,  8, -0.08),             # small arteries
    (18.0e-3, 0.4e-3, 12,  0.06),
    (25.8e-3, 0.5e-3,  8, -0.07),
]
L = 24e-3                                     # simulated vessel length
density = 17e6                                # blood scatterers per m^2

def distance_from_axis(x, z, z0, tilt):
    return -x*np.sin(tilt) + (z - z0)*np.cos(tilt)

# Blood in vessel coordinates: s = along axis, r = across
blood = []
for z0, R, tilt_deg, vmax in vessels:
    nb = int(density * L * 2*R)
    s = rng.uniform(-L/2, L/2, nb)
    r = rng.uniform(-R, R, nb)
    v = vmax * (1 - (r/R)**2)                 # Poiseuille profile
    rc = 0.05 * rng.standard_normal(nb)
    blood.append((z0, np.deg2rad(tilt_deg), s, r, v, rc))
rc_blood = np.concatenate([b[-1] for b in blood])

# Static tissue outside every lumen
nt = 5000
xt = rng.uniform(-13e-3, 13e-3, nt)
zt = rng.uniform(12e-3, 28e-3, nt)
outside = np.ones(nt, bool)
for z0, R, tilt_deg, _ in vessels:
    outside &= np.abs(distance_from_axis(xt, zt, z0, np.deg2rad(tilt_deg))) > R
xt, zt = xt[outside], zt[outside]
rc_tissue = rng.standard_normal(xt.size)
rc = np.r_[rc_tissue, rc_blood]

# --- One simulation per pulse, moving the blood in between ---
frames = []
for k in range(n_frames):
    x, z = [xt], [zt]
    for z0, tilt, s, r, v, _ in blood:
        sk = (s + v*k/param.PRF + L/2) % L - L/2  # recycle at the ends
        x.append(sk*np.cos(tilt) - r*np.sin(tilt))
        z.append(z0 + sk*np.sin(tilt) + r*np.cos(tilt))
    RF, _ = pymust.simus(np.concatenate(x), np.concatenate(z), rc, delays, param)
    frames.append(RF)
    print(f'frame {k+1}/{n_frames}', end='\r')

# The number of samples can differ slightly between frames: zero-pad
nmax = max(f.shape[0] for f in frames)
RF = np.stack([np.pad(f, ((0, nmax-f.shape[0]), (0, 0))) for f in frames], axis=2)

# --- Demodulate and beamform ---
IQ = np.stack([pymust.rf2iq(RF[:, :, k], param) for k in range(n_frames)], axis=2)
X, Z = np.meshgrid(np.linspace(-10e-3, 10e-3, 389), np.linspace(13e-3, 27e-3, 498))

# Beamform in depth strips: one matrix for the whole grid needs too much memory
IQb = np.empty(X.shape + (n_frames,), np.complex64)
S = IQ.reshape(-1, n_frames, order='F')
for i in range(0, X.shape[0], 50):
    Xs, Zs = X[i:i+50], Z[i:i+50]
    M = pymust.dasmtx(1j*np.array(IQ.shape[:2]), Xs, Zs, delays, param, 1.5)
    IQb[i:i+50] = (M @ S).reshape(Xs.shape + (n_frames,), order='F')

# --- B-mode of the first frame ---
B = np.abs(IQb[:, :, 0])
plt.figure(figsize=(7, 5))
plt.imshow(20*np.log10(B/B.max() + 1e-12), cmap='gray', vmin=-45, vmax=0,
           extent=[-10, 10, 27, 13])
plt.colorbar(label='dB')
plt.title('B-mode, frame 0'); plt.xlabel('x (mm)'); plt.ylabel('z (mm)')
plt.tight_layout()
plt.savefig('bmode_multi_vessel.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Save the sequence; slow time is the last axis ---
np.savez('flow_frames_200frames.npz',
         iq=IQ.astype(np.complex64),      # channel data (samples, elements, frames)
         iq_bf=IQb.astype(np.complex64),  # beamformed (z, x, frames)
         x=X, z=Z, delays=delays,
         fs=param.fs, fc=param.fc, c=param.c, PRF=param.PRF, pitch=param.pitch)
print('\nchannel IQ:', IQ.shape, ' beamformed IQ:', IQb.shape)
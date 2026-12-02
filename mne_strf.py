"""
EXERCISE 3.1 - Task 2: Spectro-temporal receptive field (STRF) estimation
DSCI 101 Final Exam

Source replicated:
  https://mne.tools/stable/auto_tutorials/machine-learning/30_strf.html

A person listened to continuous speech while their EEG was recorded.
We ask: which sound frequencies, at which time delays, drive the EEG?
The answer is a 2-D map: frequency on one axis, delay on the other.

This IS machine learning, and supervised: the input is the sound
spectrogram, the target is the EEG, and the model is a ridge regression
fitted over many time delays at once (TimeDelayingRidge).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.preprocessing import scale
from sklearn.model_selection import KFold

import mne
from mne.decoding import ReceptiveField, TimeDelayingRidge

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load the speech spectrogram and the EEG recorded alongside it
# ---------------------------------------------------------------
path_audio = mne.datasets.mtrf.data_path()
data = loadmat(str(path_audio / "speech_data.mat"))

audio = data["spectrogram"].T        # (n_frequencies, n_times)
print("Keys in the .mat file:", [k for k in data if not k.startswith("__")])
eeg_key = next((k for k in ("response", "EEG", "resp", "eeg") if k in data), None)
if eeg_key is None:
    raise SystemExit("Could not find the EEG variable. Keys above.")
print("Using EEG key:", eeg_key)
response = data[eeg_key].T           # (n_channels, n_times)
sfreq = float(data["Fs"][0, 0])      # sampling frequency in Hz

n_decim = 2                          # downsample by 2 to speed things up
audio = mne.filter.resample(audio, down=n_decim, npad="auto")
response = mne.filter.resample(response, down=n_decim, npad="auto")
sfreq /= n_decim

n_freqs = audio.shape[0]
freqs = np.linspace(100, 8000, n_freqs)

print(f"Audio spectrogram : {audio.shape[0]} bands x {audio.shape[1]} time points")
print(f"EEG response      : {response.shape[0]} channels x {response.shape[1]} time points")
print(f"Sampling frequency: {sfreq:.1f} Hz after downsampling")

# ---------------------------------------------------------------
# 2. Show the stimulus
# ---------------------------------------------------------------
times = np.arange(audio.shape[1]) / sfreq
fig, ax = plt.subplots(figsize=(10, 4))
ax.imshow(audio, origin="lower", aspect="auto", cmap="viridis",
          extent=[times.min(), times.max(), freqs.min(), freqs.max()])
ax.set(title="Speech spectrogram (the stimulus)",
       xlabel="time (s)", ylabel="frequency (Hz)")
fig.tight_layout()
fig.savefig(f"{OUT}/09_speech_spectrogram.png", dpi=130)
print("Saved 09_speech_spectrogram.png")

# ---------------------------------------------------------------
# 3. Scale both sides, and shape them as (n_times, n_features)
# ---------------------------------------------------------------
X = scale(audio.T)
y = scale(response[0])[:, np.newaxis]

# ---------------------------------------------------------------
# 4. Fit the receptive field.
#    tmin/tmax are DELAYS, not absolute times.
# ---------------------------------------------------------------
tmin, tmax = -0.2, 0.4

estimator = TimeDelayingRidge(
    tmin, tmax, sfreq,
    reg_type="laplacian",   # smooths the fitted map
    alpha=1e4,              # regularisation strength: bigger = smoother
)

rf = ReceptiveField(
    tmin, tmax, sfreq,
    feature_names=[f"{f:.0f} Hz" for f in freqs],
    estimator=estimator,
    scoring="corrcoef",
)

# ---------------------------------------------------------------
# 5. Cross-validate
# ---------------------------------------------------------------
n_splits = 3
cv = KFold(n_splits=n_splits)

scores = np.zeros(n_splits)
coef_list = []

for ii, (train, test) in enumerate(cv.split(X)):
    print(f"\nFold {ii + 1} of {n_splits} ...")
    rf.fit(X[train], y[train])
    scores[ii] = float(np.asarray(rf.score(X[test], y[test])).ravel()[0])
    coef_list.append(rf.coef_[0])
    print(f"  prediction score (correlation): {scores[ii]:.4f}")

mean_coefs = np.mean(coef_list, axis=0)
mean_score = scores.mean()

print("\n" + "=" * 46)
print(f"Mean prediction score across {n_splits} folds: {mean_score:.4f}")
print(f"Per-fold scores: {np.round(scores, 4)}")
print("=" * 46)

# ---------------------------------------------------------------
# 6. Plot the receptive field
# ---------------------------------------------------------------
delays_sec = rf.delays_ / sfreq

fig, ax = plt.subplots(figsize=(8, 5))
limit = np.abs(mean_coefs).max()
im = ax.pcolormesh(delays_sec, freqs, mean_coefs,
                   cmap="RdBu_r", vmin=-limit, vmax=limit, shading="gouraud")
ax.axvline(0, color="k", ls="--", lw=1)
ax.set(title=f"Spectro-temporal receptive field  (score = {mean_score:.3f})",
       xlabel="delay (s)  -  negative means the sound came first",
       ylabel="frequency (Hz)")
fig.colorbar(im, ax=ax, label="model weight")
fig.tight_layout()
fig.savefig(f"{OUT}/10_strf.png", dpi=130)
print("\nSaved 10_strf.png")

# ---------------------------------------------------------------
# 7. TRUST BUT VERIFY - does a stronger penalty give a smoother map?
# ---------------------------------------------------------------
print("\n--- verification: effect of the regularisation strength ---")
train, test = next(iter(cv.split(X)))
for alpha in [1e2, 1e4, 1e6]:
    est = TimeDelayingRidge(tmin, tmax, sfreq, reg_type="laplacian", alpha=alpha)
    rf_test = ReceptiveField(tmin, tmax, sfreq, estimator=est, scoring="corrcoef")
    rf_test.fit(X[train], y[train])
    s = float(np.asarray(rf_test.score(X[test], y[test])).ravel()[0])
    roughness = np.abs(np.diff(rf_test.coef_[0], axis=1)).mean()
    print(f"  alpha = {alpha:>7.0e} -> score {s:+.4f}, roughness {roughness:.5f}")
print("  A larger alpha gives a smoother map. Too large and the score drops.")

plt.close("all")
print("\nDone. Figures are in the 'figures' folder.")

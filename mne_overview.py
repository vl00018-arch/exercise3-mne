"""
EXERCISE 3.1 - Task 1: Overview of MEG/EEG analysis with MNE-Python
DSCI 101 Final Exam

Source replicated:
  https://mne.tools/stable/auto_tutorials/intro/10_overview.html
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # save figures to files instead of opening windows
import matplotlib.pyplot as plt
import mne

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load the raw recording
#    Simultaneous MEG + EEG from one subject who heard sounds
#    and saw checkerboards.
# ---------------------------------------------------------------
sample_data_folder = mne.datasets.sample.data_path(download=False)
raw_file = sample_data_folder / "MEG" / "sample" / "sample_audvis_filt-0-40_raw.fif"
if not raw_file.exists():
    sample_data_folder = mne.datasets.sample.data_path(
        download=True,
        force_update=True,
    )
    raw_file = sample_data_folder / "MEG" / "sample" / "sample_audvis_filt-0-40_raw.fif"

raw = mne.io.read_raw_fif(raw_file, preload=True)

print(raw)
print()
print(f"Sampling frequency : {raw.info['sfreq']} Hz")
print(f"Number of channels : {len(raw.ch_names)}")
print(f"Recording length   : {raw.times[-1]:.1f} s")
print(f"Bad channels marked: {raw.info['bads']}")

# ---------------------------------------------------------------
# 2. Look at the data before touching it
# ---------------------------------------------------------------
fig = raw.compute_psd(fmax=50).plot(picks="data", exclude="bads", show=False)
fig.savefig(f"{OUT}/01_psd_before.png", dpi=130)
print("\nSaved 01_psd_before.png  (power spectral density)")

# ---------------------------------------------------------------
# 3. Remove heartbeat and eye-blink artifacts with ICA
#    ICA splits the recording into independent components. Some of
#    them are the heart and the eyes, not the brain, so we drop those
#    and rebuild the signal without them.
# ---------------------------------------------------------------
ica = mne.preprocessing.ICA(
    n_components=20,      # how many independent sources to look for
    rng=97,               # fixed seed so the result is reproducible
    max_iter=800,         # iterations of the fitting algorithm
)
ica.fit(raw)

# Components 1 and 2 are the eye-blink and heartbeat components here.
ica.exclude = [1, 2]

figs = ica.plot_properties(raw, picks=ica.exclude, show=False)
for i, f in enumerate(figs):
    f.savefig(f"{OUT}/02_ica_component_{ica.exclude[i]}.png", dpi=130)
print("Saved 02_ica_component_*.png  (the artifact components)")

raw_clean = raw.copy()
ica.apply(raw_clean)
print("ICA applied: artifact components removed.")

# ---------------------------------------------------------------
# 4. Find the events - when did each stimulus happen?
#    Events live on a trigger channel called STI 014.
# ---------------------------------------------------------------
events = mne.find_events(raw_clean, stim_channel="STI 014")

event_dict = {
    "auditory/left": 1,
    "auditory/right": 2,
    "visual/left": 3,
    "visual/right": 4,
    "smiley": 5,
    "buttonpress": 32,
}

print(f"\nFound {len(events)} events")
for name, code in event_dict.items():
    print(f"  {name:<16} code {code:>2}:  {np.sum(events[:, 2] == code)} times")

fig = mne.viz.plot_events(
    events,
    event_id=event_dict,
    sfreq=raw_clean.info["sfreq"],
    first_samp=raw_clean.first_samp,
    show=False,
)
fig.savefig(f"{OUT}/03_events.png", dpi=130)
print("Saved 03_events.png")

# ---------------------------------------------------------------
# 5. Cut the continuous recording into epochs around each event
# ---------------------------------------------------------------
reject_criteria = dict(
    mag=4000e-15,     # 4000 fT   - drop epochs with a magnetometer spike
    grad=4000e-13,    # 4000 fT/cm
    eeg=150e-6,       # 150 uV
    eog=250e-6,       # 250 uV    - usually an eye movement
)

epochs = mne.Epochs(
    raw_clean,
    events,
    event_id=event_dict,
    tmin=-0.2,            # start 200 ms BEFORE the stimulus (the baseline)
    tmax=0.5,             # end 500 ms after it
    reject=reject_criteria,
    preload=True,
)

conds = ["auditory/left", "auditory/right", "visual/left", "visual/right"]
epochs.equalize_event_counts(conds)   # same number of trials per condition

aud_epochs = epochs["auditory"]
vis_epochs = epochs["visual"]

print(f"\nEpochs kept: {len(epochs)}")
print(f"  auditory: {len(aud_epochs)}   visual: {len(vis_epochs)}")

figs = aud_epochs.plot_image(picks=["MEG 1332", "EEG 021"], show=False)
for i, f in enumerate(np.atleast_1d(figs)):
    f.savefig(f"{OUT}/04_epochs_image_{i}.png", dpi=130)
print("Saved 04_epochs_image_*.png")

# ---------------------------------------------------------------
# 6. Time-frequency: how does power change over time, per frequency?
# ---------------------------------------------------------------
frequencies = np.arange(7, 30, 3)
power = aud_epochs.compute_tfr(
    "morlet",            # Morlet wavelets
    freqs=frequencies,
    n_cycles=2,          # wavelet width: more cycles = sharper in frequency
    return_itc=False,
    decim=3,             # keep every 3rd sample, to save memory
    average=True,
)
figs = power.plot(["MEG 1332"], show=False)
for i, f in enumerate(np.atleast_1d(figs)):
    f.savefig(f"{OUT}/05_timefreq_{i}.png", dpi=130)
print("Saved 05_timefreq_*.png")

# ---------------------------------------------------------------
# 7. Evoked responses: average all trials of one condition together.
#    Averaging cancels random noise and leaves the brain response.
# ---------------------------------------------------------------
aud_evoked = aud_epochs.average()
vis_evoked = vis_epochs.average()

figs = mne.viz.plot_compare_evokeds(
    dict(auditory=aud_evoked, visual=vis_evoked),
    legend="upper left",
    show_sensors="upper right",
    show=False,
)
for i, f in enumerate(np.atleast_1d(figs)):
    f.savefig(f"{OUT}/06_compare_evoked_{i}.png", dpi=130)

figs = aud_evoked.plot_joint(picks="eeg", show=False)
for i, f in enumerate(np.atleast_1d(figs)):
    f.savefig(f"{OUT}/07_evoked_joint_{i}.png", dpi=130)

fig = aud_evoked.plot_topomap(
    times=[0.0, 0.08, 0.1, 0.12, 0.2], ch_type="eeg", show=False
)
fig.savefig(f"{OUT}/08_topomap.png", dpi=130)
print("Saved 06/07/08 evoked figures")

# ---------------------------------------------------------------
# 8. Source estimation: where inside the head did the signal come from?
# ---------------------------------------------------------------
inv_file = sample_data_folder / "MEG" / "sample" / "sample_audvis-meg-oct-6-meg-inv.fif"
inv_operator = mne.minimum_norm.read_inverse_operator(str(inv_file))

snr = 3.0
lambda2 = 1.0 / snr**2        # regularisation: how much to trust the data

stc = mne.minimum_norm.apply_inverse(
    vis_evoked, inv_operator, lambda2=lambda2, method="MNE"
)
print(f"\nSource estimate: {stc.data.shape[0]} sources x {stc.data.shape[1]} time points")
print(f"Peak activity at t = {stc.times[np.argmax(stc.data.mean(axis=0))]:.3f} s")

# ---------------------------------------------------------------
# 9. TRUST BUT VERIFY
# ---------------------------------------------------------------
print("\n--- verification ---")
print(f"Events found by MNE        : {len(events)}")
print(f"Counted by hand from array : {events.shape[0]}")
print(f"Epochs kept after rejection: {len(epochs)}")
print(f"Baseline mean (should be ~0): {aud_evoked.data[:, :40].mean():.3e}")

plt.close("all")
print("\nDone. All figures are in the 'figures' folder.")
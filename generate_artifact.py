import numpy as np
import re
from pathlib import Path
from tqdm import tqdm
from utils import IEEGArtifactGenerator
from scipy.signal import resample

# --- 1. Setup Paths ---
windowed_path = Path("data/swec_shortterm/downsampled_256Hz_windowed/")
artifact_path = Path("data/swec_shortterm/downsampled_artifact_256Hz_windowed/")

# --- 2. Initialize Generator ---
generator = IEEGArtifactGenerator()

FS             = 256
WINDOW_SAMPLES = 2 * FS

def sort_key(p):
    return tuple(int(x) for x in re.findall(r"\d+", str(p)))

# set the seed for reproducibility
np.random.seed(42)

for patient_dir in sorted(windowed_path.glob("ID*"), key=sort_key):
    windows      = np.load(patient_dir / "windows.npy")       # (N, T, C)
    labels       = np.load(patient_dir / "labels.npy")        # (N,)
    file_indices = np.load(patient_dir / "file_indices.npy")  # (N,)

    artifact_windows = windows.copy()

    ictal_idxs = np.where(labels == 1)[0]

    for idx in tqdm(ictal_idxs, desc=f"Augmenting {patient_dir.name}"):
        window = windows[idx]   # (T, C)
        clip   = window.T       # (C, T)

        artifact_clip = generator.generate_artifact_clip(
            clean_clip=clip,
            stim_channels=[0],
            stim_rates=65,
            stim_current_low=[73.0],
            stim_current_high=[73.0],
            f_pulse_low=[2500],
            f_pulse_high=[2500],
            stim_start=0,
            stim_end=1,
            strip_distance_mean=1e-1,
            normal_strip_distance_mean=1e-3,
            delta_t_channels=2e-4,
            return_pulse_ch=False
        )

        artifact_clip = resample(artifact_clip, WINDOW_SAMPLES, axis=-1)
        artifact_windows[idx] = artifact_clip.T   # (T, C)

    out_dir = artifact_path / patient_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "windows.npy",      artifact_windows.astype(windows.dtype))
    np.save(out_dir / "labels.npy",       labels)
    np.save(out_dir / "file_indices.npy", file_indices)

    print(f"  Saved {patient_dir.name}: {artifact_windows.shape}, ictal={len(ictal_idxs)}")

print(f"\nDone! Saved to {artifact_path}")
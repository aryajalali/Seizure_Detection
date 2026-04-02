import numpy as np
import re
from pathlib import Path
from tqdm import tqdm
from utils import IEEGArtifactRemover

# --- 1. Setup Paths ---
artifact_path = Path("data/swec_shortterm/downsampled_artifact_256Hz_windowed/")
cleaned_path  = Path("data/swec_shortterm/downsampled_cleaned_256Hz_windowed/")

# --- 2. Initialize Remover ---
remover = IEEGArtifactRemover()

FS             = 256
WINDOW_SAMPLES = 2 * FS

def sort_key(p):
    return tuple(int(x) for x in re.findall(r"\d+", str(p)))

for patient_dir in sorted(artifact_path.glob("ID*"), key=sort_key):
    windows      = np.load(patient_dir / "windows.npy")       # (N, T, C)
    labels       = np.load(patient_dir / "labels.npy")        # (N,)
    file_indices = np.load(patient_dir / "file_indices.npy")  # (N,)

    cleaned_windows = windows.copy()

    ictal_idxs = np.where(labels == 1)[0]

    for idx in tqdm(ictal_idxs, desc=f"Cleaning {patient_dir.name}"):
        window       = windows[idx]                        # (T, C)
        clip         = window.T                            # (C, T)
        cleaned_clip = remover.remove_artifact(clip)       # (C, T)
        cleaned_windows[idx] = cleaned_clip.T              # (T, C)

    out_dir = cleaned_path / patient_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "windows.npy",      cleaned_windows.astype(np.float32))
    np.save(out_dir / "labels.npy",       labels)
    np.save(out_dir / "file_indices.npy", file_indices)

    print(f"  Saved {patient_dir.name}: {cleaned_windows.shape}, ictal={len(ictal_idxs)}")

print(f"\nDone! Saved to {cleaned_path}")
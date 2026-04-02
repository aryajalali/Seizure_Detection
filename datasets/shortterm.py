from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class ShortTermDataset(Dataset):

    CHANNELS         = 128          # Maximum number of channels
    PRE_ICTAL_SECS   = 3 * 60       # 3 minutes
    POST_ICTAL_SECS  = 3 * 60       # 3 minutes

    def __init__(self, patient_id: int | str, cfg: dict, is_train: bool = True) -> None:

        # self.SAMPLING_RATE = cfg.data.sampling_rate
        self.SAMPLING_RATE = cfg.dataset.sampling_rate

        self.stride = int(cfg.data.stride * self.SAMPLING_RATE)
        self.window_size = int(cfg.data.window_size * self.SAMPLING_RATE)

        self.patient_id  = patient_id

        # Always train on clean data
        self.data_root = Path(
                "data/swec_shortterm/downsampled_256Hz_windowed/"
                if is_train
                else cfg.dataset.data_root
            )

        self.patient_dir = self.data_root / f"ID{int(patient_id):02d}"

        self.windows: List[np.ndarray] = []
        self.labels:  List[int]        = []
        self.file_indices: List[int]    = []  # To track which file each window came from (for event-based metrics)

        self._load_and_window()

    @property
    def _pre_ictal_samples(self) -> int:
        return self.PRE_ICTAL_SECS * self.SAMPLING_RATE

    @property
    def _post_ictal_samples(self) -> int:
        return self.POST_ICTAL_SECS * self.SAMPLING_RATE


    def _load_and_window(self) -> None:
        """Load all .npy files, build label masks, and populate self.windows/labels."""

        self.windows = np.load(self.patient_dir / "windows.npy", allow_pickle=True)

        self.windows = self.windows.transpose(0, 2, 1)
        C = self.windows.shape[1]
        if C > self.CHANNELS:
            raise ValueError(
                f"Patient {self.patient_id}: data has {C} channels, "
                f"but CHANNELS={self.CHANNELS}. Increase CHANNELS or pre-process the data."
            )
        self.windows = np.pad(self.windows, ((0,0), (0, self.CHANNELS - C), (0,0)), mode="constant")

        self.labels = np.load(self.patient_dir / "labels.npy", allow_pickle=True).tolist()
        self.file_indices = np.load(self.patient_dir / "file_indices.npy", allow_pickle=True).tolist()

        print(f"Loaded {len(self.windows)} windows for Patient {int(self.patient_id):02d} | ")


    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        return self.windows[idx], self.labels[idx]

    def class_counts(self) -> dict:
        """Return {0: n_non_ictal, 1: n_ictal} — useful for class weighting."""
        labels = np.array(self.labels)
        return {0: int((labels == 0).sum()), 1: int((labels == 1).sum())}

    def __repr__(self) -> str:
        counts = self.class_counts()
        return (
            f"ShortTermDataset("
            f"patient_id={self.patient_id}, "
            f"windows={len(self)}, "
            f"non_ictal={counts[0]}, "
            f"ictal={counts[1]}, "
            f"window_size={self.window_size}, "
            f"stride={self.stride})"
        )

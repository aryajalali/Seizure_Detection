from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class MayoDataset(Dataset):

    def __init__(self, patient_id: int | str, cfg: dict, is_train: bool = True) -> None:
        self.SAMPLING_RATE = cfg.dataset.sampling_rate
        self.stride = int(cfg.data.stride * self.SAMPLING_RATE)
        self.window_size = int(cfg.data.window_size * self.SAMPLING_RATE)

        self.patient_id = patient_id
        self.data_root = Path(cfg.dataset.data_root)

        self.windows: np.ndarray | List[np.ndarray] = []
        self.labels: List[int] = []

        self._load_and_window()

    def _load_and_window(self) -> None:
        data_path = self.data_root / f"{self.patient_id}_data.npy"
        label_path = self.data_root / f"{self.patient_id}_label.npy"

        self.windows = np.load(data_path, allow_pickle=True).astype(np.float32)
        self.labels = np.load(label_path, allow_pickle=True).squeeze().astype(np.int8)

        self.windows = self.windows.reshape(1, -1, 7500) # 3 seconds of 2500 Hz (it has 1 channel)
        self.labels = self.labels.reshape(-1, 7500)

        self.labels = np.any(self.labels == 1, axis=1)  # (num_windows,)

    def __len__(self) -> int:
        return self.windows.shape[1]

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
        return self.windows[:1, idx, :], int(self.labels[idx])

    def class_counts(self) -> dict:
        labels = np.array(self.labels)
        return {0: int((labels == 0).sum()), 1: int((labels == 1).sum())}

    def __repr__(self) -> str:
        counts = self.class_counts()
        return (
            f"MayoDataset("
            f"patient_id={self.patient_id}, "
            f"windows={len(self)}, "
            f"non_ictal={counts[0]}, "
            f"ictal={counts[1]}, "
            f"window_size={self.window_size}, "
            f"stride={self.stride})"
        )

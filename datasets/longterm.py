from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from torch.utils.data import Dataset


class LongTermDataset(Dataset):

	CHANNELS = 128

	def __init__(self, patient_id: int | str, cfg: dict, is_train: bool = True) -> None:
		self.SAMPLING_RATE = cfg.dataset.sampling_rate
		self.stride = int(cfg.data.stride * self.SAMPLING_RATE)
		self.window_size = int(cfg.data.window_size * self.SAMPLING_RATE)

		self.patient_id = patient_id
		self.is_train = is_train
		self.data_root = Path(cfg.dataset.data_root)
		self.patient_dir = self.data_root / f"ID{int(patient_id):02d}"

		self.windows: np.ndarray | List[np.ndarray] = []
		self.labels: List[int] = []

		self._load_and_window()

	def _load_and_window(self) -> None:
		x_file = "x_train.npy" if self.is_train else "x_total.npy"
		y_file = "y_train.npy" if self.is_train else "y_total.npy"

		self.windows = np.load(self.patient_dir / x_file, allow_pickle=True).astype(np.float32)
		self.labels = np.load(self.patient_dir / y_file, allow_pickle=True).squeeze().astype(np.int8)

		# Expected shape is (num_windows, channels, timesteps). Pad channels for batching.
		if self.windows.ndim != 3:
			raise ValueError(
				f"Unexpected SWEC shape for {self.patient_dir / x_file}: {self.windows.shape}. "
				"Expected 3D array (num_windows, channels, timesteps)."
			)

		c = self.windows.shape[1]
		if c < self.CHANNELS:
			self.windows = np.pad(self.windows, ((0, 0), (0, self.CHANNELS - c), (0, 0)), mode="constant")
		elif c > self.CHANNELS:
			raise ValueError(
				f"Sample has {c} channels, which exceeds CHANNELS={self.CHANNELS}."
			)
		print(f"Loaded {len(self.windows)} windows for patient {self.patient_id} with shape {self.windows.shape}.")

	def __len__(self) -> int:
		return len(self.windows)

	def __getitem__(self, idx: int) -> Tuple[np.ndarray, int]:
		return self.windows[idx], int(self.labels[idx])

	def class_counts(self) -> dict:
		labels = np.array(self.labels)
		return {0: int((labels == 0).sum()), 1: int((labels == 1).sum())}

	def __repr__(self) -> str:
		counts = self.class_counts()
		split = "train" if self.is_train else "total"
		return (
			f"LongTermDataset("
			f"patient_id={self.patient_id}, "
			f"split={split}, "
			f"windows={len(self)}, "
			f"non_ictal={counts[0]}, "
			f"ictal={counts[1]}, "
			f"window_size={self.window_size}, "
			f"stride={self.stride})"
		)

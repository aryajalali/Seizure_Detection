from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class ConfusionCounts:
	tp: int
	tn: int
	fp: int
	fn: int


class Metrics:
	"""Compute binary classification metrics for IEEG seizure research.

	Expected labels are binary (0/1), where 1 is the positive class
	(e.g., seizure event) and 0 is the negative class.
	"""

	def __init__(self, positive_label: int = 1, zero_division: float = 0.0) -> None:
		self.positive_label = positive_label
		self.zero_division = zero_division


	def compute_event_sensitivity(self, pred, true, metadata, lookback=4, stride_secs=1.0): # I will always look back 4 seconds
		"""
		Computes metrics by grouping windows into their original files.
		
		Args:
			pred: Array of model predictions (0 or 1).
			true: Array of ground truth labels (0 or 1).
			metadata: List/Array of file indices (e.g., [0, 0, 0, 1, 1, 1...]).
			lookback: Number of windows to look before ictal start for detection.
			stride_secs: The time in seconds between the start of each window.
		"""
		unique_files = np.unique(metadata)
		all_file_sensitivities = []
		all_latencies = []

		# turn everything into numpy arrays for easier indexing
		pred = np.asarray(pred)
		true = np.asarray(true)
		metadata = np.asarray(metadata)

		for file_id in unique_files:
			# 1. Mask the data for this specific file
			file_mask = (metadata == file_id)
			f_pred = pred[file_mask]
			f_true = true[file_mask]

			# 2. Identify seizure boundaries in this file
			diff = np.diff(np.concatenate(([0], f_true, [0])))
			starts = np.where(diff == 1)[0]
			ends = np.where(diff == -1)[0]
			
			# Track detections within this specific file
			file_events_caught = 0
			
			for start, end in zip(starts, ends):
				# Check if there's any '1' within the ictal period
				if np.any(f_pred[start:end] == 1):
					file_events_caught += 1
					
					# Check for latency including the lookback period
					search_start = max(0, start - lookback)
					lookback_preds = f_pred[search_start:end]
					
					# Find the index of the first '1' relative to search_start
					first_detection_rel = np.where(lookback_preds == 1)[0][0]
					
					# Convert relative index back to global file index
					first_detection_idx = search_start + first_detection_rel
					
					# Latency = (Time of first detection) - (Time of actual seizure start)
					# If first_detection_idx < start, latency is negative (early detection)
					latency = (first_detection_idx - start) * stride_secs
					all_latencies.append(latency)

			# Calculate sensitivity for this specific file/seizure
			if len(starts) > 0:
				all_file_sensitivities.append(file_events_caught / len(starts))

		# 3. Final Aggregation
		event_sens = np.mean(all_file_sensitivities) if all_file_sensitivities else 0.0
		avg_latency = np.mean(all_latencies) if all_latencies else -1.0

		return event_sens, avg_latency

	def evaluate(self, y_true: Sequence[int], y_pred: Sequence[int], metadata: Sequence[int] = None) -> Dict[str, float]:
		"""Return confusion counts and requested metrics as a dictionary."""
		counts = self.confusion_counts(y_true, y_pred)

		# meta data is a list of file indices corresponding to each prediction, used for event sensitivity calculation

		precision = self._safe_divide(counts.tp, counts.tp + counts.fp)
		recall = self._safe_divide(counts.tp, counts.tp + counts.fn)
		specificity = self._safe_divide(counts.tn, counts.tn + counts.fp)
		accuracy = self._safe_divide(
			counts.tp + counts.tn,
			counts.tp + counts.tn + counts.fp + counts.fn,
		)
		f1_score = self._safe_divide(2.0 * precision * recall, precision + recall)
		
		event_sens, avg_latency = None, None

		if metadata is not None:
			event_sens, avg_latency = self.compute_event_sensitivity(y_pred, y_true, metadata)
			print(f"Event Sensitivity: {event_sens:.4f} | Average Latency: {avg_latency:.2f} seconds")


		# print precision, recall, specificity, f1_score, accuracy
		# print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | Specificity: {specificity:.4f} | F1 Score: {f1_score:.4f} | Accuracy: {accuracy:.4f}")

		return {
			# "tp": float(counts.tp),
			# "tn": float(counts.tn),
			# "fp": float(counts.fp),
			# "fn": float(counts.fn),
			"precision": precision,
			"recall": recall,
			"specificity": specificity,
			"f1_score": f1_score,
			"accuracy": accuracy,
			"event_sensitivity": event_sens,
			"avg_latency": avg_latency,
		}

	def confusion_counts(self, y_true: Sequence[int], y_pred: Sequence[int]) -> ConfusionCounts:
		"""Compute TP, TN, FP, FN for binary labels."""
		y_true_arr = np.asarray(list(y_true))
		y_pred_arr = np.asarray(list(y_pred))

		if y_true_arr.shape != y_pred_arr.shape:
			raise ValueError("y_true and y_pred must have the same shape.")

		y_true_pos = y_true_arr == self.positive_label
		y_pred_pos = y_pred_arr == self.positive_label

		tp = int(np.sum(y_true_pos & y_pred_pos))
		tn = int(np.sum(~y_true_pos & ~y_pred_pos))
		fp = int(np.sum(~y_true_pos & y_pred_pos))
		fn = int(np.sum(y_true_pos & ~y_pred_pos))

		return ConfusionCounts(tp=tp, tn=tn, fp=fp, fn=fn)

	def evaluate_from_scores(
		self,
		y_true: Sequence[int],
		y_score: Iterable[float],
		threshold: float = 0.5,
	) -> Dict[str, float]:
		"""Convert probabilities/scores to binary predictions then evaluate."""
		y_score_arr = np.asarray(list(y_score), dtype=float)
		y_pred = (y_score_arr >= threshold).astype(int)
		return self.evaluate(y_true, y_pred)

	def _safe_divide(self, numerator: float, denominator: float) -> float:
		if denominator == 0:
			return float(self.zero_division)
		return float(numerator / denominator)
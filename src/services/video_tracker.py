from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from src.detection.schemas import Detection, BoundingBox

logger = logging.getLogger(__name__)


class TrackedPothole:
    """Represents a unique pothole tracked across multiple video frames."""

    def __init__(self, track_id: int, detection: Detection) -> None:
        self.track_id = track_id
        self.detection = detection
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.max_confidence = detection.confidence
        self.severities = [detection.severity]

    def update(self, detection: Detection) -> None:
        self.detection = detection
        self.hits += 1
        self.age += 1
        self.time_since_update = 0
        if detection.confidence > self.max_confidence:
            self.max_confidence = detection.confidence
        self.severities.append(detection.severity)

    @property
    def representative_severity(self) -> str:
        """Determine representative severity (highest severity observed)."""
        severity_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "UNKNOWN": 0}
        best = "LOW"
        best_rank = 0
        for s in self.severities:
            rank = severity_rank.get(s, 0)
            if rank > best_rank:
                best_rank = rank
                best = s
        return best


class PotholeTracker:
    """
    Tracks potholes across video frames using IoU (Intersection over Union) matching
    to prevent counting the same physical pothole multiple times.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks: list[TrackedPothole] = []
        self.all_tracks: list[TrackedPothole] = []
        self._next_id = 1

    def _calculate_iou(self, box1: BoundingBox, box2: BoundingBox) -> float:
        xA = max(box1.x1, box2.x1)
        yA = max(box1.y1, box2.y1)
        xB = min(box1.x2, box2.x2)
        yB = min(box1.y2, box2.y2)

        interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
        if interArea == 0.0:
            return 0.0

        box1Area = box1.area
        box2Area = box2.area
        unionArea = box1Area + box2Area - interArea
        if unionArea <= 0.0:
            return 0.0

        return interArea / unionArea

    def update(self, detections: list[Detection]) -> list[tuple[int, Detection]]:
        """
        Match current frame detections against active tracks using IoU.
        Returns list of (track_id, updated_detection).
        """
        for track in self.tracks:
            track.time_since_update += 1
            track.age += 1

        matched_pairs: list[tuple[int, int]] = []
        if len(self.tracks) > 0 and len(detections) > 0:
            iou_matrix = np.zeros((len(self.tracks), len(detections)), dtype=np.float32)
            for t_idx, track in enumerate(self.tracks):
                for d_idx, det in enumerate(detections):
                    iou_matrix[t_idx, d_idx] = self._calculate_iou(track.detection.bbox, det.bbox)

            while True:
                if iou_matrix.size == 0:
                    break
                max_iou = np.max(iou_matrix)
                if max_iou < self.iou_threshold:
                    break
                t_idx, d_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                matched_pairs.append((t_idx, d_idx))
                iou_matrix[t_idx, :] = -1
                iou_matrix[:, d_idx] = -1

        matched_track_indices = {t for t, _ in matched_pairs}
        matched_det_indices = {d for _, d in matched_pairs}

        results: list[tuple[int, Detection]] = []

        # Update matched tracks
        for t_idx, d_idx in matched_pairs:
            track = self.tracks[t_idx]
            det = detections[d_idx]
            track.update(det)
            results.append((track.track_id, track.detection))

        # Create new tracks for unmatched detections
        for d_idx in range(len(detections)):
            if d_idx not in matched_det_indices:
                det = detections[d_idx]
                new_track = TrackedPothole(self._next_id, det)
                self.tracks.append(new_track)
                self.all_tracks.append(new_track)
                results.append((new_track.track_id, det))
                self._next_id += 1

        # Prune stale tracks that haven't been seen for max_age frames
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return results

    @property
    def total_unique_potholes(self) -> int:
        return len(self.all_tracks)

    def get_unique_severity_counts(self) -> dict[str, int]:
        counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "UNKNOWN": 0}
        for track in self.all_tracks:
            sev = track.representative_severity
            counts[sev] = counts.get(sev, 0) + 1
        return counts

    def get_average_confidence(self) -> Optional[float]:
        if not self.all_tracks:
            return None
        return sum(t.max_confidence for t in self.all_tracks) / len(self.all_tracks)

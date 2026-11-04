from __future__ import annotations

from typing import List

from src.detection.schemas import Detection, DetectionResult


def build_detection_table(result: DetectionResult) -> List[dict]:
    """Produce row dicts for the results table in the UI."""
    rows = []
    img_area = result.image_width * result.image_height

    for i, det in enumerate(result.detections, start=1):
        area_pct = det.normalized_bbox.area * 100
        depth_str = f"{det.depth_cm:.1f} cm" if det.depth_cm is not None else "N/A"
        rows.append({
            "#": i,
            "Class": det.class_name,
            "Confidence": f"{det.confidence:.1%}",
            "X1": int(det.bbox.x1),
            "Y1": int(det.bbox.y1),
            "X2": int(det.bbox.x2),
            "Y2": int(det.bbox.y2),
            "Area %": f"{area_pct:.2f}%",
            "Severity": det.severity,
            "Est. Depth": depth_str,
        })
    return rows


def build_summary_metrics(result: DetectionResult) -> dict:
    sc = result.severity_counts()
    avg_conf = result.average_confidence()
    return {
        "total": result.count,
        "low": sc.get("LOW", 0),
        "medium": sc.get("MEDIUM", 0),
        "high": sc.get("HIGH", 0),
        "inference_ms": round(result.inference_time_ms, 1),
        "avg_confidence": f"{avg_conf:.1%}" if avg_conf is not None else "N/A",
        "device": result.device,
        "model": result.model_name,
    }

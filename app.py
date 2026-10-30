"""
AI-Driven Vision-Based Pothole Detection for Improved Road Safety
Main Streamlit application entry point.
"""
from __future__ import annotations

import io
import sys
import logging
from pathlib import Path

# Ensure project root is on sys.path when running via `streamlit run app.py`
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
import numpy as np
from PIL import Image

from config.model_config import get_config
from src.utils.logging_config import setup_logging
from src.services.detection_service import DetectionService
from src.services.video_service import VideoService, VideoProcessingResult
from src.services.metrics_service import build_detection_table, build_summary_metrics
from src.utils.image_utils import numpy_to_bytes
from src.processing.image_processor import ImageValidationError

setup_logging()
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pothole Detection AI",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Session-cached service (loaded once per browser session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading pothole detection model…")
def get_service() -> DetectionService:
    cfg = get_config()
    svc = DetectionService(config=cfg)
    svc.initialize_detector()
    return svc


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar(service: DetectionService) -> dict:
    """Render sidebar controls and return current inference settings."""
    cfg = get_config()

    with st.sidebar:
        st.title("🚧 Pothole Detector")
        st.caption("AI-Driven Road Safety Vision System")
        st.divider()

        # Model status
        st.subheader("Model Status")
        if service.is_ready:
            info = service.model_info
            st.success(f"Ready — {info['name']}")
            st.info(f"Device: `{info['device']}`  \nBackend: `{info['backend']}`")
        else:
            st.error("Model not loaded")
            if service.model_load_error:
                with st.expander("Error details"):
                    st.code(service.model_load_error)
            st.markdown(
                "**To fix:** Place your `best.pt` weights in the `models/` directory "
                "or run the training script first. See `models/README.md`."
            )

        st.divider()

        # Inference settings
        st.subheader("Inference Settings")
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(cfg.model.confidence_threshold),
            step=0.05,
            help="Minimum detection confidence. Increase to reduce false positives.",
        )
        iou_threshold = st.slider(
            "IoU threshold (NMS)",
            min_value=0.1,
            max_value=0.9,
            value=float(cfg.model.iou_threshold),
            step=0.05,
            help="Non-max suppression overlap threshold. Lower = fewer overlapping boxes.",
        )
        image_size = st.select_slider(
            "Inference image size",
            options=[320, 416, 512, 640, 768, 1024],
            value=cfg.model.image_size,
            help="Larger sizes improve accuracy but increase inference time.",
        )

        st.divider()
        st.caption(
            "⚠️ **Severity disclaimer:** Severity (Low / Medium / High) is estimated from "
            "apparent bounding-box area relative to the full image. It is **not** a certified "
            "road-safety measurement and does not reflect physical depth or volume."
        )

    return {
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "image_size": image_size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main page
# ─────────────────────────────────────────────────────────────────────────────
def render_upload_section() -> bytes | None:
    """File uploader; returns raw bytes or None."""
    uploaded = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=False,
        help="Supported formats: JPG, PNG, WEBP. Max 20 MB.",
    )
    if uploaded is not None:
        return uploaded.read()
    return None


def render_metrics(metrics: dict) -> None:
    """Render summary metric tiles."""
    cols = st.columns(6)
    tiles = [
        ("Total", metrics["total"], "🔍"),
        ("Low", metrics["low"], "🟢"),
        ("Medium", metrics["medium"], "🟠"),
        ("High", metrics["high"], "🔴"),
        ("Latency", f"{metrics['inference_ms']} ms", "⏱️"),
        ("Avg Conf", metrics["avg_confidence"], "📊"),
    ]
    for col, (label, value, icon) in zip(cols, tiles):
        col.metric(f"{icon} {label}", value)


def render_results_table(rows: list[dict]) -> None:
    if not rows:
        return
    import pandas as pd
    df = pd.DataFrame(rows)
    # Style severity column
    def color_severity(val):
        colors = {"LOW": "#c8f7c5", "MEDIUM": "#fde8c8", "HIGH": "#f9c6c9"}
        return f"background-color: {colors.get(val, '')}"
    styled = df.style.map(color_severity, subset=["Severity"])
    st.dataframe(styled, use_container_width=True, hide_index=True)


def render_image_section(original: np.ndarray, annotated: np.ndarray) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(original, use_container_width=True)
    with col2:
        st.subheader("Annotated Image")
        st.image(annotated, use_container_width=True)


def render_download_button(annotated: np.ndarray) -> None:
    img_bytes = numpy_to_bytes(annotated, fmt="PNG")
    st.download_button(
        label="⬇️ Download annotated image",
        data=img_bytes,
        file_name="pothole_detection_result.png",
        mime="image/png",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Camera mode (optional)
# ─────────────────────────────────────────────────────────────────────────────
def render_camera_mode(service: DetectionService, settings: dict) -> None:
    st.subheader("📷 Live Camera Mode")
    st.info(
        "Camera mode processes individual captured frames using the same YOLOv8 detector. "
        "It is not continuous video streaming — each snapshot is processed independently."
    )

    img_data = st.camera_input("Capture a frame from your webcam")
    if img_data is not None:
        raw = img_data.read()
        with st.spinner("Running inference on captured frame…"):
            try:
                result = service.process_image_bytes(
                    raw,
                    confidence_threshold=settings["conf_threshold"],
                    iou_threshold=settings["iou_threshold"],
                    image_size=settings["image_size"],
                )
                metrics = build_summary_metrics(result.detection_result)
                render_metrics(metrics)
                render_image_section(result.original_image, result.annotated_image)
                rows = build_detection_table(result.detection_result)
                if rows:
                    render_results_table(rows)
                render_download_button(result.annotated_image)
            except ImageValidationError as exc:
                st.error(f"Image error: {exc}")
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
                logger.error("Camera frame inference error", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Video mode
# ─────────────────────────────────────────────────────────────────────────────
def render_video_section(service: DetectionService, settings: dict) -> None:
    st.subheader("🎬 Video Pothole Detection")
    st.markdown(
        "Upload a road video (`.mp4`, `.avi`, `.mov`, `.mkv`) to detect potholes across frames. "
        "Adjust frame skipping to speed up processing for longer videos."
    )

    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "avi", "mov", "mkv"],
        accept_multiple_files=False,
        help="Supported formats: MP4, AVI, MOV, MKV.",
    )

    frame_skip = st.slider(
        "Frame sampling (Skip interval)",
        min_value=1,
        max_value=10,
        value=1,
        help="1 = process every frame. Higher values skip frames to process faster.",
    )

    if uploaded_video is not None:
        video_bytes = uploaded_video.read()
        st.video(video_bytes)

        if st.button("🚀 Process Video", type="primary", disabled=not service.is_ready):
            if not service.is_ready:
                st.warning("Model weights are not configured.")
                return

            video_service = VideoService(service)
            progress_bar = st.progress(0, text="Initializing video processing...")

            def progress_cb(current: int, total: int) -> None:
                pct = min(1.0, current / max(1, total))
                progress_bar.progress(pct, text=f"Processing frame {current}/{total}...")

            with st.spinner("Running video pothole detection..."):
                try:
                    result = video_service.process_video_bytes(
                        video_bytes=video_bytes,
                        confidence_threshold=settings["conf_threshold"],
                        iou_threshold=settings["iou_threshold"],
                        image_size=settings["image_size"],
                        frame_skip=frame_skip,
                        progress_callback=progress_cb,
                    )
                    progress_bar.progress(1.0, text="Video processing complete!")
                    st.session_state["last_video_result"] = result
                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")
                    logger.error("Video processing error", exc_info=True)
                    st.session_state.pop("last_video_result", None)

        if "last_video_result" in st.session_state:
            res: VideoProcessingResult = st.session_state["last_video_result"]
            st.divider()
            st.subheader("📊 Video Detection Results")

            cols = st.columns(6)
            cols[0].metric("Total Frames", res.total_frames)
            cols[1].metric("Processed", res.processed_frames)
            cols[2].metric("Potholes", res.total_potholes)
            cols[3].metric("Low", res.severity_counts.get("LOW", 0))
            cols[4].metric("Med/High", res.severity_counts.get("MEDIUM", 0) + res.severity_counts.get("HIGH", 0))
            cols[5].metric("Processing FPS", f"{res.processing_fps:.1f}")

            st.caption(
                f"Time elapsed: **{res.processing_time_sec}s** | "
                f"Avg Confidence: **{f'{res.average_confidence:.2f}' if res.average_confidence else 'N/A'}** | "
                f"Severity breakdown: LOW (`{res.severity_counts.get('LOW', 0)}`), "
                f"MEDIUM (`{res.severity_counts.get('MEDIUM', 0)}`), "
                f"HIGH (`{res.severity_counts.get('HIGH', 0)}`)"
            )

            st.subheader("Annotated Output Video")
            if Path(res.output_path).exists():
                with open(res.output_path, "rb") as f:
                    v_bytes = f.read()
                st.video(v_bytes)

                st.download_button(
                    label="⬇️ Download annotated video",
                    data=v_bytes,
                    file_name="pothole_detected_output.mp4",
                    mime="video/mp4",
                )

            if st.button("🗑️ Clear Video Results"):
                st.session_state.pop("last_video_result", None)
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Application entry
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    # Header
    st.title("🚧 AI-Driven Pothole Detection")
    st.markdown(
        "Upload a road image or video to detect potholes using **YOLOv8**. "
        "Each detection is annotated with its bounding box, confidence score, and severity level."
    )

    service = get_service()
    settings = render_sidebar(service)

    # Tabs: Image Upload | Camera | Video Upload
    tab_upload, tab_camera, tab_video = st.tabs(["📁 Image Upload", "📷 Camera", "🎬 Video Upload"])

    with tab_upload:
        # Detect button triggers inference; results stored in session state
        image_bytes = render_upload_section()

        if image_bytes is not None:
            # Preview uploaded image
            st.subheader("Uploaded Image Preview")
            st.image(image_bytes, width=320)

            detect_clicked = st.button("🔍 Detect Potholes", type="primary", disabled=not service.is_ready)

            if not service.is_ready:
                st.warning(
                    "Model weights are not configured. "
                    "Place `best.pt` in the `models/` directory and restart the app."
                )

            if detect_clicked and service.is_ready:
                with st.spinner("Running pothole detection…"):
                    try:
                        inference_result = service.process_image_bytes(
                            image_bytes,
                            confidence_threshold=settings["conf_threshold"],
                            iou_threshold=settings["iou_threshold"],
                            image_size=settings["image_size"],
                        )
                        st.session_state["last_result"] = inference_result
                        st.session_state["last_image_bytes"] = image_bytes
                    except ImageValidationError as exc:
                        st.error(f"Image error: {exc}")
                        st.session_state.pop("last_result", None)
                    except RuntimeError as exc:
                        st.error(f"Model error: {exc}")
                        st.session_state.pop("last_result", None)
                    except Exception as exc:
                        st.error(f"Unexpected error: {exc}")
                        logger.error("Detection failed", exc_info=True)
                        st.session_state.pop("last_result", None)

        # Render cached result if available
        if "last_result" in st.session_state:
            result = st.session_state["last_result"]
            metrics = build_summary_metrics(result.detection_result)

            st.divider()
            st.subheader("Detection Results")

            # Metrics row
            render_metrics(metrics)

            st.caption(
                f"Model: **{metrics['model']}** | Device: **{metrics['device']}** | "
                f"Image: {result.detection_result.image_width}×{result.detection_result.image_height}px"
            )

            # Side-by-side images
            render_image_section(result.original_image, result.annotated_image)

            # Results table
            rows = build_detection_table(result.detection_result)
            if rows:
                st.subheader("Detection Table")
                render_results_table(rows)
            else:
                st.info("No potholes detected above the confidence threshold.")

            # Download
            render_download_button(result.annotated_image)

            # Clear button
            if st.button("🗑️ Clear Results"):
                st.session_state.pop("last_result", None)
                st.session_state.pop("last_image_bytes", None)
                st.rerun()

    with tab_camera:
        if service.is_ready:
            render_camera_mode(service, settings)
        else:
            st.warning("Configure model weights to enable camera mode.")

    with tab_video:
        if service.is_ready:
            render_video_section(service, settings)
        else:
            st.warning("Configure model weights to enable video processing.")


if __name__ == "__main__":
    main()

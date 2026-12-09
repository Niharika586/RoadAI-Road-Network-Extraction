
import os
import io
import json
import tempfile

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import rasterio
import matplotlib.pyplot as plt

from PIL import Image
from rasterio.io import MemoryFile

from inference import (
    predict_roads,
    extract_road_graph,
    score_road_graph_edges,
    visualize_road_graph
)


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHECKPOINT_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_model_transfer_exp2.pt"
)

EDGE_SCORER_PATH = os.path.join(
    BASE_DIR,
    "research_artifacts_v1",
    "live_edge_scoring_v1",
    "reconstructed_entropy_edge_scorer_v1.joblib"
)

LIVE_EDGE_REVIEW_THRESHOLD = 0.50

st.set_page_config(
    page_title="RoadAI - Road Network Extraction",
    page_icon="🛰️",
    layout="wide"
)



# ============================================================
# ROADAI PROFESSIONAL VISUAL SYSTEM
# ============================================================

st.markdown("""
<style>
:root {
    --road-bg: #0b1120;
    --road-panel: #121d30;
    --road-panel-2: #17243a;
    --road-border: rgba(148, 163, 184, 0.18);
    --road-text: #e8eef8;
    --road-muted: #9aabc2;
    --road-accent: #38bdf8;
}
.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(14, 116, 144, .16), transparent 38%),
        linear-gradient(145deg, #0b1120 0%, #101a2b 55%, #0b1424 100%);
    color: var(--road-text);
}
[data-testid="stHeader"] {
    background: rgba(11, 17, 32, .85);
}
[data-testid="stSidebar"] {
    background: #0a1322;
    border-right: 1px solid var(--road-border);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #b9c8dc;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 9px;
    padding: 7px 10px;
}
h1, h2, h3 {
    color: #f2f7ff !important;
    letter-spacing: -0.025em;
}
p, li, label {
    color: #c2cee0;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17263d, #111d30);
    border: 1px solid var(--road-border);
    border-radius: 13px;
    padding: 15px 17px;
    min-height: 112px;
}
[data-testid="stMetricLabel"] {
    color: #a8bad1 !important;
}
[data-testid="stMetricValue"] {
    color: #f1f7ff !important;
}
div[data-testid="stTabs"] button {
    color: #b9c8dc;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #7dd3fc;
    border-bottom-color: #38bdf8;
}
.stButton > button, .stDownloadButton > button {
    border-radius: 9px;
    border: 1px solid rgba(56, 189, 248, .42);
    background: linear-gradient(110deg, #075985, #0369a1);
    color: white;
    font-weight: 600;
    min-height: 42px;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #7dd3fc;
    color: white;
}
[data-testid="stFileUploader"] {
    background: rgba(23, 36, 58, .72);
    border: 1px dashed rgba(56, 189, 248, .4);
    border-radius: 13px;
    padding: 12px;
}
[data-testid="stExpander"] {
    border: 1px solid var(--road-border);
    border-radius: 11px;
    background: rgba(18, 29, 48, .65);
}
[data-testid="stAlert"] {
    border-radius: 11px;
}
.road-hero {
    background:
      radial-gradient(circle at 85% 20%, rgba(14,165,233,.22), transparent 30%),
      linear-gradient(120deg, #14243b, #102b43 60%, #12334a);
    border: 1px solid rgba(125, 211, 252, .25);
    border-radius: 19px;
    padding: 30px 32px;
    margin: 8px 0 22px 0;
}
.road-eyebrow {
    color: #7dd3fc;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: .16em;
    text-transform: uppercase;
}
.road-hero h1 {
    font-size: clamp(27px, 4vw, 42px);
    line-height: 1.12;
    margin: 10px 0;
}
.road-hero p {
    color: #c1d4e8;
    max-width: 760px;
    font-size: 15px;
    line-height: 1.65;
}
.road-card {
    background: linear-gradient(150deg, rgba(23,36,58,.96), rgba(15,27,45,.96));
    border: 1px solid var(--road-border);
    border-radius: 14px;
    padding: 19px;
    min-height: 166px;
    margin-bottom: 12px;
}
.road-card h3 {
    font-size: 17px;
    margin: 8px 0;
}
.road-card p {
    color: #aebed2;
    font-size: 13px;
    line-height: 1.55;
}
.road-card-icon {
    font-size: 23px;
}
.road-section-label {
    color: #7dd3fc;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .14em;
    text-transform: uppercase;
    margin-bottom: 7px;
}
.road-status {
    display: inline-block;
    border: 1px solid rgba(56,189,248,.35);
    background: rgba(8,145,178,.13);
    color: #a5e8ff;
    border-radius: 20px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 700;
}
.road-footer {
    border-top: 1px solid var(--road-border);
    margin-top: 24px;
    padding-top: 14px;
    color: #8295ad;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def create_tiff_preview(file_bytes):
    """Create an RGB-style preview from a GeoTIFF."""

    with MemoryFile(file_bytes) as memfile:
        with memfile.open() as dataset:

            image = dataset.read(masked=True)
            band_count = dataset.count

            if band_count >= 5:
                selected = image[[4, 2, 1]]
            elif band_count >= 3:
                selected = image[[2, 1, 0]]
            else:
                selected = np.repeat(
                    image[0][np.newaxis, :, :],
                    3,
                    axis=0
                )

            selected = np.ma.filled(
                selected,
                np.nan
            ).astype(np.float32)

            rgb = np.zeros(
                (selected.shape[1], selected.shape[2], 3),
                dtype=np.uint8
            )

            for channel in range(3):
                band = selected[channel]
                valid = band[np.isfinite(band)]

                if valid.size == 0:
                    continue

                low, high = np.percentile(valid, [2, 98])

                if high <= low:
                    high = low + 1

                normalized = np.clip(
                    (band - low) / (high - low),
                    0,
                    1
                )

                normalized = np.nan_to_num(normalized)

                rgb[:, :, channel] = (
                    normalized * 255
                ).astype(np.uint8)

            metadata = {
                "width": dataset.width,
                "height": dataset.height,
                "bands": dataset.count,
                "crs": str(dataset.crs),
                "dtype": str(dataset.dtypes[0]),
                "transform": str(dataset.transform)
            }

    return rgb, metadata


def create_overlay(rgb_image, road_mask):
    """Overlay predicted roads in red on the satellite preview."""

    rgb_image = np.asarray(rgb_image).astype(np.uint8)
    road_mask = np.asarray(road_mask).astype(bool)

    if rgb_image.shape[:2] != road_mask.shape:
        preview = Image.fromarray(rgb_image)
        preview = preview.resize(
            (road_mask.shape[1], road_mask.shape[0])
        )
        rgb_image = np.asarray(preview)

    overlay = rgb_image.copy()

    road_color = np.zeros_like(overlay)
    road_color[:, :, 0] = 255

    overlay[road_mask] = (
        0.45 * overlay[road_mask] +
        0.55 * road_color[road_mask]
    ).astype(np.uint8)

    return overlay


def unpack_prediction(result):
    """Accept dictionary or nine-item tuple prediction output."""

    if isinstance(result, dict):

        probability = result.get("probability")
        mask = result.get("mask")

        if probability is None or mask is None:
            raise ValueError(
                "Prediction result does not contain probability and mask."
            )

        return {
            "probability": probability,
            "mask": mask,
            "metadata": result.get("metadata", {}),
            "device": result.get("device", "Unknown"),
            "threshold": result.get("threshold", 0.40),
            "patch_size": result.get("patch_size", 256),
            "stride": result.get("stride", 224),
            "patches_processed": result.get(
                "patches_processed",
                "Unknown"
            ),
            "checkpoint_epoch": result.get(
                "checkpoint_epoch",
                "Unknown"
            )
        }

    if isinstance(result, (tuple, list)) and len(result) >= 9:

        return {
            "probability": result[0],
            "mask": result[1],
            "metadata": result[2],
            "device": result[3],
            "threshold": result[4],
            "patch_size": result[5],
            "stride": result[6],
            "patches_processed": result[7],
            "checkpoint_epoch": result[8]
        }

    raise ValueError(
        "Unexpected prediction output. Please check inference.py."
    )


def make_npy_download(array):
    """Prepare an array as a downloadable NumPy file."""

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array))
    buffer.seek(0)

    return buffer.getvalue()


def load_report(folder, filename):
    """Safely load a JSON research report."""

    path = os.path.join(folder, filename)

    if not os.path.isfile(path):
        st.warning("Report not found: " + filename)
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Could not read {filename}: {error}")
        return {}


def read_status_json(folder, filename):
    """Load a JSON file without stopping the application."""

    file_path = os.path.join(folder, filename)

    if not os.path.isfile(file_path):
        return {}

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        return {}


def create_live_edge_dataframe(graph_results):
    """Create a clean downloadable table from live graph edges."""

    edges = graph_results.get("edges", [])

    columns = [
        "edge_id",
        "start_node",
        "end_node",
        "length",
        "pixel_count",
        "mean_entropy",
        "raw_reliable_probability",
        "reliable_probability",
        "unreliable_score",
        "is_bridge",
        "review_flag",
        "priority_review",
        "review_action"
    ]

    if not edges:
        return pd.DataFrame(columns=columns)

    dataframe = pd.DataFrame(edges)

    for column in columns:
        if column not in dataframe.columns:
            dataframe[column] = np.nan

    return dataframe[columns].copy()


def remember_uploaded_image():
    """Keep the uploaded image outside the page-specific widget state."""
    selected_file = st.session_state.get("roadai_image_upload_widget")

    if selected_file is not None:
        st.session_state["roadai_persistent_image_bytes"] = selected_file.getvalue()
        st.session_state["roadai_persistent_image_name"] = selected_file.name


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🛰️ RoadAI")
st.sidebar.caption("AI-Based Road Network Extraction")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Image Demo",
        "Uncertainty & Graphs",
        "Domain Shift",
        "Research Status"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Research focus**

    - Road segmentation
    - Edge-level uncertainty
    - Connectivity preservation
    - Geographic domain shift
    """
)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================


if page == "Overview":

    st.markdown("""
    <div class="road-hero">
      <div class="road-eyebrow">Geospatial intelligence ? Research platform</div>
      <h1>RoadAI</h1>
      <p>
        An uncertainty-aware road-network extraction platform.
        Run satellite-image inference, inspect extracted road graphs,
        review uncertain connections and evaluate geographic domain shift.
      </p>
      <span class="road-status">U-Net inference workspace integrated</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="road-section-label">Research dataset at a glance</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Image?mask pairs", "198")
    c2.metric("Image dimensions", "1300 ? 1300")
    c3.metric("Input spectral bands", "8")
    c4.metric("Prepared patches", "6,768")

    st.markdown("---")
    st.markdown('<div class="road-section-label">Application workspaces</div>',
                unsafe_allow_html=True)
    st.subheader("Run experiments, inspect results")

    cards = [
        ("???", "Live road extraction",
         "Upload a satellite GeoTIFF, run U-Net inference and inspect road probability, binary masks and overlays."),
        ("???", "Road graph laboratory",
         "Inspect extracted graph nodes, edges, connected components and connectivity-aware review outputs."),
        ("?", "Uncertainty analysis",
         "Explore edge reliability scores, review flags, threshold sensitivity and calibration results."),
        ("??", "Geographic domain shift",
         "Review the Paris-to-Las Vegas zero-shot pilot and inspect the limits of cross-region generalization."),
    ]

    card_cols = st.columns(2)
    for i, (icon, title, description) in enumerate(cards):
        with card_cols[i % 2]:
            st.markdown(f"""
            <div class="road-card">
              <div class="road-card-icon">{icon}</div>
              <h3>{title}</h3>
              <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

    st.info("To run the model, select **Image Demo** in the left navigation. "
            "Upload an eight-band GeoTIFF and use the prediction controls there.")

    st.markdown("---")
    st.markdown('<div class="road-section-label">Verified research snapshot</div>',
                unsafe_allow_html=True)
    st.subheader("Evaluation results")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Validation graph edges", "5,636")
    r2.metric("Validation edge AUROC", "0.5946")
    r3.metric("Independent test AUROC", "0.5345")
    r4.metric("Independent pixel F1", "0.0975")

    r5, r6, r7, r8 = st.columns(4)
    r5.metric("Uncertain edges flagged", "5,123")
    r6.metric("Edges removed", "0")
    r7.metric("Components before", "4,438")
    r8.metric("Components after", "4,438")

    st.markdown("---")
    st.markdown('<div class="road-section-label">Model and experiment configuration</div>',
                unsafe_allow_html=True)
    with st.container(border=True):
        m1, m2, m3 = st.columns(3)
        m1.write("**Architecture**")
        m1.write("U-Net ? 8 input channels ? 1 output channel")
        m2.write("**Checkpoint**")
        m2.write("`best_model_transfer_exp2.pt`")
        m3.write("**Verified checkpoint epoch**")
        m3.write("Epoch 2")

    st.warning(
        "Research limitations: the verified checkpoint is an early training "
        "checkpoint. Independent Paris pixel F1 is 0.0975, independent edge "
        "AUROC is 0.5345, and the 10-image Las Vegas zero-shot pilot detected "
        "no road pixels. The live edge scorer is a reconstructed entropy-based "
        "prototype. These results are preliminary and should be interpreted "
        "as research findings, not production-grade road mapping."
    )

    st.markdown("""
    <div class="road-footer">
      RoadAI ? Uncertainty-aware and connectivity-preserving road-network extraction
      ? Research prototype
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 2: IMAGE DEMO AND LIVE MODEL + UNCERTAINTY GRAPH

# ============================================================

elif page == "Image Demo":

    st.title("Live Road Extraction Demo")

    # ROADAI_IMAGE_DEMO_WORKFLOW_V1
    st.markdown("### From satellite image to reviewable road network")
    st.caption(
        "A live demonstration of AI-based road extraction, "
        "skeleton graph construction, and experimental edge-level review."
    )

    stage1, stage2, stage3 = st.columns(3)

    with stage1:
        st.markdown("**01 ? INPUT**")
        st.write("Upload an eight-band satellite GeoTIFF.")
        st.caption("Preview image and inspect raster metadata.")

    with stage2:
        st.markdown("**02 ? AI PREDICTION**")
        st.write("Run the trained U-Net road segmentation model.")
        st.caption("Generate a probability map and binary road mask.")

    with stage3:
        st.markdown("**03 ? GRAPH REVIEW**")
        st.write("Extract a road graph and score its edges.")
        st.caption("Inspect uncertain edges and download review results.")

    st.info(
        "For live inference, use an eight-band GeoTIFF compatible with "
        "the trained model. PNG and JPEG files can be previewed, but "
        "cannot be used for this eight-band inference pipeline."
    )
    st.divider()


    st.markdown(
        """
        Upload an eight-band GeoTIFF satellite image to run the
        trained U-Net model. The application will display predicted
        roads, extract an approximate road graph, and calculate
        experimental edge-level reliability and review flags.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload satellite image",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
        key="roadai_image_upload_widget",
        on_change=remember_uploaded_image
    )

    # Streamlit clears page-specific widget state when the user navigates
    # away. Keep a separate session-state copy so the image is restored
    # when the user returns to Image Demo.
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name.lower()
        st.session_state["roadai_persistent_image_bytes"] = file_bytes
        st.session_state["roadai_persistent_image_name"] = uploaded_file.name
    else:
        file_bytes = st.session_state.get("roadai_persistent_image_bytes")
        saved_name = st.session_state.get("roadai_persistent_image_name")
        file_name = saved_name.lower() if saved_name else ""

    if file_bytes is not None:
        if uploaded_file is None:
            st.info(
                f"Previously uploaded image restored: "
                f"{st.session_state.get('roadai_persistent_image_name', 'satellite image')}"
            )

        preview = None
        metadata = {}

        if file_name.endswith((".tif", ".tiff")):

            try:
                preview, metadata = create_tiff_preview(file_bytes)

                st.subheader("Satellite image preview")

                st.image(
                    preview,
                    caption="RGB-style preview using bands 5, 3, 2",
                    use_container_width=True
                )

                st.subheader("Image metadata")
                st.json(metadata)

            except Exception as error:
                st.error(f"Could not read this GeoTIFF: {error}")

        else:

            try:
                preview = np.asarray(
                    Image.open(
                        io.BytesIO(file_bytes)
                    ).convert("RGB")
                )

                st.subheader("Uploaded image preview")

                st.image(
                    preview,
                    use_container_width=True
                )

                st.warning(
                    "This image can be previewed, but live model "
                    "inference requires an eight-band GeoTIFF."
                )

            except Exception as error:
                st.error(f"Could not display this image: {error}")

        if file_name.endswith((".tif", ".tiff")):

            st.divider()
            st.subheader("Run road extraction")

            if metadata.get("bands") != 8:

                st.error(
                    "The uploaded image has "
                    f"{metadata.get('bands', 'an unknown number of')} "
                    "bands. This model requires exactly 8 bands."
                )

            elif not os.path.isfile(CHECKPOINT_PATH):

                st.error(
                    "Model checkpoint not found. Expected location: "
                    f"{CHECKPOINT_PATH}"
                )

            else:

                threshold = st.slider(
                    "Road prediction threshold",
                    min_value=0.10,
                    max_value=0.90,
                    value=0.40,
                    step=0.05
                )

                if st.button(
                    "Run AI Road Extraction",
                    type="primary",
                    use_container_width=True
                ):

                    temporary_path = None
                    graph_results = None
                    graph_figure = None
                    graph_error = None
                    scoring_error = None

                    try:

                        with st.spinner(
                            "Running U-Net prediction, graph extraction "
                            "and edge uncertainty scoring..."
                        ):

                            # ------------------------------------
                            # Save uploaded TIFF temporarily
                            # ------------------------------------

                            with tempfile.NamedTemporaryFile(
                                suffix=".tif",
                                delete=False
                            ) as temporary_file:

                                temporary_file.write(file_bytes)
                                temporary_path = temporary_file.name

                            # ------------------------------------
                            # U-Net prediction
                            # ------------------------------------

                            raw_result = predict_roads(
                                temporary_path,
                                checkpoint_path=CHECKPOINT_PATH,
                                threshold=threshold
                            )

                            result = unpack_prediction(raw_result)

                            probability = np.asarray(
                                result["probability"]
                            ).squeeze()

                            mask = np.asarray(
                                result["mask"]
                            ).squeeze()

                            if probability.ndim != 2 or mask.ndim != 2:
                                raise ValueError(
                                    "The model returned an unexpected "
                                    "prediction shape."
                                )

                            if probability.shape != mask.shape:
                                raise ValueError(
                                    "Probability map and road mask "
                                    "have different dimensions."
                                )

                            probability = np.nan_to_num(
                                probability,
                                nan=0.0,
                                posinf=1.0,
                                neginf=0.0
                            )

                            probability = np.clip(
                                probability,
                                0.0,
                                1.0
                            )

                            mask = mask.astype(bool)

                            overlay = create_overlay(
                                preview,
                                mask
                            )

                            # ------------------------------------
                            # LIVE ROAD GRAPH EXTRACTION
                            # ------------------------------------

                            try:

                                graph_results = extract_road_graph(mask)

                            except Exception as graph_exception:

                                graph_error = str(graph_exception)

                            # ------------------------------------
                            # LIVE EDGE UNCERTAINTY SCORING
                            # ------------------------------------

                            if graph_results is not None:

                                try:

                                    graph_results = score_road_graph_edges(
                                        probability,
                                        graph_results,
                                        scorer_path=EDGE_SCORER_PATH,
                                        threshold=LIVE_EDGE_REVIEW_THRESHOLD
                                    )

                                except Exception as scoring_exception:

                                    scoring_error = str(scoring_exception)

                                # Draw graph even if scorer fails.
                                try:

                                    graph_figure = visualize_road_graph(
                                        mask,
                                        graph_results
                                    )

                                except Exception as visualization_exception:

                                    graph_error = (
                                        "Graph visualization error: "
                                        + str(visualization_exception)
                                    )

                        st.success(
                            "U-Net road prediction completed."
                        )

                        # ----------------------------------------
                        # Prediction metrics
                        # ----------------------------------------

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Predicted road pixels",
                            f"{int(mask.sum()):,}"
                        )

                        col2.metric(
                            "Road coverage",
                            f"{100 * mask.mean():.2f}%"
                        )

                        col3.metric(
                            "Prediction threshold",
                            f"{threshold:.2f}"
                        )

                        # ----------------------------------------
                        # Prediction result tabs
                        # ----------------------------------------

                        st.subheader("Prediction results")

                        tab1, tab2, tab3, tab4 = st.tabs(
                            [
                                "Road overlay",
                                "Binary road mask",
                                "Probability map",
                                "Live road graph"
                            ]
                        )

                        with tab1:

                            st.image(
                                overlay,
                                caption="Predicted roads highlighted in red",
                                use_container_width=True
                            )

                        with tab2:

                            st.image(
                                mask.astype(np.uint8) * 255,
                                caption="Binary road prediction",
                                clamp=True,
                                use_container_width=True
                            )

                        with tab3:

                            st.image(
                                probability,
                                caption="Model road probability values",
                                clamp=True,
                                use_container_width=True
                            )

                        # ----------------------------------------
                        # LIVE GRAPH AND UNCERTAINTY TAB
                        # ----------------------------------------

                        with tab4:

                            st.subheader(
                                "Live road graph and edge uncertainty"
                            )

                            if graph_results is not None:

                                g1, g2, g3 = st.columns(3)

                                g1.metric(
                                    "Graph nodes",
                                    f"{graph_results.get('node_count', 0):,}"
                                )

                                g2.metric(
                                    "Graph edges",
                                    f"{graph_results.get('edge_count', 0):,}"
                                )

                                g3.metric(
                                    "Connected components",
                                    f"{graph_results.get('component_count', 0):,}"
                                )

                                st.write(
                                    "Skeleton pixels:",
                                    f"{graph_results.get('skeleton_pixels', 0):,}"
                                )

                                if graph_figure is not None:

                                    st.pyplot(
                                        graph_figure,
                                        use_container_width=True
                                    )

                                    plt.close(graph_figure)
                                    graph_figure = None

                                skeleton = graph_results.get("skeleton")

                                if skeleton is not None:

                                    st.image(
                                        np.asarray(
                                            skeleton,
                                            dtype=np.uint8
                                        ) * 255,
                                        caption="Extracted road skeleton",
                                        clamp=True,
                                        use_container_width=True
                                    )

                                # --------------------------------
                                # EDGE SCORING RESULTS
                                # --------------------------------

                                st.divider()
                                st.subheader(
                                    "Live edge-level uncertainty results"
                                )

                                scoring = graph_results.get(
                                    "edge_scoring",
                                    {}
                                )

                                if scoring.get("status") == "prototype_scored":

                                    st.success(
                                        "Experimental live edge scorer "
                                        "successfully processed the graph."
                                    )

                                    m1, m2, m3, m4 = st.columns(4)

                                    m1.metric(
                                        "Edges scored",
                                        f"{scoring.get('edges_scored', 0):,}"
                                    )

                                    m2.metric(
                                        "Edges flagged",
                                        f"{scoring.get('flagged_edges', 0):,}"
                                    )

                                    m3.metric(
                                        "Priority bridge flags",
                                        f"{scoring.get('priority_bridge_edges', 0):,}"
                                    )

                                    m4.metric(
                                        "Edges removed",
                                        f"{scoring.get('edges_removed', 0):,}"
                                    )

                                    st.write(
                                        "**Scoring feature:**",
                                        scoring.get("feature", "mean_entropy")
                                    )

                                    st.write(
                                        "**Unreliability review threshold:**",
                                        f"{scoring.get('threshold', 0.50):.2f}"
                                    )

                                    st.markdown(
                                        """
                                        **Graph legend**

                                        - 🟢 Green: Not flagged by the prototype
                                        - 🟠 Orange: Flagged for human review
                                        - 🔴 Red: Uncertain bridge edge — priority review
                                        """
                                    )

                                    st.info(
                                        "All graph edges are retained. "
                                        "A review flag is a recommendation "
                                        "for human inspection, not an automatic "
                                        "decision to delete an edge."
                                    )

                                    edge_dataframe = create_live_edge_dataframe(
                                        graph_results
                                    )

                                    st.subheader(
                                        "Live edge reliability and review table"
                                    )

                                    if not edge_dataframe.empty:

                                        st.dataframe(
                                            edge_dataframe,
                                            use_container_width=True,
                                            hide_index=True
                                        )

                                        csv_data = edge_dataframe.to_csv(
                                            index=False
                                        ).encode("utf-8")

                                        st.download_button(
                                            "Download live edge review table (.csv)",
                                            data=csv_data,
                                            file_name=(
                                                "roadai_live_edge_uncertainty_review.csv"
                                            ),
                                            mime="text/csv",
                                            use_container_width=True
                                        )

                                        flagged_dataframe = edge_dataframe[
                                            edge_dataframe["review_flag"] == True
                                        ]

                                        with st.expander(
                                            "View only flagged edges"
                                        ):

                                            st.dataframe(
                                                flagged_dataframe,
                                                use_container_width=True,
                                                hide_index=True
                                            )

                                    else:

                                        st.info(
                                            "No graph edges were available "
                                            "for the live review table."
                                        )

                                    st.warning(
                                        "Prototype limitation: this is a "
                                        "reconstructed validation-based "
                                        "entropy-only scorer. The original "
                                        "Version 2 scorer artifact was not "
                                        "recovered. The 0.50 review threshold "
                                        "is experimental and is not a "
                                        "validated operational threshold."
                                    )

                                else:

                                    st.error(
                                        "The graph was extracted, but live "
                                        "edge uncertainty scoring did not "
                                        "complete successfully."
                                    )

                                    if scoring_error:
                                        st.code(scoring_error)

                                    st.info(
                                        "Graph extraction is still available. "
                                        "Check the scorer artifact and its "
                                        "compatibility before interpreting "
                                        "edge-level reliability."
                                    )

                                st.caption(
                                    "The graph is derived from the predicted "
                                    "binary mask using skeleton-based "
                                    "8-neighbour graph extraction. Edge "
                                    "reliability is an experimental estimate "
                                    "based on mean pixel entropy."
                                )

                            else:

                                st.error(
                                    "The road prediction succeeded, but "
                                    "graph extraction could not be completed."
                                )

                                if graph_error:
                                    st.code(graph_error)

                        # ----------------------------------------
                        # Inference information
                        # ----------------------------------------

                        st.divider()
                        st.subheader("Inference information")

                        info1, info2, info3 = st.columns(3)

                        info1.write(
                            f"**Device:** {result['device']}"
                        )

                        info2.write(
                            f"**Checkpoint epoch:** "
                            f"{result['checkpoint_epoch']}"
                        )

                        info3.write(
                            f"**Patches processed:** "
                            f"{result['patches_processed']}"
                        )

                        info1, info2 = st.columns(2)

                        info1.write(
                            f"**Patch size:** {result['patch_size']}"
                        )

                        info2.write(
                            f"**Stride:** {result['stride']}"
                        )

                        st.caption(
                            "The probability map represents model output. "
                            "It is not, by itself, a calibrated uncertainty "
                            "map. The live edge scorer uses mean predictive "
                            "entropy and a reconstructed experimental "
                            "calibration pipeline."
                        )

                        # ----------------------------------------
                        # Download prediction outputs
                        # ----------------------------------------

                        st.divider()
                        st.subheader("Download prediction outputs")

                        download1, download2 = st.columns(2)

                        with download1:

                            st.download_button(
                                "Download binary road mask (.npy)",
                                data=make_npy_download(
                                    mask.astype(np.uint8)
                                ),
                                file_name="predicted_road_mask.npy",
                                mime="application/octet-stream"
                            )

                        with download2:

                            st.download_button(
                                "Download probability map (.npy)",
                                data=make_npy_download(
                                    probability.astype(np.float32)
                                ),
                                file_name="road_probability_map.npy",
                                mime="application/octet-stream"
                            )

                    except Exception as error:

                        st.error(
                            f"Road extraction failed: {error}"
                        )

                        st.exception(error)

                    finally:

                        if graph_figure is not None:
                            plt.close(graph_figure)

                        if (
                            temporary_path
                            and os.path.exists(temporary_path)
                        ):

                            try:
                                os.remove(temporary_path)

                            except OSError:

                                st.warning(
                                    "The temporary inference file could "
                                    "not be removed automatically."
                                )


# ============================================================
# PAGE 3: UNCERTAINTY AND GRAPH ANALYSIS
# ============================================================

elif page == "Uncertainty & Graphs":

    st.title(
        "Research Results: Edge Reliability and Connectivity"
    )

    st.markdown("### Edge uncertainty ? Connectivity ? Independent evaluation")
    st.caption(
        "Validation and independent Paris test results. Review flags are "
        "experimental recommendations; the pipeline does not automatically "
        "delete road-network edges."
    )

    artifact_root = os.path.join(
        BASE_DIR,
        "research_artifacts_v1"
    )

    validation_dir = os.path.join(
        artifact_root,
        "validation_artifacts"
    )

    test_dir = os.path.join(
        artifact_root,
        "independent_test_artifacts"
    )

    validation = load_report(
        validation_dir,
        "edge_reliability_report.json"
    )

    connectivity = load_report(
        validation_dir,
        "connectivity_policy_report.json"
    )

    test_edges = load_report(
        test_dir,
        "test_edge_reliability_report.json"
    )

    pixel_report = load_report(
        test_dir,
        "paris_test_evaluation_report.json"
    )

    # ----------------------------------------
    # Validation results
    # ----------------------------------------

    st.subheader("Validation: Paris")

    vm = validation.get(
        "out_of_fold_metrics",
        {}
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Validation images",
        str(validation.get("validation_images", "N/A"))
    )

    c2.metric(
        "Validation edges",
        f'{validation.get("validation_edges", 0):,}'
    )

    c3.metric(
        "Edge Brier score",
        f'{vm.get("brier", float("nan")):.4f}'
    )

    c4.metric(
        "Edge AUROC",
        f'{vm.get("auroc", float("nan")):.4f}'
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Edge ECE (15 bins)",
        f'{vm.get("ece_15_bins", float("nan")):.4f}'
    )

    c2.metric(
        "Edge AUPRC",
        f'{vm.get("auprc", float("nan")):.4f}'
    )

    c3.metric(
        "Correct / incorrect edges",
        f'{validation.get("edge_correct_count", 0):,} / '
        f'{validation.get("edge_incorrect_count", 0):,}'
    )

    st.caption(
        "Validation used image-grouped two-fold out-of-fold predictions. "
        "The reported edge classifier uses mean probability and mean entropy."
    )

    # ----------------------------------------
    # Independent edge test
    # ----------------------------------------

    st.divider()

    st.subheader(
        "Independent Paris edge-reliability test"
    )

    tm = test_edges

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test graph images",
        str(tm.get("test_images", "N/A"))
    )

    c2.metric(
        "Test edges",
        f'{tm.get("test_edges", 0):,}'
    )

    c3.metric(
        "Test AUROC",
        f'{tm.get("auroc", float("nan")):.4f}'
    )

    c4.metric(
        "Test AUPRC",
        f'{tm.get("auprc", float("nan")):.4f}'
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test Brier",
        f'{tm.get("brier", float("nan")):.4f}'
    )

    c2.metric(
        "Test ECE (15 bins)",
        f'{tm.get("ece_15", float("nan")):.4f}'
    )

    c3.metric(
        "Correct / incorrect edges",
        f'{tm.get("test_correct_edges", 0):,} / '
        f'{tm.get("test_incorrect_edges", 0):,}'
    )

    thresholds = pd.DataFrame(
        tm.get("review_threshold_results", [])
    )

    if not thresholds.empty:

        st.subheader(
            "Independent-test review thresholds"
        )

        st.dataframe(
            thresholds,
            use_container_width=True,
            hide_index=True
        )

        if "reliability_threshold" in thresholds.columns:

            chart_cols = [
                column
                for column in [
                    "incorrect_edge_recall",
                    "flag_precision"
                ]
                if column in thresholds.columns
            ]

            if chart_cols:

                plot_data = thresholds.melt(
                    id_vars=["reliability_threshold"],
                    value_vars=chart_cols,
                    var_name="Metric",
                    value_name="Score"
                )

                fig = px.line(
                    plot_data,
                    x="reliability_threshold",
                    y="Score",
                    color="Metric",
                    markers=True,
                    title="Test edge-review performance by threshold"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    # ----------------------------------------

    # ----------------------------------------
    # THRESHOLD SENSITIVITY ANALYSIS
    # ----------------------------------------

    st.divider()
    st.subheader("Edge Reliability Threshold Sensitivity Analysis")

    st.markdown(
        """
        This experiment compares how the reliability threshold changes
        the review burden and detection of unreliable road-graph edges.
        A predicted edge is flagged when its estimated reliability falls
        below the selected threshold. All edges remain in the graph.
        """
    )

    threshold_csv_path = os.path.join(
        validation_dir,
        "validation_edge_review_thresholds.csv"
    )

    if os.path.isfile(threshold_csv_path):

        validation_thresholds = pd.read_csv(threshold_csv_path)

        test_threshold_records = test_edges.get(
            "review_threshold_results",
            []
        )

        test_thresholds = pd.DataFrame(test_threshold_records)

        if not validation_thresholds.empty and not test_thresholds.empty:

            validation_table = pd.DataFrame({
                "dataset": "Validation",
                "threshold": validation_thresholds["reliability_threshold"],
                "flagged_edges": validation_thresholds["flagged_edges"],
                "review_fraction": validation_thresholds["review_fraction"],
                "unreliable_edge_recall": validation_thresholds["unreliable_edge_recall"],
                "review_precision": validation_thresholds["review_precision"],
                "edges_removed": validation_thresholds["edges_deleted"]
            })

            test_table = pd.DataFrame({
                "dataset": "Independent Paris test",
                "threshold": test_thresholds["reliability_threshold"],
                "flagged_edges": test_thresholds["flagged_edges"],
                "review_fraction": test_thresholds["flagged_percent"] / 100.0,
                "unreliable_edge_recall": test_thresholds["incorrect_edge_recall"],
                "review_precision": test_thresholds["flag_precision"],
                "edges_removed": test_thresholds["edges_removed"]
            })

            threshold_comparison = pd.concat(
                [validation_table, test_table],
                ignore_index=True
            )

            threshold_options = sorted(
                threshold_comparison["threshold"].dropna().unique().tolist()
            )

            selected_threshold = st.select_slider(
                "Select edge reliability threshold",
                options=threshold_options,
                value=0.5,
                format_func=lambda value: f"{value:.2f}"
            )

            selected_rows = threshold_comparison[
                (threshold_comparison["threshold"] - selected_threshold).abs() < 0.000001
            ]

            validation_selected = selected_rows[
                selected_rows["dataset"] == "Validation"
            ]

            test_selected = selected_rows[
                selected_rows["dataset"] == "Independent Paris test"
            ]

            st.markdown("**Selected threshold results**")

            col1, col2 = st.columns(2)

            for column, dataset_name, label in [
                (col1, "Validation", "Validation"),
                (col2, "Independent Paris test", "Independent test")
            ]:
                row = selected_rows[
                    selected_rows["dataset"] == dataset_name
                ]

                with column:
                    st.markdown(f"**{label}**")

                    if not row.empty:
                        result = row.iloc[0]

                        st.metric(
                            "Edges flagged",
                            f"{int(result['flagged_edges']):,}"
                        )

                        st.metric(
                            "Review burden",
                            f"{result['review_fraction'] * 100:.2f}%"
                        )

                        st.metric(
                            "Unreliable-edge recall",
                            f"{result['unreliable_edge_recall'] * 100:.2f}%"
                        )

                        st.metric(
                            "Review precision",
                            f"{result['review_precision'] * 100:.2f}%"
                        )

                        st.metric(
                            "Edges removed",
                            int(result["edges_removed"])
                        )

            st.divider()
            st.markdown("**Review burden versus unreliable-edge recall**")

            burden_chart = px.line(
                threshold_comparison,
                x="threshold",
                y="review_fraction",
                color="dataset",
                markers=True,
                title="Percentage of edges flagged for review"
            )

            burden_chart.update_yaxes(
                tickformat=".0%",
                title="Review burden"
            )

            burden_chart.update_xaxes(
                title="Reliability threshold"
            )

            st.plotly_chart(
                burden_chart,
                use_container_width=True
            )

            st.markdown("**Unreliable-edge detection recall**")

            recall_chart = px.line(
                threshold_comparison,
                x="threshold",
                y="unreliable_edge_recall",
                color="dataset",
                markers=True,
                title="Recall of incorrect edges"
            )

            recall_chart.update_yaxes(
                tickformat=".0%",
                title="Unreliable-edge recall"
            )

            recall_chart.update_xaxes(
                title="Reliability threshold"
            )

            st.plotly_chart(
                recall_chart,
                use_container_width=True
            )

            st.markdown("**Review precision comparison**")

            precision_chart = px.line(
                threshold_comparison,
                x="threshold",
                y="review_precision",
                color="dataset",
                markers=True,
                title="Precision among flagged edges"
            )

            precision_chart.update_yaxes(
                tickformat=".0%",
                title="Review precision"
            )

            precision_chart.update_xaxes(
                title="Reliability threshold"
            )

            st.plotly_chart(
                precision_chart,
                use_container_width=True
            )

            display_threshold_table = threshold_comparison.copy()

            for metric in [
                "review_fraction",
                "unreliable_edge_recall",
                "review_precision"
            ]:
                display_threshold_table[metric] = (
                    display_threshold_table[metric] * 100
                ).round(2)

            display_threshold_table = display_threshold_table.rename(
                columns={
                    "dataset": "Dataset",
                    "threshold": "Reliability threshold",
                    "flagged_edges": "Flagged edges",
                    "review_fraction": "Review burden (%)",
                    "unreliable_edge_recall": "Unreliable-edge recall (%)",
                    "review_precision": "Review precision (%)",
                    "edges_removed": "Edges removed"
                }
            )

            st.markdown("**Complete threshold comparison table**")

            st.dataframe(
                display_threshold_table,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download threshold comparison CSV",
                data=threshold_comparison.to_csv(index=False).encode("utf-8"),
                file_name="roadai_threshold_sensitivity_comparison.csv",
                mime="text/csv"
            )

            st.info(
                "Research interpretation: increasing the reliability "
                "threshold increases the number of edges flagged and "
                "generally increases unreliable-edge recall, but also "
                "increases human review workload. The review-only policy "
                "retains all edges; no automatic edge deletion is performed."
            )

            st.caption(
                "Validation results use saved validation threshold analysis. "
                "Independent test results use the separately evaluated Paris "
                "test report. Test labels were not used to fit the classifier "
                "or tune its threshold."
            )

        else:
            st.warning(
                "Threshold analysis could not be displayed because one "
                "or both threshold result datasets are empty."
            )

    else:
        st.warning(
            "Validation threshold CSV was not found: "
            + threshold_csv_path
        )


    # Connectivity policy
    # ----------------------------------------

    st.divider()

    st.subheader(
        "Connectivity-preserving review policy"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Validation graph edges",
        f'{connectivity.get("edges", 0):,}'
    )

    c2.metric(
        "Bridge edges",
        f'{connectivity.get("bridges", 0):,}'
    )

    c3.metric(
        "Uncertain edges flagged",
        f'{connectivity.get("uncertain_edges_flagged", 0):,}'
    )

    c4.metric(
        "Uncertain bridges priority flagged",
        f'{connectivity.get("uncertain_bridges_priority_flagged", 0):,}'
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Edges removed",
        str(connectivity.get("edges_removed", "N/A"))
    )

    c2.metric(
        "Components before",
        f'{connectivity.get("components_before_total", 0):,}'
    )

    c3.metric(
        "Components after",
        f'{connectivity.get("components_after_total", 0):,}'
    )

    st.info(
        "Implemented policy: retain every edge, flag low-reliability edges, "
        "and prioritize uncertain bridge edges for human review. "
        "No edges are automatically deleted."
    )

    st.warning(
        "Connectivity is preserved by the review-only policy because no "
        "edges are removed. This does not prove that the extracted graph "
        "matches the true road-network topology."
    )

    # ----------------------------------------
    # Pixel evaluation
    # ----------------------------------------

    st.divider()

    st.subheader(
        "Pixel-level independent Paris evaluation"
    )

    raw = pixel_report.get(
        "thresholds",
        {}
    ).get(
        "raw_threshold_0.4",
        {}
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test images",
        str(pixel_report.get("test_images", "N/A"))
    )

    c2.metric(
        "Test patches",
        f'{pixel_report.get("test_patches", 0):,}'
    )

    c3.metric(
        "Pixel F1 at 0.4",
        f'{raw.get("F1", float("nan")):.4f}'
    )

    c4.metric(
        "Pixel IoU at 0.4",
        f'{raw.get("IoU", float("nan")):.4f}'
    )

    st.caption(
        "Pixel metrics and edge metrics are different evaluations. "
        "The edge test uses 49 images; the pixel report uses 66 images."
    )

    # ----------------------------------------
    # Limitations
    # ----------------------------------------

    st.subheader("Research limitations")

    st.markdown(
        """
        - Test edge AUROC is approximately 0.535, indicating weak
          discrimination and substantial scope for improvement.
        - Edge correctness is based on spatial support within 2.5 pixels
          of the ground-truth road mask, not complete topological correctness.
        - Independent testing is within Paris; it does not establish
          geographical domain-shift generalization.
        - Review flags support human inspection; automatic edge removal
          is not implemented by this policy.
        """
    )


# ============================================================
# PAGE 4: GEOGRAPHICAL DOMAIN SHIFT
# ============================================================

elif page == "Domain Shift":

    st.title(
        "Geographical Domain Shift Evaluation"
    )

    st.markdown("### Cross-region generalization experiment")
    st.caption(
        "Paris-trained model evaluated on a separate Las Vegas region "
        "without retraining or adaptation."
    )
    st.warning(
        "The current Las Vegas zero-shot pilot produced no predicted road "
        "pixels. This is a negative generalization result, not evidence "
        "of successful cross-region transfer."
    )

    st.markdown(
        """
        This experiment evaluates whether a road-extraction model
        trained on Paris satellite imagery generalizes to Las Vegas
        without retraining or adapting the model.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Training region")
        st.write("Paris, France")
        st.write("SpaceNet 3 road dataset")

    with col2:

        st.subheader("Zero-shot evaluation region")
        st.write("Las Vegas, USA")
        st.write("Separate geographical region")

    st.divider()

    st.subheader(
        "Las Vegas zero-shot pilot result"
    )

    st.error(
        "The frozen Paris-trained model did not detect road pixels "
        "in the 10-image Las Vegas pilot at threshold 0.50."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Vegas images", "10")
    c2.metric("Evaluation threshold", "0.50")
    c3.metric("Maximum predicted probability", "0.09013")

    st.subheader("Pixel-level evaluation")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("True positives", "0")
    c2.metric("False positives", "0")
    c3.metric("False negatives", "92,294")
    c4.metric("Dice / IoU", "0.0000 / 0.0000")

    st.markdown(
        """
        **Evaluation protocol**

        - Model: frozen Paris-trained U-Net checkpoint.
        - Normalization: Paris training-set normalization.
        - Evaluation: zero-shot cross-region pilot.
        - No Vegas-based model fitting or calibration is claimed.
        """
    )

    st.divider()

    st.subheader("Interpretation")

    st.warning(
        "The pilot demonstrates a failure to generalize under this "
        "evaluation setup. It does not demonstrate successful "
        "domain-shift robustness."
    )

    st.markdown(
        """
        Possible factors requiring further investigation:

        1. Satellite spectral characteristics and band compatibility.
        2. Differences in image normalization and radiometric values.
        3. Geographical appearance and road-network structure.
        4. Image preprocessing and spatial resolution.
        5. Image and annotation alignment.

        These are hypotheses, not confirmed causes.
        """
    )

    st.subheader(
        "Research limitations and next experiments"
    )

    st.markdown(
        """
        - Verify the Vegas imagery, annotations, and preprocessing.
        - Inspect probability distributions and image-band statistics.
        - Compare Paris and Vegas predictions using consistent evaluation.
        - Investigate threshold sensitivity without tuning on the final
          evaluation labels.
        - Evaluate additional Vegas images before making broader
          generalization claims.
        """
    )

    st.info(
        "Conclusion: A 10-image zero-shot Vegas pilot has been reported. "
        "Cross-region generalization remains an unresolved research "
        "challenge and requires further investigation."
    )


# ============================================================
# PAGE 5: RESEARCH STATUS
# ============================================================

elif page == "Research Status":

    st.title(
        "Research Implementation and Validation Status"
    )

    st.markdown("### Implementation audit ? Experiments ? Limitations")
    st.caption(
        "A transparent summary of implemented components and measured "
        "results. Experimental prototypes and incomplete evaluations are "
        "identified separately from validated findings."
    )

    artifact_root = os.path.join(
        BASE_DIR,
        "research_artifacts_v1"
    )

    validation_dir = os.path.join(
        artifact_root,
        "validation_artifacts"
    )

    test_dir = os.path.join(
        artifact_root,
        "independent_test_artifacts"
    )

    report_dir = os.path.join(
        artifact_root,
        "research_report_v2"
    )

    edge_val = read_status_json(
        validation_dir,
        "edge_reliability_report.json"
    )

    connectivity = read_status_json(
        validation_dir,
        "connectivity_policy_report.json"
    )

    edge_test = read_status_json(
        test_dir,
        "test_edge_reliability_report.json"
    )

    paris_test = read_status_json(
        test_dir,
        "paris_test_evaluation_report.json"
    )

    st.subheader("Overall project progress")

    status_rows = [
        ["Paris dataset preparation", "Completed"],
        ["Training and validation data split", "Completed"],
        ["Eight-band image preprocessing", "Implemented"],
        ["U-Net road segmentation model", "Implemented"],
        ["Model training", "Partial — epoch 2 of 10 planned"],
        [
            "Live road inference integration",
            "Integrated — final browser check pending"
        ],
        [
            "Live road graph extraction",
            "Integrated into Image Demo — testing pending"
        ],
        [
            "Offline edge reliability calibration",
            "Experiment completed and evaluated"
        ],
        [
            "Reconstructed live edge scorer",
            "Prototype integrated — browser test pending"
        ],
        [
            "Unreliable-edge review policy",
            "Implemented and evaluated"
        ],
        [
            "Connectivity-aware review policy",
            "Implemented and evaluated"
        ],
        [
            "Independent Paris pixel evaluation",
            "Completed"
        ],
        [
            "Independent Paris edge evaluation",
            "Completed"
        ],
        [
            "Vegas zero-shot pilot",
            "Completed — unsuccessful generalization"
        ],
        [
            "Successful cross-region generalization",
            "Not achieved"
        ],
        [
            "Final end-to-end application testing",
            "Pending"
        ]
    ]

    status_data = pd.DataFrame(
        status_rows,
        columns=[
            "Research component",
            "Current status"
        ]
    )

    st.dataframe(
        status_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader(
        "Paris validation and independent-test results"
    )

    validation_metrics = edge_val.get(
        "out_of_fold_metrics",
        {}
    )

    pixel_metrics = paris_test.get(
        "thresholds",
        {}
    ).get(
        "raw_threshold_0.4",
        {}
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Validation graph edges",
        f'{edge_val.get("validation_edges", 0):,}'
    )

    c2.metric(
        "Validation edge AUROC",
        f'{validation_metrics.get("auroc", float("nan")):.4f}'
    )

    c3.metric(
        "Independent test edge AUROC",
        f'{edge_test.get("auroc", float("nan")):.4f}'
    )

    c4.metric(
        "Independent pixel F1",
        f'{pixel_metrics.get("F1", float("nan")):.4f}'
    )

    st.divider()

    st.subheader(
        "Connectivity-aware review results"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Graph edges",
        f'{connectivity.get("edges", 0):,}'
    )

    c2.metric(
        "Uncertain edges flagged",
        f'{connectivity.get("uncertain_edges_flagged", 0):,}'
    )

    c3.metric(
        "Edges removed",
        str(connectivity.get("edges_removed", "N/A"))
    )

    c4.metric(
        "Components before / after",
        f'{connectivity.get("components_before_total", 0):,} / '
        f'{connectivity.get("components_after_total", 0):,}'
    )

    st.info(
        "The review policy retains all graph edges and flags uncertain "
        "edges for human inspection. This preserves connectivity under "
        "the policy, but does not prove true road-network topology."
    )

    st.divider()

    st.subheader(
        "Live scorer artifact"
    )

    if os.path.isfile(EDGE_SCORER_PATH):

        st.success(
            "Reconstructed experimental edge scorer file found."
        )

        st.write(
            "Feature: mean pixel entropy"
        )

        st.write(
            "Review threshold: 0.50"
        )

        st.warning(
            "This is not the original Version 2 scorer artifact. "
            "It is a reconstructed validation-based prototype and "
            "requires further independent validation."
        )

    else:

        st.error(
            "Live edge scorer artifact not found at the configured path."
        )

    st.divider()

    st.subheader(
        "Geographical domain-shift pilot"
    )

    st.write("Training region: Paris, France")
    st.write("Evaluation region: Las Vegas, USA")
    st.write("Pilot size: 10 images")
    st.write("Threshold: 0.50")
    st.write("Maximum predicted probability: 0.09013")
    st.write("True positives: 0 | False positives: 0")
    st.write("False negatives: 92,294")
    st.write("Dice: 0.0000 | IoU: 0.0000")

    st.error(
        "The Vegas pilot did not demonstrate successful geographical "
        "generalization. Further investigation and experiments are needed."
    )

    st.divider()

    st.subheader(
        "Model checkpoint and training status"
    )

    if os.path.isfile(CHECKPOINT_PATH):

        st.success("Model checkpoint file found.")

        st.write(
            os.path.relpath(
                CHECKPOINT_PATH,
                BASE_DIR
            )
        )

        st.write("Recorded checkpoint epoch: 2")

        st.warning(
            "The consolidated report records epoch 2 of 10 planned. "
            "Completion of all 10 epochs has not been verified."
        )

    else:

        st.error("Model checkpoint is missing.")

    st.divider()

    st.subheader(
        "Saved research report and artifacts"
    )

    final_json = os.path.join(
        report_dir,
        "final_research_results_v2.json"
    )

    final_md = os.path.join(
        report_dir,
        "final_research_results_v2.md"
    )

    inventory = os.path.join(
        report_dir,
        "experiment_artifact_inventory_v2.csv"
    )

    if os.path.isfile(final_json):

        try:

            with open(
                final_json,
                "r",
                encoding="utf-8"
            ) as file:

                st.json(json.load(file))

        except (OSError, json.JSONDecodeError) as error:

            st.warning(
                f"Could not read final JSON report: {error}"
            )

    else:

        st.warning(
            "Final JSON research report not found."
        )

    if os.path.isfile(final_md):

        with open(
            final_md,
            "r",
            encoding="utf-8"
        ) as file:

            report_text = file.read()

        with st.expander(
            "Read consolidated research report"
        ):

            st.markdown(report_text)

    else:

        st.warning(
            "Final Markdown research report not found."
        )

    if os.path.isfile(inventory):

        inventory_df = pd.read_csv(inventory)

        st.write(
            f"Recorded artifact entries: {len(inventory_df):,}"
        )

        with st.expander(
            "View experiment artifact inventory"
        ):

            st.dataframe(
                inventory_df,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.warning(
            "Experiment artifact inventory not found."
        )

    st.divider()

    st.subheader("Remaining research work")

    st.markdown(
        """
        1. Verify and, if feasible, continue model training beyond the
           recorded epoch-2 checkpoint.
        2. Investigate weak independent Paris segmentation and edge
           reliability performance.
        3. Investigate the zero-prediction Las Vegas pilot and verify
           image-band and annotation compatibility.
        4. Conduct further cross-region experiments before claiming
           domain-shift robustness.
        5. Complete final end-to-end testing of all website pages.
        6. Finalize the research report with results and limitations.
        """
    )

    st.warning(
        "Research implementation and several experiments are complete, "
        "but the project is not fully validated. The current results "
        "must be reported with their limitations."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "RoadAI Research Project | Uncertainty-Aware and "
    "Connectivity-Preserving Road Network Extraction"
)

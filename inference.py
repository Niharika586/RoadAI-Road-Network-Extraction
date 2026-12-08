
import os

import numpy as np
import rasterio
import torch
import networkx as nx
import pandas as pd
import joblib

from skimage.morphology import skeletonize
from model import load_road_model


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BAND_P1 = np.array(
    [162.0, 216.0, 213.0, 102.0, 109.0, 110.0, 184.0, 85.0],
    dtype=np.float32
)

BAND_P99 = np.array(
    [245.0, 443.0, 606.0, 410.0, 607.0, 481.0, 1125.0, 560.0],
    dtype=np.float32
)

PATCH_SIZE = 256
STRIDE = 224

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_EDGE_SCORER_PATH = os.path.join(
    BASE_DIR,
    "research_artifacts_v1",
    "live_edge_scoring_v1",
    "reconstructed_entropy_edge_scorer_v1.joblib"
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def get_positions(length, patch_size=PATCH_SIZE, stride=STRIDE):
    """Generate patch positions, including the final image edge."""

    if length <= patch_size:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    final_position = length - patch_size

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def load_satellite_image(image_path):
    """Read an eight-band GeoTIFF without modifying the source."""

    with rasterio.open(image_path) as src:
        image = src.read().astype(np.float32)

        metadata = {
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "crs": str(src.crs),
            "transform": src.transform
        }

    if image.shape[0] != 8:
        raise ValueError(
            f"Expected 8 image bands, found {image.shape[0]}."
        )

    return image, metadata


def normalize_image(image):
    """Apply the Paris training-set normalization."""

    p1 = BAND_P1[:, None, None]
    p99 = BAND_P99[:, None, None]

    normalized = (image - p1) / (p99 - p1)
    normalized = np.clip(normalized, 0.0, 1.0)

    return normalized.astype(np.float32)


# ============================================================
# LIVE U-NET INFERENCE
# ============================================================

def predict_roads(
    image_path,
    checkpoint_path="checkpoints/best_model_transfer_exp2.pt",
    threshold=0.40
):
    """Run tiled U-Net inference and combine overlapping predictions."""

    image, metadata = load_satellite_image(image_path)
    normalized = normalize_image(image)

    height, width = normalized.shape[1:]

    pad_height = max(0, PATCH_SIZE - height)
    pad_width = max(0, PATCH_SIZE - width)

    if pad_height or pad_width:
        normalized = np.pad(
            normalized,
            ((0, 0), (0, pad_height), (0, pad_width)),
            mode="edge"
        )

    padded_height, padded_width = normalized.shape[1:]

    model, device, checkpoint = load_road_model(checkpoint_path)

    probability_sum = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    prediction_count = np.zeros(
        (padded_height, padded_width),
        dtype=np.uint16
    )

    y_positions = get_positions(padded_height)
    x_positions = get_positions(padded_width)

    total_patches = len(y_positions) * len(x_positions)
    completed = 0

    model.eval()

    with torch.inference_mode():

        for y in y_positions:
            for x in x_positions:

                patch = normalized[
                    :,
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                tensor = torch.from_numpy(
                    patch[None, ...]
                ).to(device)

                logits = model(tensor)
                probabilities = torch.sigmoid(logits)

                probability_patch = (
                    probabilities[0, 0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                probability_sum[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ] += probability_patch

                prediction_count[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ] += 1

                completed += 1

    averaged = probability_sum / np.maximum(
        prediction_count, 1
    )

    averaged = averaged[:height, :width]

    binary_mask = (averaged >= threshold).astype(np.uint8)

    return {
        "probability": averaged,
        "mask": binary_mask,
        "metadata": metadata,
        "device": str(device),
        "threshold": threshold,
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "patches_processed": completed,
        "total_patches": total_patches,
        "checkpoint_epoch": checkpoint.get("epoch")
    }


# ============================================================
# ROAD GRAPH EXTRACTION
# ============================================================

def extract_road_graph(binary_mask):
    """
    Convert a binary road mask into an approximate skeleton graph.

    Nodes represent skeleton endpoints and junctions.
    Edges represent skeleton paths connecting nodes.
    """

    mask = np.asarray(binary_mask).astype(bool)

    if mask.ndim != 2:
        raise ValueError("Road mask must be a 2D array.")

    skeleton = skeletonize(mask)

    pixels = set(map(
        tuple,
        np.argwhere(skeleton)
    ))

    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    adjacency = {}

    for y, x in pixels:

        neighbours = []

        for dy, dx in directions:

            point = (y + dy, x + dx)

            if point in pixels:
                neighbours.append(point)

        adjacency[(y, x)] = neighbours

    critical = {
        pixel
        for pixel, neighbours in adjacency.items()
        if len(neighbours) != 2
    }

    # Add an anchor to closed-loop components.
    unseen = set(pixels)

    while unseen:

        start = min(unseen)
        stack = [start]
        component = set()

        unseen.remove(start)

        while stack:

            current = stack.pop()
            component.add(current)

            for neighbour in adjacency[current]:

                if neighbour in unseen:
                    unseen.remove(neighbour)
                    stack.append(neighbour)

        if component and not (component & critical):
            critical.add(min(component))

    graph = nx.Graph()

    sorted_nodes = sorted(critical)

    node_ids = {
        pixel: index
        for index, pixel in enumerate(sorted_nodes)
    }

    for pixel, node_id in node_ids.items():

        y, x = pixel

        graph.add_node(
            node_id,
            x=int(x),
            y=int(y),
            pixel=(int(y), int(x)),
            degree=len(adjacency[pixel])
        )

    visited_links = set()
    edge_records = []

    def link_key(a, b):
        return tuple(sorted((a, b)))

    for start in sorted_nodes:

        for neighbour in adjacency[start]:

            first_link = link_key(start, neighbour)

            if first_link in visited_links:
                continue

            path = [start, neighbour]
            visited_links.add(first_link)

            previous = start
            current = neighbour

            while current not in critical:

                candidates = [
                    point
                    for point in adjacency[current]
                    if point != previous
                ]

                if not candidates:
                    break

                next_pixel = candidates[0]

                visited_links.add(
                    link_key(current, next_pixel)
                )

                path.append(next_pixel)

                previous = current
                current = next_pixel

            if current in critical:

                start_id = node_ids[start]
                end_id = node_ids[current]

                length = sum(
                    np.hypot(
                        path[i + 1][0] - path[i][0],
                        path[i + 1][1] - path[i][1]
                    )
                    for i in range(len(path) - 1)
                )

                coordinates = [
                    (int(y), int(x))
                    for y, x in path
                ]

                graph.add_edge(
                    start_id,
                    end_id,
                    length=float(length),
                    pixels=len(path),
                    coordinates=coordinates
                )

                edge_records.append({
                    "edge_id": len(edge_records),
                    "start_node": start_id,
                    "end_node": end_id,
                    "length": float(length),
                    "pixel_count": len(path),
                    "coordinates": coordinates
                })

    components = list(nx.connected_components(graph))

    return {
        "skeleton": skeleton.astype(np.uint8),
        "graph": graph,
        "nodes": [
            {
                "node_id": node_id,
                "x": int(pixel[1]),
                "y": int(pixel[0])
            }
            for pixel, node_id in node_ids.items()
        ],
        "edges": edge_records,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "component_count": len(components),
        "connected_components": components,
        "skeleton_pixels": int(skeleton.sum()),
        "graph_connectivity": "8-neighbour"
    }


# ============================================================
# PIXEL-LEVEL BINARY ENTROPY
# ============================================================

def binary_entropy_map(probability_map):
    """
    Calculate binary entropy in nats.

    H(p) = -p*ln(p) - (1-p)*ln(1-p)

    Maximum entropy is approximately 0.6931.
    """

    probability = np.asarray(
        probability_map,
        dtype=np.float64
    )

    probability = np.clip(
        probability,
        1e-7,
        1.0 - 1e-7
    )

    entropy = -(
        probability * np.log(probability)
        + (1.0 - probability) * np.log(1.0 - probability)
    )

    return entropy.astype(np.float32)


# ============================================================
# LOAD RECONSTRUCTED EDGE SCORER
# ============================================================

def load_edge_scorer(scorer_path=DEFAULT_EDGE_SCORER_PATH):
    """Load and validate the reconstructed experimental scorer."""

    if not os.path.isfile(scorer_path):

        raise FileNotFoundError(
            "Live edge scorer not found: "
            f"{scorer_path}"
        )

    artifact = joblib.load(scorer_path)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Edge scorer artifact has an unexpected format."
        )

    if artifact.get("feature") != "mean_entropy":
        raise ValueError(
            "Expected a scorer using the mean_entropy feature."
        )

    if artifact.get("model") is None:
        raise ValueError("Scorer model is missing.")

    if artifact.get("calibrator") is None:
        raise ValueError("Scorer calibrator is missing.")

    return artifact


# ============================================================
# LIVE EDGE-LEVEL UNCERTAINTY AND REVIEW FLAGS
# ============================================================

def score_road_graph_edges(
    probability_map,
    graph_results,
    scorer_path=DEFAULT_EDGE_SCORER_PATH,
    threshold=None
):
    """
    Score every extracted graph edge using mean pixel entropy.

    Reliability is estimated using the reconstructed experimental
    classifier and its isotonic calibrator.

    All edges are retained. Flags only prioritize human review.
    """

    probability = np.asarray(
        probability_map,
        dtype=np.float32
    )

    if probability.ndim != 2:
        raise ValueError(
            "Probability map must be a 2D array."
        )

    if not isinstance(graph_results, dict):
        raise ValueError(
            "Graph results must be a dictionary."
        )

    artifact = load_edge_scorer(scorer_path)

    review_threshold = (
        float(artifact.get("threshold", 0.50))
        if threshold is None
        else float(threshold)
    )

    if not 0.0 <= review_threshold <= 1.0:
        raise ValueError(
            "Review threshold must be between 0 and 1."
        )

    graph = graph_results.get("graph")

    if graph is None:
        raise ValueError(
            "Graph results do not contain a NetworkX graph."
        )

    entropy = binary_entropy_map(probability)

    height, width = probability.shape

    # Identify bridges once for the complete graph.
    bridge_pairs = {
        frozenset((u, v))
        for u, v in nx.bridges(graph)
    }

    edge_records = graph_results.get("edges", [])

    feature_values = []
    valid_records = []

    # ----------------------------------------
    # Calculate mean entropy for each edge.
    # ----------------------------------------

    for edge in edge_records:

        coordinates = np.asarray(
            edge.get("coordinates", []),
            dtype=np.int64
        )

        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or len(coordinates) == 0
        ):

            edge.update({
                "mean_entropy": float("nan"),
                "raw_reliable_probability": float("nan"),
                "reliable_probability": float("nan"),
                "unreliable_score": float("nan"),
                "review_flag": False,
                "is_bridge": False,
                "priority_review": False,
                "review_action": "RETAIN_UNSCORED_INVALID_COORDINATES"
            })

            continue

        ys = coordinates[:, 0]
        xs = coordinates[:, 1]

        in_bounds = (
            (ys >= 0)
            & (ys < height)
            & (xs >= 0)
            & (xs < width)
        )

        if not np.any(in_bounds):

            edge.update({
                "mean_entropy": float("nan"),
                "raw_reliable_probability": float("nan"),
                "reliable_probability": float("nan"),
                "unreliable_score": float("nan"),
                "review_flag": False,
                "is_bridge": False,
                "priority_review": False,
                "review_action": "RETAIN_UNSCORED_OUT_OF_BOUNDS"
            })

            continue

        mean_entropy = float(
            np.mean(
                entropy[
                    ys[in_bounds],
                    xs[in_bounds]
                ]
            )
        )

        edge["mean_entropy"] = mean_entropy

        feature_values.append(mean_entropy)
        valid_records.append(edge)

    # ----------------------------------------
    # Predict and calibrate edge reliability.
    # ----------------------------------------

    if valid_records:

        feature_frame = pd.DataFrame({
            "mean_entropy": feature_values
        })

        raw_reliable = artifact["model"].predict_proba(
            feature_frame
        )[:, 1]

        calibrated_reliable = np.asarray(
            artifact["calibrator"].predict(raw_reliable),
            dtype=np.float64
        )

        calibrated_reliable = np.clip(
            calibrated_reliable,
            0.0,
            1.0
        )

        for edge, raw_value, reliable_value in zip(
            valid_records,
            raw_reliable,
            calibrated_reliable
        ):

            unreliable = float(1.0 - reliable_value)

            start_node = edge["start_node"]
            end_node = edge["end_node"]

            is_bridge = (
                frozenset((start_node, end_node))
                in bridge_pairs
            )

            review_flag = (
                unreliable >= review_threshold
            )

            priority_review = bool(
                review_flag and is_bridge
            )

            if priority_review:
                action = "RETAIN_AND_PRIORITY_REVIEW"

            elif review_flag:
                action = "RETAIN_AND_FLAG_FOR_REVIEW"

            else:
                action = "RETAIN_NO_REVIEW_FLAG"

            edge.update({
                "raw_reliable_probability": float(raw_value),
                "reliable_probability": float(reliable_value),
                "unreliable_score": unreliable,
                "review_flag": bool(review_flag),
                "is_bridge": bool(is_bridge),
                "priority_review": priority_review,
                "review_action": action
            })

            # Keep the NetworkX graph attributes synchronized.
            if graph.has_edge(start_node, end_node):

                graph.edges[start_node, end_node].update({
                    "mean_entropy": edge["mean_entropy"],
                    "raw_reliable_probability": float(raw_value),
                    "reliable_probability": float(reliable_value),
                    "unreliable_score": unreliable,
                    "review_flag": bool(review_flag),
                    "is_bridge": bool(is_bridge),
                    "priority_review": priority_review,
                    "review_action": action
                })

    flagged_count = sum(
        bool(edge.get("review_flag", False))
        for edge in edge_records
    )

    priority_count = sum(
        bool(edge.get("priority_review", False))
        for edge in edge_records
    )

    graph_results["edge_scoring"] = {
        "status": "prototype_scored",
        "scorer_type": "reconstructed_validation_based_entropy_only",
        "original_version2_scorer_recovered": False,
        "feature": "mean_entropy",
        "threshold": review_threshold,
        "edges_scored": len(valid_records),
        "edges_unscored": len(edge_records) - len(valid_records),
        "flagged_edges": flagged_count,
        "priority_bridge_edges": priority_count,
        "edges_removed": 0,
        "policy": "retain_all_edges_and_flag_for_human_review"
    }

    return graph_results


# ============================================================
# VISUALIZE GRAPH AND UNCERTAINTY FLAGS
# ============================================================

def visualize_road_graph(binary_mask, graph_results):
    """Visualize graph edges by their experimental review category."""

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    graph = graph_results["graph"]

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.imshow(binary_mask, cmap="gray")

    for edge in graph_results.get("edges", []):

        coordinates = np.asarray(
            edge.get("coordinates", [])
        )

        if len(coordinates) == 0:
            continue

        if edge.get("priority_review", False):

            color = "red"
            linewidth = 2.0

        elif edge.get("review_flag", False):

            color = "orange"
            linewidth = 1.6

        elif "reliable_probability" in edge:

            color = "limegreen"
            linewidth = 1.2

        else:

            color = "deepskyblue"
            linewidth = 1.2

        ax.plot(
            coordinates[:, 1],
            coordinates[:, 0],
            color=color,
            linewidth=linewidth
        )

    nodes = graph_results.get("nodes", [])

    if nodes:

        xs = [node["x"] for node in nodes]
        ys = [node["y"] for node in nodes]

        ax.scatter(
            xs,
            ys,
            s=12,
            c="white",
            edgecolors="black",
            linewidths=0.4
        )

    legend_items = [
        Line2D(
            [0], [0],
            color="limegreen",
            lw=2,
            label="Not flagged by prototype"
        ),
        Line2D(
            [0], [0],
            color="orange",
            lw=2,
            label="Flagged for review"
        ),
        Line2D(
            [0], [0],
            color="red",
            lw=2,
            label="Flagged bridge - priority review"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=6,
            label="Graph node"
        )
    ]

    ax.legend(
        handles=legend_items,
        loc="upper right",
        fontsize=8,
        framealpha=0.9
    )

    ax.set_title(
        "Road Graph with Experimental Edge Review Flags"
    )

    ax.set_axis_off()
    fig.tight_layout()

    return fig

"""Phase 2 OpenCV flowchart extraction and graph comparison baseline (F8, F9, Appendix A9).

Detects basic geometric nodes (rectangles/diamonds/ellipses) and connecting line/arrow
segments into a JSON graph, then compares extracted graphs against a teacher-expected graph.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class FlowchartNode:
    id: str
    shape: str  # rectangle | diamond | oval | unknown
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    label: str = ""
    confidence: float | None = None

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "shape": self.shape,
            "bbox": list(self.bbox),
            "label": self.label,
            "confidence": self.confidence,
        }


@dataclass
class FlowchartEdge:
    source: str
    target: str
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "confidence": self.confidence}


@dataclass
class FlowchartGraph:
    nodes: list[FlowchartNode] = field(default_factory=list)
    edges: list[FlowchartEdge] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


def _classify_shape(contour: np.ndarray) -> str:
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    vertices = len(approx)
    if vertices == 4:
        pts = approx.reshape(4, 2)
        x, y, w, h = cv2.boundingRect(approx)
        aspect = w / max(h, 1)
        # Diamonds often have vertices near midpoints of bounding box edges
        cx, cy = x + w / 2.0, y + h / 2.0
        mid_hits = sum(1 for px, py in pts if abs(px - cx) < w * 0.2 or abs(py - cy) < h * 0.2)
        if mid_hits >= 3 and 0.6 <= aspect <= 1.6:
            return "diamond"
        return "rectangle"
    if vertices >= 6:
        return "oval"
    return "unknown"


def _nearest_node(point: tuple[float, float], nodes: list[FlowchartNode], max_dist: float) -> FlowchartNode | None:
    best: FlowchartNode | None = None
    best_d = max_dist
    px, py = point
    for node in nodes:
        x0, y0, x1, y1 = node.bbox
        # Distance to bounding box
        dx = max(x0 - px, 0.0, px - x1)
        dy = max(y0 - py, 0.0, py - y1)
        d = math.hypot(dx, dy)
        if d <= best_d:
            best_d = d
            best = node
    return best


def extract_flowchart_graph(image_path: Path, min_node_area: int = 1200) -> FlowchartGraph:
    """Extract basic flowchart nodes and edges from a raster diagram image."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read flowchart image: {image_path}")

    _, binary_inv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    nodes: list[FlowchartNode] = []
    node_mask = np.zeros_like(binary_inv)
    idx = 1
    for cnt in sorted(contours, key=lambda c: cv2.boundingRect(c)[1]):
        area = cv2.contourArea(cnt)
        if area < min_node_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 30 or h < 20:
            continue
        shape = _classify_shape(cnt)
        if shape == "unknown":
            continue
        nodes.append(
            FlowchartNode(
                id=f"node_{idx:02d}",
                shape=shape,
                bbox=(int(x), int(y), int(x + w), int(y + h)),
            )
        )
        cv2.rectangle(node_mask, (x, y), (x + w, y + h), 255, thickness=-1)
        idx += 1

    # Detect connecting line segments outside filled node boxes
    edge_canvas = cv2.bitwise_and(binary_inv, cv2.bitwise_not(node_mask))
    lines = cv2.HoughLinesP(edge_canvas, rho=1, theta=np.pi / 180, threshold=25, minLineLength=18, maxLineGap=10)
    edges: list[FlowchartEdge] = []
    seen_pairs: set[tuple[str, str]] = set()
    if lines is not None:
        for seg in lines[:, 0]:
            x1, y1, x2, y2 = map(float, seg)
            n_start = _nearest_node((x1, y1), nodes, max_dist=35.0)
            n_end = _nearest_node((x2, y2), nodes, max_dist=35.0)
            if n_start is None or n_end is None or n_start.id == n_end.id:
                continue
            # Baseline heuristic: top-to-bottom / left-to-right ordering for direction
            src, dst = n_start, n_end
            if (src.center[1], src.center[0]) > (dst.center[1], dst.center[0]):
                src, dst = dst, src
            pair = (src.id, dst.id)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                edges.append(FlowchartEdge(source=src.id, target=dst.id, confidence=None))

    return FlowchartGraph(nodes=nodes, edges=edges)


def compare_flowchart_graphs(
    extracted: dict[str, Any],
    expected: dict[str, Any],
) -> dict[str, Any]:
    """Compare extracted vs teacher-expected flowchart graphs (F9) and compute node/edge F1."""
    ext_nodes = {str(n.get("label") or n["id"]).strip().lower() for n in extracted.get("nodes", [])}
    exp_nodes = {str(n.get("label") or n["id"]).strip().lower() for n in expected.get("nodes", [])}

    missing_nodes = sorted(exp_nodes - ext_nodes)
    extra_nodes = sorted(ext_nodes - exp_nodes)
    matched_nodes = len(ext_nodes & exp_nodes)

    node_p = matched_nodes / len(ext_nodes) if ext_nodes else 0.0
    node_r = matched_nodes / len(exp_nodes) if exp_nodes else 0.0
    node_f1 = (2 * node_p * node_r / (node_p + node_r)) if (node_p + node_r) > 0 else 0.0

    ext_edges = {(str(e["source"]).lower(), str(e["target"]).lower()) for e in extracted.get("edges", [])}
    exp_edges = {(str(e["source"]).lower(), str(e["target"]).lower()) for e in expected.get("edges", [])}
    missing_edges = [list(e) for e in sorted(exp_edges - ext_edges)]
    extra_edges = [list(e) for e in sorted(ext_edges - exp_edges)]
    matched_edges = len(ext_edges & exp_edges)

    edge_p = matched_edges / len(ext_edges) if ext_edges else 0.0
    edge_r = matched_edges / len(exp_edges) if exp_edges else 0.0
    edge_f1 = (2 * edge_p * edge_r / (edge_p + edge_r)) if (edge_p + edge_r) > 0 else 0.0

    return {
        "missing_nodes": missing_nodes,
        "extra_nodes": extra_nodes,
        "missing_edges": missing_edges,
        "extra_edges": extra_edges,
        "node_precision": round(node_p, 4),
        "node_recall": round(node_r, 4),
        "node_f1": round(node_f1, 4),
        "edge_precision": round(edge_p, 4),
        "edge_recall": round(edge_r, 4),
        "edge_f1": round(edge_f1, 4),
    }

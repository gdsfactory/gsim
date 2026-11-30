"""Folded-mesh guard of the signed edge couples (pure numpy, no DEVSIM).

Signed couples are defined only on a mesh whose triangles do not overlap and
have an area. The guard is orientation-free: it never reads the order of the
nodes of a triangle, because Gmsh surfaces may be clockwise or
counter-clockwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from gsim.tcad.device import _folded_mesh_message, _folded_mesh_report

_N = 6  # cells per side of the unit-cell grid
_MOVED = 2 * (_N + 1) + 3  # interior node (i=3, j=2)


def _grid() -> tuple[np.ndarray, np.ndarray]:
    """Right-angle grid of unit cells, all counter-clockwise, diagonal a-d."""
    pts = np.array([(i, j) for j in range(_N + 1) for i in range(_N + 1)], dtype=float)
    tris = []
    for j in range(_N):
        for i in range(_N):
            a = j * (_N + 1) + i
            b, c, d = a + 1, a + _N + 1, a + _N + 2
            tris += [(a, b, d), (a, d, c)]
    return pts, np.array(tris)


def _signed_areas(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    u, v = pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _flip_half(tris: np.ndarray) -> np.ndarray:
    flipped = tris.copy()
    mask = np.random.default_rng(0).random(len(tris)) < 0.5
    flipped[mask] = flipped[mask][:, [0, 2, 1]]
    return flipped


def _moved(dx: float, dy: float = 0.0) -> np.ndarray:
    pts, _ = _grid()
    pts[_MOVED] += (dx, dy)
    return pts


def test_valid_grid_reports_nothing():
    pts, tris = _grid()
    assert _folded_mesh_report(pts, tris).clean


def test_mixed_orientation_valid_mesh_reports_nothing():
    pts, tris = _grid()
    mixed = _flip_half(tris)
    areas = _signed_areas(pts, mixed)
    # Both orientations are present, so the check is not trivially satisfied.
    assert (areas > 0).any()
    assert (areas < 0).any()
    assert _folded_mesh_report(pts, mixed).clean


def test_all_clockwise_mesh_reports_nothing():
    pts, tris = _grid()
    clockwise = tris[:, [0, 2, 1]]
    assert np.all(_signed_areas(pts, clockwise) < 0)
    assert _folded_mesh_report(pts, clockwise).clean


@pytest.mark.parametrize("flip", [False, True], ids=["ccw", "mixed"])
def test_node_pushed_across_a_neighbour_folds_four_edges(flip):
    pts0, tris = _grid()
    tris = _flip_half(tris) if flip else tris
    pts = _moved(1.5)
    # Some triangle changed orientation: the mesh really is inverted.
    assert (_signed_areas(pts, tris) * _signed_areas(pts0, tris) < 0).any()
    report = _folded_mesh_report(pts, tris)
    assert len(report.folded_midpoints) == 4
    assert len(report.degenerate_centroids) == 0
    # Flagged edges lie among the triangles touching the moved node: its old
    # star spans x in [2, 4], y in [1, 3]; its new position is (4.5, 2).
    mid = report.folded_midpoints
    assert np.all((mid[:, 0] >= 2.0) & (mid[:, 0] <= 5.0))
    assert np.all((mid[:, 1] >= 1.0) & (mid[:, 1] <= 3.0))


def test_node_moved_onto_a_neighbour_gives_two_degenerate_triangles():
    # Node (3, 2) moved onto the neighbouring node (3, 3): the two triangles
    # holding both have zero area; no edge is folded.
    pts, tris = _grid()
    pts[_MOVED] = (3.0, 3.0)
    report = _folded_mesh_report(pts, tris)
    assert len(report.degenerate_centroids) == 2
    assert len(report.folded_midpoints) == 0


def test_node_moved_onto_a_neighbour_edge_line_gives_a_degenerate_triangle():
    # Node (3, 2) moved to (2.5, 1): on the segment (2, 1)-(3, 1), so the
    # triangle on that edge is flat; the others stay valid.
    pts, tris = _grid()
    pts[_MOVED] = (2.5, 1.0)
    report = _folded_mesh_report(pts, tris)
    assert len(report.degenerate_centroids) == 1
    assert len(report.folded_midpoints) == 0


def test_degenerate_bound_is_relative_to_the_triangle_size():
    pts, tris = _grid()
    pts[_MOVED] = (3.0, 3.0)
    for scale in (1.0, 1e-4):
        report = _folded_mesh_report(pts * scale, tris)
        assert len(report.degenerate_centroids) == 2


def test_message_names_regions_counts_and_locations():
    pts, tris = _grid()
    folded = _folded_mesh_report(_moved(1.5), tris)
    flat_pts = pts.copy()
    flat_pts[_MOVED] = (3.0, 3.0)
    flat = _folded_mesh_report(flat_pts, tris)
    clean = _folded_mesh_report(pts, tris)
    message = _folded_mesh_message(
        {"p_doped": folded, "oxide": flat, "n_doped": clean}, scale=1.0
    )
    lines = message.splitlines()
    assert lines[0].startswith("Folded mesh:")
    assert lines[-1] == "Remesh these Regions."
    assert "n_doped" not in message
    x, y = folded.folded_midpoints[0]
    assert (
        f"  Region 'p_doped': 4 edges where triangles overlap, "
        f"first at ({x:.3f}, {y:.3f}) um"
    ) in lines
    x, y = flat.degenerate_centroids[0]
    assert (
        f"  Region 'oxide': 2 zero-area triangles, first at ({x:.3f}, {y:.3f}) um"
    ) in lines


def test_message_converts_cm_to_um():
    _, tris = _grid()
    report = _folded_mesh_report(_moved(1.5) * 1e-4, tris)
    message = _folded_mesh_message({"lower": report}, scale=1e4)
    x, y = report.folded_midpoints[0] * 1e4
    assert f"({x:.3f}, {y:.3f}) um" in message


def test_message_covers_edges_shared_by_three_triangles():
    # Three triangles on edge (0, 0)-(1, 0): two on one side, one on the
    # other. Only the count of triangles on the edge makes it folded.
    pts = np.array([(0, 0), (1, 0), (0.3, 1), (0.7, 1), (0.5, -1)], dtype=float)
    tris = np.array([(0, 1, 2), (0, 1, 3), (0, 1, 4)])
    report = _folded_mesh_report(pts, tris)
    assert len(report.folded_midpoints) == 1
    x, y = report.folded_midpoints[0]
    assert (x, y) == (0.5, 0.0)
    message = _folded_mesh_message({"lower": report}, scale=1.0)
    assert (
        "  Region 'lower': 1 edge where triangles overlap, first at (0.500, 0.000) um"
    ) in message.splitlines()

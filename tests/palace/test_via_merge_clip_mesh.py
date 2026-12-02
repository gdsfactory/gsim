"""Meshing with ``clip_merged_vias`` on the synthetic stack (gsim#411).

A 2 x 3 array of 0.4 um cuts at 1.5 um pitch on the generic stack of
``_electrode_layouts`` (``m1`` [0, 1], ``v1`` [1, 2], ``m2`` [2, 3]), meshed
with a merge distance of 2 um, which joins the six cuts into one slab.
The number of via volumes in the mesh result tells what clipping did.
"""

from __future__ import annotations

import logging

import meshio
import numpy as np
import pytest

from gsim.palace.mesh import geometry
from tests._electrode_layouts import make_sim

LOGGER = geometry.logger.name
MESH = {"refined_mesh_size": 0.5, "max_mesh_size": 3.0}
SIDE = 0.4
CELLS = [(i * 1.5, j * 1.5) for i in range(3) for j in range(2)]
CUTS = [("v1", x, y, x + SIDE, y + SIDE) for x, y in CELLS]
LANDING = (-0.5, -0.5, 4.0, 2.5)
FAR = ("m1", 6, 0, 8, 2)  # the second electrode
PORTS = [("PLUS", 0.2, 0.2, "m1")]


def _mesh(tmp_path, boxes, clip: bool, *, merge_distance: float = 2.0):
    sim = make_sim(tmp_path / f"es_{clip}", boxes, PORTS)
    sim.add_terminal("A", net="PLUS")
    sim.add_terminal("B", region=FAR[1:], layer="m1")
    sim.mesh(**MESH, merge_via_distance=merge_distance, clip_merged_vias=clip)
    return sim


def _via_volumes(sim) -> int:
    return len(sim.mesh_groups["volumes"]["v1"]["tags"])


def _via_bounds(sim):
    mesh = meshio.read(sim.mesh_path)
    via_tag, dimension = mesh.field_data["v1"]
    assert dimension == 3
    tetrahedra = mesh.get_cells_type("tetra")
    tags = mesh.get_cell_data("gmsh:physical", "tetra")
    points = mesh.points[np.unique(tetrahedra[tags == via_tag])]
    return points.min(axis=0), points.max(axis=0)


def _via_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "Via layer" in r.getMessage()
    ]


def test_a_slab_between_full_bars_meshes_the_same_with_clipping(tmp_path) -> None:
    """Full landing bars enclose the entire merged via."""
    boxes = [("m1", *LANDING), *CUTS, ("m2", *LANDING), FAR]
    plain = _mesh(tmp_path, boxes, clip=False)
    clipped = _mesh(tmp_path, boxes, clip=True)
    assert _via_volumes(plain) == 1
    assert _via_volumes(clipped) == 1
    np.testing.assert_allclose(_via_bounds(plain), [[0, 0, 1], [3.4, 1.9, 2]])
    np.testing.assert_allclose(_via_bounds(clipped), [[0, 0, 1], [3.4, 1.9, 2]])


def test_per_cut_pads_under_a_full_bar_give_one_volume_per_cut(
    tmp_path, caplog
) -> None:
    """Landing pads on m1 only where the cuts are keep the vias separate."""
    pads = [("m1", x - 0.1, y - 0.1, x + 0.5, y + 0.5) for x, y in CELLS]
    boxes = [*pads, *CUTS, ("m2", *LANDING), FAR]
    plain = _mesh(tmp_path, boxes, clip=False)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        clipped = _mesh(tmp_path, boxes, clip=True)
    assert _via_volumes(plain) == 1
    assert _via_volumes(clipped) == len(CUTS)
    assert any("Via clipping of 'v1'" in r.getMessage() for r in caplog.records)


def test_no_metal_above_the_cuts_keeps_them_as_drawn(tmp_path, caplog) -> None:
    """No m2 over the vias: the landing area is empty, so the cuts stay as drawn."""
    boxes = [("m1", *LANDING), *CUTS, FAR]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        clipped = _mesh(tmp_path, boxes, clip=True)
    assert _via_volumes(clipped) == len(CUTS)
    assert _via_warnings(caplog) == []  # clipped back to the drawn area


def test_clipping_off_still_warns_and_points_to_the_option(tmp_path, caplog) -> None:
    boxes = [("m1", *LANDING), *CUTS, FAR]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        plain = _mesh(tmp_path, boxes, clip=False)
    assert _via_volumes(plain) == 1
    (text,) = _via_warnings(caplog)
    assert "grew the via area" in text
    assert "Set clip_merged_vias=True" in text


@pytest.mark.parametrize("clip", [False, True])
def test_merging_off_ignores_the_flag(tmp_path, clip) -> None:
    boxes = [("m1", *LANDING), *CUTS, ("m2", *LANDING), FAR]
    sim = _mesh(tmp_path, boxes, clip, merge_distance=0)
    assert _via_volumes(sim) == len(CUTS)

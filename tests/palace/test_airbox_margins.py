"""``set_airbox`` takes a margin per side: a float or a ``(low, high)`` pair.

A conductor flush with a side wall that has no wave port is shorted to a PEC
box, so a wave-port corner needs margin 0 on the two sides its ports face and
margin on the other two. One margin per axis cannot say that.
"""

from __future__ import annotations

from types import SimpleNamespace

import meshio
import pytest

from gsim.palace import DrivenSim, MagnetostaticSim
from gsim.palace._margins import as_margin_pair, normalize_margin
from gsim.palace._mesh_fingerprint import mesh_inputs_fingerprint
from gsim.palace.mesh.geometry import (
    GeometryData,
    add_ports,
    overlapping_wave_ports,
    resolve_dielectric_regions,
    resolve_mesh_domain_bounds,
    wave_port_face,
)
from gsim.palace.ports.config import PalacePort, PortType
from tests._electrode_layouts import MESH, make_sim, stack

GEOMETRY = GeometryData(polygons=[], bbox=(0.0, 0.0, 100.0, 80.0), layer_bboxes={})


def _bounds(**kwargs):
    return resolve_mesh_domain_bounds(
        GEOMETRY, stack(), margin_x=0.0, margin_y=0.0, **kwargs
    )


def _airbox(**kwargs):
    regions = resolve_dielectric_regions(
        GEOMETRY, stack(), margin_x=0.0, margin_y=0.0, **kwargs
    )
    return next(r for r in regions if r.name == "airbox")


# ----- the margin helper ----------------------------------------------------------


def test_a_number_is_kept_as_given() -> None:
    assert normalize_margin(50, "margin_x") == 50
    assert isinstance(normalize_margin(50, "margin_x"), int)
    assert normalize_margin(0.0, "margin_x") == 0.0


def test_a_pair_is_kept_only_when_the_sides_differ() -> None:
    assert normalize_margin([50, 0], "margin_x") == (50, 0)
    assert normalize_margin((50, 50), "margin_x") == 50
    assert normalize_margin((0.0, 0.0), "margin_x") == 0.0


def test_as_margin_pair() -> None:
    assert as_margin_pair(5) == (5.0, 5.0)
    assert as_margin_pair((1, 2)) == (1.0, 2.0)


@pytest.mark.parametrize("name", ["margin_x", "margin_y"])
@pytest.mark.parametrize("value", [-1, -0.1, (-1, 5), (5, -1), (-1, -1)])
def test_negative_margins_are_rejected(name, value) -> None:
    with pytest.raises(ValueError, match=f"{name} must be >= 0"):
        DrivenSim().set_airbox(**{name: value})


@pytest.mark.parametrize("value", [(1, 2, 3), (1,), (), "ab", object()])
def test_a_malformed_pair_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="margin_x must be"):
        DrivenSim().set_airbox(margin_x=value)


# ----- the domain -----------------------------------------------------------------


def test_the_domain_is_padded_per_side() -> None:
    kwargs = {
        "airbox_margin_x": (50.0, 0.0),
        "airbox_margin_y": (0.0, 30.0),
        "airbox_z_above": 10.0,
        "airbox_z_below": 5.0,
    }
    bounds = _bounds(**kwargs)
    airbox = _airbox(**kwargs)

    # x from 0 to 100 and y from 0 to 80 around the layout; z from the oxide
    assert bounds[0] == pytest.approx(-50.0)
    assert bounds[3] == pytest.approx(100.0)
    assert bounds[1] == pytest.approx(0.0)
    assert bounds[4] == pytest.approx(110.0)
    assert (airbox.xmin, airbox.xmax) == pytest.approx((-50.0, 100.0))
    assert (airbox.ymin, airbox.ymax) == pytest.approx((0.0, 110.0))
    assert (airbox.zmin, airbox.zmax) == pytest.approx((bounds[2], bounds[5]))


def test_a_pair_with_a_zero_side_still_builds_an_airbox() -> None:
    airbox = _airbox(
        airbox_margin_x=(0.0, 7.0),
        airbox_margin_y=0.0,
        airbox_z_above=0.0,
        airbox_z_below=0.0,
    )
    assert (airbox.xmin, airbox.xmax) == pytest.approx((0.0, 107.0))
    assert (airbox.ymin, airbox.ymax) == pytest.approx((0.0, 80.0))


@pytest.mark.parametrize("margin", [0.0, 3, 12.5])
def test_a_float_and_an_equal_pair_give_the_same_domain(margin) -> None:
    kwargs = {"airbox_z_above": 4.0, "airbox_z_below": 2.0}
    as_float = {"airbox_margin_x": margin, "airbox_margin_y": margin, **kwargs}
    as_pair = {
        "airbox_margin_x": (margin, margin),
        "airbox_margin_y": (margin, margin),
        **kwargs,
    }
    assert _bounds(**as_float) == _bounds(**as_pair)
    assert _airbox(**as_float) == _airbox(**as_pair)
    assert _bounds(**as_float)[0] == pytest.approx(-margin)
    assert _bounds(**as_float)[3] == pytest.approx(100.0 + margin)


# ----- wave ports on the domain faces ---------------------------------------------


def _corner_ports(x_face: float, y_face: float):
    """A port facing -y at the bottom and one facing +x at the right."""
    south = PalacePort(
        name="south",
        port_type=PortType.WAVEPORT,
        layer="m1",
        center=(40.0, y_face),
        width=10.0,
        orientation=270.0,
        max_size=True,
    )
    east = PalacePort(
        name="east",
        port_type=PortType.WAVEPORT,
        layer="m1",
        center=(x_face, 40.0),
        width=10.0,
        orientation=0.0,
        max_size=True,
    )
    return south, east


def test_a_corner_puts_both_max_size_wave_ports_on_the_domain_faces(
    kernel, port_stack
) -> None:
    """Ports facing -y and +x with margin 0 on those sides and 50 on the others."""
    kwargs = {
        "airbox_margin_x": (50.0, 0.0),
        "airbox_margin_y": (0.0, 50.0),
        "airbox_z_above": 10.0,
        "airbox_z_below": 5.0,
    }
    domain = resolve_mesh_domain_bounds(
        GEOMETRY, port_stack, margin_x=0.0, margin_y=0.0, **kwargs
    )
    xmin, ymin, zmin, xmax, ymax, zmax = domain
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-50.0, 0.0, 100.0, 130.0))

    south, east = _corner_ports(x_face=100.0, y_face=0.0)
    south_face, south_is_y, _ = wave_port_face(
        south, port_stack, port_stack.layers["m1"], domain_bounds=domain
    )
    east_face, east_is_y, _ = wave_port_face(
        east, port_stack, port_stack.layers["m1"], domain_bounds=domain
    )

    # the -y port is a sheet at the domain's y minimum spanning the whole x range
    assert south_is_y
    assert south_face == pytest.approx((xmin, ymin, zmin, xmax, ymin, zmax))
    # the +x port is a sheet at the domain's x maximum spanning the whole y range
    assert not east_is_y
    assert east_face == pytest.approx((xmax, ymin, zmin, xmax, ymax, zmax))
    # the two sheets lie in perpendicular planes
    assert overlapping_wave_ports([south, east], port_stack, domain_bounds=domain) == []

    # and the mesher builds one surface for each
    tags, info = add_ports(
        kernel, [south, east], port_stack, domain_bounds=domain, domain_bbox=None
    )
    kernel.synchronize()
    assert sorted(tags) == ["P1", "P2"]
    assert [p["portnumber"] for p in info] == [1, 2]
    assert kernel.getMass(2, tags["P1"][0]) == pytest.approx(150.0 * (zmax - zmin))
    assert kernel.getMass(2, tags["P2"][0]) == pytest.approx(130.0 * (zmax - zmin))


def test_one_margin_per_axis_cannot_put_both_ports_on_the_domain_faces(
    port_stack,
) -> None:
    """The reason for per-side margins: a float pads the faces the ports sit on."""
    domain = resolve_mesh_domain_bounds(
        GEOMETRY,
        port_stack,
        margin_x=0.0,
        margin_y=0.0,
        airbox_margin_x=50.0,
        airbox_margin_y=50.0,
        airbox_z_above=10.0,
        airbox_z_below=5.0,
    )
    # the ports sit on the layout's bottom and right edge, 50 um inside the walls
    assert domain[1] == pytest.approx(-50.0)
    assert domain[3] == pytest.approx(150.0)


# ----- storage and hashing --------------------------------------------------------


def _fingerprint_of(airbox_config) -> dict[str, str]:
    from tests._electrode_layouts import component

    return mesh_inputs_fingerprint(
        component=component(),
        stack=stack(),
        airbox_config=airbox_config,
        pec_blocks=[],
        symmetry_planes=[],
        port_configs=[],
    )


def test_a_float_is_stored_as_before_and_the_fingerprint_is_unchanged() -> None:
    sim = DrivenSim()
    sim.set_airbox(margin_x=50, margin_y=20.0, z_above=100.0, z_below=10)

    # the form set_airbox stored before pairs existed
    legacy = {
        "margin_x": 50,
        "margin_y": 20.0,
        "z_above": 100.0,
        "z_below": 10,
        "material": "air",
    }
    assert sim._airbox_config == legacy
    assert list(sim._airbox_config) == list(legacy)
    assert _fingerprint_of(sim._airbox_config) == _fingerprint_of(legacy)
    assert _fingerprint_of(sim._airbox_config)["airbox"] == (
        '{"margin_x":50,"margin_y":20.0,"material":"air","z_above":100.0,"z_below":10}'
    )


def test_equal_sides_are_stored_as_the_float() -> None:
    a, b = DrivenSim(), DrivenSim()
    a.set_airbox(margin_x=(50.0, 50.0), margin_y=(0.0, 0.0), z_above=1.0)
    b.set_airbox(margin_x=50.0, margin_y=0.0, z_above=1.0)

    assert a._airbox_config == b._airbox_config
    assert _fingerprint_of(a._airbox_config) == _fingerprint_of(b._airbox_config)


def test_a_pair_appears_only_when_the_sides_differ() -> None:
    sim = DrivenSim()
    sim.set_airbox(margin_x=(50.0, 0.0), margin_y=(0.0, 50.0), z_above=1.0)

    assert sim._airbox_config["margin_x"] == (50.0, 0.0)
    assert sim._airbox_config["margin_y"] == (0.0, 50.0)
    assert '"margin_x":[50.0,0.0]' in _fingerprint_of(sim._airbox_config)["airbox"]
    # a different pair is a different airbox
    other = {**sim._airbox_config, "margin_x": (0.0, 50.0)}
    assert (
        _fingerprint_of(other)["airbox"]
        != _fingerprint_of(sim._airbox_config)["airbox"]
    )


# ----- the pair reaches the mesher ------------------------------------------------


def test_mesh_passes_the_pair_to_the_generator(monkeypatch, tmp_path) -> None:
    seen: dict = {}

    def _fake(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            mesh_path=tmp_path / "palace.msh",
            config_path=None,
            port_info=[],
            mesh_stats={},
            metadata={},
            groups={},
        )

    monkeypatch.setattr("gsim.palace.mesh.generator.generate_mesh", _fake)
    sim = make_sim(tmp_path / "sim")
    sim.add_terminal("PLUS", layer="m1")
    sim.add_terminal("MINUS", layer="m2")
    sim.set_airbox(margin_x=(5.0, 0.0), margin_y=2.0, z_above=5, z_below=0)

    sim.mesh(verbose=False)

    assert seen["airbox_margin_x"] == (5.0, 0.0)
    assert seen["airbox_margin_y"] == 2.0
    # the airbox owns the lateral margin: it is not applied twice
    assert seen["margin_x"] == 0.0
    assert seen["margin_y"] == 0.0


def test_a_meshed_domain_follows_the_pair(tmp_path) -> None:
    sim = make_sim(tmp_path / "sim")
    sim.add_terminal("PLUS", layer="m1")
    sim.add_terminal("MINUS", layer="m2")
    # the layout spans x 0..10 and y 0..7
    sim.set_airbox(margin_x=(5.0, 0.0), margin_y=(0.0, 3.0), z_above=5, z_below=0)

    sim.mesh(verbose=False, **MESH)

    points = meshio.read(sim.mesh_path).points
    assert points[:, 0].min() == pytest.approx(-5.0)
    assert points[:, 0].max() == pytest.approx(10.0)
    assert points[:, 1].min() == pytest.approx(0.0)
    assert points[:, 1].max() == pytest.approx(10.0)


# ----- other readers of the stored margins ----------------------------------------


def test_magnetostatic_airbox_warning_counts_the_smaller_side() -> None:
    from tests._electrode_layouts import component

    sim = MagnetostaticSim()
    sim.set_geometry(component())  # about 10 um across
    sim.set_airbox(margin_x=(500.0, 1.0), margin_y=500.0, z_above=500, z_below=500)

    (message,) = sim._airbox_warnings(None)

    # only the 1 um side is named; the recipe in the message lists margin_y itself
    assert "{'margin_x': 1.0}" in message


def test_apply_airbox_overrides_keeps_a_stored_pair() -> None:
    sim = DrivenSim()
    sim.set_airbox(margin_x=(5.0, 0.0), margin_y=1.0, z_above=1.0)

    sim._apply_airbox_overrides(z_above=3.0)

    assert sim._airbox_config["margin_x"] == (5.0, 0.0)
    assert sim._airbox_config["z_above"] == 3.0

"""Thermal result contracts with known fields and no numerical solve."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gsim.thermal import (
    CrossSectionMesh,
    HeaterReport,
    StepResponse,
    TemperatureMap,
    ThermalResult,
)


@pytest.fixture
def heater_result(tmp_path):
    skfem = pytest.importorskip("skfem")
    points = np.array([0.0, 2.0])
    mesh = skfem.MeshTri.init_tensor(points, points)
    window = CrossSectionMesh(
        mesh=mesh,
        element_region=np.array(["heater", "heater"]),
        region_material={"heater": "tin"},
        boundary_facets={},
        msh_path=tmp_path / "section.msh",
        plane="x=0",
        window=(0.0, 2.0),
        z_range=(0.0, 2.0),
    )
    # 20 mW adds half a wavelength to the optical path of the 100 µm arm.
    slopes = {"arm": 0.000375, "neighbour": 0.00009375}
    return ThermalResult(
        phase_shifter="arm",
        wavelength_um=1.5,
        length_um=100.0,
        p_pi_mw=20.0,
        efficiency_rad_per_mw=math.pi / 20,
        resistance_ohm=100.0,
        v_pi_v=math.sqrt(2),
        crosstalk_rad={"neighbour": math.pi / 4},
        crosstalk_ratio={"neighbour": 0.25},
        thermal_resistance_k_per_mw={"arm": 1.0, "neighbour": 0.5},
        dneff_per_mw=slopes,
        dneff_first_order_per_mw=slopes.copy(),
        heater_layers=("heater",),
        mesh=window,
        rise_per_power_per_length=0.1 * mesh.p[1],
    )


@pytest.fixture
def linear_step():
    # The phase rises at 0.25 rad/µs throughout the sampled interval.
    return StepResponse(
        time_us=np.array([0.0, 2.0, 4.0, 8.0]),
        power_mw=20.0,
        phase_shifter="arm",
        phase_rad=np.array([0.0, 0.5, 1.0, 2.0]),
        steady_phase_rad=2.0,
        temperature_rise_k={"arm": np.array([0.0, 5.0, 10.0, 20.0])},
        tau_us=6.4,
        tau_1e_us=8 * (1 - 1 / math.e),
    )


def test_the_phase_shifter_picks_up_pi_at_p_pi(heater_result):
    assert heater_result.phase(20.0) == pytest.approx(
        {"arm": math.pi, "neighbour": math.pi / 4}
    )
    assert heater_result.phase(10.0) == pytest.approx(
        {"arm": math.pi / 2, "neighbour": math.pi / 8}
    )


def test_temperature_rise_scales_with_heater_power(heater_result):
    one = heater_result.temperature(power_mw=10.0)
    two = heater_result.temperature(power_mw=20.0)
    assert one.at(0.5, 1.0) == pytest.approx(10.0)
    assert two.at(0.5, 1.0) == pytest.approx(20.0)
    np.testing.assert_allclose(two.values, 2.0 * one.values)


def test_temperatures_are_rises_unless_an_ambient_is_given(heater_result):
    tmap = heater_result.temperature(power_mw=10.0)
    assert tmap.at(0.5, 1.0, ambient_k=293.15) == pytest.approx(303.15)
    np.testing.assert_allclose(
        tmap.at([0.5, 1.5], [0.5, 1.5], ambient_k=300.0), [305.0, 315.0]
    )
    assert tmap.peak() == pytest.approx(20.0)
    assert tmap.peak(ambient_k=300.0) == pytest.approx(320.0)
    assert tmap.peak("heater", ambient_k=300.0) == pytest.approx(320.0)
    with pytest.raises(ValueError, match="kelvin"):
        tmap.peak(ambient_k=-20.0)


def test_drive_power_from_a_voltage_or_a_current(heater_result):
    assert heater_result.drive_power(voltage_v=5.0) == pytest.approx(250.0)
    assert heater_result.drive_power(current_a=0.01) == pytest.approx(10.0)
    assert heater_result.drive_power(voltage_v=heater_result.v_pi_v) == pytest.approx(
        heater_result.p_pi_mw
    )
    with pytest.raises(ValueError, match="exactly one"):
        heater_result.drive_power(voltage_v=1.0, current_a=0.01)
    with pytest.raises(ValueError, match="exactly one"):
        heater_result.drive_power()


def test_report_labels_figures_of_merit_and_crosstalk(heater_result, linear_step):
    report = heater_result.report(linear_step)
    assert isinstance(report, HeaterReport)
    assert report.peak_temperature_rise_k == pytest.approx(40.0)
    assert report.tau_us == pytest.approx(6.4)
    for label in ("P_pi (mW)", "V_pi (V)", "tau 10-90 % (us)", "neighbour"):
        assert label in str(report)
    assert "<table" in report._repr_html_()


def test_step_plot_marks_the_rise_time_and_time_constant(linear_step):
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    assert linear_step.plot(ax=ax) is ax
    assert ax.get_xlabel() == "Time (µs)"
    marks = {line.get_label(): line for line in ax.get_lines()}
    np.testing.assert_allclose(marks["10 % and 90 %"].get_xdata(), [0.8, 7.2])
    np.testing.assert_allclose(marks["10 % and 90 %"].get_ydata(), [0.2, 1.8])
    np.testing.assert_allclose(marks["1/e"].get_xdata(), [linear_step.tau_1e_us])


def test_temperature_plot_renders_a_quadratic_field_with_requested_limits(
    heater_result,
):
    from matplotlib.figure import Figure
    from skfem import Basis, ElementTriP2

    basis = Basis(heater_result.mesh.mesh, ElementTriP2())
    field = TemperatureMap(heater_result.mesh, basis.doflocs[1] ** 2, power_mw=10.0)
    ax = Figure().subplots()
    assert field.plot(ax=ax, xlim=(0.25, 1.75), zlim=(0.5, 1.5)) is ax
    assert ax.get_xlabel() == "y (µm)"
    assert ax.get_xlim() == (0.25, 1.75)
    assert ax.get_ylim() == (0.5, 1.5)
    assert ax.collections[0].get_array().max() == pytest.approx(4.0)

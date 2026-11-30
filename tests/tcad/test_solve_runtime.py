"""Runtime-gated drift-diffusion solve tests (require DEVSIM).

Deselected by default (see pyproject addopts); run with
``pytest -m tcad_local``, mirroring the ``meep_local`` convention.
"""

from __future__ import annotations

import numpy as np
import pytest

from gsim.common.stack.pn_junction import PNJunctionConfig
from gsim.tcad import Simulation, StepDoping
from gsim.tcad.validation import compare_capacitance, estimate_depletion_width_um
from tests._helpers import skip_without_devsim

from .conftest import build_padded_diode

skip_without_devsim()

pytestmark = pytest.mark.tcad_local

_NA_CM3 = 1e18
_ND_CM3 = 1e18
_RIB_HEIGHT_UM = 0.22
# Positive cathode (n-side) bias reverse-biases the junction.
_REVERSE_BIASES = [0.0, 0.5, 1.0]


def _meshed_diode(output_dir, **solver):
    comp, stack, _names = build_padded_diode(zmax=_RIB_HEIGHT_UM)
    sim = Simulation()
    sim.geometry(comp, stack=stack)
    sim.domain(plane="x=0", margin_x=3.0, margin_y=3.0, z_above=2.0, z_below=2.0)
    # Contacts on the outer pads, away from the junction; interfaces make
    # the four doped regions one continuous device.
    sim.contacts.add(name="anode", semiconductor="p_pad", electrode="sio2")
    sim.contacts.add(name="cathode", semiconductor="n_pad", electrode="sio2")
    sim.interfaces.add(name="junction", region_a="p_rib", region_b="n_rib")
    sim.interfaces.add(name="p_link", region_a="p_pad", region_b="p_rib")
    sim.interfaces.add(name="n_link", region_a="n_pad", region_b="n_rib")
    for region in ("p_rib", "p_pad"):
        sim.doping.add(
            StepDoping(region=region, dopant_type="acceptor", concentration_cm3=_NA_CM3)
        )
    for region in ("n_rib", "n_pad"):
        sim.doping.add(
            StepDoping(region=region, dopant_type="donor", concentration_cm3=_ND_CM3)
        )
    sim.solver(
        mesh_preset="coarse", refined_mesh_size_um=0.02, max_mesh_size_um=40.0, **solver
    )
    sim.mesh(output_dir=output_dir)
    return sim


@pytest.fixture(scope="module")
def meshed_diode(tmp_path_factory):
    return _meshed_diode(tmp_path_factory.mktemp("tcad-runtime"))


@pytest.fixture(scope="module")
def solved_sweep(meshed_diode):
    meshed_diode.materials.temperature_k = 300.0
    return meshed_diode.sweep(_REVERSE_BIASES, contact="cathode")


class TestDriftDiffusionSolve:
    def test_carrier_maps_physical(self, solved_sweep):
        point = solved_sweep.points[0]
        assert np.all(point.carriers.electrons_cm3 > 0.0)
        assert np.all(point.carriers.holes_cm3 > 0.0)
        # Majority carriers approach the doping levels somewhere on each side.
        assert point.carriers.holes_cm3.max() == pytest.approx(_NA_CM3, rel=0.5)
        assert point.carriers.electrons_cm3.max() == pytest.approx(_ND_CM3, rel=0.5)

    def test_capacitance_positive_and_decreasing_in_reverse_bias(self, solved_sweep):
        c = solved_sweep.capacitance_f_per_cm
        assert np.all(c > 0.0)
        # Depletion widens under reverse bias: C(V) decreases.
        assert c[-1] < c[0]

    def test_reverse_leakage_is_small(self, solved_sweep):
        currents = solved_sweep.points[-1].currents_a_per_cm
        # Reverse-biased diode: terminal currents balance and are tiny.
        assert abs(currents["anode"] + currents["cathode"]) <= 1e-6 * max(
            abs(currents["anode"]), abs(currents["cathode"]), 1e-30
        )
        assert abs(currents["cathode"]) < 1e-6


class TestAnalyticCrossCheck:
    def test_capacitance_tracks_sze_model(self, solved_sweep):
        junction = PNJunctionConfig(na_cm3=_NA_CM3, nd_cm3=_ND_CM3)
        comparison = compare_capacitance(
            junction, solved_sweep, height_um=_RIB_HEIGHT_UM
        )
        # Fully depleted regime on an abrupt symmetric junction: the numeric
        # small-signal C(V) must track the depletion approximation.
        assert comparison.within(0.35)

    def test_carrier_profile_edges_match_depletion_extents(self, solved_sweep):
        junction = PNJunctionConfig(
            na_cm3=_NA_CM3, nd_cm3=_ND_CM3, v_reverse=_REVERSE_BIASES[-1]
        )
        carriers = solved_sweep.points[-1].carriers
        # 1D cut across the junction at mid rib height.
        band = np.abs(carriers.y_um - _RIB_HEIGHT_UM / 2) < 0.03
        order = np.argsort(carriers.x_um[band])
        width = estimate_depletion_width_um(
            carriers.x_um[band][order],
            carriers.electrons_cm3[band][order],
            carriers.holes_cm3[band][order],
            na_cm3=_NA_CM3,
            nd_cm3=_ND_CM3,
        )
        assert width == pytest.approx(junction.w_um, rel=0.5)


class TestReferenceSweep:
    """Regression reference: the padded diode's sweep, solved by gsim.

    Recorded with signed edge couples. The earlier ``ChargeTransportSim``
    (#298) assembled with DEVSIM's own couples, which read obtuse
    triangles wrong: its C was 10 % to 15 % above these values (signed
    couples lower it by 9.3 % to 12.8 %), its reverse current up to 24 %
    above, and its carrier sums within 0.2 %. Each Contact also holds the
    rib's node where it ends on the Interface, which raises the reverse
    current by 0.2 % and lowers Re(Y) by 4 % against a solve that left
    that node untied.
    """

    C_F_PER_CM = (4.947358481043972e-12, 3.578515613706044e-12, 2.929373295368441e-12)
    I_CATHODE_A_PER_CM = (0.0, -3.537339177885073e-15, -3.933150312607743e-15)
    Y_S_PER_CM = (
        6.470938642141968e-05 + 0.031085019339111085j,
        3.242155054504931e-05 + 0.022484422150894873j,
        2.1212269535416e-05 + 0.018405765238659295j,
    )
    N_NODES = 639
    ELECTRONS_SUM_CM3 = (
        2.7845711609212944e20,
        2.745474466504581e20,
        2.717844237021558e20,
    )
    HOLES_SUM_CM3 = (
        2.7932762258659302e20,
        2.7544611645204146e20,
        2.7268334047103297e20,
    )

    def test_capacitance(self, solved_sweep):
        np.testing.assert_allclose(
            solved_sweep.capacitance_f_per_cm, self.C_F_PER_CM, rtol=1e-6
        )

    def test_terminal_currents(self, solved_sweep):
        currents = [p.currents_a_per_cm["cathode"] for p in solved_sweep.points]
        np.testing.assert_allclose(
            currents, self.I_CATHODE_A_PER_CM, rtol=1e-3, atol=1e-20
        )

    def test_small_signal_admittance(self, solved_sweep):
        admittance = [p.admittance_s_per_cm for p in solved_sweep.points]
        np.testing.assert_allclose(admittance, self.Y_S_PER_CM, rtol=1e-6)

    def test_carrier_maps(self, solved_sweep):
        for point, n_sum, p_sum in zip(
            solved_sweep.points,
            self.ELECTRONS_SUM_CM3,
            self.HOLES_SUM_CM3,
            strict=True,
        ):
            assert point.carriers.x_um.size == self.N_NODES
            assert point.carriers.electrons_cm3.sum() == pytest.approx(n_sum, rel=1e-6)
            assert point.carriers.holes_cm3.sum() == pytest.approx(p_sum, rel=1e-6)


class TestSemiconductorPermittivity:
    def test_capacitance_follows_the_depletion_formula(self, tmp_path):
        """C goes as sqrt(eps) on a junction with no oxide to fringe through.

        The 5 nm box resolves the 50 nm depletion region: the module's coarser
        mesh leaves the ratio at 1.006, whatever the permittivity does.
        """
        sim = _meshed_diode(
            tmp_path, refinement_boxes=[(-20.15, -19.85, 0.0, _RIB_HEIGHT_UM, 0.005)]
        )
        junction = PNJunctionConfig(na_cm3=_NA_CM3, nd_cm3=_ND_CM3)
        sweeps = {}
        comparisons = {}
        for eps in (11.1, 11.7):
            sim.materials.semiconductor_permittivity = eps
            sweeps[eps] = sim.sweep([0.0], contact="cathode")
            comparisons[eps] = compare_capacitance(
                junction, sweeps[eps], height_um=_RIB_HEIGHT_UM
            )

        [ratio] = sweeps[11.7].capacitance_f_per_cm / sweeps[11.1].capacitance_f_per_cm
        # The formula's own answer, sqrt(11.7 / 11.1).
        assert PNJunctionConfig(
            na_cm3=_NA_CM3, nd_cm3=_ND_CM3, permittivity=11.7
        ).c_per_area / PNJunctionConfig(
            na_cm3=_NA_CM3, nd_cm3=_ND_CM3, permittivity=11.1
        ).c_per_area == pytest.approx(1.02667135, rel=1e-8)
        assert ratio == pytest.approx(1.02667135, abs=5e-4)
        # The comparison follows the solve, so its deviation does not jump.
        assert comparisons[11.7].max_relative_deviation == pytest.approx(
            comparisons[11.1].max_relative_deviation, abs=1e-3
        )


class TestSiliconConstants:
    def test_the_constants_are_devsims(self):
        from gsim.tcad.runtime import import_simple_physics
        from gsim.tcad.silicon import (
            INTRINSIC_DENSITY_300K_CM3,
            SILICON_RELATIVE_PERMITTIVITY,
        )

        sp = import_simple_physics()
        assert sp.eps_si == SILICON_RELATIVE_PERMITTIVITY
        assert sp.n_i == INTRINSIC_DENSITY_300K_CM3

    def test_an_unset_permittivity_is_devsims_own_product(self, meshed_diode):
        import devsim

        from gsim.tcad.runtime import import_simple_physics

        sp = import_simple_physics()
        name = meshed_diode._setup_device()
        permittivities = {
            region: devsim.get_parameter(
                device=name, region=region, name="Permittivity"
            )
            for region in ("p_rib", "p_pad", "n_rib", "n_pad")
        }
        assert permittivities == dict.fromkeys(permittivities, sp.eps_si * sp.eps_0)

    def test_the_built_in_voltage_falls_with_temperature(self, meshed_diode):
        from gsim.tcad.silicon import intrinsic_density_cm3

        built_in = {}
        try:
            for temperature_k in (250.0, 300.0, 350.0):
                meshed_diode.materials.temperature_k = temperature_k
                potential = meshed_diode.solve(
                    0.0, contact="cathode"
                ).carriers.potential_v
                built_in[temperature_k] = float(potential.max() - potential.min())
                expected = PNJunctionConfig(
                    na_cm3=_NA_CM3,
                    nd_cm3=_ND_CM3,
                    temperature_k=temperature_k,
                    ni_cm3=intrinsic_density_cm3(temperature_k),
                ).v_bi
                assert built_in[temperature_k] == pytest.approx(expected, rel=0.01)
        finally:
            meshed_diode.materials.temperature_k = 300.0
        assert built_in[350.0] < built_in[300.0] < built_in[250.0]


class TestBiasHistory:
    def test_a_solve_does_not_depend_on_the_contact_swept_before(self, meshed_diode):
        meshed_diode._reset_device()
        fresh = meshed_diode.solve(0.0, contact="anode").capacitance_f_per_cm
        meshed_diode.solve(1.0, contact="cathode")
        after = meshed_diode.solve(0.0, contact="anode").capacitance_f_per_cm
        assert after == pytest.approx(fresh, rel=1e-6)


class TestFoldedMeshSetup:
    """The guard's failure runs the real cleanup of ``Device.setup``.

    A folded mesh cannot come out of ``sim.mesh()``, so ``_folded_mesh_report``
    is patched to report a fold on one Region of a valid simulation; the
    DEVSIM device, the cleanup and the registry are real.
    """

    def test_a_fold_raises_and_leaves_no_live_device(self, tmp_path, monkeypatch):
        import numpy as np

        from gsim.tcad import device as device_module

        # A fresh simulation, so the failed build does not leave the
        # module-scoped ``meshed_diode`` without a device.
        diode = _meshed_diode(tmp_path)

        folded = device_module._FoldReport(
            folded_midpoints=np.array([[1e-4, 2e-4]]),
            degenerate_centroids=np.zeros((0, 2)),
        )
        monkeypatch.setattr(
            device_module, "_folded_mesh_report", lambda _xy, _triangles: folded
        )
        with pytest.raises(ValueError, match="Folded mesh"):
            diode.solve(0.0, contact="cathode")
        # ``setup`` releases every earlier gsim device before building its own
        # (``claim_devsim_namespace``), so after the failed build none is live.
        assert set() == device_module._LIVE_DEVICES
        assert diode._device is None or diode._device.name is None

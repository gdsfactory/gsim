# Shared components guide

Use shared geometry and layer-stack objects to describe components and their fabrication stack across simulation engines.
The links below open the API reference for each object or helper.

`gsim.common` itself is a narrow façade: it re-exports the geometry and
stack names of the two sections below and nothing else. Everything else in
the package — `modes`, `circuit`, `carriers`, `junction`,
`transmission_line`, `twmzm`, `staircase`, `interpolate`, `mesh_regions`,
`convergence`, `fsv`, `validation_record` —
is imported by its submodule path, as
`from gsim.common.transmission_line import RFLineParams`, so importing
`gsim.common` never pulls a backend's dependencies in with it.

## Geometry

- [`Geometry`][gsim.common.Geometry]
- [`GeometryModel`][gsim.common.GeometryModel]
- [`Prism`][gsim.common.Prism]
- [`extract_geometry_model`][gsim.common.extract_geometry_model]

## Stack

- [`LayerStack`][gsim.common.LayerStack]
- [`Layer`][gsim.common.Layer]

## PN Junction

Depletion model after Sze & Ng, *Physics of Semiconductor Devices*, ch. 2:
the quick analytic path beside the charge-transport solve, and the
reference its numeric `C(V)` is validated against.

- [`PNJunctionConfig`][gsim.common.stack.PNJunctionConfig]
- [`built_in_voltage`][gsim.common.stack.built_in_voltage]
- [`depletion_width`][gsim.common.stack.depletion_width]
- [`depletion_extents`][gsim.common.stack.depletion_extents]
- [`junction_capacitance_per_area`][gsim.common.stack.junction_capacitance_per_area]

## Visualization

- [`plot_prisms_3d`][gsim.common.viz.plot_prisms_3d]
- [`plot_prism_slices`][gsim.common.viz.plot_prism_slices]
- [`create_web_export`][gsim.common.viz.create_web_export]
- [`export_3d_mesh`][gsim.common.viz.export_3d_mesh]

## Transmission line

The Traveling-wave electrode as a transmission line: what a mode solve says
about it, its per-unit-length circuit, how the junction's series-RC branch
loads it, and what a periodically loaded electrode behaves as. The
[TW-MZM notebook](../nbs/tcad_twmzm.md) turns these into device figures of
merit.

- [`RFLineParams`][gsim.common.transmission_line.RFLineParams]
- [`line_params_from_neff`][gsim.common.transmission_line.line_params_from_neff]
- [`line_params_from_gamma`][gsim.common.transmission_line.line_params_from_gamma]
- [`rlgc_from_line_params`][gsim.common.transmission_line.rlgc_from_line_params]
- [`JunctionBranch`][gsim.common.junction.JunctionBranch]
- [`series_rc_from_admittance`][gsim.common.junction.series_rc_from_admittance]
- [`loaded_line_params`][gsim.common.transmission_line.loaded_line_params]
- [`section_abcd`][gsim.common.transmission_line.section_abcd]
- [`segmented_period_abcd`][gsim.common.transmission_line.segmented_period_abcd]
- [`segmented_line_params`][gsim.common.transmission_line.segmented_line_params]
- [`segmented_line`][gsim.common.transmission_line.segmented_line]
- [`bragg_fraction`][gsim.common.transmission_line.bragg_fraction]

## Circuit export

The compact-model handoff to circuit simulators: the Traveling-wave
electrode as a two-port, the junction as a tabulated series-RC model
file, and the plain-numpy readers and driven-line responses that prove
the round trip. The junction model file format is specified in
`write_junction_model`.

- [`line_smatrix`][gsim.common.circuit.line_smatrix]
- [`write_touchstone`][gsim.common.circuit.write_touchstone]
- [`read_touchstone`][gsim.common.circuit.read_touchstone]
- [`sax_line_model`][gsim.common.circuit.sax_line_model]
- [`write_junction_model`][gsim.common.circuit.write_junction_model]
- [`read_junction_model`][gsim.common.circuit.read_junction_model]
- [`terminated_response`][gsim.common.circuit.terminated_response]
- [`line_driven_response`][gsim.common.circuit.line_driven_response]

## S-matrix export

An n-port S-matrix built from photonic solver runs by [`gsim.fdtd.s_matrix`][gsim.fdtd.s_matrix] or
[`gsim.meep.s_matrix`][gsim.meep.s_matrix], with exports to a SAX model and a Touchstone file.

- [`SMatrix`][gsim.common.s_matrix.SMatrix]
- [`SMatrixRun`][gsim.common.s_matrix.SMatrixRun]
- [`assemble_s_matrix`][gsim.common.s_matrix.assemble_s_matrix]

## Traveling-wave MZM figures of merit

The traveling-wave Mach-Zehnder modulator on plain arrays: the electro-optic and walk-off responses, $V_\pi L$, the
static transfer, drive range and chirp (`gsim.common.twmzm`), and the whole-device report wired from RF line parameters
and an optical bias sweep (`gsim.common.twmzm_report`). The [TW-MZM notebook](../nbs/tcad_twmzm.md) uses both.

- [`eo_response`][gsim.common.twmzm.eo_response]
- [`eo_bandwidth`][gsim.common.twmzm.eo_bandwidth]
- [`segmented_eo_response`][gsim.common.twmzm.segmented_eo_response]
- [`walkoff_bandwidth`][gsim.common.twmzm.walkoff_bandwidth]
- [`walkoff_bandwidth_dispersive`][gsim.common.twmzm.walkoff_bandwidth_dispersive]
- [`vpi_length_vcm`][gsim.common.twmzm.vpi_length_vcm]
- [`mzm_transfer`][gsim.common.twmzm.mzm_transfer]
- [`mzm_transfer_figures`][gsim.common.twmzm.mzm_transfer_figures]
- [`MZMTransferFigures`][gsim.common.twmzm.MZMTransferFigures]
- [`mzm_drive_range`][gsim.common.twmzm.mzm_drive_range]
- [`mzm_chirp`][gsim.common.twmzm.mzm_chirp]
- [`twmzm_figures_of_merit`][gsim.common.twmzm_report.twmzm_figures_of_merit]
- [`TWMZMReport`][gsim.common.twmzm_report.TWMZMReport]
- [`OpticalPhaseSweep`][gsim.common.twmzm_report.OpticalPhaseSweep]
- [`LoadedLineComparison`][gsim.common.twmzm_report.LoadedLineComparison]

## Staircase cross-section

A carrier map averaged into piecewise-constant strips and redrawn as a meshable cross-section, the representation a
mode solver with one material per region can take. Each strip carries the carrier coupling's optical permittivity or RF
conductivity.

- [`build_staircase_cross_section`][gsim.common.staircase.build_staircase_cross_section]
- [`StaircaseCrossSection`][gsim.common.staircase.StaircaseCrossSection]
- [`CarrierCoupling`][gsim.common.staircase.CarrierCoupling]
- [`OpticalStripMaterial`][gsim.common.staircase.OpticalStripMaterial]
- [`RFStripMaterial`][gsim.common.staircase.RFStripMaterial]
- [`ElectrodeSpec`][gsim.common.staircase.ElectrodeSpec]
- [`surroundings_from_section`][gsim.common.staircase.surroundings_from_section]
- [`staircase_profile`][gsim.common.staircase.staircase_profile]

## Convergence study

Check that an output quantity has stopped changing as you refine one numerical knob (cell size, resolution, mesh,
simulation duration). Run three or more refinement levels, coarsest first, declare a tolerance before looking at the
results, and pass the stacked outputs to `convergence_study`. It analyses finished runs and never starts a solver. The
numerical uncertainty it reports is the measured change between the converged and the finest level, not an extrapolated
error.

```python
import numpy as np
from gsim.common.convergence import convergence_study

cell_size_nm = [60.0, 40.0, 27.0]  # coarsest first; one finished FDTD result each
s21 = np.stack([r.s_parameters["S(o2,o1)"].values for r in results])
valid = np.stack([r.s_parameters["S(o2,o1)"].valid for r in results])

study = convergence_study(cell_size_nm, np.abs(s21), tol=0.01, valid=valid)
study.converged, study.converged_level, study.uncertainty
```

- [`convergence_study`][gsim.common.convergence.convergence_study]
- [`ConvergenceStudy`][gsim.common.convergence.ConvergenceStudy]

Limits:

- `converged` means the changes stayed within `tol`, not that they shrink: a steady drift of steps just below `tol`
  counts as converged. Check `study.contraction` (well below 1 for a decaying change) when that matters;
  `study.remaining_change_estimate` is `None` when the contraction is within 1e-6 of 1 or above.
- Every level must be sampled at the same frequencies; the helper does not interpolate. Compare the grids before
  stacking.
- Refine one knob at a time. FDTD `pml_cells` counts cells, so a smaller `cell_size_nm` at fixed `pml_cells` also thins
  the absorber; scale `pml_cells` to keep its thickness.
- A Palace adaptive sweep (default `adaptive_tol=0.02`) interpolates between solved frequencies; set `adaptive_tol=0`
  for a mesh study. For Palace AMR passes, [`refinement_convergence`][gsim.palace.refinement_convergence] tabulates the
  error norm per pass.

## Feature Selective Validation (FSV)

Score how well the shapes of two curves over the same axis agree, for example one coupler's transmission from two
solvers. `fsv_comparison` returns the amplitude, feature and global difference measures (ADM, FDM, GDM), each with its
mean, confidence category, Grade and Spread; lower is better. FSV is a graded comparison, not a pass/fail test, and the
order of the two curves does not matter.

```python
import numpy as np
from gsim.common.fsv import fsv_comparison

f_fdtd = fdtd_result.frequency_hz  # uniform in wavelength, so not in frequency
f = np.linspace(f_fdtd.min(), f_fdtd.max(), f_fdtd.size)
s21_fdtd = np.abs(fdtd_result.s_parameters["S(o2,o1)"].values)
t_fdtd = np.interp(f, f_fdtd[::-1], s21_fdtd[::-1])

c = 299792458.0  # m/s, exact
# The Meep grid is uniform in frequency.
f_meep = c / (np.asarray(meep_result.wavelengths) * 1e-6)
t_meep = np.abs(np.asarray(meep_result.s_params["S21"]))

cmp = fsv_comparison(t_fdtd, t_meep, x1=f, x2=f_meep)
cmp.gdm.mean, cmp.gdm.mean_category, cmp.gdm.grade, cmp.gdm.spread
```

gsim implements FSV as IEEE Std 1597.1-2008 clause 6 specifies, with IEEE Std 1597.2-2010 clause 7 for the steps
1597.1 leaves open; the choices neither standard fixes are listed in the `gsim.common.fsv` reference. Grade and Spread
count categories until the cumulative fraction exceeds the threshold (0 < threshold < 1). `visual_scale(x)` maps a
value onto the 1 to 6 visual scale of 1597.1 Table 4, and `FSVMeasure.visual_scale` gives it for a measure's mean. On the
worked example of 1597.2 Annex H, gsim reproduces the published forty-percent points and breakpoint exactly and the
published ADM (0.63 against 0.62) and GDM (0.83 against 0.80); the FDM is 0.43 against the published 0.39, a gap that
none of the readings of the open steps we tried closes. gsim has not been checked against IEEE Std 1597.1-2022, and
scores can differ from other FSV tools on the same data.

- [`fsv_comparison`][gsim.common.fsv.fsv_comparison]
- [`FSVComparison`][gsim.common.fsv.FSVComparison]
- [`FSVMeasure`][gsim.common.fsv.FSVMeasure]
- [`visual_scale`][gsim.common.fsv.visual_scale]

Limits:

- Each curve needs at least 26 points in the shared x range (Meep's default `num_freqs=11` is too few); only that
  overlap is compared.
- x must be uniformly spaced to 1 %. FDTD grids are uniform in wavelength and Meep grids in frequency, so resample one,
  as above; for a log sweep pass `log10(f)`.
- FSV compares real curves as given. Choose |S|, dB or unwrapped phase yourself; scores differ between scales.

References: IEEE Std 1597.1-2008, clause 6, and IEEE Std 1597.2-2010, clause 7 and Annex H. Secondary: J. Bongiorno and
A. Mariscotti, *Electronics* 11, 2532 (2022), [doi:10.3390/electronics11162532](https://doi.org/10.3390/electronics11162532);
A. Duffy and A. Orlandi, *ACES Journal* 21(2), 164–172 (2006),
[open copy](https://journals.riverpublishers.com/index.php/ACES/article/view/16497).

## Validation record

Keep what a validation exercise showed, and on what evidence, in one file: the intended use, acceptance criteria
declared before comparing, the validated range, the reference data's source and digest, the FSV comparisons and
convergence studies, and the solver and inputs. The record evaluates each criterion as met, not met or not evaluated and
lists the ones not met or not evaluated as caveats. It gives no overall verdict, so `if record.caveats:` is your gate.
The fields follow the NASA-STD-7009B requirements for those themes, listed in the `gsim.common.validation_record`
reference. The record is evidence for a credibility assessment, not the assessment.

A record is self-attested. Reading it checks that the stored summaries agree with the embedded results, which catches
edits and corruption, but nothing in the file proves the results came from a solver run. Only the reference digest ties
a record to data: recompute it with `reference_digest` from the reference data you hold.

```python
from gsim.common.validation_record import (
    Comparison,
    ConvergenceCriterion,
    ConvergenceEntry,
    FSVCriterion,
    OutputQuantity,
    RangeAxis,
    Reference,
    SolverInfo,
    ValidationRecord,
    read_validation_record,
    reference_digest,
    write_validation_record,
)
from gsim.hashing import compute_dir_digest

# cmp, study, t_meep and f_meep come from the two sections above;
# the solver version and input digest are read as described in the module reference.
solver_version = "..."  # for example the job's solver_version
input_digest = compute_dir_digest("path/to/the/input/bundle")

record = ValidationRecord(
    name="Coupler |S21|, FDTD against Meep",
    intended_use="Transmission of the coupler across the C band, to choose its length.",
    quantities=[OutputQuantity(name="s21", unit="1", definition="|S(o2,o1)|")],
    criteria=[
        FSVCriterion(quantity="s21", measure="gdm", statistic="grade", limit=2),
        ConvergenceCriterion(
            quantity="s21", condition="uncertainty", bound=0.01, change="absolute"
        ),
    ],
    validated_range=[
        RangeAxis(name="frequency", unit="Hz", low=cmp.x[0], high=cmp.x[-1])
    ],
    references=[
        Reference(
            label="meep",
            kind="simulation",
            source="Meep run, same layout",
            digest=reference_digest(t_meep, x=f_meep),
        )
    ],
    comparisons=[
        Comparison(quantity="s21", reference="meep", fsv=cmp, axis="frequency")
    ],
    convergence=[
        ConvergenceEntry(
            quantity="s21", parameter="cell_size", parameter_unit="nm", study=study
        )
    ],
    solver=SolverInfo(name="FDTD", version=solver_version, input_digest=input_digest),
)
write_validation_record("coupler_record.json", record)
[(o.status, o.statement) for o in read_validation_record("coupler_record.json").caveats]
```

- [`ValidationRecord`][gsim.common.validation_record.ValidationRecord]
- [`write_validation_record`][gsim.common.validation_record.write_validation_record]
- [`read_validation_record`][gsim.common.validation_record.read_validation_record]
- [`reference_digest`][gsim.common.validation_record.reference_digest]
- [`CriterionOutcome`][gsim.common.validation_record.CriterionOutcome]

Limits:

- The record stores a digest of the reference data, not the data. It does embed the FSV pointwise measures and working
  grid, which show where and by how much the curves differ.
- An asserted criterion is your claim, not a check: the record cannot recompute tolerances or interval overlap, and it
  labels such outcomes as asserted.
- gsim fills in only its own version. How to read the solver version and the input digest for each backend is in the
  module reference.

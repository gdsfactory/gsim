"""Palace API module for EM simulation with gdsfactory.

This module provides a comprehensive API for setting up and running
electromagnetic simulations using the Palace solver with gdsfactory components.

Features:
    - Problem-specific simulation classes (DrivenSim, EigenmodeSim,
      ElectrostaticSim, MagnetostaticSim, BoundaryModeSim)
    - Layer stack extraction from PDK
    - Lumped-port geometry (inplane, gap, interlayer, CPW)
    - Mesh generation with quality presets
    - Palace config file generation

Usage:
    from gsim.palace import DrivenSim

    # Create and configure simulation
    sim = DrivenSim()
    sim.set_geometry(component)
    sim.set_stack()
    sim.set_airbox(margin_x=120.0, margin_above=120.0, margin_below=20.0)
    sim.add_cpw_port("o1", layer="topmetal2", s_width=10, gap_width=6)
    sim.set_driven(fmin=1e9, fmax=100e9)

    # Generate mesh and run
    sim.set_output_dir("./sim")
    sim.mesh(preset="fine")
    results = sim.run()
"""

from __future__ import annotations

from functools import partial

# Common components (shared with FDTD)
from gsim.common import Geometry, LayerStack, Stack

# Stack utilities (from common, shared with FDTD)
from gsim.common.stack import (
    MATERIALS_DB,
    Layer,
    MaterialProperties,
    StackLayer,
    extract_from_pdk,
    extract_layer_stack,
    get_material_properties,
    get_stack,
    load_stack_yaml,
    parse_layer_stack,
    plot_stack,
    print_stack,
    print_stack_table,
)
from gsim.gcloud import RunResult, print_job_summary, register_result_parser
from gsim.gcloud import run_simulation as _run_simulation

# New simulation classes (composition, no inheritance)
from gsim.palace.boundarymode import BoundaryModeSim

# Capacitance matrices of electrostatic runs
from gsim.palace.capacitance import CapacitanceMatrices, load_capacitance

# Palace AC circuit synthesis, the EM-to-circuit fit and S/Z/Y conversions
from gsim.palace.circuit import (
    CircuitSynthesis,
    RLCFit,
    VectorFit,
    differential_impedance,
    fit_rlc,
    initial_guess_rlc,
    is_complete,
    load_circuit_synthesis,
    s_to_y,
    s_to_z,
    y_to_s,
    y_to_z,
    z_rlc,
    z_to_s,
    z_to_y,
)
from gsim.palace.driven import DrivenSim
from gsim.palace.eigenmode import EigenmodeSim
from gsim.palace.electrostatic import ElectrostaticSim

# Memory and time estimate of a run, before it is submitted
from gsim.palace.estimate import ResourceEstimate, estimate_resources

# Visualization
from gsim.palace.field_viz import (
    extract_streamplot_inputs_2d,
    plot_fields_2d,
    resolve_physical_groups,
)

# Field-visualization (NaN-free direct mesh rendering)
from gsim.palace.fields import (
    BoundaryFieldData,
    SelectorContext,
    VolumeFieldData,
    activate_vector_component,
    build_selector_context,
    extract_axis_slice,
    extract_boundary_cells,
    extract_plane_slice,
    extract_slice_contours,
    load_boundary_field_data,
    load_field_context,
    load_volume_field_data,
    plot_boundary_field,
    plot_volume_contours,
    plot_volume_slice,
    resolve_boundary_type_attributes,
    resolve_entity_attributes,
    resolve_scalar_field,
)

# Inductance matrix of magnetostatic runs
from gsim.palace.inductance import InductanceMatrix, load_inductance

# Inductance extraction (magnetostatic)
from gsim.palace.magnetostatic import MagnetostaticSim

# Material resolution with dispersion
from gsim.palace.materials import resolve_palace_materials_at_frequency

# Mesh utilities
from gsim.palace.mesh import (
    MeshConfig,
    MeshResult,
    generate_mesh,
)
from gsim.palace.mesh.nets import Net, Nets, extract_nets
from gsim.palace.mesh.validation import check_lumped_port_contact

# Saved boundary-mode fields, and the line parameters they carry
from gsim.palace.mode_fields import (
    BoundaryModeField,
    load_boundary_mode_field,
    load_port_mode_fields,
)

# Models (new submodule)
from gsim.palace.models import (
    BoundaryModeConfig,
    BoundaryModeSolverConfig,
    CPWPortConfig,
    CrossSectionPlaneConfig,
    CurrentSourceConfig,
    DrivenConfig,
    DrivenSolverConfig,
    EigenmodeConfig,
    EigenmodeSolverConfig,
    ElectrostaticConfig,
    ElectrostaticSolverConfig,
    GeometryConfig,
    LinearSolverConfig,
    MagnetostaticConfig,
    MagnetostaticSolverConfig,
    MaterialConfig,
    MeshGrading,
    NumericalConfig,
    PECBlockConfig,
    PortConfig,
    SimulationResult,
    SolverConfig,
    SuperconductorConfig,
    SymmetryPlaneConfig,
    TerminalConfig,
    TransientConfig,
    TwoTerminalPortConfig,
    ValidationResult,
    WavePortConfig,
)
from gsim.palace.plane_section import plot_plane_section

# Port utilities
from gsim.palace.ports import (
    PalacePort,
    PortGeometry,
    PortType,
    configure_cpw_port,
    configure_gap_port,
    configure_inplane_port,
    configure_interlayer_port,
    configure_two_terminal_port,
    configure_via_port,
    extract_ports,
)
from gsim.palace.postprocessing import add_domain_energy_postprocessing

# Results utilities
from gsim.palace.results import (
    SParam,
    SParams,
    get_port_map,
    load_fields,
    load_refinement_history,
    load_sparams,
    refinement_convergence,
)

# Runtime / binary resolution (self-contained; can auto-download a Palace CPU runtime)
from gsim.palace.runtime import (
    install_palace_runtime,
    local_abort_report,
    require_palace_binary,
    resolve_palace_binary,
    resolve_palace_library_dir,
)

# Mixed-mode and time-domain analysis for multi-port networks
from gsim.palace.signal_integrity import (
    check_network,
    complete_network,
    differential_delay,
    gap_arrival,
    interpolate_complex,
    line_network,
    tdr,
)

# Terminal (multi-pin) port S-parameters from modal S-parameters
from gsim.palace.terminal import (
    currents_from_reaction,
    degenerate_mode_groups,
    modal_to_terminal_s,
    terminal_to_modal_s,
    uniform_line_modal_s,
)

# Terminal (multi-pin) wave ports: layout, modal S assembly, terminal S
from gsim.palace.terminal_ports import (
    LumpedTerminal,
    ModalRun,
    PortModes2D,
    TerminalPortSpec,
    align_gauge,
    build_terminal_s,
    declare_terminal_paths,
    load_modal_run,
    mixed_mode,
    modal_s_from_runs,
    port_mode_reference_voltages,
    port_modes_2d,
    port_terminal_matrices,
    short_terminals,
    terminal_paths,
    terminal_s,
)
from gsim.viz import (
    close_interactive_view,
    close_interactive_views,
    interactive_mode,
    plot_cross_section,
    plot_mesh,
    set_interactive_mode,
    set_trame_backend,
)

__all__ = [
    "MATERIALS_DB",
    "BoundaryFieldData",
    "BoundaryModeConfig",
    "BoundaryModeField",
    "BoundaryModeSim",
    "BoundaryModeSolverConfig",
    "CPWPortConfig",
    "CapacitanceMatrices",
    "CircuitSynthesis",
    "CrossSectionPlaneConfig",
    "CurrentSourceConfig",
    "DrivenConfig",
    "DrivenSim",
    "DrivenSolverConfig",
    "EigenmodeConfig",
    "EigenmodeSim",
    "EigenmodeSolverConfig",
    "ElectrostaticConfig",
    "ElectrostaticSim",
    "ElectrostaticSolverConfig",
    "Geometry",
    "GeometryConfig",
    "InductanceMatrix",
    "Layer",
    "LayerStack",
    "LinearSolverConfig",
    "LumpedTerminal",
    "MagnetostaticConfig",
    "MagnetostaticSim",
    "MagnetostaticSolverConfig",
    "MaterialConfig",
    "MaterialProperties",
    "MeshConfig",
    "MeshGrading",
    "MeshResult",
    "ModalRun",
    "Net",
    "Nets",
    "NumericalConfig",
    "PECBlockConfig",
    "PalacePort",
    "PortConfig",
    "PortGeometry",
    "PortModes2D",
    "PortType",
    "RLCFit",
    "ResourceEstimate",
    "SParam",
    "SParams",
    "SelectorContext",
    "SimulationResult",
    "SolverConfig",
    "Stack",
    "StackLayer",
    "SuperconductorConfig",
    "SymmetryPlaneConfig",
    "TerminalConfig",
    "TerminalPortSpec",
    "TransientConfig",
    "TwoTerminalPortConfig",
    "ValidationResult",
    "VectorFit",
    "VolumeFieldData",
    "WavePortConfig",
    "activate_vector_component",
    "add_domain_energy_postprocessing",
    "align_gauge",
    "build_selector_context",
    "build_terminal_s",
    "check_lumped_port_contact",
    "check_network",
    "close_interactive_view",
    "close_interactive_views",
    "complete_network",
    "configure_cpw_port",
    "configure_gap_port",
    "configure_inplane_port",
    "configure_interlayer_port",
    "configure_two_terminal_port",
    "configure_via_port",
    "currents_from_reaction",
    "declare_terminal_paths",
    "degenerate_mode_groups",
    "differential_delay",
    "differential_impedance",
    "estimate_resources",
    "extract_axis_slice",
    "extract_boundary_cells",
    "extract_from_pdk",
    "extract_layer_stack",
    "extract_nets",
    "extract_plane_slice",
    "extract_ports",
    "extract_slice_contours",
    "extract_streamplot_inputs_2d",
    "fit_rlc",
    "gap_arrival",
    "generate_mesh",
    "get_material_properties",
    "get_port_map",
    "get_stack",
    "initial_guess_rlc",
    "install_palace_runtime",
    "interactive_mode",
    "interpolate_complex",
    "is_complete",
    "line_network",
    "load_boundary_field_data",
    "load_boundary_mode_field",
    "load_capacitance",
    "load_circuit_synthesis",
    "load_field_context",
    "load_fields",
    "load_inductance",
    "load_modal_run",
    "load_port_mode_fields",
    "load_refinement_history",
    "load_sparams",
    "load_stack_yaml",
    "load_volume_field_data",
    "local_abort_report",
    "mixed_mode",
    "modal_s_from_runs",
    "modal_to_terminal_s",
    "parse_layer_stack",
    "plot_boundary_field",
    "plot_cross_section",
    "plot_fields_2d",
    "plot_mesh",
    "plot_plane_section",
    "plot_stack",
    "plot_volume_contours",
    "plot_volume_slice",
    "port_mode_reference_voltages",
    "port_modes_2d",
    "port_terminal_matrices",
    "print_job_summary",
    "print_stack",
    "print_stack_table",
    "refinement_convergence",
    "require_palace_binary",
    "resolve_boundary_type_attributes",
    "resolve_entity_attributes",
    "resolve_palace_binary",
    "resolve_palace_library_dir",
    "resolve_palace_materials_at_frequency",
    "resolve_physical_groups",
    "resolve_scalar_field",
    "run_simulation",
    "s_to_y",
    "s_to_z",
    "set_interactive_mode",
    "set_trame_backend",
    "short_terminals",
    "tdr",
    "terminal_paths",
    "terminal_s",
    "terminal_to_modal_s",
    "uniform_line_modal_s",
    "y_to_s",
    "y_to_z",
    "z_rlc",
    "z_to_s",
    "z_to_y",
]


def _parse_palace_result(run_result: RunResult) -> SParams | dict:
    """Parse Palace cloud results into SParams."""
    from gsim.palace.results import load_sparams

    try:
        return load_sparams(run_result.files)
    except FileNotFoundError:
        return run_result.files


register_result_parser("palace", _parse_palace_result)

# Palace-specific run_simulation with job_type preset
run_simulation = partial(_run_simulation, job_type="palace")

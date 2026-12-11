"""Palace configuration file generation.

This module handles generating Palace config.json and collecting mesh statistics.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import gmsh
import numpy as np

from gsim.palace._superconductor import superconductor_boundaries
from gsim.palace.mesh.floquet import periodic_boundary_config
from gsim.palace.mesh.gmsh_utils import gmsh_options, mesh_hash
from gsim.palace.mesh.metadata import (
    tetrahedral_topology,
    update_field_dofs,
    write_metadata,
)
from gsim.palace.mesh.quality import tetrahedron_distortion
from gsim.palace.models.solver import _ESTIMATOR_KEYS
from gsim.palace.ports.config import PortType
from gsim.palace.ports.modes import (
    PORT_MODES_FILENAME,
    PortModeEntry,
    same_face_pairs,
    write_port_modes,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gsim.common.stack import LayerStack
    from gsim.palace._superconductor import SuperconductorConfig
    from gsim.palace.models import (
        BoundaryModeConfig,
        DrivenConfig,
        EigenmodeConfig,
        ElectrostaticConfig,
        MagnetostaticConfig,
        NumericalConfig,
        RefinementConfig,
        SolverConfig,
    )
    from gsim.palace.models.ports import ImpedanceBoundaryConfig, TerminalConfig
    from gsim.palace.ports.config import PalacePort
    from gsim.palace.terminals import ResolvedTerminal


# Deprecated ``hints`` keys and the keyword argument that replaced each.
_DEPRECATED_HINT_KEYWORDS = {
    "_impedance_boundaries": "impedance_boundaries",
    "_metallic_boundaries": "metallic_boundaries",
    "_conductor_boundary": "conductor_boundary",
    "_mode_postprocessing": "mode_postprocessing",
    "_cross_section_axis": "cross_section_axis",
}


def _split_hints(
    hints: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split hints into JSON entries and values for deprecated private keys.

    Other ``_``-prefixed keys were never read and are still dropped.

    Returns:
        The entries to merge into the JSON, and the deprecated values by the
        name of the keyword argument that replaced them.
    """
    extras = {k: v for k, v in (hints or {}).items() if not k.startswith("_")}
    deprecated = {
        keyword: hints[key]
        for key, keyword in _DEPRECATED_HINT_KEYWORDS.items()
        if hints and key in hints
    }
    if deprecated:
        names = ", ".join(sorted(deprecated))
        warnings.warn(
            f"Passing private keys in hints is deprecated; use the keyword "
            f"arguments {names}.",
            DeprecationWarning,
            # Name the caller, through write_config or not.
            skip_file_prefixes=(str(Path(__file__).parent),),
        )
    return extras, deprecated


def _solver_block(
    numerical_config: SolverConfig | NumericalConfig | None,
    simulation_type: str,
) -> dict[str, object]:
    """Build the Palace ``Solver`` block, using the class defaults of the problem.

    Without ``numerical_config`` the defaults are those of the simulation
    type's solver class, so boundary mode writes ``MGMaxLevels`` 1 (multigrid
    off). A supplied config keeps what it sets, but a boundary-mode run whose
    config leaves ``mg_max_levels`` unset also gets 1, not the generic 100.
    """
    from gsim.palace.models.numerical import NumericalConfig
    from gsim.palace.models.solver import (
        _BOUNDARY_MODE_LINEAR_DEFAULTS,
        BoundaryModeSolverConfig,
        EigenmodeSolverConfig,
        MagnetostaticSolverConfig,
        SolverConfig,
    )

    if numerical_config is None:
        defaults: SolverConfig = (
            EigenmodeSolverConfig()
            if simulation_type == "eigenmode"
            else MagnetostaticSolverConfig()
            if simulation_type == "magnetostatic"
            else BoundaryModeSolverConfig()
            if simulation_type == "boundarymode"
            else SolverConfig()
        )
        return dict(defaults.to_solver_config())

    solver_conf = dict(numerical_config.to_solver_config())
    if simulation_type == "boundarymode":
        if isinstance(numerical_config, NumericalConfig):
            explicit = numerical_config.model_fields_set
        else:
            explicit = numerical_config.linear.model_fields_set
        if "mg_max_levels" not in explicit:
            linear = cast("dict[str, Any]", solver_conf["Linear"])
            linear["MGMaxLevels"] = _BOUNDARY_MODE_LINEAR_DEFAULTS["mg_max_levels"]
    return solver_conf


def _resolve_impedance_boundaries(
    raw: list[ImpedanceBoundaryConfig] | None,
    groups: dict,
) -> list[dict[str, object]]:
    """Resolve impedance boundary configs into Palace format entries.

    For interface-based entries (layer_a + layer_b), looks up the interface
    physical group and divides absolute values by the stored curve length.
    For attribute-based entries, uses the values as-is.

    Returns:
        List of dicts suitable for the Palace ``Impedance`` boundary section.
    """
    from gsim.palace.models.ports import ImpedanceBoundaryConfig

    if not raw:
        return []

    entries: list[dict[str, object]] = []
    for ib in raw:
        if not isinstance(ib, ImpedanceBoundaryConfig):
            continue

        if ib.attributes is not None:
            # Attribute-based: use values directly (already per-unit-length).
            entry: dict[str, object] = {
                "Attributes": sorted(ib.attributes),
            }
            if ib.resistance is not None:
                entry["Rs"] = ib.resistance
            if ib.inductance is not None:
                entry["Ls"] = ib.inductance
            if ib.capacitance is not None:
                entry["Cs"] = ib.capacitance
            entries.append(entry)
            continue

        # Interface-based: look up the interface physical group.
        candidates = [
            f"interface_{ib.layer_a}_{ib.layer_b}",
            f"interface_{ib.layer_b}_{ib.layer_a}",
        ]
        group_info = None
        for name in candidates:
            info = groups.get("interface_surfaces", {}).get(name)
            if info is not None:
                group_info = info
                break

        if group_info is None:
            logger.warning(
                "Impedance boundary interface '%s' / '%s' not found in mesh. "
                "Available interfaces: %s",
                ib.layer_a,
                ib.layer_b,
                ", ".join(sorted(groups.get("interface_surfaces", {}).keys())),
            )
            continue

        entry: dict[str, object] = {
            "Attributes": [group_info["phys_group"]],
        }

        # Convert absolute values to per-unit-length using the stored length.
        length_um = group_info.get("length_um", 0.0)
        if length_um <= 0.0:
            logger.warning(
                "Interface '%s' / '%s' has zero or unknown length; "
                "using absolute values directly.",
                ib.layer_a,
                ib.layer_b,
            )
            length_um = 1.0  # fallback: treat as 1 um

        length_m = length_um * 1e-6
        if ib.resistance is not None:
            entry["Rs"] = ib.resistance / length_m
        if ib.inductance is not None:
            entry["Ls"] = ib.inductance / length_m
        if ib.capacitance is not None:
            entry["Cs"] = ib.capacitance / length_m

        entries.append(entry)

    return entries


def _section_attributes(section: object) -> set[int]:
    """Every integer under an ``Attributes`` key of a section, at any depth."""
    found: set[int] = set()
    if isinstance(section, dict):
        for key, value in section.items():
            if key == "Attributes" and isinstance(value, list):
                found.update(int(a) for a in value if isinstance(a, int))
            else:
                found.update(_section_attributes(value))
    elif isinstance(section, list):
        for item in section:
            found.update(_section_attributes(item))
    return found


def _check_superconductor_overlap(
    boundaries: dict[str, Any],
    user_impedance: list[dict[str, object]],
    attributes: set[int],
    *,
    moved_to_pec: set[int],
) -> None:
    """Refuse a superconducting surface that another boundary also claims.

    Palace takes one boundary condition per surface attribute. The attributes
    of the superconducting layers were taken out of ``Conductivity`` and
    ``PEC``; what is left to overlap is a user ``Impedance`` entry or an
    attribute claimed by a port, a wall or a plane.

    Args:
        boundaries: The boundary sections built so far.
        user_impedance: The interface or attribute ``Impedance`` entries.
        attributes: The attributes of the superconducting layers.
        moved_to_pec: Superconducting attributes put in ``PEC`` on purpose
            (a boundary-mode run with perfect-conductor conductors).

    Raises:
        ValueError: If an attribute is claimed twice.
    """
    for key, section in [*boundaries.items(), ("Impedance", user_impedance)]:
        claimed = _section_attributes(section)
        if key == "PEC":
            claimed -= moved_to_pec
        if overlap := claimed & attributes:
            raise ValueError(
                f"The surface attributes {sorted(overlap)} of a superconducting "
                f"layer also appear under Boundaries.{key}. A surface takes one "
                "boundary condition: remove the other entry or "
                "the superconductor setting."
            )


def _electrostatic_net_boundaries(
    groups: dict, resolved_terminals: list[ResolvedTerminal] | None
) -> dict[str, Any]:
    """Terminal and Ground entries of an electrostatic mesh with a group per net.

    Each terminal drives the physical groups of its nets: the conductor shells,
    planar conductor surfaces and via boundary faces of exactly those nets.
    Every other conductor, planar-conductor, PEC-block and via-boundary group is
    Ground, so the Terminal and Ground attributes never overlap.

    Args:
        groups: The mesh groups, with ``groups["nets"]`` from the net split.
        resolved_terminals: The terminals resolved to net positions, in the
            order of the Palace terminal indices (from 1).

    Raises:
        ValueError: If there are no resolved terminals, a terminal names a net
            that is not in the mesh, or a terminal ends up with no surface.
    """
    if not resolved_terminals:
        raise ValueError(
            "The mesh has one physical group per net, so the terminals must be "
            "resolved to nets; pass resolved_terminals (ElectrostaticSim does)."
        )
    nets = groups["nets"]
    terminal_entries: list[dict[str, object]] = []
    used: set[int] = set()
    for index, terminal in enumerate(resolved_terminals, start=1):
        bad = [k for k in terminal.nets if not 0 <= k < len(nets)]
        if bad:
            raise ValueError(
                f"Terminal '{terminal.name}' refers to net position {bad[0]}, but "
                f"the mesh has {len(nets)} nets. Run mesh() again."
            )
        attributes = sorted(
            {pg for k in terminal.nets for pg in nets[k]["phys_groups"]}
        )
        if not attributes:
            names = ", ".join(repr(nets[k]["name"]) for k in terminal.nets)
            raise ValueError(
                f"Terminal '{terminal.name}' has no surfaces to drive: its nets "
                f"({names}) have no conductor or via faces in the mesh."
            )
        terminal_entries.append({"Index": index, "Attributes": attributes})
        used.update(attributes)

    every: set[int] = set()
    for section in ("conductor_surfaces", "pec_surfaces"):
        every.update(info["phys_group"] for info in groups.get(section, {}).values())
    for pgs in groups.get("via_boundary_surfaces", {}).values():
        every.update(pgs)
    boundaries: dict[str, Any] = {"Terminal": terminal_entries}
    if ground := sorted(every - used):
        boundaries["Ground"] = {"Attributes": ground}
    return boundaries


def check_model_name(model_name: str) -> str:
    """Return ``model_name`` if it is a plain name for files in the sim directory.

    It names ``<model_name>.msh`` and ``output/<model_name>``, the directory a
    local run clears before Palace writes to it. So it must not be empty, ``.``,
    ``..``, or contain a path separator, any of which would point that directory
    at the simulation directory itself or outside it.

    Raises:
        ValueError: If ``model_name`` is not a plain name.
    """
    if model_name in {"", ".", ".."} or any(
        sep in model_name for sep in ("/", "\\", ":")
    ):
        raise ValueError(
            f"model_name must be a plain file name, not {model_name!r}: no path "
            "separators, and not empty, '.' or '..'."
        )
    return model_name


def output_subdir(model_name: str) -> Path:
    """Where Palace writes its tables, relative to the simulation directory.

    Raises:
        ValueError: If ``model_name`` is not a plain name.
    """
    return Path("output") / check_model_name(model_name)


#: Physical axis (0=x, 1=y, 2=z) behind each of the mesh's x, y and z, for a
#: cross-section whose plane normal is the key. The native 2D mesh puts the
#: in-plane coordinate on mesh x, the vertical one on mesh y and the
#: propagation direction (the plane normal) on mesh z.
_SECTION_FRAME_AXES: dict[str, tuple[int, int, int]] = {
    "x": (1, 2, 0),  # x=<v> plane: mesh (x, y, z) = (y, z, x)
    "y": (0, 2, 1),  # y=<v> plane: mesh (x, y, z) = (x, z, y)
}
_TENSOR_KEYS = ("permittivity", "permeability", "conductivity", "loss_tangent")


def _to_section_frame(props: dict[str, Any], axis: str) -> dict[str, Any]:
    """Write a material's diagonal tensors in the 2D mesh's own axes.

    Palace reads a tensor in the frame of the mesh file. A native 2D
    cross-section is meshed with the in-plane coordinate on mesh x, the
    vertical coordinate on mesh y and the propagation direction on mesh z, so
    a ``[xx, yy, zz]`` given in layout axes has to be re-ordered: ``(yy, zz,
    xx)`` for an ``x=...`` plane and ``(xx, zz, yy)`` for a ``y=...`` plane.
    Scalars are unchanged.

    Args:
        props: Material properties in layout axes (not modified).
        axis: Normal of the cross-section plane.

    Returns:
        The properties with every three-component tensor re-ordered.

    Raises:
        ValueError: For ``material_axes`` other than the identity, whose
            frame change is not implemented.
    """
    order = _SECTION_FRAME_AXES.get(axis)
    if order is None:
        return props
    axes = props.get("material_axes")
    if axes is not None and not np.allclose(np.asarray(axes, dtype=float), np.eye(3)):
        raise ValueError(
            "material_axes other than the identity are not supported on a "
            "BoundaryMode cross-section yet: the tensor would have to be "
            "rotated into the mesh frame."
        )
    out = dict(props)
    for key in _TENSOR_KEYS:
        value = props.get(key)
        if isinstance(value, list | tuple) and len(value) == 3:
            out[key] = [value[i] for i in order]
    return out


def _voltage_path(points: Sequence[Sequence[float]]) -> list[list[float]]:
    """A wave-port ``VoltagePath`` in mesh units (um, as the 2D mode paths are)."""
    return [[float(c) for c in point] for point in points]


def _multimode_entries(
    multimode: list[tuple[int, PalacePort, int]],
    first_free_index: int,
    wave_ports: list[dict[str, object]],
    ports: list[PalacePort],
    stack: LayerStack | None = None,
) -> list[PortModeEntry]:
    """Add the observation entries of the multimode wave ports to ``wave_ports``.

    The active entry of every multimode port is already in ``wave_ports`` with
    the port's own index. Each further mode of the port becomes an entry on
    the same boundary attribute with ``"Active": false`` and an index after
    all the ports, so the active entry has the lowest index of its face
    (Palace refuses an active port on an attribute an earlier entry took).

    Args:
        multimode: ``(port index, port, boundary attribute)`` of each multimode
            port, in port order.
        first_free_index: The first index after all ports.
        wave_ports: The ``WavePort`` entries so far; extended in place.
        ports: Every port of the simulation.
        stack: The layer stack. With it, ports at one centre and
            orientation are on one face only where their generated faces
            overlap, so ports on layers that do not overlap in z are
            separate faces. Without it the centre and orientation decide.

    Returns:
        The map from Palace index to (port, mode, active), in index order.

    Raises:
        ValueError: If two wave ports are on one face.
    """
    if not multimode:
        return []
    if stack is None:
        faces = [
            (p.name, (float(p.center[0]), float(p.center[1])), float(p.orientation))
            for p in ports
            if p.port_type == PortType.WAVEPORT
        ]
        pairs = same_face_pairs(faces)
    else:
        from gsim.palace.mesh.geometry import same_surface_pairs

        pairs = same_surface_pairs(ports, stack)
    if pairs:
        first, second = pairs[0]
        raise ValueError(
            f"Wave ports {first!r} and {second!r} are on the same face. A "
            "multimode wave port holds all the modes of its face; declare one "
            "port per face and list the modes with modes=..."
        )
    rows: list[PortModeEntry] = []
    attrs_by_port = {number: attr for number, _, attr in multimode}
    next_index = first_free_index
    extras: list[PortModeEntry] = []
    for number, port, attribute in multimode:
        rows.append(
            PortModeEntry(
                index=number,
                port=port.name,
                portnumber=number,
                mode=port.mode,
                active=True,
                excited=port.excited,
                attributes=(attribute,),
            )
        )
        template = next(
            e for e in wave_ports if e["Index"] == number and e.get("Mode") == port.mode
        )
        for mode in port.modes:
            if mode == port.mode:
                continue
            excited = bool(port.excited and port.excite_modes == "all")
            entry: dict[str, object] = {
                "Index": next_index,
                "Mode": mode,
                "Offset": port.offset,
                "Excitation": next_index if excited else False,
                "Attributes": [attrs_by_port[number]],
                "Active": False,
            }
            for key in (
                "SolverType",
                "EigenTol",
                "KSPTol",
                "MaxSize",
                "Verbose",
                "MaxIts",
                "ComplexCoarseSolve",
            ):
                if key in template:
                    entry[key] = template[key]
            if pilot := port.pilot_paths.get(mode):
                entry["VoltagePath"] = _voltage_path(pilot)
            wave_ports.append(entry)
            extras.append(
                PortModeEntry(
                    index=next_index,
                    port=port.name,
                    portnumber=number,
                    mode=mode,
                    active=False,
                    excited=excited,
                    attributes=(attrs_by_port[number],),
                )
            )
            next_index += 1
    return sorted([*rows, *extras], key=lambda row: row.index)


# Without AMR nothing reads the indicator precisely, so a loose tolerance is
# enough. With AMR it drives refinement, so Palace's defaults apply.
_ESTIMATOR_DEFAULTS_AMR_OFF: Mapping[str, float | int | bool] = {"EstimatorTol": 1e-2}
_ESTIMATOR_DEFAULTS_AMR_ON: Mapping[str, float | int | bool] = {}


def _resolve_estimator_settings(
    linear: dict[str, Any], refinement: RefinementConfig
) -> None:
    """Fill unset error estimator keys in ``linear`` by AMR state, in place.

    Explicit values win key by key. All estimator keys are re-appended in
    Palace's read order so the written bytes do not depend on which were set.
    """
    amr_on = refinement.max_its > 0
    defaults = _ESTIMATOR_DEFAULTS_AMR_ON if amr_on else _ESTIMATOR_DEFAULTS_AMR_OFF
    for key in _ESTIMATOR_KEYS:
        value = linear.pop(key, defaults.get(key))
        if value is not None:
            linear[key] = value
    if amr_on and linear.get("EstimatorMaxIts") == 0:
        logger.warning(
            "estimator_max_iterations=0 with AMR on (refinement max_its=%d): "
            "Palace's error indicator is not computed, so refinement follows "
            "field energy instead of error and will not stop at refinement tol.",
            refinement.max_its,
        )


def _surface_current_direction(port: PalacePort) -> str:
    """The signed cardinal Palace ``Direction`` of a source sheet (``+X``...)."""
    direction = port.direction.upper()
    return direction if direction.startswith("-") else f"+{direction}"


def _magnetostatic_boundaries(
    groups: dict,
    ports: list[PalacePort],
    conductor_attrs: list[int],
    pec_attrs: list[int],
) -> dict[str, Any]:
    """``PEC`` and ``SurfaceCurrent`` boundaries of a magnetostatic solve.

    Palace models conductors only as perfect conductors here, so every
    conductor surface, PEC surface and via side wall is PEC: without the via
    walls a loop that drops through a via would be open. Each current source
    is one ``SurfaceCurrent`` sheet, with ``Index`` in the order the sources
    were added. The outer wall is left to the ``_metallic_boundaries`` hint.

    Raises:
        ValueError: If a port is not a current source, a source has no sheet
            in the mesh, or a sheet is also a PEC attribute.
    """
    pec = set(conductor_attrs) | set(pec_attrs)
    for via_groups in groups.get("via_boundary_surfaces", {}).values():
        pec.update(via_groups)

    surface_currents: list[dict[str, object]] = []
    for index, port in enumerate(ports, start=1):
        if port.port_type != PortType.SURFACE_CURRENT:
            raise ValueError(
                f"Port {port.name!r} is not a current source; a magnetostatic "
                "solve takes only current sources (add_current_source)."
            )
        sheet = groups["port_surfaces"].get(f"P{index}")
        if sheet is None:
            raise ValueError(
                f"Current source {port.name!r} has no sheet in the mesh; run "
                "mesh() again."
            )
        attribute = sheet["phys_group"]
        if attribute in pec:
            raise ValueError(
                f"The sheet of current source {port.name!r} (attribute "
                f"{attribute}) is also a PEC surface; a source sheet must not "
                "be PEC."
            )
        surface_currents.append(
            {
                "Index": index,
                "Attributes": [attribute],
                "Direction": _surface_current_direction(port),
            }
        )
    return {"PEC": {"Attributes": sorted(pec)}, "SurfaceCurrent": surface_currents}


def generate_palace_config(
    groups: dict,
    ports: list[PalacePort],
    port_info: list,
    stack: LayerStack,
    output_path: Path,
    model_name: str,
    fmax: float,
    simulation_type: str = "driven",
    driven_config: DrivenConfig | None = None,
    eigenmode_config: EigenmodeConfig | None = None,
    numerical_config: SolverConfig | NumericalConfig | None = None,
    boundary_mode_config: BoundaryModeConfig | None = None,
    absorbing_boundary: bool = True,
    periodic_axis: str | None = None,
    hints: dict[str, Any] | None = None,
    electrostatic_config: ElectrostaticConfig | None = None,
    terminals: list[TerminalConfig] | None = None,
    refinement_config: RefinementConfig | None = None,
    periodic_translation: tuple[float, float, float] | None = None,
    resolved_terminals: list[ResolvedTerminal] | None = None,
    absorbing_order: int = 2,
    *,
    impedance_boundaries: list[ImpedanceBoundaryConfig] | None = None,
    metallic_boundaries: bool | None = None,
    conductor_boundary: Literal["conductivity", "pec"] | None = None,
    mode_postprocessing: dict[str, list[dict[str, object]]] | None = None,
    cross_section_axis: str | None = None,
    magnetostatic_config: MagnetostaticConfig | None = None,
    superconductors: Mapping[str, SuperconductorConfig] | None = None,
) -> Path:
    """Generate Palace config.json file.

    Args:
        groups: Physical group information from mesh generation
        ports: List of PalacePort objects
        port_info: Port metadata list
        stack: Layer stack for material properties
        output_path: Output directory path
        model_name: Base name for output files
        fmax: Maximum frequency (Hz) - used as fallback if driven_config not provided
        driven_config: Optional DrivenConfig for frequency sweep settings.
            When provided, material dispersion is evaluated at the center
            frequency ``(fmin + fmax) / 2`` of the sweep band.
            Its ``waveport_boundary`` sets the numeric wave-port policy; a
            driven run without it uses ``"inherit"``, the ``DrivenConfig``
            default, and other run types keep the PEC approximation.
        eigenmode_config: Optional EigenmodeConfig for eigenproblems settings
        absorbing_boundary: Whether to add an absorbing boundary on the outer walls
        absorbing_order: Order (1 or 2) of that absorbing boundary condition
        periodic_axis: Optional periodic axis identifier
        periodic_translation: Actual donor-to-receiver translation in mesh units
        hints: Additional entries merged into the top level of the JSON.
            Private ``_``-prefixed keys for the options below are deprecated;
            a keyword passed explicitly wins over its private key.
        impedance_boundaries: Impedance boundaries to add to the config
        metallic_boundaries: Put a perfect conductor on the outer wall.
            ``None`` (the default) means ``False``.
        conductor_boundary: ``"pec"`` makes a boundary-mode run's conductor
            surfaces perfect conductors instead of finite-conductivity ones.
            ``None`` (the default) means ``"conductivity"``.
        mode_postprocessing: A boundary-mode run's voltage and impedance paths,
            written as ``Boundaries.Postprocessing``
        cross_section_axis: Normal axis of a boundary-mode cross-section; the
            material tensors are written in the frame of its 2D mesh
        refinement_config: Optional RefinementConfig for adaptive mesh
            refinement. Defaults to AMR off.
        resolved_terminals: Electrostatic terminals resolved to nets; needed
            when the mesh has one group per net (``"nets"`` in ``groups``),
            where they replace ``terminals``.
        magnetostatic_config: Optional MagnetostaticConfig for the
            magnetostatic problem settings; ``Save: 0`` without it.
        superconductors: Superconducting layers by stack layer name. Each
            layer's surfaces get a lossless ``Impedance`` entry with the London
            surface inductance ``Ls`` in place of their ``Conductivity`` or
            ``PEC`` entry (a boundary-mode run with
            ``conductor_boundary="pec"`` keeps them perfect conductors). Not
            for electrostatic or magnetostatic problems.

    Returns:
        Path to the generated config.json

    Raises:
        ValueError: For an unsupported simulation type, or when a
            superconducting layer is not a conductor of the stack, has no
            thickness, is used with an electrostatic or magnetostatic problem,
            or shares a surface with another boundary entry.
    """
    from gsim.palace.models import RefinementConfig
    from gsim.palace.ports.config import PortGeometry

    if refinement_config is None:
        refinement_config = RefinementConfig()

    hints, deprecated = _split_hints(hints)
    # A keyword the caller passed wins over its deprecated hint, even a falsy
    # one; ``None`` means the keyword was not passed.
    if impedance_boundaries is None:
        impedance_boundaries = deprecated.get("impedance_boundaries")
    if metallic_boundaries is None:
        metallic_boundaries = bool(deprecated.get("metallic_boundaries", False))
    if conductor_boundary is None:
        conductor_boundary = deprecated.get("conductor_boundary", "conductivity")
    if mode_postprocessing is None:
        mode_postprocessing = deprecated.get("mode_postprocessing")
    if cross_section_axis is None:
        cross_section_axis = deprecated.get("cross_section_axis")

    if simulation_type not in (
        "driven",
        "eigenmode",
        "boundarymode",
        "electrostatic",
        "electrostatics",
        "magnetostatic",
    ):
        raise ValueError(f"Unsupported simulation type: {simulation_type}")

    if superconductors and simulation_type in (
        "electrostatic",
        "electrostatics",
        "magnetostatic",
    ):
        raise ValueError(
            "Superconducting layers (London surface inductance) apply to driven, "
            "eigenmode and boundary-mode simulations, not "
            f"{simulation_type!r}: Palace has no surface impedance there."
        )

    sym = groups.get("boundary_surfaces", {}).get("symmetry")
    if sym is not None and simulation_type not in ("driven", "eigenmode"):
        # Palace >= 0.16.1 treats PMC/ZeroCharge and PEC/Ground as exclusive,
        # so the plane would need a different mapping for these solvers.
        raise ValueError(
            "Symmetry planes are only supported for driven and eigenmode "
            f"simulations, not {simulation_type!r}."
        )

    # Use driven_config if provided, otherwise fall back to legacy parameters
    if driven_config is not None:
        solver_driven = driven_config.to_palace_config()
    else:
        # Legacy behavior - compute from fmax
        freq_step = fmax / 40e9
        solver_driven = {
            "Samples": [
                {
                    "Type": "Linear",
                    "MinFreq": 1.0,  # 1 GHz
                    "MaxFreq": fmax / 1e9,
                    "FreqStep": freq_step,
                    "SaveStep": 0,
                }
            ],
            "AdaptiveTol": 0.02,
        }

    if eigenmode_config is not None:
        solver_eigenmode = eigenmode_config.to_palace_config()
    else:
        # Legacy behavior - compute from fmax
        solver_eigenmode = {
            "N": 10,
            "Tol": 1.0e-9,
            "Target": fmax / 1e9,
        }

    if boundary_mode_config is not None:
        solver_boundarymode = boundary_mode_config.to_palace_config()
    else:
        solver_boundarymode = {
            "Freq": fmax / 1e9,
            "N": 1,
            "Save": 0,
            "Tol": 1.0e-6,
            "Type": "Default",
        }

    solver_conf = _solver_block(numerical_config, simulation_type)
    _resolve_estimator_settings(
        cast("dict[str, Any]", solver_conf["Linear"]), refinement_config
    )

    if simulation_type == "driven":
        solver_conf["Driven"] = solver_driven
    elif simulation_type == "eigenmode":
        solver_conf["Eigenmode"] = solver_eigenmode
    elif simulation_type in ("electrostatic", "electrostatics"):
        if electrostatic_config is not None:
            solver_conf["Electrostatic"] = electrostatic_config.to_palace_config()
        else:
            solver_conf["Electrostatic"] = {"Save": 0}
    elif simulation_type == "boundarymode":
        solver_conf["BoundaryMode"] = solver_boundarymode
    elif simulation_type == "magnetostatic":
        solver_conf["Magnetostatic"] = (
            magnetostatic_config.to_palace_config()
            if magnetostatic_config is not None
            else {"Save": 0}
        )
    else:
        raise NotImplementedError

    problem_type_map = {
        "driven": "Driven",
        "eigenmode": "Eigenmode",
        "boundarymode": "BoundaryMode",
        "electrostatic": "Electrostatic",
        "electrostatics": "Electrostatic",
        "magnetostatic": "Magnetostatic",
    }

    model_l0 = 1e-6

    config: dict[str, object] = {
        "Problem": {
            "Type": problem_type_map[simulation_type],
            "Verbose": 3,
            "Output": output_subdir(model_name).as_posix(),
        },
        "Model": {
            "Mesh": f"{model_name}.msh",
            "L0": model_l0,  # um
            "Refinement": refinement_config.to_palace_config(),
        },
        "Solver": solver_conf,
    }

    # Build domains section
    # Evaluate dispersion models at the problem's target frequency. Driven
    # simulations use the sweep center frequency; boundary mode (2D waveguide
    # cross-section) uses its single operating frequency so optical modes are
    # computed with the true frequency-resolved permittivity (e.g. Sellmeier
    # silicon at 1550 nm) rather than the RF constant values.
    stack_materials = stack.materials
    section_axis: str | None = None
    if driven_config is not None:
        from gsim.palace.materials import resolve_palace_materials_at_frequency

        stack_materials = resolve_palace_materials_at_frequency(
            stack.materials, driven_config.center_frequency
        )
    elif boundary_mode_config is not None:
        from gsim.palace.materials import resolve_palace_materials_at_frequency

        stack_materials = resolve_palace_materials_at_frequency(
            stack.materials, boundary_mode_config.freq
        )
        # The 2D mesh has its own axes (see _to_section_frame); the tensors
        # of the materials in the mesh are written in them, not in the layout's.
        section_axis = cross_section_axis

    # Support material keys with different capitalization conventions
    # between stack layers and material dictionaries.
    _materials_by_lower = {
        str(name).lower(): props for name, props in stack_materials.items()
    }

    def _raw_material(name: str) -> dict[str, object]:
        """The stack's entry for a material: the exact name, else ignoring case."""
        props = stack_materials.get(name)
        if not isinstance(props, dict):
            props = _materials_by_lower.get(str(name).lower())
        if not isinstance(props, dict):
            return {}
        return props

    def _lookup_material(name: str) -> dict[str, object]:
        props = _raw_material(name)
        if section_axis is not None:
            return _to_section_frame(props, section_axis)
        return props

    materials: list[dict[str, object]] = []
    for volume_name, info in groups["volumes"].items():
        material_name = volume_name
        is_via = info.get("is_via", False)
        is_shaped_dielectric = info.get("is_shaped_dielectric", False)

        if is_via or is_shaped_dielectric:
            layer = stack.layers.get(material_name)
            if layer is None:
                # Native 2D material domains (e.g. sio2/sin) may not map to
                # a stack layer name; resolve them directly as material names.
                mat_props = _lookup_material(material_name)
            else:
                mat_props = _lookup_material(layer.material)
        else:
            mat_props = _lookup_material(material_name)

        mat_entry: dict[str, object] = {"Attributes": [info["phys_group"]]}

        if volume_name in {"airbox", "air"}:
            mat_entry["Permittivity"] = 1.0
            mat_entry["LossTan"] = 0.0
        elif is_via:
            sigma = mat_props.get("conductivity", 0.0)
            mat_entry["Permittivity"] = 1.0
            if isinstance(sigma, (int, float)) and sigma > 0:
                mat_entry["Conductivity"] = sigma
        elif is_shaped_dielectric:
            perm = mat_props.get("permittivity", 1.0)
            mat_entry["Permittivity"] = perm

            lt = mat_props.get("loss_tangent", 0.0)
            if isinstance(lt, list) or (isinstance(lt, (int, float)) and lt > 0):
                mat_entry["LossTan"] = lt
            else:
                mat_entry["LossTan"] = 0.0

            # Finite-conductivity shaped dielectrics (e.g. doped silicon)
            # need a Conductivity entry so Palace treats them as lossy
            # semiconductors rather than ideal dielectrics.
            sigma = mat_props.get("conductivity", 0.0)
            if (isinstance(sigma, (int, float)) and sigma > 0) or isinstance(
                sigma, list
            ):
                mat_entry["Conductivity"] = sigma

            if "permeability" in mat_props:
                mat_entry["Permeability"] = mat_props["permeability"]

            if "material_axes" in mat_props:
                mat_entry["MaterialAxes"] = mat_props["material_axes"]
        else:
            perm = mat_props.get("permittivity", 1.0)
            mat_entry["Permittivity"] = perm

            if "permeability" in mat_props:
                mat_entry["Permeability"] = mat_props["permeability"]

            sigma = mat_props.get("conductivity", 0.0)
            lt = mat_props.get("loss_tangent", 0.0)
            if (isinstance(sigma, (int, float)) and sigma > 0) or isinstance(
                sigma, list
            ):
                mat_entry["Conductivity"] = sigma
            elif isinstance(lt, list) or (isinstance(lt, (int, float)) and lt > 0):
                mat_entry["LossTan"] = lt
            else:
                mat_entry["LossTan"] = 0.0

            if "material_axes" in mat_props:
                mat_entry["MaterialAxes"] = mat_props["material_axes"]

        materials.append(mat_entry)

    config["Domains"] = {
        "Materials": materials,
        "Postprocessing": {"Energy": [], "Probe": []},
    }

    # Build boundaries section
    conductors: list[dict[str, object]] = []
    conductor_attrs: list[int] = []

    # Palace >= 0.19 reads an interior Conductivity boundary as a thin film
    # unless it is cracked. A 3D conductor is meshed as a shell with the
    # dielectric inside, so its boundary is interior and "Crack" keeps it a
    # thick conductor. A native 2D conductor is a hole in the mesh, so its
    # boundary is exterior and takes no key.
    crack_conductors = simulation_type in ("driven", "eigenmode")

    # Superconducting layers: their surfaces get a lossless Impedance entry
    # (London surface inductance) instead of a Conductivity or PEC entry.
    sc_entries, sc_attrs = superconductor_boundaries(
        superconductors, groups, stack, simulation_type
    )
    sc_as_pec = simulation_type == "boundarymode" and conductor_boundary == "pec"
    if sc_attrs and sc_as_pec:
        logger.warning(
            "conductor_boundary='pec': the superconducting layers %s are "
            "perfect conductors in this boundary-mode run, so the London "
            "inductance is not in the modes (the 3D wave-port eigenproblem "
            "treats them the same way).",
            sorted(superconductors or {}),
        )

    for name, info in groups["conductor_surfaces"].items():
        if info["phys_group"] in sc_attrs:
            continue
        # Extract layer name from "layer_xy" / "layer_z" (3D) or use
        # the raw key directly for native 2D conductor boundaries.
        layer_name = name.rsplit("_", 1)[0] if name.endswith(("_xy", "_z")) else name
        layer = stack.layers.get(layer_name)
        if layer:
            # Not _lookup_material: no section-frame transform, as before.
            mat_props = _raw_material(layer.material)
            conductor: dict[str, object] = {
                "Attributes": [info["phys_group"]],
                "Conductivity": mat_props.get("conductivity", 5.8e7),
                "Thickness": layer.zmax - layer.zmin,
            }
            if crack_conductors:
                conductor["Crack"] = True
            conductors.append(conductor)
            conductor_attrs.append(info["phys_group"])

    # Handle PEC surfaces (planar conductors + PEC blocks)
    pec_attrs: list[int] = [
        info["phys_group"]
        for info in groups.get("pec_surfaces", {}).values()
        if info["phys_group"] not in sc_attrs
    ]
    boundaries: dict[str, Any]
    mode_rows: list[PortModeEntry] = []

    is_electrostatic = simulation_type in ("electrostatic", "electrostatics")

    if is_electrostatic and "nets" in groups:
        # One physical group per net: terminals and Ground follow the nets
        boundaries = _electrostatic_net_boundaries(groups, resolved_terminals)

    elif is_electrostatic and terminals:
        # Layer-only terminals here: net or region terminals take the branch above.
        terminal_layer_names: set[str] = {
            t.layer for t in terminals if t.layer is not None
        }
        via_boundary = groups.get("via_boundary_surfaces", {})

        def _via_touches(via_name: str, conductor_layer_name: str) -> bool:
            """Z-range overlap (or touching) between a via and a conductor."""
            via = stack.layers.get(via_name)
            cond = stack.layers.get(conductor_layer_name)
            if via is None or cond is None:
                return False
            return via.zmin <= cond.zmax and via.zmax >= cond.zmin

        terminal_entries: list[dict[str, object]] = []
        assigned_pgs: set[int] = set()

        # Track which vias were attached to a terminal so we don't also
        # send their surfaces to ground.
        vias_on_terminal: set[str] = set()

        pec_surfaces = groups.get("pec_surfaces", {})

        for idx, terminal in enumerate(terminals, start=1):
            attrs: list[int] = []
            # Thick conductor shells (named "<layer>_xy" / "<layer>_z")
            for surf_name, surf_info in groups["conductor_surfaces"].items():
                surf_layer = surf_name.rsplit("_", 1)[0]
                if surf_layer == terminal.layer:
                    attrs.append(surf_info["phys_group"])
            # Planar (thin) conductor surfaces (keyed by layer name)
            if terminal.layer in pec_surfaces:
                attrs.append(pec_surfaces[terminal.layer]["phys_group"])
            # Vias touching this terminal's layer
            for via_name, via_pgs in via_boundary.items():
                if terminal.layer is not None and _via_touches(
                    via_name, terminal.layer
                ):
                    attrs.extend(via_pgs)
                    vias_on_terminal.add(via_name)

            assigned_pgs.update(attrs)
            terminal_entries.append(
                {
                    "Index": idx,
                    "Attributes": sorted(attrs),
                }
            )

        # Anything that wasn't assigned to a terminal becomes Ground.
        ground_attrs: list[int] = []
        for surf_info in groups["conductor_surfaces"].values():
            pg = surf_info["phys_group"]
            if pg not in assigned_pgs:
                ground_attrs.append(pg)
        for surf_info in pec_surfaces.values():
            pg = surf_info["phys_group"]
            if pg not in assigned_pgs:
                ground_attrs.append(pg)

        # Vias that touch a non-terminal conductor -> tie to ground so they
        # don't float (Palace's solver has no current-flow through volumes).
        for via_name, via_pgs in via_boundary.items():
            if via_name in vias_on_terminal:
                continue
            for cond_name in stack.layers or {}:
                if cond_name in terminal_layer_names:
                    continue
                cond = stack.layers.get(cond_name)
                if cond is None or cond.layer_type != "conductor":
                    continue
                if _via_touches(via_name, cond_name):
                    ground_attrs.extend(via_pgs)
                    break

        boundaries: dict[str, Any] = {
            "Terminal": terminal_entries,
        }
        if ground_attrs:
            boundaries["Ground"] = {"Attributes": sorted(set(ground_attrs))}

    elif simulation_type == "boundarymode":
        boundaries = {}
        # conductor_boundary="pec": the finite-conductivity conductor surfaces
        # are perfect conductors, as in the 3D wave-port eigenproblem
        # (WavePortPEC). Exactly those attributes move from Conductivity to
        # PEC; nothing else in the configuration changes.
        conductors_as_pec = conductor_boundary == "pec"
        if conductors and not conductors_as_pec:
            boundaries["Conductivity"] = conductors
        boundary_pec = set(pec_attrs)
        if conductors_as_pec:
            boundary_pec.update(conductor_attrs)
            # A superconducting layer is a perfect conductor in the same sense
            boundary_pec.update(sc_attrs)
        if boundary_pec:
            boundaries["PEC"] = {"Attributes": sorted(boundary_pec)}
        # Postprocessing-only voltage/impedance paths (mode-V.csv / mode-Z.csv).
        # These do not load the 2D eigenproblem.
        if mode_postprocessing:
            boundaries["Postprocessing"] = mode_postprocessing

    elif simulation_type == "magnetostatic":
        if absorbing_boundary:
            raise ValueError(
                "Palace ignores an Absorbing boundary in a magnetostatic solve "
                "and leaves the outer wall PMC; use metallic_boundaries to "
                "choose a PEC (True) or PMC (False) outer wall instead."
            )
        boundaries = _magnetostatic_boundaries(
            groups, ports, conductor_attrs, pec_attrs
        )

    else:
        lumped_ports: list[dict[str, object]] = []
        wave_ports: list[dict[str, object]] = []
        multimode: list[tuple[int, PalacePort, int]] = []
        port_idx = 1

        for port in ports:
            if simulation_type != "driven":
                port.excited = False
            port_key = f"P{port_idx}"
            if port_key in groups["port_surfaces"]:
                port_group = groups["port_surfaces"][port_key]

                if port.multi_element:
                    # Multi-element port (CPW or two-terminal EDGE)
                    if port_group.get("type") in ("cpw", "two_terminal"):
                        elements = [
                            {
                                "Attributes": [elem["phys_group"]],
                                "Direction": elem["direction"],
                            }
                            for elem in port_group["elements"]
                        ]
                        lumped_ports.append(
                            {
                                "Index": port_idx,
                                "R": port.impedance,
                                "Excitation": port_idx if port.excited else False,
                                "Elements": elements,
                            }
                        )
                else:
                    # Single-element port
                    if port.port_type == PortType.LUMPED:
                        direction = (
                            "Z"
                            if port.geometry
                            in (PortGeometry.INTERLAYER, PortGeometry.VIA)
                            else port.direction.upper()
                        )

                        # One entry per port carries R/L/C; Palace applies them in
                        # parallel, on excited ports too. A second entry on the same
                        # surface would have to be "Active": false, and Palace skips
                        # inactive ports altogether (#354).
                        entry: dict[str, object] = {
                            "Index": port_idx,
                            "Direction": direction,
                            "Excitation": port_idx if port.excited else False,
                            "Attributes": [port_group["phys_group"]],
                        }
                        has_reactive = (
                            port.inductance is not None and port.inductance > 0
                        ) or (port.capacitance is not None and port.capacitance > 0)
                        if simulation_type == "driven" and port.excited:
                            # An excited port's R is also its reference impedance,
                            # so a separate element resistance cannot be represented.
                            if (
                                port.resistance is not None
                                and port.resistance != port.impedance
                            ):
                                logger.warning(
                                    "Port %s is excited: Palace uses one R as both "
                                    "the reference impedance and the element "
                                    "resistance, so resistance=%s is ignored and "
                                    "R = impedance (%s ohm) is used.",
                                    port_idx,
                                    port.resistance,
                                    port.impedance,
                                )
                            entry["R"] = port.impedance
                        elif port.resistance is not None:
                            entry["R"] = port.resistance
                        elif port.impedance and not has_reactive:
                            # A purely reactive termination (e.g. a junction as
                            # L/C) must not get the default impedance in parallel.
                            entry["R"] = port.impedance
                        if port.inductance is not None and port.inductance > 0:
                            entry["L"] = port.inductance
                        if port.capacitance is not None and port.capacitance > 0:
                            entry["C"] = port.capacitance
                        lumped_ports.append(entry)

                    elif port.port_type == PortType.WAVEPORT:
                        wave_port_entry: dict[str, object] = {
                            "Index": port_idx,
                            "Mode": port.mode,
                            "Offset": port.offset,
                            "Excitation": port_idx if port.excited else False,
                            "Attributes": [port_group["phys_group"]],
                        }
                        if port.eigensolver_type is not None:
                            wave_port_entry["SolverType"] = port.eigensolver_type
                        if port.eigensolver_tol is not None:
                            wave_port_entry["EigenTol"] = port.eigensolver_tol
                        if port.eigensolver_ksp_tol is not None:
                            wave_port_entry["KSPTol"] = port.eigensolver_ksp_tol
                        if port.eigensolver_max_size is not None:
                            wave_port_entry["MaxSize"] = port.eigensolver_max_size
                        if port.eigensolver_verbose is not None:
                            wave_port_entry["Verbose"] = port.eigensolver_verbose
                        if port.eigensolver_max_its is not None:
                            wave_port_entry["MaxIts"] = port.eigensolver_max_its
                        if port.eigensolver_complex_coarse_solve is not None:
                            wave_port_entry["ComplexCoarseSolve"] = (
                                port.eigensolver_complex_coarse_solve
                            )
                        if pilot := port.pilot_paths.get(port.mode):
                            wave_port_entry["VoltagePath"] = _voltage_path(pilot)
                        wave_ports.append(wave_port_entry)
                        if port.modes:
                            multimode.append((port_idx, port, port_group["phys_group"]))
            port_idx += 1

        # The other modes of a multimode port: entries on the same face, after
        # every port, so the active entry keeps the lowest index of its face.
        mode_rows = _multimode_entries(multimode, port_idx, wave_ports, ports, stack)

        boundaries: dict[str, Any] = {
            "Conductivity": conductors,
            "LumpedPort": lumped_ports,
            "WavePort": wave_ports,
        }

        # Add PEC boundaries if any exist
        if pec_attrs:
            boundaries["PEC"] = {"Attributes": pec_attrs}

    if "absorbing" in groups["boundary_surfaces"] and absorbing_boundary:
        absorbing_pg = groups["boundary_surfaces"]["absorbing"]["phys_group"]
        # phys_group may be a list (multiple __None groups) or a single int
        attrs = absorbing_pg if isinstance(absorbing_pg, list) else [absorbing_pg]
        boundaries["Absorbing"] = {
            "Attributes": attrs,
            "Order": absorbing_order,
        }

    # Symmetry plane: PMC (even/common mode) or PEC (odd/differential mode).
    # Never absorbing.
    plane_attrs: list[int] = []
    if sym is not None:
        plane_pg = sym["phys_group"]
        plane_attrs = sorted(plane_pg if isinstance(plane_pg, list) else [plane_pg])
        if set(plane_attrs) & set(
            boundaries.get("Absorbing", {}).get("Attributes", [])
        ):
            raise ValueError(
                "Symmetry plane attributes must not be in the absorbing boundary"
            )
        if sym["kind"] == "pmc":
            boundaries["PMC"] = {"Attributes": plane_attrs}
        else:
            merged = set(plane_attrs) | set(
                boundaries.get("PEC", {}).get("Attributes", [])
            )
            boundaries["PEC"] = {"Attributes": sorted(merged)}

    if metallic_boundaries:
        # A metallic window: the outer wall of the domain carries a
        # perfect-conductor condition, so the solve is a shielded one.
        # Without it Palace assigns its own default to an unconditioned
        # outer boundary, which is PMC — the opposite wall.
        outer = groups["boundary_surfaces"].get("absorbing")
        if outer is None:
            raise ValueError(
                "metallic_boundaries asks for a perfect-conductor outer "
                "wall, but the mesh carries no outer-boundary physical "
                "group to put it on."
            )
        if "Absorbing" in boundaries:
            raise ValueError(
                "metallic_boundaries and absorbing_boundary both claim the "
                "outer wall; turn one of them off."
            )
        outer_pg = outer["phys_group"]
        outer_attrs = outer_pg if isinstance(outer_pg, list) else [outer_pg]
        existing = boundaries.get("PEC", {}).get("Attributes", [])
        boundaries["PEC"] = {"Attributes": sorted({*existing, *outer_attrs})}

    if (
        simulation_type == "eigenmode"
        and eigenmode_config is not None
        and eigenmode_config.floquet
    ):
        boundaries["Periodic"] = periodic_boundary_config(
            groups, eigenmode_config, periodic_axis, periodic_translation
        )

    # Process impedance boundaries (interface-based or attribute-based)
    impedance_entries = _resolve_impedance_boundaries(impedance_boundaries, groups)
    if sc_attrs:
        _check_superconductor_overlap(
            boundaries,
            impedance_entries,
            sc_attrs,
            moved_to_pec=sc_attrs if sc_as_pec else set(),
        )
    if impedance_entries:
        boundaries.setdefault("Impedance", []).extend(impedance_entries)
    # London surface inductance: per square already, so no curve-length
    # division, and no Crack (see _superconductor). Before WavePortPEC below,
    # which lists every Impedance attribute.
    if sc_entries and not sc_as_pec:
        boundaries.setdefault("Impedance", []).extend(sc_entries)

    # Driven runs follow set_driven(waveport_boundary=...), "inherit" by
    # default, also when no DrivenConfig is passed: the port eigenproblem keeps
    # its physical Robin terms, including conductor loss. Other run types
    # (eigenmode) have no way to choose, so they keep the PEC approximation
    # they always had. This policy never changes the 3D problem's boundary
    # conditions.
    if driven_config is not None:
        port_boundary = driven_config.waveport_boundary
    elif simulation_type == "driven":
        port_boundary = "inherit"
    else:
        port_boundary = "pec"
    if boundaries.get("WavePort") and port_boundary == "pec":
        waveport_pec_attrs: set[int] = set()
        absorbing_entry = boundaries.get("Absorbing")
        if absorbing_entry:
            waveport_pec_attrs.update(absorbing_entry.get("Attributes", []))
        for cond_entry in boundaries.get("Conductivity", []):
            waveport_pec_attrs.update(cond_entry.get("Attributes", []))
        for imp_entry in boundaries.get("Impedance", []):
            waveport_pec_attrs.update(imp_entry.get("Attributes", []))
        # A PMC plane must stay natural (PMC) in the port eigenproblem, or the
        # port would return the opposite-symmetry mode. This is the last step
        # so a change to the Robin rule above (#310) cannot pull it in.
        # A PEC plane is not listed: it is a PEC attribute already.
        # Palace's port mode solve makes only PEC and WavePortPEC attributes
        # Dirichlet; any other attribute on the port edge is natural (PMC).
        waveport_pec_attrs -= set(plane_attrs)
        if waveport_pec_attrs:
            boundaries["WavePortPEC"] = {"Attributes": sorted(waveport_pec_attrs)}

    config["Boundaries"] = boundaries

    # Merge any extra hints into the config
    config.update(hints)

    # Write config file
    config_path = output_path / "config.json"
    with config_path.open("w") as f:
        json.dump(config, f, indent=4)

    # Write port information file
    port_info_path = output_path / "port_information.json"
    port_info_struct: dict[str, Any] = {
        "ports": port_info,
        "unit": 1e-6,
        "name": model_name,
    }
    if sym is not None:
        port_info_struct["ports"] = [
            {**p, "cut_by_symmetry_plane": p.get("cut_by_symmetry_plane", False)}
            for p in port_info
        ]
        port_info_struct["symmetry"] = {
            "axis": sym["axis"],
            "position": sym["position"],
            "kind": sym["kind"],
            "keep": sym["keep"],
            "mode": "even" if sym["kind"] == "pmc" else "odd",
        }
    with port_info_path.open("w") as f:
        json.dump(port_info_struct, f, indent=4)

    # Which Palace index is which (face, mode, active) of a multimode port.
    # A sidecar left by an earlier run in this folder must not outlive a
    # config without multimode ports.
    if mode_rows:
        write_port_modes(output_path, mode_rows)
    else:
        (output_path / PORT_MODES_FILENAME).unlink(missing_ok=True)

    return config_path


def collect_mesh_stats(*, field_order: int = 2, problem_type: str = "driven") -> dict:
    """Collect mesh statistics from gmsh after mesh generation.

    Must be called while gmsh is initialized and the mesh is generated.

    Handles both linear (4-node) and high-order (10/20-node) tetrahedra, so
    quality/SICN/edge-length metrics are still reported when the mesh was
    promoted to high-order elements.

    Returns:
        Dict with mesh statistics including:
        - bbox: Bounding box coordinates
        - nodes: Number of nodes
        - elements: Total element count
        - tetrahedra: Tet count
        - element_type: gmsh element type code of the (first) tetrahedra block
        - quality: Shape quality metrics (gamma)
        - sicn: Signed Inverse Condition Number
        - kappa: Worst tet-center distortion (Palace/MFEM convention)
        - topology: Unique tetrahedral edges and triangular faces
        - field_dofs: Estimated Field DOFs before Palace preprocessing
        - edge_length: Min/max edge lengths
        - groups: Physical group info
        - mesh_hash: Hash of the mesh that ignores node and element numbering
        - versions: gsim and Gmsh versions
        - gmsh_options: Effective Gmsh options that shape the mesh
    """
    stats = {}

    # Get bounding box
    try:
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        stats["bbox"] = {
            "xmin": xmin,
            "ymin": ymin,
            "zmin": zmin,
            "xmax": xmax,
            "ymax": ymax,
            "zmax": zmax,
        }
    except Exception:
        pass

    # Get node count
    node_tags = coordinates = None
    try:
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        stats["nodes"] = len(node_tags)
    except Exception:
        pass

    # Get element counts and collect tet tags for quality
    tet_tags = []
    tet_blocks = []
    all_volumes_are_tetrahedra = True
    try:
        element_types, element_tags, element_nodes = gmsh.model.mesh.getElements()
        total_elements = sum(len(tags) for tags in element_tags)
        stats["elements"] = total_elements

        # Include both linear and higher-order tetrahedra.
        dimension = 0
        geometry_orders = set()
        elements_by_type = {}
        for etype, tags, nodes in zip(
            element_types, element_tags, element_nodes, strict=True
        ):
            name, dim, order, _, _, primary_nodes = (
                gmsh.model.mesh.getElementProperties(int(etype))
            )
            if not len(tags):
                continue
            elements_by_type[name] = len(tags)
            if dim > dimension:
                dimension = dim
                geometry_orders.clear()
            if dim == dimension:
                geometry_orders.add(order)
            if dim == 3 and primary_nodes == 4 and len(tags):
                stats.setdefault("element_type", int(etype))
                tet_tags.extend(tags)
                tet_blocks.append((int(etype), tags, nodes))
            elif dim == 3:
                all_volumes_are_tetrahedra = False
        stats["dimension"] = dimension
        stats["geometry_orders"] = sorted(geometry_orders)
        stats["elements_by_type"] = elements_by_type
        if tet_tags:
            stats["tetrahedra"] = len(tet_tags)
    except Exception:
        all_volumes_are_tetrahedra = False

    if tet_blocks and all_volumes_are_tetrahedra:
        try:
            stats["topology"] = tetrahedral_topology(tet_blocks)
        except Exception:
            logger.debug("Unable to count tetrahedral topology", exc_info=True)
    update_field_dofs(stats, field_order=field_order, problem_type=problem_type)

    # Get mesh quality for tetrahedra
    if tet_tags:
        if node_tags is not None and coordinates is not None:
            try:
                stats["kappa"] = tetrahedron_distortion(
                    tet_blocks, node_tags, coordinates
                )
            except Exception:
                logger.debug("Unable to compute tetrahedron distortion", exc_info=True)

        # Gamma: inscribed/circumscribed radius ratio (shape quality)
        try:
            qualities = gmsh.model.mesh.getElementQualities(tet_tags, "gamma")
            if len(qualities) > 0:
                stats["quality"] = {
                    "min": round(min(qualities), 3),
                    "max": round(max(qualities), 3),
                    "mean": round(sum(qualities) / len(qualities), 3),
                }
        except Exception:
            pass

        # SICN: Signed Inverse Condition Number (negative = invalid element)
        try:
            sicn = gmsh.model.mesh.getElementQualities(tet_tags, "minSICN")
            if len(sicn) > 0:
                sicn_min = min(sicn)
                invalid_count = sum(1 for s in sicn if s < 0)
                stats["sicn"] = {
                    "min": round(sicn_min, 3),
                    "mean": round(sum(sicn) / len(sicn), 3),
                    "invalid": invalid_count,
                }
        except Exception:
            pass

        # Edge lengths
        try:
            min_edges = gmsh.model.mesh.getElementQualities(tet_tags, "minEdge")
            max_edges = gmsh.model.mesh.getElementQualities(tet_tags, "maxEdge")
            if len(min_edges) > 0 and len(max_edges) > 0:
                stats["edge_length"] = {
                    "min": round(min(min_edges), 3),
                    "max": round(max(max_edges), 3),
                }
        except Exception:
            pass

    # Get physical groups with tags and the elements each one holds
    try:
        groups = {"volumes": [], "surfaces": []}
        for dim, tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, tag)
            group_tags = np.concatenate(
                [
                    tags
                    for entity in gmsh.model.getEntitiesForPhysicalGroup(dim, tag)
                    for tags in gmsh.model.mesh.getElements(dim, entity)[1]
                ]
                or [np.empty(0, dtype=np.uint64)]
            )
            entry = {"name": name, "tag": tag, "elements": len(group_tags)}
            if len(group_tags):
                entry["edge_length"] = {
                    "min": float(
                        min(gmsh.model.mesh.getElementQualities(group_tags, "minEdge"))
                    ),
                    "max": float(
                        max(gmsh.model.mesh.getElementQualities(group_tags, "maxEdge"))
                    ),
                }
            if dim == 3:
                groups["volumes"].append(entry)
            elif dim == 2:
                groups["surfaces"].append(entry)
        stats["groups"] = groups
    except Exception:
        pass

    # Identify the mesh independently of node and element numbering, and record
    # what produced it, so meshes from different runs and hosts can be compared.
    try:
        import gsim

        stats["versions"] = {"gsim": gsim.__version__, "gmsh": gmsh.__version__}
        stats["gmsh_options"] = gmsh_options()
    except Exception:
        pass
    try:
        if digest := mesh_hash():
            stats["mesh_hash"] = digest
    except Exception as error:
        logger.warning("Could not hash the mesh: %s", error)

    return stats


def write_config(
    mesh_result,
    stack: LayerStack,
    ports: list[PalacePort],
    simulation_type: str = "driven",
    driven_config: DrivenConfig | None = None,
    eigenmode_config: EigenmodeConfig | None = None,
    numerical_config: SolverConfig | NumericalConfig | None = None,
    boundary_mode_config: BoundaryModeConfig | None = None,
    absorbing_boundary: bool = True,
    hints: dict[str, Any] | None = None,
    electrostatic_config: ElectrostaticConfig | None = None,
    terminals: list[TerminalConfig] | None = None,
    refinement_config: RefinementConfig | None = None,
    resolved_terminals: list[ResolvedTerminal] | None = None,
    absorbing_order: int = 2,
    *,
    impedance_boundaries: list[ImpedanceBoundaryConfig] | None = None,
    metallic_boundaries: bool | None = None,
    conductor_boundary: Literal["conductivity", "pec"] | None = None,
    mode_postprocessing: dict[str, list[dict[str, object]]] | None = None,
    cross_section_axis: str | None = None,
    magnetostatic_config: MagnetostaticConfig | None = None,
    superconductors: Mapping[str, SuperconductorConfig] | None = None,
) -> Path:
    """Write Palace config.json from a MeshResult.

    Use this to generate config separately after mesh().

    Args:
        mesh_result: Result from generate_mesh(write_config=False)
        stack: LayerStack for material properties
        ports: List of PalacePort objects
        driven_config: Optional DrivenConfig for frequency sweep settings.
            When provided, material dispersion is evaluated at the center
            frequency of the sweep band.
            Its ``waveport_boundary`` sets the numeric wave-port policy; a
            driven run without it uses ``"inherit"``, the ``DrivenConfig``
            default, and other run types keep the PEC approximation.
        eigenmode_config: Optional EigenmodeConfig for eigenproblems settings
        absorbing_boundary: Whether to add an absorbing boundary on the outer walls
        absorbing_order: Order (1 or 2) of that absorbing boundary condition
        hints: Additional entries merged into the top level of the JSON.
            Private ``_``-prefixed keys for the options below are deprecated;
            a keyword passed explicitly wins over its private key.
        impedance_boundaries: Impedance boundaries to add to the config
        metallic_boundaries: Put a perfect conductor on the outer wall.
            ``None`` (the default) means ``False``.
        conductor_boundary: ``"pec"`` makes a boundary-mode run's conductor
            surfaces perfect conductors instead of finite-conductivity ones.
            ``None`` (the default) means ``"conductivity"``.
        mode_postprocessing: A boundary-mode run's voltage and impedance paths,
            written as ``Boundaries.Postprocessing``
        cross_section_axis: Normal axis of a boundary-mode cross-section; the
            material tensors are written in the frame of its 2D mesh
        resolved_terminals: Electrostatic terminals resolved to nets, for a
            mesh with one physical group per net
        magnetostatic_config: Optional MagnetostaticConfig for the
            magnetostatic problem settings
        superconductors: Superconducting layers by stack layer name; see
            :func:`generate_palace_config`

    Returns:
        Path to the generated config.json

    Raises:
        ValueError: If mesh_result has no groups data

    Example:
        >>> result = sim.mesh(output_dir, write_config=False)
        >>> config_path = write_config(result, stack, ports, driven_config)
    """
    if not mesh_result.groups:
        raise ValueError(
            "MeshResult has no groups data. Was it generated with write_config=False?"
        )

    config_path = generate_palace_config(
        groups=mesh_result.groups,
        ports=ports,
        port_info=mesh_result.port_info,
        stack=stack,
        output_path=mesh_result.output_dir,
        model_name=mesh_result.model_name,
        fmax=mesh_result.fmax,
        simulation_type=simulation_type,
        driven_config=driven_config,
        eigenmode_config=eigenmode_config,
        numerical_config=numerical_config,
        boundary_mode_config=boundary_mode_config,
        absorbing_boundary=absorbing_boundary,
        periodic_axis=mesh_result.periodic_axis,
        periodic_translation=mesh_result.periodic_translation,
        hints=hints,
        electrostatic_config=electrostatic_config,
        terminals=terminals,
        refinement_config=refinement_config,
        resolved_terminals=resolved_terminals,
        absorbing_order=absorbing_order,
        impedance_boundaries=impedance_boundaries,
        metallic_boundaries=metallic_boundaries,
        conductor_boundary=conductor_boundary,
        mode_postprocessing=mode_postprocessing,
        cross_section_axis=cross_section_axis,
        magnetostatic_config=magnetostatic_config,
        superconductors=superconductors,
    )

    # Update the mesh_result with the config path
    mesh_result.config_path = config_path
    mesh_result.metadata = write_metadata(
        mesh_result.mesh_stats, mesh_result.output_dir, config_path
    )

    return config_path


__all__ = [
    "collect_mesh_stats",
    "generate_palace_config",
    "output_subdir",
    "write_config",
]

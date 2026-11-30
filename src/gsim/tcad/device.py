"""The DEVSIM device behind a :class:`gsim.tcad.Simulation`.

Builds the device from the shared native-2D mesh and the validated
concerns, and solves it bias point by bias point. The solve uses DEVSIM's
prebuilt Scharfetter-Gummel drift-diffusion physics
(``devsim.python_packages.simple_physics``). Doping enters as ``Donors`` /
``Acceptors`` node solutions evaluated from the analytic profiles in
:mod:`gsim.tcad.doping`, combined into the ``NetDoping`` node model.

DEVSIM keeps meshes, devices and its circuit in one process-wide
namespace; this module owns gsim's share of it.
"""

from __future__ import annotations

import itertools
import math
import sys
import warnings
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import meshio
import numpy as np
from numpy.typing import NDArray
from scipy.constants import epsilon_0 as EPS0  # noqa: N812

from gsim.common.mesh_regions import cell_blocks, group_tags
from gsim.tcad.doping import DopingProfile, acceptor_donor_concentrations
from gsim.tcad.mesh import UM_TO_CM, line_group_points
from gsim.tcad.results import BiasPoint, CarrierMap
from gsim.tcad.runtime import import_simple_physics, require_devsim
from gsim.tcad.silicon import intrinsic_density_cm3

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gsim.tcad.api import Contact, Interface, Materials, Solver, TCADMesh

# DEVSIM keeps meshes and devices in one process-wide namespace, so every
# sim (and every re-mesh) claims its own names: two simulations, or one
# re-solved after a configuration change, would otherwise collide on the
# second setup with "a mesh already exists with name ...".
_DEVSIM_NAME_IDS = itertools.count()


#: Vacuum permittivity in DEVSIM's units (F/cm).
VACUUM_PERMITTIVITY_F_PER_CM: float = EPS0 * 1e-2

#: Rounding of node coordinates (cm) when matching a mesh node to a DEVSIM
#: region node: 1e-10 cm is a picometre, far below any element.
_NODE_KEY_CM: float = 1e-10

#: DEVSIM material name given to the insulating regions.
INSULATOR_MATERIAL: str = "Oxide"

#: Mesh groups that name a Region an electrode can be: a meshed volume, or
#: a conductor the mesh pipeline turned into a boundary.
_ELECTRODE_GROUPS: tuple[str, ...] = ("volumes", "conductor_surfaces", "pec_surfaces")


#: DEVSIM models holding the signed edge couples and node volumes.
SIGNED_EDGE_COUPLE: str = "SignedEdgeCouple"
SIGNED_NODE_VOLUME: str = "SignedNodeVolume"


#: A triangle is zero-area when ``|cross| <= rtol * (longest edge)**2``; relative,
#: so it does not depend on the unit of the coordinates (DEVSIM's are in cm).
_DEGENERATE_RTOL: float = 1e-12


@dataclass(frozen=True)
class _FoldReport:
    """Folded edges and zero-area triangles of one Region's triangles.

    Attributes:
        folded_midpoints: ``(n, 2)`` midpoints of the folded edges.
        degenerate_centroids: ``(m, 2)`` centroids of the zero-area triangles.
    """

    folded_midpoints: NDArray[np.float64]
    degenerate_centroids: NDArray[np.float64]

    @property
    def clean(self) -> bool:
        """Whether the triangles have no fold and no zero area."""
        return not (len(self.folded_midpoints) or len(self.degenerate_centroids))


def _folded_mesh_report(
    xy: NDArray[np.float64], triangles: NDArray[np.int64]
) -> _FoldReport:
    """Find the folded edges and zero-area triangles of a Region.

    An edge is folded when two of the Region's triangles share it and both
    opposite apexes lie on the same side of its line (they overlap), or
    when more than two triangles share it. The rule never reads the node
    order of a triangle, so clockwise, counter-clockwise and mixed
    orientations all pass when the triangles do not overlap. A triangle has
    zero area when ``|cross| <= 1e-12 * (longest edge)**2``.

    Args:
        xy: ``(n_nodes, 2)`` node coordinates.
        triangles: ``(n_triangles, 3)`` node indices.
    """
    xy = np.asarray(xy, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    n_nodes = len(xy)
    # Edge k is the one opposite node k of its triangle.
    a, b = triangles[:, [1, 2, 0]], triangles[:, [2, 0, 1]]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    d = xy[hi] - xy[lo]
    r = xy[triangles] - xy[lo]
    # Side of the apex of the edge's line, edge always taken low -> high node.
    side = d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]
    longest2 = np.max(np.sum(d**2, axis=-1), axis=1)
    degenerate = np.abs(side[:, 0]) <= _DEGENERATE_RTOL * longest2
    centroids = xy[triangles[degenerate]].mean(axis=1)

    keys = (lo * n_nodes + hi).ravel()
    sign = np.sign(side).ravel()
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    positive = np.bincount(inverse, weights=sign > 0, minlength=len(unique))
    negative = np.bincount(inverse, weights=sign < 0, minlength=len(unique))
    folded = (counts > 2) | ((counts == 2) & ((positive == 2) | (negative == 2)))
    ends = np.column_stack([unique // n_nodes, unique % n_nodes])[folded]
    midpoints = 0.5 * (xy[ends[:, 0]] + xy[ends[:, 1]])
    return _FoldReport(folded_midpoints=midpoints, degenerate_centroids=centroids)


def _plural(count: int, noun: str) -> str:
    """``"1 edge"`` or ``"3 edges"``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _folded_mesh_message(reports: dict[str, _FoldReport], scale: float) -> str:
    """The error text for the Regions whose report is not clean.

    Args:
        reports: Fold report of each Region by name.
        scale: Factor from the coordinates of the reports to micrometres
            (1e4 for DEVSIM's cm).
    """

    def where(point: NDArray[np.float64]) -> str:
        return f"first at ({point[0] * scale:.3f}, {point[1] * scale:.3f}) um"

    header = (
        "Folded mesh: signed edge couples need non-overlapping, "
        "non-degenerate triangles."
    )
    lines = [header]
    for region, report in reports.items():
        parts = []
        if len(report.folded_midpoints):
            parts.append(
                f"{_plural(len(report.folded_midpoints), 'edge')} where "
                f"triangles overlap, {where(report.folded_midpoints[0])}"
            )
        if len(report.degenerate_centroids):
            parts.append(
                f"{_plural(len(report.degenerate_centroids), 'zero-area triangle')}"
                f", {where(report.degenerate_centroids[0])}"
            )
        if parts:
            lines.append(f"  Region '{region}': " + "; ".join(parts))
    lines.append("Remesh these Regions.")
    return "\n".join(lines)


def _region_mesh(
    devsim: Any, device: str, region: str
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """A Region's node coordinates (cm) and triangles, as DEVSIM holds them."""
    xy = np.column_stack(
        [
            np.asarray(
                devsim.get_node_model_values(device=device, region=region, name=axis),
                dtype=np.float64,
            )
            for axis in ("x", "y")
        ]
    )
    triangles = np.asarray(
        devsim.get_element_node_list(device=device, region=region), dtype=np.int64
    ).reshape(-1, 3)
    return xy, triangles


def _install_region_couples(
    devsim: Any,
    device: str,
    region: str,
    mesh: tuple[NDArray[np.float64], NDArray[np.int64]],
) -> None:
    """Store a Region's signed edge couples and node volumes as DEVSIM models.

    The couple of an edge is the sum, over the Region's triangles holding
    it, of ``cot(theta) / 2`` times its length, ``theta`` the triangle's
    angle opposite the edge: the weight of the P1 finite-element
    Laplacian. Each triangle gives both ends of each of its edges a volume
    of ``couple * length / 4``; per triangle these add up to its area.
    DEVSIM's own ``EdgeCouple`` and ``NodeVolume`` take ``|cot(theta)|``,
    which differs on every obtuse triangle.

    Args:
        devsim: The DEVSIM module.
        device: DEVSIM device name.
        region: Region name.
        mesh: The Region's node coordinates and triangles, as returned by
            :func:`_region_mesh`.
    """
    xy, triangles = mesh
    devsim.edge_from_node_model(device=device, region=region, node_model="node_index")
    ends = np.column_stack(
        [
            np.asarray(
                devsim.get_edge_model_values(
                    device=device, region=region, name=f"node_index@{end}"
                )
            )
            for end in ("n0", "n1")
        ]
    ).astype(np.int64)
    n_nodes = xy.shape[0]

    def edge_keys(a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.int64]:
        return np.minimum(a, b) * n_nodes + np.maximum(a, b)

    edge_index = dict(
        zip(edge_keys(ends[:, 0], ends[:, 1]).tolist(), itertools.count())
    )

    couples = np.zeros(ends.shape[0])
    volumes = np.zeros(n_nodes)
    for k in range(3):
        apex = triangles[:, k]
        a, b = triangles[:, (k + 1) % 3], triangles[:, (k + 2) % 3]
        u, v = xy[a] - xy[apex], xy[b] - xy[apex]
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        half_cot = 0.5 * np.einsum("ij,ij->i", u, v) / cross
        length = np.hypot(*(xy[a] - xy[b]).T)
        edges = np.array([edge_index[key] for key in edge_keys(a, b).tolist()])
        np.add.at(couples, edges, half_cot * length)
        volume = 0.25 * half_cot * length**2
        np.add.at(volumes, a, volume)
        np.add.at(volumes, b, volume)

    devsim.edge_solution(device=device, region=region, name=SIGNED_EDGE_COUPLE)
    devsim.set_edge_values(
        device=device, region=region, name=SIGNED_EDGE_COUPLE, values=list(couples)
    )
    devsim.node_solution(device=device, region=region, name=SIGNED_NODE_VOLUME)
    devsim.set_node_values(
        device=device, region=region, name=SIGNED_NODE_VOLUME, values=list(volumes)
    )


def _install_signed_couples(devsim: Any, device: str, regions: Iterable[str]) -> None:
    """Make DEVSIM assemble the device with signed couples and volumes.

    Installs :func:`_install_region_couples` in every Region and points
    the device's ``edge_couple_model`` and ``node_volume_model``
    parameters at them. The parameters are set on the device alone, so
    other DEVSIM devices in the process keep their own.

    Every Region is first checked for a folded mesh (overlapping or
    zero-area triangles, see :func:`_folded_mesh_report`); one
    ``ValueError`` names all bad Regions and nothing is installed.

    Only the nodal and edge couples are replaced. DEVSIM's element-edge
    and ``edge_volume_model`` assembly keep their own ``|cot|`` models;
    no equation gsim builds reads them.
    """
    regions = list(regions)
    reports = {}
    meshes = {}
    for region in regions:
        meshes[region] = _region_mesh(devsim, device, region)
        report = _folded_mesh_report(*meshes[region])
        if not report.clean:
            reports[region] = report
    if reports:
        raise ValueError(_folded_mesh_message(reports, scale=1.0 / UM_TO_CM))
    for region in regions:
        _install_region_couples(devsim, device, region, meshes[region])
    devsim.set_parameter(
        device=device, name="edge_couple_model", value=SIGNED_EDGE_COUPLE
    )
    devsim.set_parameter(
        device=device, name="node_volume_model", value=SIGNED_NODE_VOLUME
    )


def _node_keys(points_cm: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Node coordinates as hashable keys, rounded far below any element."""
    return [
        (round(float(x) / _NODE_KEY_CM), round(float(y) / _NODE_KEY_CM))
        for x, y in points_cm
    ]


def _region_nodes(devsim: Any, device: str, region: str) -> dict[tuple[int, int], int]:
    """DEVSIM's node index of *region* at each coordinate key."""
    coords = np.column_stack(
        [
            np.asarray(
                devsim.get_node_model_values(device=device, region=region, name=axis),
                dtype=np.float64,
            )
            for axis in ("x", "y")
        ]
    )
    return {key: i for i, key in enumerate(_node_keys(coords))}


def _unique_devsim_name(kind: str) -> str:
    """Return a process-unique DEVSIM mesh or device name."""
    return f"gsim_tcad_{kind}_{next(_DEVSIM_NAME_IDS)}"


#: DEVSIM devices this process created and has not deleted. DEVSIM solves
#: every registered device in one Newton, so a device left behind by a
#: finished sim would take part in the next sim's solve.
_LIVE_DEVICES: set[str] = set()


def _release_gsim_devices(devsim: Any) -> None:
    """Delete the DEVSIM devices gsim created and still holds."""
    for name in list(_LIVE_DEVICES):
        with suppress(Exception):
            devsim.delete_device(device=name)
        _LIVE_DEVICES.discard(name)


@dataclass(frozen=True)
class _ContactEnd:
    """A node of another Region on a Contact's curve, claimed by the Contact.

    Attributes:
        name: Mesh point group and DEVSIM contact holding the node.
        region: The Region the node belongs to.
        point: Its in-plane coordinates, in the mesh's unit.
    """

    name: str
    region: str
    point: tuple[float, float]


def _write_contact_ends(
    src: Path, dst: Path, contact_regions: dict[str, str], solved: list[str]
) -> dict[str, list[_ContactEnd]]:
    """Copy a gmsh mesh, adding a point group for every end of a Contact.

    A Contact's curve touches the other solved Regions at its end points:
    an Interface to the next doped Region, or the oxide. Each such node of
    another Region gets a point group of its own, so DEVSIM can make it a
    contact of that Region.

    Returns:
        The ends of each Contact that has any; the mesh is written only
        when there are some.
    """
    mesh = meshio.read(str(src), file_format="gmsh")
    lines, line_tags = cell_blocks(mesh, "line")
    triangles, triangle_tags = cell_blocks(mesh, "triangle")
    curves = group_tags(mesh, dim=1)
    surfaces = group_tags(mesh, dim=2)
    taken = {str(name) for name in mesh.field_data}
    region_nodes = {
        region: set(triangles[triangle_tags == surfaces[region]].ravel().tolist())
        for region in solved
        if region in surfaces
    }
    next_tag = 1 + max(int(np.asarray(v)[0]) for v in mesh.field_data.values())
    contact_curves = {
        contact: set(lines[line_tags == curves[contact]].ravel().tolist())
        for contact in contact_regions
    }
    # A node on another Contact's curve in its own Region is that
    # Contact's: two Contacts meeting at a point keep their own nodes.
    held = {
        (region, node)
        for contact, region in contact_regions.items()
        for node in contact_curves[contact]
    }
    ends: dict[str, list[_ContactEnd]] = {}
    groups: list[tuple[str, int, int]] = []
    for contact, region in contact_regions.items():
        curve = contact_curves[contact] & region_nodes.get(region, set())
        for other, nodes in region_nodes.items():
            if other == region:
                continue
            for node in sorted(curve & nodes):
                if (other, node) in held:
                    continue
                # The first Contact, in declaration order, to reach a node
                # keeps it: a node takes one boundary condition only.
                held.add((other, node))
                name = f"{contact}_end_{other}_{node}"
                while name in taken:
                    name += "_"
                taken.add(name)
                groups.append((name, next_tag, node))
                next_tag += 1
                x, y = mesh.points[node, :2]
                ends.setdefault(contact, []).append(
                    _ContactEnd(name=name, region=other, point=(float(x), float(y)))
                )
    if not groups:
        return ends
    physical = list(mesh.cell_data["gmsh:physical"])
    geometrical = list(mesh.cell_data.get("gmsh:geometrical", physical))
    cells = list(mesh.cells)
    field_data = dict(mesh.field_data)
    for name, tag, node in groups:
        cells.append(meshio.CellBlock("vertex", np.array([[node]])))
        physical.append(np.array([tag]))
        geometrical.append(np.array([tag]))
        field_data[name] = np.array([tag, 0])
    meshio.write(
        str(dst),
        meshio.Mesh(
            mesh.points,
            cells,
            cell_data={"gmsh:physical": physical, "gmsh:geometrical": geometrical},
            field_data=field_data,
        ),
        file_format="gmsh22",
        binary=False,
    )
    return ends


@dataclass(frozen=True)
class DeviceLayout:
    """The device a mesh and the declarations describe, checked.

    Attributes:
        regions: The doped Regions, in the order the profiles name them.
        insulators: Insulating Region to relative permittivity.
        contact_regions: Contact name to the doped Region it injects into.
        interface_regions: Interface name to its two doped Regions.
        insulator_interfaces: Shared-curve group name to the (doped or
            insulating, insulating) Region pair it joins.
    """

    regions: list[str]
    insulators: dict[str, float]
    contact_regions: dict[str, str]
    interface_regions: dict[str, tuple[str, str]]
    insulator_interfaces: dict[str, tuple[str, str]]


def check_layout(
    groups: dict[str, Any],
    *,
    doping: list[DopingProfile],
    insulators: dict[str, float],
    contacts: list[Contact],
    interfaces: list[Interface],
) -> DeviceLayout:
    """Check the declarations against the mesh and against each other.

    A Region is doped or insulating, never both. A Contact joins a doped
    Region (its ``semiconductor``) to a Region that is neither (its
    ``electrode``); an Interface joins two doped Regions.

    Args:
        groups: Physical groups of the mesh.
        doping: The doping profiles.
        insulators: Insulating Region to relative permittivity.
        contacts: The declared contacts.
        interfaces: The declared interfaces.

    Returns:
        The checked layout.

    Raises:
        ValueError: On the first declaration that the mesh or the rules
            refuse, naming it.
    """
    if not doping:
        raise ValueError(
            "No doping profiles declared. Call sim.doping.add() with at least "
            "one profile."
        )
    if not contacts:
        raise ValueError(
            "Charge transport requires at least one contact. Call "
            "sim.contacts.add(name=..., semiconductor=..., electrode=...)."
        )

    volumes = set(groups.get("volumes", {}))
    electrodes = {name for key in _ELECTRODE_GROUPS for name in groups.get(key, {})}
    contact_lines = set(groups.get("contact_lines", {}))
    interface_lines = set(groups.get("interface_lines", {}))

    regions = list(dict.fromkeys(profile.region for profile in doping))
    unknown = [r for r in regions if r not in volumes]
    if unknown:
        raise ValueError(
            f"Doping regions {unknown} are not volume groups on the mesh. "
            f"Available regions: {sorted(volumes)}"
        )

    insulating = list(insulators)
    missing = [r for r in insulating if r not in volumes]
    if missing:
        raise ValueError(
            f"Insulating regions {missing} are not volume groups on the mesh. "
            f"Available regions: {sorted(volumes)}"
        )
    both = [r for r in insulating if r in regions]
    if both:
        raise ValueError(
            f"Regions {both} are declared insulating and carry a doping "
            "profile; a Region is one or the other."
        )

    contact_regions: dict[str, str] = {}
    for contact in contacts:
        if contact.name not in contact_lines:
            raise ValueError(
                f"Contact '{contact.name}' has no line group on the mesh: "
                f"'{contact.semiconductor}' and '{contact.electrode}' share no "
                "boundary."
            )
        if contact.semiconductor in insulating:
            raise ValueError(
                f"Contact '{contact.name}': semiconductor "
                f"'{contact.semiconductor}' is declared insulating."
            )
        if contact.semiconductor not in regions:
            raise ValueError(
                f"Contact '{contact.name}': semiconductor "
                f"'{contact.semiconductor}' carries no doping profile. Doped "
                f"regions: {regions}"
            )
        if contact.electrode in regions:
            raise ValueError(
                f"Contact '{contact.name}': electrode '{contact.electrode}' "
                "carries a doping profile. The electrode is the metal side of "
                "the contact."
            )
        if contact.electrode in insulating:
            raise ValueError(
                f"Contact '{contact.name}' lies on the boundary between "
                f"'{contact.semiconductor}' and '{contact.electrode}', and "
                f"'{contact.electrode}' is declared insulating: one curve "
                "cannot be both a Contact and a semiconductor-insulator "
                "Interface. Declare the Contact against its electrode, or "
                "leave the insulator out."
            )
        if contact.electrode not in electrodes:
            raise ValueError(
                f"Contact '{contact.name}': electrode '{contact.electrode}' is "
                f"not a region of the mesh. Available: {sorted(electrodes)}"
            )
        contact_regions[contact.name] = contact.semiconductor

    interface_regions: dict[str, tuple[str, str]] = {}
    for interface in interfaces:
        if interface.name not in interface_lines:
            raise ValueError(
                f"Interface '{interface.name}' has no line group on the mesh: "
                f"'{interface.region_a}' and '{interface.region_b}' share no "
                "boundary."
            )
        if interface.region_a not in regions or interface.region_b not in regions:
            raise ValueError(
                f"Interface '{interface.name}' must join two doped regions; got "
                f"'{interface.region_a}' and '{interface.region_b}' with doped "
                f"regions {regions}."
            )
        interface_regions[interface.name] = (interface.region_a, interface.region_b)

    # The mesh pipeline tags the curve every two touching Regions share
    # ("interface_<a>_<b>"). Two touching doped Regions with no declared
    # Interface would be two devices that never exchange a carrier, and
    # the capacitance between the contacts collapses to nothing.
    shared_curves = set(groups.get("interface_surfaces", {}))
    declared = {frozenset(pair) for pair in interface_regions.values()}
    for index, region_a in enumerate(regions):
        for region_b in regions[index + 1 :]:
            touching = {
                f"interface_{region_a}_{region_b}",
                f"interface_{region_b}_{region_a}",
            } & shared_curves
            if touching and frozenset((region_a, region_b)) not in declared:
                raise ValueError(
                    f"Doped regions '{region_a}' and '{region_b}' touch but no "
                    "Interface joins them, so no carrier crosses between them. "
                    f"Declare it: sim.interfaces.add(name=..., region_a="
                    f"'{region_a}', region_b='{region_b}')."
                )

    # The Interfaces an insulator shares with a doped Region or with
    # another insulator are the pairwise shared-curve groups the mesh
    # pipeline tags on its own.
    insulator_interfaces: dict[str, tuple[str, str]] = {}
    for index, insulator in enumerate(insulating):
        for other in [*regions, *insulating[:index]]:
            for name in (
                f"interface_{other}_{insulator}",
                f"interface_{insulator}_{other}",
            ):
                if name in shared_curves:
                    insulator_interfaces[name] = (other, insulator)

    return DeviceLayout(
        regions=regions,
        insulators=dict(insulators),
        contact_regions=contact_regions,
        interface_regions=interface_regions,
        insulator_interfaces=insulator_interfaces,
    )


@dataclass
class Device:
    """One DEVSIM device: its setup, its bias state and its solve.

    Built on the first solve and dropped whenever the mesh or a device
    input changes; never shared between simulations.
    """

    mesh: TCADMesh
    materials: Materials
    doping: list[DopingProfile]
    contacts: list[Contact]
    interfaces: list[Interface]
    solver: Solver
    layout: DeviceLayout
    name: str | None = None
    mesh_name: str | None = None
    dd_initialized: bool = False
    current_bias: dict[str, float] = field(default_factory=dict)
    contact_ends: dict[str, list[_ContactEnd]] = field(default_factory=dict)

    _CONTINUITY_EQUATIONS: ClassVar[dict[str, str]] = {
        "Potential": "PotentialEquation",
        "Electrons": "ElectronContinuityEquation",
        "Holes": "HoleContinuityEquation",
    }

    # ------------------------------------------------------------------
    # Setup and release
    # ------------------------------------------------------------------

    @property
    def deleted(self) -> bool:
        """Whether the device was set up and has since left DEVSIM.

        Another simulation claiming DEVSIM's namespace deletes it.
        """
        return self.name is not None and self.name not in _LIVE_DEVICES

    def release(self) -> None:
        """Best-effort removal of this device and its DEVSIM mesh."""
        if self.name is None:
            return
        # Read the module already in sys.modules rather than importing it:
        # a device only exists because DEVSIM was imported to create it,
        # and a second import in a process that has dropped the module
        # re-runs DEVSIM's one-shot initialisation, which then raises.
        devsim: Any = sys.modules.get("devsim")
        if devsim is not None:
            with suppress(Exception):
                devsim.delete_device(device=self.name)
            if self.mesh_name is not None:
                with suppress(Exception):
                    devsim.delete_mesh(mesh=self.mesh_name)
        _LIVE_DEVICES.discard(self.name)
        self.name = None
        self.mesh_name = None
        self.dd_initialized = False
        self.current_bias = {}
        self.contact_ends = {}

    def setup(self, name: str | None = None) -> str:
        """Create the DEVSIM device from the shared mesh.

        Loads the cm-scaled mesh, registers one DEVSIM region per doped
        and insulating mesh region and one contact per declared contact,
        plus one per node of another Region at a contact's ends (written
        as point groups into ``<mesh>_contact_ends.msh`` beside the mesh),
        applies the doping node models, and sets up the potential-only
        physics.

        DEVSIM's meshes, devices and circuits live in one process-global
        namespace, and it refuses new circuit nodes once an analysis has
        run. The device therefore claims the circuit by default
        (``solver.claim_devsim_namespace``), which drops the contact
        sources of any DEVSIM device built earlier in the process. One
        charge-transport device is live at a time; meshes and devices
        themselves get process-unique names.

        Args:
            name: DEVSIM device name; a process-unique one is generated
                when omitted.

        Returns:
            The device name.
        """
        layout = self.layout
        device = name if name is not None else _unique_devsim_name("device")
        devsim = require_devsim()
        sp = import_simple_physics()

        if self.solver.claim_devsim_namespace:
            # The circuit is process-global and refuses new nodes after an
            # analysis, and every registered device joins the next solve;
            # a previous charge device's circuit and device have to go.
            with suppress(Exception):
                devsim.delete_circuit()
            _release_gsim_devices(devsim)

        # 128-bit float assembly (see Solver.extended_precision). The
        # parameters are process-wide, so they are set either way: an
        # earlier device's choice must not carry over.
        extended = self.solver.extended_precision
        for name in ("extended_solver", "extended_model", "extended_equation"):
            devsim.set_parameter(name=name, value=extended)

        mesh_name = _unique_devsim_name("mesh")
        self.mesh_name = mesh_name
        mesh_path = self.mesh.devsim_mesh_path
        ends_path = mesh_path.with_name(f"{mesh_path.stem}_contact_ends.msh")
        self.contact_ends = _write_contact_ends(
            mesh_path,
            ends_path,
            layout.contact_regions,
            [*layout.regions, *layout.insulators],
        )
        devsim.create_gmsh_mesh(
            mesh=mesh_name, file=str(ends_path if self.contact_ends else mesh_path)
        )
        for region in layout.regions:
            devsim.add_gmsh_region(
                mesh=mesh_name,
                gmsh_name=region,
                region=region,
                material=self.materials.semiconductor,
            )
        for region in layout.insulators:
            devsim.add_gmsh_region(
                mesh=mesh_name,
                gmsh_name=region,
                region=region,
                material=INSULATOR_MATERIAL,
            )
        for contact in self.contacts:
            devsim.add_gmsh_contact(
                mesh=mesh_name,
                gmsh_name=contact.name,
                region=layout.contact_regions[contact.name],
                material="metal",
                name=contact.name,
            )
        for end in (end for ends in self.contact_ends.values() for end in ends):
            devsim.add_gmsh_contact(
                mesh=mesh_name,
                gmsh_name=end.name,
                region=end.region,
                material="metal",
                name=end.name,
            )
        for interface, (region_a, region_b) in layout.interface_regions.items():
            devsim.add_gmsh_interface(
                mesh=mesh_name,
                gmsh_name=interface,
                region0=region_a,
                region1=region_b,
                name=interface,
            )
        devsim.finalize_mesh(mesh=mesh_name)
        devsim.create_device(mesh=mesh_name, device=device)
        self.name = device
        _LIVE_DEVICES.add(device)
        try:
            # DEVSIM's own couples misread obtuse triangles; see
            # _install_region_couples.
            _install_signed_couples(
                devsim, device, [*layout.regions, *layout.insulators]
            )
            bound = self._bind_insulator_interfaces(devsim, device)
            for region in layout.regions:
                self._apply_doping(devsim, device, region)
                sp.SetSiliconParameters(device, region, self.materials.temperature_k)
                # In DEVSIM's own vacuum value, which is rounded: the default
                # then reproduces simple_physics' product exactly.
                devsim.set_parameter(
                    device=device,
                    region=region,
                    name="Permittivity",
                    value=self.materials.semiconductor_permittivity * sp.eps_0,
                )
                # simple_physics keeps n_i at its 300 K value whatever the
                # temperature; the SRH trap densities n1 = p1 = n_i follow.
                n_i = intrinsic_density_cm3(self.materials.temperature_k)
                for name in ("n_i", "n1", "p1"):
                    devsim.set_parameter(
                        device=device, region=region, name=name, value=n_i
                    )
                sp.CreateSiliconPotentialOnly(device, region)
            for region, permittivity in layout.insulators.items():
                # Potential only, for good: the drift-diffusion stage never
                # reaches these Regions, so they hold no carriers.
                devsim.set_parameter(
                    device=device,
                    region=region,
                    name="Permittivity",
                    value=permittivity * VACUUM_PERMITTIVITY_F_PER_CM,
                )
                sp.CreateOxidePotentialOnly(device, region)
            for contact in self.contacts:
                # Each contact is driven through a circuit voltage source so the
                # small-signal AC solve can read the terminal admittance (the
                # C(V) extraction) and the DC current from the circuit node.
                devsim.circuit_element(
                    name=self._source_name(contact.name),
                    n1=sp.GetContactBiasName(contact.name),
                    n2=0,
                    value=0.0,
                    acreal=0.0,
                    acimag=0.0,
                )
                sp.CreateSiliconPotentialOnlyContact(
                    device, layout.contact_regions[contact.name], contact.name, True
                )
                self.current_bias[contact.name] = 0.0
            self._hold_contact_ends(devsim, sp, device)
            for interface in (*layout.interface_regions, *bound):
                self._interface_continuity(devsim, sp, device, interface, "Potential")
        except BaseException:
            # A device set up halfway would be taken for a finished one by
            # the next solve.
            self.release()
            raise
        self.dd_initialized = False
        return device

    def _apply_doping(self, devsim: Any, device: str, region: str) -> None:
        """Evaluate the region's profiles onto DEVSIM node solutions."""
        x_cm = np.asarray(
            devsim.get_node_model_values(device=device, region=region, name="x"),
            dtype=np.float64,
        )
        y_cm = np.asarray(
            devsim.get_node_model_values(device=device, region=region, name="y"),
            dtype=np.float64,
        )
        profiles = [p for p in self.doping if p.region == region]
        acceptors, donors = acceptor_donor_concentrations(
            profiles, x_cm / UM_TO_CM, y_cm / UM_TO_CM
        )
        for name, values in (("Acceptors", acceptors), ("Donors", donors)):
            devsim.node_solution(device=device, region=region, name=name)
            devsim.set_node_values(
                device=device, region=region, name=name, values=list(values)
            )
        devsim.node_model(
            device=device,
            region=region,
            name="NetDoping",
            equation="Donors - Acceptors",
        )
        # The mobilities are node values rather than a DEVSIM expression so
        # that the transport solve and the RF conductivity evaluate one
        # model, not two transcriptions of it. They depend on the doping
        # alone, so the current's derivatives are unchanged.
        impurity = acceptors + donors
        mobility = self.materials.mobility
        for name, values in (
            ("ElectronMobility", mobility.electrons_cm2(impurity)),
            ("HoleMobility", mobility.holes_cm2(impurity)),
        ):
            devsim.node_solution(device=device, region=region, name=name)
            devsim.set_node_values(
                device=device, region=region, name=name, values=list(values)
            )
            devsim.edge_average_model(
                device=device,
                region=region,
                node_model=name,
                edge_model=f"{name}Edge",
                average_type="arithmetic",
            )

    def _bind_insulator_interfaces(self, devsim: Any, device: str) -> list[str]:
        """Create the insulator Interfaces node by node; return their names.

        The mesh already tags the curves an insulator shares with each
        neighbour, but DEVSIM cannot take them whole: a node that carries
        two Interfaces — the end of every Interface between doped Regions,
        where the insulator meets both — assembles neither correctly, and
        the device then drives a current through itself at zero bias. So
        each Interface is built from its node pairs
        (``create_interface_from_nodes``), leaving out the nodes that
        already carry a Contact, a declared Interface or an earlier
        insulator Interface. The insulator's own node at such a point
        stays an ordinary interior node of the insulator, tied to the
        silicon through its neighbours one element away.
        """
        layout = self.layout
        if not layout.insulator_interfaces:
            return []
        mesh_path = self.mesh.devsim_mesh_path
        nodes = {
            region: _region_nodes(devsim, device, region)
            for pair in layout.insulator_interfaces.values()
            for region in pair
        }
        taken = {
            key
            for name in (
                *(contact.name for contact in self.contacts),
                *layout.interface_regions,
            )
            for key in _node_keys(line_group_points(mesh_path, name))
        }

        bound: list[str] = []
        unmatched: dict[str, int] = {}
        for name, (other, insulator) in layout.insulator_interfaces.items():
            free = [
                key
                for key in _node_keys(line_group_points(mesh_path, name))
                if key not in taken
            ]
            shared = [
                key for key in free if key in nodes[other] and key in nodes[insulator]
            ]
            if len(shared) < len(free):
                unmatched[name] = len(free) - len(shared)
            if not shared:
                continue
            taken.update(shared)
            devsim.create_interface_from_nodes(
                device=device,
                name=name,
                region0=other,
                region1=insulator,
                nodes0=[nodes[other][key] for key in shared],
                nodes1=[nodes[insulator][key] for key in shared],
            )
            bound.append(name)
        if unmatched:
            # The pairs are found by coordinate; a node found on one side
            # only is a point where the potential is not continuous.
            warnings.warn(
                "Insulator Interface nodes of the mesh match no node of their "
                "two Regions and are left untied, so the potential is not "
                "continuous there: "
                + ", ".join(f"{count} on {name!r}" for name, count in unmatched.items())
                + ".",
                stacklevel=2,
            )
        return bound

    def _hold_contact_ends(self, devsim: Any, sp: Any, device: str) -> None:
        """Hold the claimed end nodes at their Contact's potential.

        A doped Region's end node is an ohmic contact of its own doping,
        as the Contact's own nodes are. An insulator's end node takes the
        potential the Contact holds at the same point. Both answer to the
        Contact's circuit node, so their charge and current are the
        Contact's.
        """
        layout = self.layout
        n_i = intrinsic_density_cm3(self.materials.temperature_k)
        for contact, ends in self.contact_ends.items():
            region = layout.contact_regions[contact]
            bias = sp.GetContactBiasName(contact)
            v_t = float(devsim.get_parameter(device=device, region=region, name="V_t"))
            profiles = [p for p in self.doping if p.region == region]
            for end in ends:
                if end.region in layout.regions:
                    # simple_physics' own ohmic condition.
                    equilibrium = (
                        f"ifelse(NetDoping > 0, V_t*log({sp.celec_model}/n_i), "
                        f"-V_t*log({sp.chole_model}/n_i))"
                    )
                else:
                    x_um, y_um = (value / UM_TO_CM for value in end.point)
                    acceptors, donors = acceptor_donor_concentrations(
                        profiles, np.array([x_um]), np.array([y_um])
                    )
                    net = float(donors[0] - acceptors[0])
                    equilibrium = repr(v_t * math.asinh(net / (2.0 * n_i)))
                model = f"{end.name}nodemodel"
                for model_name, equation in (
                    (model, f"Potential - {bias} - {equilibrium}"),
                    (f"{model}:Potential", "1"),
                    (f"{model}:{bias}", "-1"),
                ):
                    devsim.contact_node_model(
                        device=device,
                        contact=end.name,
                        name=model_name,
                        equation=equation,
                    )
                devsim.contact_equation(
                    device=device,
                    contact=end.name,
                    name="PotentialEquation",
                    node_model=model,
                    edge_charge_model="PotentialEdgeFlux",
                    circuit_node=bias,
                )

    # ------------------------------------------------------------------
    # Solving
    # ------------------------------------------------------------------

    def _solve_dc(self, devsim: Any) -> None:
        """Run one DC Newton solve with the configured tolerances."""
        devsim.solve(
            type="dc",
            absolute_error=self.solver.absolute_error,
            relative_error=self.solver.relative_error,
            maximum_iterations=self.solver.max_iterations,
        )

    @staticmethod
    def _create_solution(sp: Any, device: str, region: str, name: str) -> None:
        """simple_physics re-exports CreateSolution in most DEVSIM versions."""
        create = getattr(sp, "CreateSolution", None)
        if create is None:  # pragma: no cover - version-dependent fallback
            import importlib

            create = importlib.import_module(
                "devsim.python_packages.model_create"
            ).CreateSolution
        create(device, region, name)

    def _interface_continuity(
        self, devsim: Any, sp: Any, device: str, interface: str, variable: str
    ) -> None:
        """Enforce continuity of *variable* across a region-region interface."""
        equation = self._CONTINUITY_EQUATIONS[variable]
        create = getattr(sp, "CreateContinuousInterfaceModel", None)
        if create is not None:
            model_name = create(device, interface, variable)
        else:  # pragma: no cover - version-dependent fallback
            model_name = f"continuous{variable}"
            devsim.interface_model(
                device=device,
                interface=interface,
                name=model_name,
                equation=f"{variable}@r0 - {variable}@r1",
            )
        devsim.interface_equation(
            device=device,
            interface=interface,
            name=equation,
            interface_model=model_name,
            type="continuous",
        )

    def _initialize_drift_diffusion(self) -> None:
        """Initial potential-only solve, then switch on drift-diffusion."""
        if self.dd_initialized:
            return
        if self.name is None:
            self.setup()
        devsim = require_devsim()
        sp = import_simple_physics()
        device = self.name
        if device is None:  # pragma: no cover - setup() above set it
            raise RuntimeError("DEVSIM device setup did not complete.")

        self._solve_dc(devsim)

        for region in self.layout.regions:
            for carrier, intrinsic in (
                ("Electrons", "IntrinsicElectrons"),
                ("Holes", "IntrinsicHoles"),
            ):
                self._create_solution(sp, device, region, carrier)
                devsim.set_node_values(
                    device=device,
                    region=region,
                    name=carrier,
                    init_from=intrinsic,
                )
            sp.CreateSiliconDriftDiffusion(
                device, region, "ElectronMobilityEdge", "HoleMobilityEdge"
            )
        for contact in self.contacts:
            sp.CreateSiliconDriftDiffusionAtContact(
                device, self.layout.contact_regions[contact.name], contact.name, True
            )
        for interface in self.layout.interface_regions:
            self._interface_continuity(devsim, sp, device, interface, "Electrons")
            self._interface_continuity(devsim, sp, device, interface, "Holes")
        self._hold_contact_end_carriers(devsim, sp, device)
        self._solve_dc(devsim)
        self.dd_initialized = True

    def _hold_contact_end_carriers(self, devsim: Any, sp: Any, device: str) -> None:
        """Hold the carriers of doped end nodes at their equilibrium values.

        The ohmic condition simple_physics puts on a Contact's own nodes,
        with the carrier currents flowing into the Contact's circuit node.
        """
        for contact, ends in self.contact_ends.items():
            bias = sp.GetContactBiasName(contact)
            for end in ends:
                if end.region not in self.layout.regions:
                    continue
                for carrier, equation, value in (
                    (
                        "Electrons",
                        "ElectronContinuityEquation",
                        (
                            f"ifelse(NetDoping > 0, {sp.celec_model}, "
                            f"n_i^2/{sp.chole_model})"
                        ),
                    ),
                    (
                        "Holes",
                        "HoleContinuityEquation",
                        (
                            f"ifelse(NetDoping < 0, {sp.chole_model}, "
                            f"n_i^2/{sp.celec_model})"
                        ),
                    ),
                ):
                    model = f"{end.name}node{carrier.lower()}"
                    devsim.contact_node_model(
                        device=device,
                        contact=end.name,
                        name=model,
                        equation=f"{carrier} - {value}",
                    )
                    devsim.contact_node_model(
                        device=device,
                        contact=end.name,
                        name=f"{model}:{carrier}",
                        equation="1",
                    )
                    devsim.contact_equation(
                        device=device,
                        contact=end.name,
                        name=equation,
                        node_model=model,
                        edge_current_model=f"{carrier[:-1]}Current",
                        circuit_node=bias,
                    )

    @staticmethod
    def _source_name(contact: str) -> str:
        """Circuit voltage-source name attached to a contact."""
        return f"V_{contact}"

    def _set_bias(self, contact: str, bias: float) -> None:
        """Ramp the contact bias to the target in ``bias_step_v`` steps."""
        devsim = require_devsim()
        start = self.current_bias.get(contact, 0.0)
        delta = bias - start
        n_steps = max(1, math.ceil(abs(delta) / self.solver.bias_step_v))
        for i in range(1, n_steps + 1):
            value = start + delta * i / n_steps
            devsim.circuit_alter(name=self._source_name(contact), value=value)
            self._solve_dc(devsim)
        self.current_bias[contact] = bias

    def _contact_current(self, devsim: Any, contact: str) -> float:
        """DC terminal current from the contact's circuit source (A/cm)."""
        return float(
            devsim.get_circuit_node_value(
                node=f"{self._source_name(contact)}.I", solution="dcop"
            )
        )

    def _contact_charge(self, devsim: Any, contact: str) -> float:
        """Contact charge from the potential equation in C per cm of depth.

        The charge on the nodes of other Regions the Contact claimed at its
        ends is the Contact's too.
        """
        names = [contact, *(end.name for end in self.contact_ends.get(contact, []))]
        return sum(
            float(
                devsim.get_contact_charge(
                    device=self.name, contact=name, equation="PotentialEquation"
                )
            )
            for name in names
        )

    def _collect_carriers(self, devsim: Any) -> CarrierMap:
        """Concatenate node fields across the device regions (coords in um)."""
        columns: dict[str, list[NDArray[np.float64]]] = {
            "x": [],
            "y": [],
            "Electrons": [],
            "Holes": [],
            "Potential": [],
            "NetDoping": [],
        }
        region_names: list[str] = []
        for region in self.layout.regions:
            n_nodes = 0
            for name, column in columns.items():
                values = np.asarray(
                    devsim.get_node_model_values(
                        device=self.name, region=region, name=name
                    ),
                    dtype=np.float64,
                )
                n_nodes = values.size
                column.append(values)
            region_names.extend([region] * n_nodes)
        return CarrierMap(
            x_um=np.asarray(np.concatenate(columns["x"]) / UM_TO_CM, dtype=np.float64),
            y_um=np.asarray(np.concatenate(columns["y"]) / UM_TO_CM, dtype=np.float64),
            region=region_names,
            electrons_cm3=np.concatenate(columns["Electrons"]),
            holes_cm3=np.concatenate(columns["Holes"]),
            potential_v=np.concatenate(columns["Potential"]),
            net_doping_cm3=np.concatenate(columns["NetDoping"]),
        )

    def solve_point(self, bias: float, contact: str) -> BiasPoint:
        """Solve one bias point on the swept contact.

        Returns:
            The solved :class:`BiasPoint`, with carrier maps, terminal
            currents, and the small-signal capacitance ``Im(I)/omega`` from
            the quasi-static AC solve.
        """
        self._initialize_drift_diffusion()
        devsim = require_devsim()

        # The other contacts go back to 0 V first: one swept earlier would
        # otherwise keep its bias.
        for other in self.contacts:
            if other.name != contact and self.current_bias.get(other.name, 0.0):
                self._set_bias(other.name, 0.0)
        self._set_bias(contact, bias)
        carriers = self._collect_carriers(devsim)
        currents = {
            other.name: self._contact_current(devsim, other.name)
            for other in self.contacts
        }
        charge = self._contact_charge(devsim, contact)

        # Small-signal AC solve at a quasi-static frequency: the terminal
        # admittance of the swept contact's unit-amplitude source gives
        # C = |Im(I)| / omega (the small-signal charge per volt). Only the
        # swept source carries AC amplitude; the others stay AC-grounded.
        for other in self.contacts:
            devsim.circuit_alter(
                name=self._source_name(other.name),
                param="acreal",
                value=1.0 if other.name == contact else 0.0,
            )
        freq = self.solver.small_signal_freq_hz
        node = f"{self._source_name(contact)}.I"
        devsim.solve(type="ac", frequency=freq)
        current_imag = float(
            devsim.get_circuit_node_value(node=node, solution="ssac_imag")
        )
        capacitance = abs(current_imag) / (2.0 * math.pi * freq)

        # A second AC solve, high enough that the capacitive current
        # dominates the junction's DC leakage (which owns Re(Y) at the
        # quasi-static frequency) yet far below the branch's RC rolloff:
        # this is the admittance the series-RC junction fit inverts. The
        # source drives the swept contact with unit AC amplitude, so its
        # circuit-node current is the terminal admittance Y = I / V — up
        # to sign: the circuit node reports the current through the
        # source, which flows out of the contact it drives.
        devsim.solve(type="ac", frequency=self.solver.junction_freq_hz)
        admittance = -complex(
            float(devsim.get_circuit_node_value(node=node, solution="ssac_real")),
            float(devsim.get_circuit_node_value(node=node, solution="ssac_imag")),
        )

        return BiasPoint(
            bias_v=bias,
            carriers=carriers,
            currents_a_per_cm=currents,
            charge_c_per_cm=charge,
            capacitance_f_per_cm=capacitance,
            admittance_s_per_cm=admittance,
            admittance_freq_hz=self.solver.junction_freq_hz,
        )


__all__ = [
    "INSULATOR_MATERIAL",
    "VACUUM_PERMITTIVITY_F_PER_CM",
    "Device",
    "DeviceLayout",
    "check_layout",
]

"""
view_atoms.py
=============
Interactive 3D visualiser for ASE Atoms objects, built on Plotly.

Features
--------
- Multiple rendering styles: 'ball-and-stick' | 'spacefill' | 'sticks'
- CPK element colours with hover tooltips (element, index, x/y/z)
- Polyhedron overlays from atom-index lists (convex hull by default,
  manual face override supported), rendered with transparent filled faces;
  recomputed every frame for trajectories so they track moving atoms
- Live camera azimuth / elevation display (updated on mouse interaction)
- Optional unit cell box overlay and/or background grid (axes only shown
  when show_grid=True; hover tooltips never show axis projection lines)
- Light / dark theme toggle
- Element visibility: hide_elements=['Cu'] permanently omits those atom and
  bond traces; interactive checkboxes control the remaining elements and
  polyhedra in HTML (visibility persists across frame changes)
- Shift+click (or tap on a touchscreen) two atoms to measure
  distance (line + label persist; "Clear measurements" button removes all)
- Trajectory support: pass a list of Atoms objects.
    HTML: custom JS slider + play/pause button in toolbar.
    Jupyter: native Plotly animation (slider + play/pause embedded in figure).
    Camera rotation, pan, and zoom remain interactive during playback.
- Export to self-contained HTML (interactive, fills the page) and/or
  PNG (static, single frame) and/or a rotating GIF (camera orbits the
  vertical axis at fixed elevation, starting from the given camera view)
- Camera orientation settable via azimuth+elevation angles or raw xyz vector

Dependencies
------------
    pip install plotly ase scipy kaleido Pillow matplotlib

Usage example
-------------
    from ase.build import bulk
    from view_atoms import view_atoms

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)

    view_atoms(
        atoms,
        style="ball-and-stick",
        shapes=[{"indices": [0, 1, 2, 3], "name": "Site type A",
                 "color": "steelblue", "opacity": 0.35}],
        show_cell=True,
        show_grid=False,
        theme="dark",
        title="Copper structure",
        hide_elements=["Cu"],
        save_html="cu.html",
        save_png="cu.png",
        save_dpi=300,
        save_pdf="cu.pdf",
        save_crop=((0.1, 0.9), (0.2, 0.8)),
        camera={"azimuth": 30, "elevation": 20},
    )

    # Trajectory (slider + play button):
    view_atoms([atoms0, atoms1, atoms2, ...], save_html="traj.html")
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import webbrowser
from functools import lru_cache
from html import escape
from types import MethodType
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
from scipy.spatial import ConvexHull, cKDTree

# ---------------------------------------------------------------------------
# CPK colours - element symbol -> hex string
# ---------------------------------------------------------------------------
CPK_COLOURS: dict[str, str] = {
    "H":  "#FFFFFF", "He": "#D9FFFF", "Li": "#CC80FF", "Be": "#C2FF00",
    "B":  "#FFB5B5", "C":  "#909090", "N":  "#3050F8", "O":  "#FF0D0D",
    "F":  "#90E050", "Ne": "#B3E3F5", "Na": "#AB5CF2", "Mg": "#8AFF00",
    "Al": "#BFA6A6", "Si": "#F0C8A0", "P":  "#FF8000", "S":  "#FFFF30",
    "Cl": "#1FF01F", "Ar": "#80D1E3", "K":  "#8F40D4", "Ca": "#3DFF00",
    "Sc": "#E6E6E6", "Ti": "#BFC2C7", "V":  "#A6A6AB", "Cr": "#8A99C7",
    "Mn": "#9C7AC7", "Fe": "#E06633", "Co": "#F090A0", "Ni": "#50D050",
    "Cu": "#C88033", "Zn": "#7D80B0", "Ga": "#C28F8F", "Ge": "#668F8F",
    "As": "#BD80E3", "Se": "#FFA100", "Br": "#A62929", "Kr": "#5CB8D1",
    "Rb": "#702EB0", "Sr": "#00FF00", "Y":  "#94FFFF", "Zr": "#77CACA",
    "Nb": "#73C2C9", "Mo": "#54B5B5", "Tc": "#3B9E9E", "Ru": "#248F8F",
    "Rh": "#0A7D8C", "Pd": "#006985", "Ag": "#C0C0C0", "Cd": "#FFD98F",
    "In": "#A67573", "Sn": "#668080", "Sb": "#9E63B5", "Te": "#D47A00",
    "I":  "#940094", "Xe": "#429EB0", "Cs": "#57178F", "Ba": "#00C900",
    "La": "#4FCAFF", "Ce": "#FFFFC7", "Pr": "#D9FFC7", "Nd": "#C7FFC7",
    "Pm": "#A3FFC7", "Sm": "#8FFFC7", "Eu": "#61FFC7", "Gd": "#45FFC7",
    "Tb": "#30FFC7", "Dy": "#1FFFC7", "Ho": "#00FF9C", "Er": "#00E675",
    "Tm": "#00D452", "Yb": "#00BF38", "Lu": "#00AB24", "Hf": "#4DC2FF",
    "Ta": "#4DA6FF", "W":  "#2194D6", "Re": "#267DAB", "Os": "#266696",
    "Ir": "#175487", "Pt": "#D0D0E0", "Au": "#FFD123", "Hg": "#B8B8D0",
    "Tl": "#A6544D", "Pb": "#575961", "Bi": "#9E4FB5", "Po": "#AB5C00",
    "At": "#754F45", "Rn": "#428296", "Fr": "#420066", "Ra": "#007D00",
    "Ac": "#70ABFA", "Th": "#00BAFF", "Pa": "#00A1FF", "U":  "#008FFF",
    "Np": "#0080FF", "Pu": "#006BFF", "Am": "#545CF2", "Cm": "#785CE3",
}

# Approximate covalent radii in Angstroms
COVALENT_RADII: dict[str, float] = {
    "H":  0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B":  0.84,
    "C":  0.76, "N":  0.71, "O":  0.66, "F":  0.57, "Ne": 0.58,
    "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P":  1.07,
    "S":  1.05, "Cl": 1.02, "Ar": 1.06, "K":  2.03, "Ca": 1.76,
    "Sc": 1.70, "Ti": 1.60, "V":  1.53, "Cr": 1.39, "Mn": 1.61,
    "Fe": 1.52, "Co": 1.50, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20,
    "Kr": 1.16, "Rb": 2.20, "Sr": 1.95, "Y":  1.90, "Zr": 1.75,
    "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42,
    "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39,
    "Sb": 1.39, "Te": 1.38, "I":  1.39, "Xe": 1.40, "Cs": 2.44,
    "Ba": 2.15, "La": 2.07, "Hf": 1.75, "Ta": 1.70, "W":  1.62,
    "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36,
    "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "U":  1.96,
}
DEFAULT_RADIUS = 1.20

# Representative ion radii in Angstroms for oxide structures. Ion radius
# depends on oxidation state and coordination number, so the choices used for
# this element-keyed lookup are documented beside each value rather than being
# presented as universal radii.
#
# Source: F. C. Hawthorne and O. C. Gagné, "New ion radii for oxides and
# oxysalts, fluorides, chlorides and nitrides", Acta Cryst. B80 (2024),
# 326-339, Table 2. https://doi.org/10.1107/S2052520624005080
IONIC_RADII: dict[str, float] = {
    "Li": 0.606,  # Li+, coordination number 4
    "O":  1.366,  # O2-, fixed reference radius used by the source
    "La": 1.182,  # La3+, coordination number 8
    "Zr": 0.712,  # Zr4+, coordination number 6
    "Ta": 0.622,  # Ta5+, coordination number 6
    "Nb": 0.627,  # Nb5+, coordination number 6
    "W":  0.585,  # W6+, coordination number 6
    "Al": 0.380,  # Al3+, coordination number 4
    "Ga": 0.476,  # Ga3+, coordination number 4
    "Mg": 0.723,  # Mg2+, coordination number 6
    "Ca": 1.132,  # Ca2+, coordination number 8
    "Y":  1.024,  # Y3+, coordination number 8
    "Ti": 0.605,  # Ti4+, coordination number 6
    "Hf": 0.716,  # Hf4+, coordination number 6
}

# ---------------------------------------------------------------------------
# Theme palettes
# ---------------------------------------------------------------------------
THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "paper_bg":    "#0f0f1a",
        "scene_bg":    "#0f0f1a",
        "panel_bg":    "#1a1a2e",
        "grid_color":  "#2d2d4e",
        "line_color":  "#3d3d5e",
        "text_color":  "#aaaacc",
        "title_color": "#e0e0ff",
        "bond_color":  "#888888",
        "cell_color":  "#6699cc",
        "hover_bg":    "#1e1e3a",
        "hover_text":  "#e0e0ff",
        "hover_border":"#4444aa",
        "annot_color": "#7777bb",
        "toolbar_bg":  "#12122a",
        "toolbar_border": "#2a2a4a",
        "status_color":"#aaaacc",
        "hint_color":  "#555577",
        "accent":      "#ffdd44",
        "select_color":"#88ccff",
        "body_bg":     "#0f0f1a",
        "cb_text":     "#ccccee",
    },
    "light": {
        "paper_bg":    "#ffffff",
        "scene_bg":    "#ffffff",
        "panel_bg":    "#f2f2f5",
        "grid_color":  "#d8d8e0",
        "line_color":  "#999999",
        "text_color":  "#222222",
        "title_color": "#111111",
        "bond_color":  "#777777",
        "cell_color":  "#3366aa",
        "hover_bg":    "#ffffff",
        "hover_text":  "#111111",
        "hover_border":"#888888",
        "annot_color": "#555555",
        "toolbar_bg":  "#eeeef2",
        "toolbar_border": "#cccccc",
        "status_color":"#333333",
        "hint_color":  "#888888",
        "accent":      "#cc7a00",
        "select_color":"#1a66cc",
        "body_bg":     "#ffffff",
        "cb_text":     "#222222",
    },
}


def _cpk_colour(symbol: str) -> str:
    return CPK_COLOURS.get(symbol, "#FF69B4")


def _cov_radius(symbol: str) -> float:
    return COVALENT_RADII.get(symbol, DEFAULT_RADIUS)


def _radius(symbol: str, radius_table: dict[str, float] | None = None) -> float:
    """Return a radius from *radius_table*, retaining the covalent default."""
    table = COVALENT_RADII if radius_table is None else radius_table
    return table.get(symbol, DEFAULT_RADIUS)


def _in_jupyter() -> bool:
    """Return True when running inside a Jupyter kernel."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Sphere mesh helper
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _unit_sphere_mesh(
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    """Return reusable unit-sphere vertices and triangle indices."""
    phi = np.linspace(0, math.pi, n)
    theta = np.linspace(0, 2 * math.pi, n)
    phi, theta = np.meshgrid(phi, theta)
    xs = (np.sin(phi) * np.cos(theta)).flatten()
    ys = (np.sin(phi) * np.sin(theta)).flatten()
    zs = np.cos(phi).flatten()
    ii, jj, kk = [], [], []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col; b = a + 1; c = a + n; d = c + 1
            ii += [a, b]; jj += [b, d]; kk += [c, c]
    return xs, ys, zs, np.array(ii), np.array(jj), np.array(kk)


def _sphere_mesh(
    cx: float, cy: float, cz: float, r: float, n: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    """Return (x,y,z, i,j,k) arrays for a triangulated sphere mesh."""
    xs, ys, zs, ii, jj, kk = _unit_sphere_mesh(n)
    return cx + r * xs, cy + r * ys, cz + r * zs, ii, jj, kk


# ---------------------------------------------------------------------------
# Bond detection
# ---------------------------------------------------------------------------
def _get_bonds(
    positions: np.ndarray,
    symbols: list[str],
    tolerance: float = 1.2,
    hidden: set[str] | None = None,
    radius_table: dict[str, float] | None = None,
) -> list[tuple[int, int]]:
    """Return (i, j) pairs for bonded atoms, skipping hidden elements."""
    hidden = hidden or set()
    visible = np.array([
        i for i, (pos, sym) in enumerate(zip(positions, symbols))
        if sym not in hidden and np.isfinite(pos).all()
    ])
    if len(visible) < 2 or tolerance < 0 or math.isnan(tolerance):
        return []

    radii = np.array([_radius(symbols[i], radius_table) for i in visible])
    candidates = cKDTree(positions[visible]).query_pairs(
        2 * radii.max() * tolerance,
    )
    bonds = []
    for a, b in candidates:
        i, j = sorted((int(visible[a]), int(visible[b])))
        cutoff = (
            _radius(symbols[i], radius_table)
            + _radius(symbols[j], radius_table)
        ) * tolerance
        if np.linalg.norm(positions[i] - positions[j]) <= cutoff:
            bonds.append((i, j))
    return sorted(bonds)


# ---------------------------------------------------------------------------
# Convex-hull / Delaunay face computation
# ---------------------------------------------------------------------------
def _convex_hull_faces(
    positions: np.ndarray, indices: list[int],
) -> list[tuple[int, int, int]]:
    """Triangulate atom subset. 3-D convex hull with 2-D Delaunay fallback."""
    pts = positions[indices]
    n = len(indices)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    try:
        hull = ConvexHull(pts)
        return [tuple(f) for f in hull.simplices]
    except Exception:
        pass
    try:
        from scipy.spatial import Delaunay
        centred = pts - pts.mean(axis=0)
        _, _, Vt = np.linalg.svd(centred, full_matrices=False)
        tri = Delaunay(centred @ Vt[:2].T)
        return [tuple(t) for t in tri.simplices]
    except Exception as exc:
        print(f"[view_atoms] Could not triangulate shape {indices}: {exc}")
        return []


# ---------------------------------------------------------------------------
# Unit cell box
# ---------------------------------------------------------------------------
def _fitted_cell_box(
    cell: np.ndarray,
    positions: np.ndarray,
    symbols: list[str],
    hidden: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop a cell at the midplanes between visible and hidden atoms."""
    if not hidden:
        return cell, np.zeros(3)
    visible = np.array([symbol not in hidden for symbol in symbols])
    if not visible.any():
        return cell, np.zeros(3)

    fractional = positions @ np.linalg.pinv(cell)
    lower, upper = np.zeros(3), np.ones(3)
    for axis in range(3):
        shown = fractional[visible, axis]
        omitted = fractional[~visible, axis]
        below = omitted[omitted < shown.min()]
        above = omitted[omitted > shown.max()]
        if below.size:
            lower[axis] = (below.max() + shown.min()) / 2
        if above.size:
            upper[axis] = (shown.max() + above.min()) / 2
    return (upper - lower)[:, None] * cell, lower @ cell


def _cell_box_trace(
    cell: np.ndarray,
    centre: np.ndarray,
    color: str,
    origin: np.ndarray | None = None,
) -> go.Scatter3d:
    a, b, c = cell[0], cell[1], cell[2]
    o = (np.zeros(3) if origin is None else origin) - centre
    corners = np.array([o, o+a, o+b, o+c, o+a+b, o+a+c, o+b+c, o+a+b+c])
    edges = [(0,1),(0,2),(0,3),(1,4),(1,5),(2,4),(2,6),(3,5),(3,6),(4,7),(5,7),(6,7)]
    xs, ys, zs = [], [], []
    for i, j in edges:
        xs += [corners[i,0], corners[j,0], None]
        ys += [corners[i,1], corners[j,1], None]
        zs += [corners[i,2], corners[j,2], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                        line={"color": color, "width": 2, "dash": "dot"},
                        hoverinfo="skip", showlegend=False, name="unit_cell")


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------
def _az_el_to_camera(az_deg: float, el_deg: float, distance: float = 2.5) -> dict:
    az, el = math.radians(az_deg), math.radians(el_deg)
    return {"eye": {"x": distance * math.cos(el) * math.sin(az),
                    "y": distance * math.cos(el) * math.cos(az),
                    "z": distance * math.sin(el)}}


def _xyz_to_camera(position: tuple[float, float, float]) -> dict:
    x, y, z = position
    return {"eye": {"x": float(x), "y": float(y), "z": float(z)}}


def _camera_eye_to_az_el_dist(eye: dict) -> tuple[float, float, float]:
    """Inverse of _az_el_to_camera: eye dict -> (azimuth_deg, elevation_deg, distance)."""
    ex = eye.get("x", 1.25)
    ey = eye.get("y", 1.25)
    ez = eye.get("z", 1.25)
    dist = math.sqrt(ex * ex + ey * ey + ez * ez)
    if dist == 0:
        return 0.0, 0.0, 2.5
    el = math.degrees(math.asin(max(-1.0, min(1.0, ez / dist))))
    az = math.degrees(math.atan2(ex, ey))
    return az, el, dist


# ---------------------------------------------------------------------------
# Per-frame trace builder
# ---------------------------------------------------------------------------
def _build_frame_traces(
    pos: np.ndarray,
    positions_raw: np.ndarray,
    symbols: list[str],
    style: str,
    eff_scale: float | dict[str, float],
    sphere_resolution: int,
    bond_tolerance: float,
    shapes: list[dict] | None,
    show_cell: bool,
    cell: np.ndarray | None,
    centre: np.ndarray,
    cell_color: str,
    hide_elements: set[str],
    native_hover: bool = True,
    radius_table: dict[str, float] | None = None,
    shapes_meta: list[dict] | None = None,
) -> list[go.BaseTraceType]:
    """
    Build all traces for one frame.

    Trace naming convention (used by JS visibility toggles):
      - Atom batches:        name = "atoms_{sym}", legendgroup = "elem_{sym}"
      - Atom hit targets:    name = "click_targets_{sym}", same legendgroup
      - bonds:               name = "bonds",         legendgroup = "bonds"
      - Polyhedra:           batched by group and identical visual style
      - Unit cell:           name = "unit_cell"
    """
    draw_spheres = style in ("ball-and-stick", "spacefill")
    draw_bonds   = style in ("ball-and-stick", "sticks")
    traces: list[go.BaseTraceType] = []
    atom_groups: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        if sym in hide_elements:
            continue
        atom_groups.setdefault(sym, []).append(idx)
    atom_tips = {
        sym: [
            (f"<b>{sym}</b><br>Index: {idx}<br>"
             f"x: {positions_raw[idx,0]:.4f}\u00a0\u00c5<br>"
             f"y: {positions_raw[idx,1]:.4f}\u00a0\u00c5<br>"
             f"z: {positions_raw[idx,2]:.4f}\u00a0\u00c5")
            for idx in indices
        ]
        for sym, indices in atom_groups.items()
    } if native_hover else {}

    # ── atom spheres ──────────────────────────────────────────────────────
    if draw_spheres:
        ux, uy, uz, ui, uj, uk = _unit_sphere_mesh(sphere_resolution)
        vertices_per_atom = len(ux)
        for sym, indices in atom_groups.items():
            scale = eff_scale.get(sym, 0.4) if isinstance(eff_scale, dict) else eff_scale
            radius = _radius(sym, radius_table) * scale
            indices_array = np.asarray(indices)
            centres = pos[indices_array]
            xs = (centres[:, 0, None] + radius * ux).ravel()
            ys = (centres[:, 1, None] + radius * uy).ravel()
            zs = (centres[:, 2, None] + radius * uz).ravel()
            offsets = (
                np.arange(len(indices), dtype=ui.dtype) * vertices_per_atom
            )[:, None]
            if not native_hover:
                xs = xs.astype(np.float32)
                ys = ys.astype(np.float32)
                zs = zs.astype(np.float32)
            hover = (
                {
                    "customdata": np.repeat(
                        np.column_stack((
                            indices_array, positions_raw[indices_array],
                        )),
                        vertices_per_atom, axis=0,
                    ),
                    "hovertemplate": (
                        f"<b>{sym}</b><br>Index: %{{customdata[0]:.0f}}<br>"
                        "x: %{customdata[1]:.4f}\u00a0\u00c5<br>"
                        "y: %{customdata[2]:.4f}\u00a0\u00c5<br>"
                        "z: %{customdata[3]:.4f}\u00a0\u00c5<extra></extra>"
                    ),
                }
                if native_hover else {"hoverinfo": "none"}
            )
            traces.append(go.Mesh3d(
                x=xs, y=ys, z=zs,
                i=(ui[None, :] + offsets).ravel().astype(np.uint32),
                j=(uj[None, :] + offsets).ravel().astype(np.uint32),
                k=(uk[None, :] + offsets).ravel().astype(np.uint32),
                color=_cpk_colour(sym), opacity=1.0, flatshading=False,
                lighting={"diffuse": 0.8, "specular": 0.4, "roughness": 0.5,
                          "ambient": 0.4, "fresnel": 0.2},
                lightposition={"x": 100, "y": 200, "z": 150},
                name=f"atoms_{sym}", legendgroup=f"elem_{sym}",
                showlegend=False,
                **hover,
            ))

    # Per-element hit targets retain per-atom hover/click data without making
    # every sphere a separate WebGL trace. They also support "sticks" mode.
    for sym, indices in atom_groups.items():
        scale = eff_scale.get(sym, 0.4) if isinstance(eff_scale, dict) else eff_scale
        click_data = ([{
            "atom_index": idx,
            "atom_symbol": sym,
            "atom_position": [float(v) for v in pos[idx]],
        } for idx in indices] if native_hover else None)
        hover = (
            {"text": atom_tips[sym],
             "hovertemplate": "%{text}<extra></extra>"}
            if native_hover else {"hoverinfo": "none"}
        )
        traces.append(go.Scatter3d(
            x=pos[indices, 0], y=pos[indices, 1], z=pos[indices, 2],
            mode="markers",
            marker={
                "size": max(
                    _radius(sym, radius_table) * max(scale, 0.25) * 70, 12,
                ),
                "color": "rgba(0,0,0,0.01)",
                "opacity": 0.01,
            },
            showlegend=False,
            name=f"click_targets_{sym}", legendgroup=f"elem_{sym}",
            **hover,
            **({"customdata": click_data} if native_hover else {}),
        ))

    # ── bonds ─────────────────────────────────────────────────────────────
    if draw_bonds:
        bonds = _get_bonds(pos, symbols, tolerance=bond_tolerance,
                           hidden=hide_elements, radius_table=radius_table)
        bx, by, bz = [], [], []
        for i, j in bonds:
            bx += [pos[i,0], pos[j,0], None]
            by += [pos[i,1], pos[j,1], None]
            bz += [pos[i,2], pos[j,2], None]
        traces.append(go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            line={"color": "#888888", "width": 4},
            hoverinfo="skip", showlegend=False,
            name="bonds", legendgroup="bonds",
        ))

    # ── polyhedron overlays ───────────────────────────────────────────────
    shape_batches: dict[int, dict[str, Any]] = {}
    for shape_idx, shape in enumerate(shapes or []):
        meta = shapes_meta[shape_idx] if shapes_meta is not None else None
        batch_id = meta["batch"] if meta is not None else shape_idx
        indices = shape["indices"]
        color   = shape.get("color", "steelblue")
        opacity = shape.get("opacity", 0.35)
        edge_opacity = shape.get("edge_opacity", 1.0)
        raw_faces = shape.get("faces")
        faces = ([tuple(f) for f in raw_faces] if raw_faces is not None
                 else _convex_hull_faces(pos, indices))
        verts = pos[indices]
        batch = shape_batches.setdefault(batch_id, {
            "id": batch_id,
            "group": meta["group"] if meta is not None else shape_idx,
            "color": color,
            "opacity": opacity,
            "edge_opacity": edge_opacity,
            "visible": meta["visible"] if meta is not None else True,
            "x": [], "y": [], "z": [], "i": [], "j": [], "k": [],
            "ex": [], "ey": [], "ez": [],
        })
        offset = len(batch["x"])
        batch["x"].extend(verts[:, 0])
        batch["y"].extend(verts[:, 1])
        batch["z"].extend(verts[:, 2])
        batch["i"].extend(offset + f[0] for f in faces)
        batch["j"].extend(offset + f[1] for f in faces)
        batch["k"].extend(offset + f[2] for f in faces)

        seen: set[tuple[int,int]] = set()
        for a, b, c in faces:
            for p, q in [(a,b),(b,c),(a,c)]:
                e = (min(p,q), max(p,q))
                if e not in seen:
                    seen.add(e)
                    batch["ex"] += [verts[p,0], verts[q,0], None]
                    batch["ey"] += [verts[p,1], verts[q,1], None]
                    batch["ez"] += [verts[p,2], verts[q,2], None]

    for batch in shape_batches.values():
        batched = shapes_meta is not None
        name = (f"poly_batch_{batch['id']}" if batched
                else f"poly_{batch['id']}")
        legendgroup = (f"poly_group_{batch['group']}" if batched
                       else f"poly_{batch['id']}")
        coordinate_dtype = np.float32 if batched else float
        traces.append(go.Mesh3d(
            x=np.asarray(batch["x"], dtype=coordinate_dtype),
            y=np.asarray(batch["y"], dtype=coordinate_dtype),
            z=np.asarray(batch["z"], dtype=coordinate_dtype),
            i=np.asarray(batch["i"], dtype=np.uint32),
            j=np.asarray(batch["j"], dtype=np.uint32),
            k=np.asarray(batch["k"], dtype=np.uint32),
            color=batch["color"], opacity=batch["opacity"], flatshading=True,
            hoverinfo="skip", showlegend=False, visible=batch["visible"],
            name=f"{name}_face", legendgroup=legendgroup,
        ))
        traces.append(go.Scatter3d(
            x=batch["ex"], y=batch["ey"], z=batch["ez"], mode="lines",
            line={"color": batch["color"], "width": 3},
            opacity=batch["edge_opacity"],
            hoverinfo="skip", showlegend=False, visible=batch["visible"],
            name=f"{name}_edge", legendgroup=legendgroup,
        ))

    # ── unit cell ─────────────────────────────────────────────────────────
    if show_cell and cell is not None:
        box_cell, box_origin = _fitted_cell_box(
            cell, positions_raw, symbols, hide_elements,
        )
        traces.append(_cell_box_trace(box_cell, centre, cell_color, box_origin))

    return traces


def _frame_payload(
    frame_atoms,
    centre: np.ndarray,
    bond_tolerance: float,
    shapes: list[dict] | None,
    show_cell: bool,
    draw_bonds: bool,
    radius_table: dict[str, float] | None = None,
    hide_elements: set[str] | None = None,
) -> dict:
    """Return compact per-frame data; Plotly geometry stays in frame zero."""
    raw = frame_atoms.get_positions()
    pos = raw - centre
    symbols = list(frame_atoms.get_chemical_symbols())
    hidden = hide_elements or set()
    box = (_fitted_cell_box(frame_atoms.cell[:], raw, symbols, hidden)
           if show_cell else None)
    payload = {
        "p": pos.tolist(),
        "r": raw.tolist(),
        "b": (_get_bonds(pos, symbols, bond_tolerance, hidden,
                          radius_table=radius_table)
              if draw_bonds else []),
        "s": symbols,
        "h": [],
        "c": {"v": box[0].tolist(), "o": box[1].tolist()} if box else None,
    }
    for shape in shapes or []:
        indices = shape["indices"]
        faces = shape.get("faces")
        payload["h"].append({
            "v": pos[indices].tolist(),
            "f": [
                [int(vertex) for vertex in face]
                for face in (faces if faces is not None
                             else _convex_hull_faces(pos, indices))
            ],
        })
    return payload


# ---------------------------------------------------------------------------
# JavaScript for the HTML viewer
# ---------------------------------------------------------------------------
def _build_js(
    frames_json: str,
    n_frames: int,
    theme: dict[str, str],
    elements_json: str,       # JSON array of element symbols present
    shapes_meta_json: str,    # JSON array of shape display/group metadata
    hidden_elements_json: str,# JSON array of initially-hidden element symbols
    style: str,
    eff_scale: float | dict[str, float],
    sphere_resolution: int,
    centre_json: str,
    radius_table: dict[str, float] | None = None,
    enable_measurements: bool = True,
) -> str:
    radii_json = json.dumps(
        COVALENT_RADII if radius_table is None else radius_table,
    )
    return f"""
<script>
(function() {{
  var FRAMES   = {frames_json};
  var N_FRAMES = {n_frames};
  var currentFrame = 0;
  var playing  = false;
  var playTimer = null;

  // Visibility state: persists across frame changes
  // elemVisible[sym]    = true/false
  // polyGroupVisible[group] = true/false
  var elemVisible = {{}};
  var polyGroupVisible = {{}};

  // Initialise from Python hide_elements
  var ELEMENTS       = {elements_json};
  var HIDDEN_INIT    = {hidden_elements_json};
  var SHAPES_META    = {shapes_meta_json};
  var STYLE          = {json.dumps(style)};
  var ATOM_SCALE     = {json.dumps(eff_scale)};
  var SPHERE_N       = {sphere_resolution};
  var CENTRE         = {centre_json};
  var RADII          = {radii_json};
  var COLORS         = {json.dumps(CPK_COLOURS)};
  var DEFAULT_RADIUS = {DEFAULT_RADIUS};
  var ENABLE_MEASUREMENTS = {json.dumps(enable_measurements)};
  ELEMENTS.forEach(function(sym) {{
    elemVisible[sym] = HIDDEN_INIT.indexOf(sym) === -1;
  }});
  // One entry per named group. Any hidden member hides the whole group.
  SHAPES_META.forEach(function(s) {{
    if (!(s.group in polyGroupVisible)) polyGroupVisible[s.group] = s.visible;
  }});

  function dist3(a, b) {{
    var dx=a[0]-b[0], dy=a[1]-b[1], dz=a[2]-b[2];
    return Math.sqrt(dx*dx+dy*dy+dz*dz);
  }}

  var firstAtom = null;
  var measurements = [];

  function unitSphere() {{
    var x=[], y=[], z=[], i=[], j=[], k=[];
    var denominator=Math.max(1,SPHERE_N-1);
    for (var row=0; row<SPHERE_N; row++) {{
      var theta = 2*Math.PI*row/denominator;
      for (var col=0; col<SPHERE_N; col++) {{
        var phi = Math.PI*col/denominator;
        x.push(Math.sin(phi)*Math.cos(theta));
        y.push(Math.sin(phi)*Math.sin(theta));
        z.push(Math.cos(phi));
      }}
    }}
    for (var row=0; row<SPHERE_N-1; row++) {{
      for (var col=0; col<SPHERE_N-1; col++) {{
        var a=row*SPHERE_N+col, b=a+1, c=a+SPHERE_N, d=c+1;
        i.push(a,b); j.push(b,d); k.push(c,c);
      }}
    }}
    return {{x:new Float32Array(x),y:new Float32Array(y),z:new Float32Array(z),
      i:new Uint32Array(i),j:new Uint32Array(j),k:new Uint32Array(k)}};
  }}
  var UNIT_SPHERE = unitSphere();

  var BATCH_TOPOLOGY = {{}};
  function batchTopology(count) {{
    if (BATCH_TOPOLOGY[count]) return BATCH_TOPOLOGY[count];
    var faces=UNIT_SPHERE.i.length, vertices=UNIT_SPHERE.x.length;
    var i=new Uint32Array(count*faces), j=new Uint32Array(count*faces),
      k=new Uint32Array(count*faces);
    for (var atom=0; atom<count; atom++) {{
      var faceOffset=atom*faces, vertexOffset=atom*vertices;
      for (var face=0; face<faces; face++) {{
        var out=faceOffset+face;
        i[out]=UNIT_SPHERE.i[face]+vertexOffset;
        j[out]=UNIT_SPHERE.j[face]+vertexOffset;
        k[out]=UNIT_SPHERE.k[face]+vertexOffset;
      }}
    }}
    return BATCH_TOPOLOGY[count]={{i:i,j:j,k:k}};
  }}

  function sphereBatch(positions, indices, radius) {{
    var vertices=UNIT_SPHERE.x.length, total=indices.length*vertices;
    var x=new Float32Array(total), y=new Float32Array(total), z=new Float32Array(total);
    for (var atom=0; atom<indices.length; atom++) {{
      var p=positions[indices[atom]], offset=atom*vertices;
      for (var vertex=0; vertex<vertices; vertex++) {{
        var out=offset+vertex;
        x[out]=p[0]+radius*UNIT_SPHERE.x[vertex];
        y[out]=p[1]+radius*UNIT_SPHERE.y[vertex];
        z[out]=p[2]+radius*UNIT_SPHERE.z[vertex];
      }}
    }}
    var topology=batchTopology(indices.length);
    return {{x:x,y:y,z:z,i:topology.i,j:topology.j,k:topology.k}};
  }}

  function lineCoordinates(pairs, positions) {{
    var x=[], y=[], z=[];
    pairs.forEach(function(pair) {{
      var a=positions[pair[0]], b=positions[pair[1]];
      x.push(a[0],b[0],null); y.push(a[1],b[1],null); z.push(a[2],b[2],null);
    }});
    return {{x:x,y:y,z:z}};
  }}

  function cellCoordinates(box) {{
    if (!box) return {{x:[],y:[],z:[]}};
    var cell=box.v, o=box.o.map(function(v,i){{return v-CENTRE[i];}}),
      a=cell[0], b=cell[1], c=cell[2];
    function add() {{
      var p=o.slice();
      for (var n=0;n<arguments.length;n++) for (var q=0;q<3;q++) p[q]+=arguments[n][q];
      return p;
    }}
    var corners=[o,add(a),add(b),add(c),add(a,b),add(a,c),add(b,c),add(a,b,c)];
    return lineCoordinates([[0,1],[0,2],[0,3],[1,4],[1,5],[2,4],[2,6],
      [3,5],[3,6],[4,7],[5,7],[6,7]], corners);
  }}

  function shapeEdges(shape) {{
    var seen={{}}, pairs=[];
    shape.f.forEach(function(face) {{
      [[face[0],face[1]],[face[1],face[2]],[face[0],face[2]]].forEach(function(pair) {{
        var a=Math.min(pair[0],pair[1]), b=Math.max(pair[0],pair[1]), key=a+','+b;
        if (!seen[key]) {{ seen[key]=true; pairs.push([a,b]); }}
      }});
    }});
    return lineCoordinates(pairs, shape.v);
  }}

  function frameTraces(frame) {{
    var traces=[], positions=frame.p, symbols=frame.s;
    var groups={{}};
    symbols.forEach(function(sym,idx) {{
      (groups[sym] || (groups[sym]=[])).push(idx);
    }});
    if (STYLE !== 'sticks') ELEMENTS.forEach(function(sym) {{
      var indices=groups[sym];
      if (!indices || !indices.length) return;
      var scale=typeof ATOM_SCALE === 'number' ? ATOM_SCALE : (ATOM_SCALE[sym] ?? 0.4);
      var radius=(RADII[sym] || DEFAULT_RADIUS)*scale;
      traces.push(Object.assign(sphereBatch(positions,indices,radius),
        {{type:'mesh3d',color:COLORS[sym] || '#FF69B4',opacity:1,flatshading:false,
          lighting:{{diffuse:0.8,specular:0.4,roughness:0.5,ambient:0.4,fresnel:0.2}},
          lightposition:{{x:100,y:200,z:150}},hoverinfo:'none',
          name:'atoms_'+sym,legendgroup:'elem_'+sym,
          visible:elemVisible[sym] !== false,showlegend:false}}));
    }});
    ELEMENTS.forEach(function(sym) {{
      var indices=groups[sym];
      if (!indices || !indices.length) return;
      var scale=typeof ATOM_SCALE === 'number' ? ATOM_SCALE : (ATOM_SCALE[sym] ?? 0.4);
      var x=[],y=[],z=[];
      indices.forEach(function(idx) {{
        var p=positions[idx];
        x.push(p[0]); y.push(p[1]); z.push(p[2]);
      }});
      traces.push({{type:'scatter3d',x:x,y:y,z:z,mode:'markers',
        marker:{{size:Math.max((RADII[sym]||DEFAULT_RADIUS)*Math.max(scale,0.25)*70,12),
          color:'rgba(0,0,0,0.01)',opacity:0.01}},hoverinfo:'none',showlegend:false,
        name:'click_targets_'+sym,legendgroup:'elem_'+sym,
        visible:elemVisible[sym] !== false}});
    }});
    var visibleBonds=frame.b.filter(function(pair) {{
      return elemVisible[symbols[pair[0]]] !== false && elemVisible[symbols[pair[1]]] !== false;
    }});
    if (STYLE !== 'spacefill') traces.push(Object.assign(lineCoordinates(visibleBonds,positions),
      {{type:'scatter3d',mode:'lines',line:{{color:'#888888',width:4}},hoverinfo:'skip',showlegend:false,
        name:'bonds',legendgroup:'bonds',visible:ELEMENTS.some(function(s){{return elemVisible[s];}})}}));
    var shapeBatches={{}};
    frame.h.forEach(function(shape,idx) {{
      var meta=SHAPES_META[idx], batch=shapeBatches[meta.batch];
      if (!batch) batch=shapeBatches[meta.batch]={{style:meta,x:[],y:[],z:[],i:[],j:[],k:[],
        ex:[],ey:[],ez:[]}};
      var offset=batch.x.length;
      shape.v.forEach(function(p) {{ batch.x.push(p[0]); batch.y.push(p[1]); batch.z.push(p[2]); }});
      shape.f.forEach(function(f) {{
        batch.i.push(offset+f[0]); batch.j.push(offset+f[1]); batch.k.push(offset+f[2]);
      }});
      var edges=shapeEdges(shape);
      batch.ex.push.apply(batch.ex,edges.x);
      batch.ey.push.apply(batch.ey,edges.y);
      batch.ez.push.apply(batch.ez,edges.z);
    }});
    Object.keys(shapeBatches).forEach(function(batchId) {{
      var batch=shapeBatches[batchId], meta=batch.style, legendgroup='poly_group_'+meta.group;
      traces.push({{type:'mesh3d',x:new Float32Array(batch.x),y:new Float32Array(batch.y),
        z:new Float32Array(batch.z),i:new Uint32Array(batch.i),j:new Uint32Array(batch.j),
        k:new Uint32Array(batch.k),color:meta.color,opacity:meta.opacity,
        flatshading:true,hoverinfo:'skip',showlegend:false,name:'poly_batch_'+batchId+'_face',
        legendgroup:legendgroup,visible:polyGroupVisible[meta.group] !== false}});
      traces.push({{type:'scatter3d',x:batch.ex,y:batch.ey,z:batch.ez,mode:'lines',
        line:{{color:meta.color,width:3}},opacity:meta.edge_opacity,hoverinfo:'skip',showlegend:false,
        name:'poly_batch_'+batchId+'_edge',legendgroup:legendgroup,
        visible:polyGroupVisible[meta.group] !== false}});
    }});
    if (frame.c) traces.push(Object.assign(cellCoordinates(frame.c),{{type:'scatter3d',mode:'lines',
      line:{{color:{json.dumps(theme["cell_color"])},width:2,dash:'dot'}},hoverinfo:'skip',showlegend:false,name:'unit_cell'}}));
    return traces;
  }}

  function init() {{
    var plots = document.querySelectorAll('.js-plotly-plot');
    if (!plots.length) {{ setTimeout(init, 200); return; }}
    var gd = document.getElementById('{{plot_id}}') || plots[0];
    if (gd.__viewAtomsReady) return;
    gd.__viewAtomsReady = true;
    var touchMode = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
    var selectAtPointerDown = false;
    var touchPoints = {{}}, pinchDistance = null, pinching = false;
    function currentPinchDistance() {{
      var points=Object.values(touchPoints);
      return points.length < 2 ? null
        : Math.hypot(points[0].x-points[1].x,points[0].y-points[1].y);
    }}
    gd.addEventListener('pointerdown', function(ev) {{
      selectAtPointerDown = !!ev.shiftKey || ev.pointerType === 'touch';
      if (ev.pointerType !== 'touch') return;
      touchPoints[ev.pointerId]={{x:ev.clientX,y:ev.clientY}};
      pinchDistance=currentPinchDistance();
      if (pinchDistance !== null) {{
        pinching=true; selectAtPointerDown=false;
        ev.preventDefault(); ev.stopImmediatePropagation();
      }}
    }}, true);

    function resizePlot() {{ try {{ Plotly.Plots.resize(gd); }} catch(e) {{}} }}
    window.addEventListener('resize', resizePlot);
    setTimeout(resizePlot, 50); setTimeout(resizePlot, 300);

    // Plotly cancels its internal 3-D drag whenever trace data redraws. While
    // playing, keep the same camera controls independent of those redraws.
    var cameraDrag=null, queuedCamera=null, cameraRaf=null;
    function liveCamera() {{
      try {{ return gd._fullLayout.scene._scene.getCamera(); }} catch(e) {{}}
      return gd.layout.scene.camera || {{}};
    }}
    function copyCamera(camera) {{
      return JSON.parse(JSON.stringify(camera || {{}}));
    }}
    function normalise(v) {{
      var length=Math.hypot(v.x,v.y,v.z) || 1;
      return {{x:v.x/length,y:v.y/length,z:v.z/length}};
    }}
    function cross(a,b) {{
      return {{x:a.y*b.z-a.z*b.y,y:a.z*b.x-a.x*b.z,z:a.x*b.y-a.y*b.x}};
    }}
    function queueCamera(camera) {{
      queuedCamera=camera;
      gd.layout.scene.camera=camera;
      if (cameraRaf !== null) return;
      cameraRaf=requestAnimationFrame(function() {{
        cameraRaf=null;
        var next=queuedCamera; queuedCamera=null;
        Plotly.relayout(gd,{{'scene.camera':next}});
      }});
    }}
    function isScenePointer(ev) {{
      return ev.target && String(ev.target.tagName).toLowerCase() === 'canvas';
    }}
    gd.addEventListener('pointerdown', function(ev) {{
      if (!playing || ev.shiftKey || ev.button !== 0 || !isScenePointer(ev)) return;
      var dragmode=gd._fullLayout.scene.dragmode;
      if (dragmode === false) return;
      var camera=copyCamera(liveCamera());
      camera.eye=camera.eye || {{x:1.25,y:1.25,z:1.25}};
      camera.center=camera.center || {{x:0,y:0,z:0}};
      camera.up=camera.up || {{x:0,y:0,z:1}};
      cameraDrag={{x:ev.clientX,y:ev.clientY,camera:camera,pointerId:ev.pointerId,
        dragmode:dragmode || 'orbit'}};
      ev.preventDefault(); ev.stopImmediatePropagation();
    }},true);
    window.addEventListener('pointermove', function(ev) {{
      if (ev.pointerType === 'touch' && touchPoints[ev.pointerId]) {{
        touchPoints[ev.pointerId]={{x:ev.clientX,y:ev.clientY}};
        var distance=currentPinchDistance();
        if (pinching) {{
          if (distance !== null && pinchDistance) {{
            var pinchCamera=copyCamera(liveCamera());
            var pinchEye=pinchCamera.eye || {{x:1.25,y:1.25,z:1.25}};
            var pinchCenter=pinchCamera.center || {{x:0,y:0,z:0}};
            var factor=Math.max(0.5,Math.min(2,pinchDistance/distance));
            pinchCamera.eye={{x:pinchCenter.x+(pinchEye.x-pinchCenter.x)*factor,
              y:pinchCenter.y+(pinchEye.y-pinchCenter.y)*factor,
              z:pinchCenter.z+(pinchEye.z-pinchCenter.z)*factor}};
            pinchCamera.center=pinchCenter;
            queueCamera(pinchCamera);
          }}
          pinchDistance=distance;
          ev.preventDefault(); ev.stopImmediatePropagation();
          return;
        }}
      }}
      if (!cameraDrag || ev.pointerId !== cameraDrag.pointerId) return;
      var dx=ev.clientX-cameraDrag.x, dy=ev.clientY-cameraDrag.y;
      cameraDrag.x=ev.clientX; cameraDrag.y=ev.clientY;
      var camera=cameraDrag.camera, eye=camera.eye, center=camera.center;
      var vx=eye.x-center.x, vy=eye.y-center.y, vz=eye.z-center.z;
      var distance=Math.hypot(vx,vy,vz) || 1;
      var dragmode=cameraDrag.dragmode;
      if (dragmode === 'pan') {{
        var view=normalise({{x:-vx,y:-vy,z:-vz}});
        var right=cross(view,camera.up);
        if (Math.hypot(right.x,right.y,right.z) < 1e-9)
          right=cross(view,{{x:0,y:1,z:0}});
        right=normalise(right);
        var screenUp=normalise(cross(right,view));
        var scale=distance*0.0025;
        var tx=(-dx*right.x+dy*screenUp.x)*scale;
        var ty=(-dx*right.y+dy*screenUp.y)*scale;
        var tz=(-dx*right.z+dy*screenUp.z)*scale;
        camera.eye={{x:eye.x+tx,y:eye.y+ty,z:eye.z+tz}};
        camera.center={{x:center.x+tx,y:center.y+ty,z:center.z+tz}};
      }} else if (dragmode === 'zoom') {{
        var factor=Math.exp(dy*0.01);
        camera.eye={{x:center.x+vx*factor,y:center.y+vy*factor,z:center.z+vz*factor}};
      }} else {{
        var az=Math.atan2(vx,vy)+dx*0.008;
        var el=Math.asin(Math.max(-1,Math.min(1,vz/distance)));
        if (dragmode !== 'turntable') el+=dy*0.008;
        el=Math.max(-Math.PI/2+0.01,Math.min(Math.PI/2-0.01,el));
        var horizontal=distance*Math.cos(el);
        camera.eye={{x:center.x+horizontal*Math.sin(az),
          y:center.y+horizontal*Math.cos(az),z:center.z+distance*Math.sin(el)}};
      }}
      queueCamera(camera);
      ev.preventDefault(); ev.stopImmediatePropagation();
    }},true);
    function stopCameraDrag(ev) {{
      var wasPinching=pinching;
      if (ev && ev.pointerType === 'touch') delete touchPoints[ev.pointerId];
      if (Object.keys(touchPoints).length < 2) pinchDistance=null;
      if (!Object.keys(touchPoints).length) pinching=false;
      if (cameraDrag && (!ev || ev.pointerId === cameraDrag.pointerId)) cameraDrag=null;
      if (wasPinching && ev) {{ ev.preventDefault(); ev.stopImmediatePropagation(); }}
    }}
    window.addEventListener('pointerup',stopCameraDrag,true);
    window.addEventListener('pointercancel',stopCameraDrag,true);
    gd.addEventListener('wheel',function(ev) {{
      if (!playing || !isScenePointer(ev)) return;
      var camera=copyCamera(liveCamera());
      var eye=camera.eye || {{x:1.25,y:1.25,z:1.25}};
      var center=camera.center || {{x:0,y:0,z:0}};
      var factor=Math.exp(ev.deltaY*0.001);
      camera.eye={{x:center.x+(eye.x-center.x)*factor,
        y:center.y+(eye.y-center.y)*factor,z:center.z+(eye.z-center.z)*factor}};
      camera.center=center;
      queueCamera(camera);
      ev.preventDefault(); ev.stopImmediatePropagation();
    }},true);

    // ── camera annotation ────────────────────────────────────────────────
    var camThrottle = null;
    function updateCamAnnotation() {{
      if (camThrottle) return;
      camThrottle = requestAnimationFrame(function() {{
        camThrottle = null;
        try {{
          var camera = gd._fullLayout.scene._scene.getCamera();
          var eye=camera.eye, center=camera.center || {{x:0,y:0,z:0}};
          var ex=eye.x-center.x, ey=eye.y-center.y, ez=eye.z-center.z;
          var d = Math.sqrt(ex*ex+ey*ey+ez*ez);
          var el = Math.asin(Math.max(-1,Math.min(1,ez/d)))*180/Math.PI;
          var az = Math.atan2(ex,ey)*180/Math.PI;
          var txt = 'Az\u202f'+az.toFixed(1)+'\u00b0\u2002El\u202f'+el.toFixed(1)
                  + '\u00b0\u2002|\u2002eye ('
                  + eye.x.toFixed(3)+', '+eye.y.toFixed(3)+', '+eye.z.toFixed(3)+')';
          var nodes = gd.querySelectorAll('.annotation-text-g text');
          if (nodes.length) nodes[0].textContent = txt;
        }} catch(e) {{}}
      }});
    }}
    gd.on('plotly_relayout', updateCamAnnotation);
    gd.on('plotly_afterplot', updateCamAnnotation);

    // ── status bar ───────────────────────────────────────────────────────
    var root = gd.closest ? gd.closest('#va-root') : null;
    var statusEl = root ? root.querySelector('#va-status') : null;
    var clearBtn = root ? root.querySelector('#va-clear') : null;
    if (ENABLE_MEASUREMENTS && touchMode && statusEl)
      statusEl.textContent = 'Tap an atom to start measuring';
    if (ENABLE_MEASUREMENTS && !statusEl && gd.parentElement) {{
      gd.parentElement.style.position = 'relative';
      var panel = document.createElement('div');
      panel.style.cssText = 'position:absolute;left:8px;top:8px;z-index:1000;display:flex;'
        +'align-items:center;gap:10px;padding:5px 8px;border-radius:4px;font:11px monospace;'
        +'pointer-events:auto;background:{theme["toolbar_bg"]};color:{theme["status_color"]};'
        +'border:1px solid {theme["toolbar_border"]}';
      statusEl = document.createElement('span');
      statusEl.textContent = 'Shift+click an atom to start measuring';
      clearBtn = document.createElement('button');
      clearBtn.textContent = 'Clear measurements';
      clearBtn.style.cssText = 'padding:3px 8px;font:11px monospace;cursor:pointer;border-radius:4px;'
        +'background:{theme["hover_bg"]};color:{theme["accent"]};border:1px solid {theme["accent"]}';
      panel.appendChild(statusEl); panel.appendChild(clearBtn);
      gd.parentElement.appendChild(panel);
    }}
    function setStatus(msg, color) {{
      if (!statusEl) return;
      statusEl.textContent = msg;
      statusEl.style.color = color || '{theme["status_color"]}';
    }}

    // ── apply current visibility state to gd.data ─────────────────────
    // We set visibility directly on gd.data traces by legendgroup name,
    // then call Plotly.restyle (cheap – no re-layout).
    // Polyhedra are grouped by name.

    function updateBonds() {{
      var bondIndex=gd.data.findIndex(function(tr){{return tr.legendgroup === 'bonds';}});
      if (bondIndex < 0) return;
      var frame=FRAMES[currentFrame];
      var pairs=frame.b.filter(function(pair) {{
        return elemVisible[frame.s[pair[0]]] !== false && elemVisible[frame.s[pair[1]]] !== false;
      }});
      var lines=lineCoordinates(pairs,frame.p);
      Plotly.restyle(gd,{{x:[lines.x],y:[lines.y],z:[lines.z]}},[bondIndex]);
    }}

    function applyVisibility() {{
      var updates = {{}};
      gd.data.forEach(function(tr, i) {{
        var lg = tr.legendgroup || '';
        var vis;
        if (lg.indexOf('elem_') === 0) {{
          var sym = lg.slice(5);
          vis = elemVisible[sym] !== false;
        }} else if (lg.indexOf('poly_group_') === 0) {{
          var group = parseInt(lg.slice(11), 10);
          vis = polyGroupVisible[group] !== false;
        }} else if (lg === 'bonds') {{
          var anyVisible = ELEMENTS.some(function(s) {{ return elemVisible[s]; }});
          vis = anyVisible;
        }} else {{
          return; // unit_cell and measurement traces — don't touch
        }}
        updates[i] = vis;
      }});
      var indices = Object.keys(updates).map(Number);
      if (indices.length)
        Plotly.restyle(gd, {{'visible': indices.map(function(i){{ return updates[i]; }})}}, indices);
      updateBonds();
    }}

    function applyPolyVisibility(group) {{
      var legendgroup='poly_group_'+group, indices=[];
      gd.data.forEach(function(trace,index) {{
        if (trace.legendgroup === legendgroup) indices.push(index);
      }});
      if (indices.length)
        Plotly.restyle(gd,{{visible:indices.map(function(){{return polyGroupVisible[group];}})}},indices);
    }}

    // ── element checkboxes ───────────────────────────────────────────────
    ELEMENTS.forEach(function(sym) {{
      var cb = document.getElementById('va-elem-' + sym);
      if (!cb) return;
      cb.checked = elemVisible[sym];
      cb.addEventListener('change', function() {{
        elemVisible[sym] = cb.checked;
        applyVisibility();
      }});
    }});

    // ── polyhedron checkboxes (grouped by name) ───────────────────────────
    var seenGroups = {{}};
    SHAPES_META.forEach(function(s) {{
      if (seenGroups[s.group]) return;
      seenGroups[s.group] = true;
      var cb = document.getElementById('va-poly-group-' + s.group);
      if (!cb) return;
      cb.checked = polyGroupVisible[s.group];
      cb.addEventListener('change', function() {{
        polyGroupVisible[s.group] = cb.checked;
        applyPolyVisibility(s.group);
      }});
    }});

    // ── click handler: Shift+click ────────────────────────────────────────
    function atomFromEvent(data) {{
      if (!data || !data.points || !data.points.length) return null;
      for (var p = 0; p < data.points.length; p++) {{
        var pt = data.points[p];
        var atom = null;
        var traceName=pt.data && pt.data.name ? pt.data.name : '';
        var groupedSym=null, groupedPoint=null;
        if (traceName.indexOf('atoms_') === 0 && pt.pointNumber !== undefined) {{
          groupedSym=traceName.slice(6);
          groupedPoint=Math.floor(Number(pt.pointNumber)/UNIT_SPHERE.x.length);
        }} else if (traceName.indexOf('click_targets_') === 0
                   && pt.pointNumber !== undefined) {{
          groupedSym=traceName.slice(14);
          groupedPoint=Number(pt.pointNumber);
        }}
        if (groupedSym !== null) {{
          var groupIndices=[];
          FRAMES[currentFrame].s.forEach(function(sym,idx) {{
            if (sym === groupedSym) groupIndices.push(idx);
          }});
          var idxFromGroup=groupIndices[groupedPoint];
          if (idxFromGroup !== undefined) {{
            atom={{atom_index:idxFromGroup,atom_symbol:groupedSym,
              atom_position:FRAMES[currentFrame].p[idxFromGroup]}};
          }}
        }} else if (pt.data && pt.data.meta && pt.data.meta.atom_index !== undefined) {{
          atom = pt.data.meta;
        }} else if (pt.customdata && pt.customdata.atom_index !== undefined) {{
          atom = pt.customdata;
        }} else {{
          var name = pt.data && pt.data.name ? pt.data.name : '';
          var m = name.match(/^[A-Za-z]+_(\\d+)$/);
          if (m) {{
            var idxFromName = parseInt(m[1], 10);
            var frameAtom = FRAMES[currentFrame];
            atom = {{
              atom_index: idxFromName,
              atom_symbol: frameAtom.s[idxFromName],
              atom_position: frameAtom.p[idxFromName]
            }};
          }}
        }}
        if (!atom) continue;
        var idx = atom.atom_index !== undefined ? atom.atom_index : atom.index;
        var sym = atom.atom_symbol || atom.sym;
        var pos = atom.atom_position || atom.pos;
        if (idx === undefined || !sym || !pos || elemVisible[sym] === false) continue;
        return {{index: Number(idx), sym: sym, pos: pos}};
      }}
      return null;
    }}

    // Mesh batches carry only a compact atom-index map. Draw the tooltip in
    // HTML so Plotly does not copy hover metadata to every sphere vertex.
    var hoverHost=gd.parentElement || gd;
    hoverHost.style.position='relative';
    var atomHover=document.createElement('div');
    atomHover.setAttribute('role','tooltip');
    atomHover.style.cssText='display:none;position:absolute;z-index:1200;pointer-events:none;'
      +'padding:6px 8px;border-radius:3px;white-space:nowrap;font:12px monospace;'
      +'background:{theme["hover_bg"]};color:{theme["hover_text"]};'
      +'border:1px solid {theme["hover_border"]};';
    hoverHost.appendChild(atomHover);
    gd.on('plotly_hover', function(data) {{
      var atom=atomFromEvent(data);
      if (!atom) {{ atomHover.style.display='none'; return; }}
      var raw=FRAMES[currentFrame].r[atom.index];
      atomHover.innerHTML='<b>'+atom.sym+'</b><br>Index: '+atom.index
        +'<br>x: '+raw[0].toFixed(4)+'\u00a0\u00c5<br>y: '+raw[1].toFixed(4)
        +'\u00a0\u00c5<br>z: '+raw[2].toFixed(4)+'\u00a0\u00c5';
      atomHover.style.display='block';
      var ev=data && data.event, box=hoverHost.getBoundingClientRect();
      var left=ev && ev.clientX !== undefined ? ev.clientX-box.left+12 : 12;
      var top=ev && ev.clientY !== undefined ? ev.clientY-box.top+12 : 12;
      left=Math.max(4,Math.min(left,hoverHost.clientWidth-atomHover.offsetWidth-4));
      top=Math.max(4,Math.min(top,hoverHost.clientHeight-atomHover.offsetHeight-4));
      atomHover.style.left=left+'px'; atomHover.style.top=top+'px';
    }});
    gd.on('plotly_unhover', function() {{ atomHover.style.display='none'; }});

    function addMeasurement(a, b) {{
      var d = dist3(a.pos, b.pos);
      var mx=(a.pos[0]+b.pos[0])/2, my=(a.pos[1]+b.pos[1])/2, mz=(a.pos[2]+b.pos[2])/2;
      var lineTrace = {{type:'scatter3d', mode:'lines',
        x:[a.pos[0],b.pos[0]], y:[a.pos[1],b.pos[1]], z:[a.pos[2],b.pos[2]],
        line:{{color:'{theme["accent"]}',width:5}},
        hoverinfo:'none', showlegend:false, name:'measure_line'}};
      var labelTrace = {{type:'scatter3d', mode:'text+markers',
        x:[mx], y:[my], z:[mz],
        text:[d.toFixed(3)+' \u00c5'],
        textfont:{{color:'{theme["accent"]}',size:13,family:'monospace'}},
        textposition:'top center',
        marker:{{size:3,color:'{theme["accent"]}',opacity:0.8}},
        hoverinfo:'none', showlegend:false, name:'measure_label'}};
      var nBefore = gd.data.length;
      Plotly.addTraces(gd, [lineTrace, labelTrace]);
      measurements.push({{traceIndices:[nBefore,nBefore+1]}});
    }}

    gd.on('plotly_click', function(data) {{
      var ev = (data && data.event) ? data.event : null;
      var selecting = selectAtPointerDown || !!(ev && ev.shiftKey);
      selectAtPointerDown = false;
      if (!ENABLE_MEASUREMENTS || !selecting) return;
      var atom = atomFromEvent(data);
      if (atom === null) return;
      if (firstAtom === null) {{
        firstAtom = atom;
        setStatus('\u25cf Selected: '+atom.sym+' #'+atom.index
                  +'  \u2014  '+(touchMode ? 'tap' : 'Shift+click')+' a second atom to measure',
                  '{theme["select_color"]}');
      }} else if (firstAtom.index === atom.index) {{
        firstAtom = null;
        setStatus('Selection cleared.', '{theme["status_color"]}');
      }} else {{
        addMeasurement(firstAtom, atom);
        var d = dist3(firstAtom.pos, atom.pos);
        setStatus(firstAtom.sym+'#'+firstAtom.index+' \u2194 '
                  +atom.sym+'#'+atom.index+':  '+d.toFixed(4)+' \u00c5',
                  '{theme["accent"]}');
        firstAtom = null;
      }}
    }});

    // ── clear measurements button ─────────────────────────────────────────
    function clearMeasurements() {{
      var removed=Promise.resolve();
      if (measurements.length) {{
        var toRemove = [];
        measurements.forEach(function(m) {{ toRemove = toRemove.concat(m.traceIndices); }});
        toRemove.sort(function(a,b){{return b-a;}});
        removed=Plotly.deleteTraces(gd, toRemove);
      }}
      measurements = []; firstAtom = null;
      return removed;
    }}
    if (clearBtn) {{
      clearBtn.addEventListener('click', function() {{
        clearMeasurements();
        setStatus('Measurements cleared.', '{theme["status_color"]}');
      }});
    }}

    // ── trajectory controls ───────────────────────────────────────────────
    if (N_FRAMES > 1) {{
      var slider   = root ? root.querySelector('#va-frame-slider') : null;
      var frameLbl = root ? root.querySelector('#va-frame-label') : null;
      var playBtn  = root ? root.querySelector('#va-play') : null;
      var nextFrame = null;
      var rendering = false;
      var renderPromise = Promise.resolve();

      function canRestyle(traces) {{
        if (gd.data.length !== traces.length) return false;
        for (var i=0; i<traces.length; i++) {{
          if (gd.data[i].type !== traces[i].type || gd.data[i].name !== traces[i].name)
            return false;
          if (traces[i].name.indexOf('atoms_') === 0
              && gd.data[i].x.length !== traces[i].x.length) return false;
        }}
        return true;
      }}

      function renderFrame(traces) {{
        if (!canRestyle(traces)) return Plotly.react(gd,traces,gd.layout);
        var indices=traces.map(function(_,i){{return i;}});
        return Plotly.restyle(gd,{{
          x:traces.map(function(trace){{return trace.x;}}),
          y:traces.map(function(trace){{return trace.y;}}),
          z:traces.map(function(trace){{return trace.z;}})
        }},indices).then(function() {{
          var polyIndices=[], polyMeshes=[];
          traces.forEach(function(trace,i) {{
            if (trace.type === 'mesh3d' && trace.name.indexOf('poly_') === 0) {{
              polyIndices.push(i); polyMeshes.push(trace);
            }}
          }});
          if (!polyIndices.length) return;
          return Plotly.restyle(gd,{{
            i:polyMeshes.map(function(trace){{return trace.i;}}),
            j:polyMeshes.map(function(trace){{return trace.j;}}),
            k:polyMeshes.map(function(trace){{return trace.k;}})
          }},polyIndices);
        }});
      }}

      function goToFrame(f) {{
        nextFrame = Math.max(0, Math.min(N_FRAMES-1, f));
        if (rendering) return renderPromise;
        rendering = true;
        function renderLatest() {{
          var target = nextFrame;
          nextFrame = null;
          return clearMeasurements()
            .then(function() {{ return renderFrame(frameTraces(FRAMES[target])); }})
            .then(function() {{
              currentFrame = target;
              if (slider) slider.value = target;
              if (frameLbl) frameLbl.textContent = (target+1)+' / '+N_FRAMES;
              if (!slider && gd.layout.sliders && gd.layout.sliders.length)
                gd.layout.sliders[0].active = target;
              if (nextFrame !== null) return renderLatest();
              rendering = false;
            }});
        }}
        renderPromise = renderLatest();
        return renderPromise;
      }}

      function scheduleNextFrame(delay) {{
        clearTimeout(playTimer);
        if (!playing) return;
        playTimer = setTimeout(function() {{
          if (!playing) return;
          var started = Date.now();
          goToFrame((currentFrame+1) % N_FRAMES).then(function() {{
            scheduleNextFrame(Math.max(0, 250 - (Date.now() - started)));
          }});
        }}, delay);
      }}

      if (slider) {{
        slider.addEventListener('input', function() {{
          goToFrame(parseInt(slider.value, 10));
        }});
      }}
      if (playBtn) {{
        playBtn.addEventListener('click', function() {{
          playing = !playing;
          playBtn.textContent = playing ? '\u23f8 Pause' : '\u25b6 Play';
          if (playing) {{
            scheduleNextFrame(250);
          }} else {{
            clearTimeout(playTimer);
          }}
        }});
      }}

      // Native-looking notebook controls use method="skip" and arrive here.
      gd.on('plotly_sliderchange', function(event) {{
        var f = Number(event.step && event.step.args ? event.step.args[0] : 0);
        goToFrame(f);
      }});
      gd.on('plotly_buttonclicked', function(event) {{
        var action = event.button && event.button.args ? event.button.args[0] : null;
        if (action === 'play' && !playing) {{ playing=true; scheduleNextFrame(250); }}
        if (action === 'pause') {{ playing=false; clearTimeout(playTimer); }}
      }});

    }}
  }}

  document.addEventListener('DOMContentLoaded', init);
  if (document.readyState !== 'loading') init();
}})();
</script>
"""


def _enable_notebook_measurements(
    fig: go.Figure,
    post_script: str,
    plotly_config: dict,
) -> None:
    """Make notebook and direct HTML representations include viewer JavaScript."""
    original_to_html = fig.to_html
    original_write_html = fig.write_html
    original_show = fig.show

    def _to_html(self, *args, **kwargs):
        kwargs.setdefault("post_script", post_script)
        kwargs.setdefault("auto_play", False)
        return original_to_html(*args, **kwargs)

    def _write_html(self, *args, **kwargs):
        kwargs.setdefault("post_script", post_script)
        kwargs.setdefault("auto_play", False)
        return original_write_html(*args, **kwargs)

    def _show(self, *args, **kwargs):
        renderer = kwargs.get("renderer", args[0] if args else None)
        if renderer in {"png", "jpeg", "jpg", "svg", "pdf", "json"}:
            return original_show(*args, **kwargs)
        in_notebook = _in_jupyter() and renderer != "browser"
        html = original_to_html(
            full_html=not in_notebook,
            include_plotlyjs=True,
            include_mathjax=False,
            config=kwargs.get("config", plotly_config),
            default_width=kwargs.get("width", "100%"),
            default_height=kwargs.get("height", "650px"),
            post_script=post_script,
            auto_play=False,
        )
        if in_notebook:
            from IPython.display import HTML, display
            return display(HTML(html))
        temporary = tempfile.NamedTemporaryFile(
            suffix=".html", delete=False, mode="w", encoding="utf-8",
        )
        temporary.write(html); temporary.close()
        return webbrowser.open("file://" + os.path.abspath(temporary.name))

    def _repr_mimebundle(self, include=None, exclude=None, validate=True, **kwargs):
        return {
            "text/html": original_to_html(
                full_html=False,
                include_plotlyjs=True,
                include_mathjax=False,
                config=plotly_config,
                default_width="100%",
                default_height="650px",
                post_script=post_script,
                auto_play=False,
            )
        }

    fig.to_html = MethodType(_to_html, fig)
    fig.write_html = MethodType(_write_html, fig)
    fig.show = MethodType(_show, fig)
    fig._ipython_display_ = MethodType(lambda self: self.show(), fig)
    fig._repr_mimebundle_ = MethodType(_repr_mimebundle, fig)


# ---------------------------------------------------------------------------
# HTML wrapper
# ---------------------------------------------------------------------------
def _wrap_html(
    plotly_div: str,
    js_block: str,
    theme: dict[str, str],
    n_frames: int,
    elements: list[str],
    elements_colors: dict[str, str],
    shapes_meta: list[dict],
    hidden_elements: set[str],
    enable_measurements: bool = True,
) -> str:
    th = theme

    # Element checkboxes
    elem_cbs = ""
    for sym in elements:
        checked = "" if sym in hidden_elements else "checked"
        col = elements_colors.get(sym, "#aaaaaa")
        elem_cbs += (
            f'<label style="display:inline-flex;align-items:center;gap:4px;'
            f'margin-right:10px;cursor:pointer;color:{th["cb_text"]};font-size:12px;">'
            f'<input type="checkbox" id="va-elem-{sym}" {checked} '
            f'style="accent-color:{col};">'
            f'<span style="display:inline-block;width:10px;height:10px;'
            f'border-radius:50%;background:{col};margin-right:2px;"></span>'
            f'{sym}</label>'
        )

    # Polyhedron checkboxes, one per named group
    poly_cbs = ""
    seen_groups: set[int] = set()
    for sm in shapes_meta:
        group = sm["group"]
        if group in seen_groups:
            continue
        seen_groups.add(group)
        checked = "checked" if sm["visible"] else ""
        color = sm["color"]
        poly_cbs += (
            f'<label style="display:inline-flex;align-items:center;gap:4px;'
            f'margin-right:10px;cursor:pointer;color:{th["cb_text"]};font-size:12px;">'
            f'<input type="checkbox" id="va-poly-group-{group}" {checked} '
            f'style="accent-color:{color};">'
            f'<span style="display:inline-block;width:10px;height:10px;'
            f'background:{color};opacity:0.7;margin-right:2px;"></span>'
            f'{escape(sm["name"])}</label>'
        )

    slider_html = ""
    if n_frames > 1:
        slider_html = f"""
<div id="va-traj-bar">
  <button id="va-play">&#9654; Play</button>
  <input id="va-frame-slider" type="range" min="0" max="{n_frames-1}" value="0" step="1">
  <span id="va-frame-label">1 / {n_frames}</span>
</div>"""

    visibility_row = ""
    if elem_cbs or poly_cbs:
        sections = []
        if elem_cbs:
            sections.append(
                f'<span style="margin-right:6px;color:{th["hint_color"]};font-size:11px;">Atoms:</span>'
                + elem_cbs
            )
        if poly_cbs:
            sections.append(
                f'<span style="margin-right:6px;color:{th["hint_color"]};font-size:11px;">Polyhedra:</span>'
                + poly_cbs
            )
        visibility_row = (
            f'<div id="va-visibility" style="display:flex;align-items:center;'
            f'flex-wrap:wrap;gap:4px;padding:5px 14px;'
            f'background:{th["toolbar_bg"]};border-bottom:1px solid {th["toolbar_border"]};">'
            + "  ".join(sections)
            + "</div>"
        )

    measurement_toolbar = ""
    if enable_measurements:
        measurement_toolbar = """
  <div id="va-toolbar">
    <span id="va-status">Shift+click an atom to start measuring</span>
    <span id="va-hint">Shift+click &#8594; select &#8195; Shift+click again &#8594; measure</span>
    <button id="va-clear">Clear measurements</button>
  </div>"""

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>
  html, body {{ margin:0; padding:0; height:100%; width:100%;
    background:{th["body_bg"]}; font-family:monospace; overflow:hidden; }}
  #va-root {{ display:flex; flex-direction:column; height:100vh; height:100dvh; width:100vw; }}
  #va-toolbar {{ display:flex; align-items:center; gap:12px;
    padding:6px 14px; background:{th["toolbar_bg"]};
    border-bottom:1px solid {th["toolbar_border"]}; flex:0 0 auto; }}
  #va-status {{ flex:1; font-size:12px; color:{th["status_color"]}; }}
  #va-clear {{ padding:4px 12px; font-size:11px; font-family:monospace;
    background:{th["hover_bg"]}; color:{th["accent"]};
    border:1px solid {th["accent"]}; border-radius:4px; cursor:pointer; }}
  #va-clear:hover {{ filter:brightness(1.15); }}
  #va-hint {{ font-size:11px; color:{th["hint_color"]}; }}
  #va-traj-bar {{ display:flex; align-items:center; gap:12px;
    padding:6px 14px; background:{th["toolbar_bg"]};
    border-bottom:1px solid {th["toolbar_border"]}; flex:0 0 auto; }}
  #va-play {{ padding:4px 12px; font-size:12px; font-family:monospace;
    background:{th["hover_bg"]}; color:{th["select_color"]};
    border:1px solid {th["select_color"]}; border-radius:4px; cursor:pointer; }}
  #va-play:hover {{ filter:brightness(1.15); }}
  #va-frame-slider {{ flex:1; }}
  #va-frame-label {{ font-size:12px; color:{th["status_color"]}; min-width:70px; text-align:right; }}
  #va-plot-wrap {{ flex:1 1 auto; min-height:0; position:relative; touch-action:none; }}
  #va-plot-wrap .js-plotly-plot, #va-plot-wrap .plot-container {{
    width:100% !important; height:100% !important; }}
  @media (max-width: 600px), (pointer: coarse) {{
    #va-toolbar {{ flex-wrap:wrap; gap:6px 10px;
      padding:6px max(8px, env(safe-area-inset-right)) 6px max(8px, env(safe-area-inset-left)); }}
    #va-status {{ flex-basis:calc(100% - 100px); }}
    #va-hint {{ display:none; }}
    #va-clear, #va-play {{ min-height:44px; }}
    #va-visibility {{ max-height:22vh; overflow:auto; }}
    #va-traj-bar {{ gap:8px; padding:4px 8px; }}
    #va-frame-label {{ min-width:52px; }}
    input[type="checkbox"] {{ width:20px; height:20px; }}
  }}
</style>
</head>
<body>
<div id="va-root">
  {measurement_toolbar}
  {visibility_row}
  {slider_html}
  <div id="va-plot-wrap">{plotly_div}</div>
</div>
{js_block}
</body>
</html>"""


# ---------------------------------------------------------------------------
# Plotly native controls for Jupyter
# ---------------------------------------------------------------------------
def _add_jupyter_animation(
    fig: go.Figure,
    n_frames: int,
    theme: dict[str, str],
) -> None:
    """Add notebook controls; compact JavaScript performs the frame updates."""
    th = theme

    fig.update_layout(
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "y": 0,
            "x": 0.05,
            "xanchor": "right",
            "yanchor": "top",
            "buttons": [
                {"label": "\u25b6 Play", "method": "skip", "args": ["play"]},
                {"label": "\u23f8 Pause", "method": "skip", "args": ["pause"]},
            ],
            "bgcolor": th["toolbar_bg"],
            "bordercolor": th["toolbar_border"],
            "font": {"color": th["select_color"], "family": "monospace", "size": 12},
        }],
        sliders=[{
            "active": 0,
            "currentvalue": {
                "prefix": "Frame: ", "visible": True, "xanchor": "center",
                "font": {"color": th["text_color"], "family": "monospace", "size": 11},
            },
            "transition": {"duration": 0},
            "pad": {"b": 4, "t": 4},
            "len": 0.55,
            "x": 0.2,
            "y": 0,
            "bgcolor": th["toolbar_bg"],
            "bordercolor": th["toolbar_border"],
            "tickcolor": th["text_color"],
            "font": {"color": th["text_color"], "size": 10},
            "steps": [
                {"args": [frame], "label": str(frame + 1), "method": "skip"}
                for frame in range(n_frames)
            ],
        }],
        margin={"l": 0, "r": 0, "t": 40, "b": 80},
    )


# ---------------------------------------------------------------------------
# Rotating GIF export (orbits the camera around the vertical/z axis)
# ---------------------------------------------------------------------------
def _save_rotation_gif(
    fig: go.Figure,
    camera_dict: dict,
    gif_path: str,
    duration_s: float,
    fps: int,
) -> None:
    """
    Render *fig* from a series of camera positions that orbit the vertical
    (z) axis at constant elevation and distance, starting from whatever
    camera the figure was already set to (camera_dict, or Plotly's default
    eye=(1.25,1.25,1.25) if none was specified), and stitch the frames
    into a looping GIF.

    The figure's camera is restored to its original value before returning,
    so this call has no visible side effect on *fig* afterwards.
    """
    try:
        import io
        from PIL import Image
    except ImportError:
        print("[view_atoms] GIF export failed: Pillow is not installed.\n"
              "  pip install Pillow")
        return

    default_eye = {"x": 1.25, "y": 1.25, "z": 1.25}  # Plotly's own default camera
    eye0 = (camera_dict or {}).get("eye", default_eye)
    az0, el0, dist0 = _camera_eye_to_az_el_dist(eye0)

    n_rot_frames = max(4, round(duration_s * fps))
    frame_duration_ms = max(1, round(1000 / fps))

    original_camera = camera_dict or {}
    images = []
    try:
        for i in range(n_rot_frames):
            az_i = az0 + (360.0 * i / n_rot_frames)
            cam_i = _az_el_to_camera(az_i, el0, distance=dist0)
            fig.update_layout(scene_camera=cam_i)
            png_bytes = fig.to_image(format="png", width=800, height=600, scale=1)
            images.append(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
    except Exception as exc:
        print(f"[view_atoms] GIF export failed while rendering frames: {exc}\n"
              "  Ensure kaleido and Chrome are installed:\n"
              "    pip install kaleido && plotly_get_chrome")
        fig.update_layout(scene_camera=original_camera)
        return

    # Restore the figure's original camera so this call has no side effect
    fig.update_layout(scene_camera=original_camera)

    try:
        images[0].save(
            gif_path, save_all=True, append_images=images[1:],
            duration=frame_duration_ms, loop=0, optimize=True,
        )
        print(f"GIF saved -> {gif_path} "
              f"({n_rot_frames} frames, {fps} fps, {duration_s:.1f}s loop)")
    except Exception as exc:
        print(f"[view_atoms] GIF export failed while saving: {exc}")


# ---------------------------------------------------------------------------
# Static PNG / PDF export
# ---------------------------------------------------------------------------
def _export_geometry(
    crop: tuple[tuple[float, float], tuple[float, float]],
    aspect_ratio: tuple[float, float] | None,
) -> tuple[tuple[tuple[float, float], tuple[float, float]], int, int]:
    """Validate export framing and return crop plus canvas render size."""
    try:
        (x0, x1), (y0, y1) = crop
        x0, x1, y0, y1 = map(float, (x0, x1, y0, y1))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "save_crop must be ((x0, x1), (y0, y1))."
        ) from exc
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("save_crop bounds must satisfy 0 <= min < max <= 1.")

    if aspect_ratio is None:
        aspect_width, aspect_height = 4.0, 3.0
    else:
        try:
            aspect_width, aspect_height = map(float, aspect_ratio)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "save_aspect_ratio must be (width, height) or None."
            ) from exc
    if not (
        math.isfinite(aspect_width)
        and math.isfinite(aspect_height)
        and aspect_width > 0
        and aspect_height > 0
    ):
        raise ValueError("save_aspect_ratio values must be finite and positive.")

    final_width = 1200
    canvas_height = max(1, round(final_width * aspect_height / aspect_width))
    return (
        ((x0, x1), (y0, y1)),
        final_width,
        canvas_height,
    )


def _save_png(
    fig: go.Figure,
    path: str,
    crop: tuple[tuple[float, float], tuple[float, float]],
    render_width: int,
    render_height: int,
    dpi: float,
) -> None:
    """Save a cropped PNG at the requested pixel density."""
    import io

    from PIL import Image

    requested_scale = dpi / 100
    # ponytail: keep WebGL below texture limits; Pillow handles larger output.
    render_scale = min(
        requested_scale, 3.0, 4096 / render_width, 4096 / render_height,
    )
    image_bytes = fig.to_image(
        format="png", width=render_width, height=render_height,
        scale=render_scale,
    )
    x_bounds, y_bounds = crop
    with Image.open(io.BytesIO(image_bytes)) as image:
        target_size = (
            round(render_width * requested_scale),
            round(render_height * requested_scale),
        )
        if image.size != target_size:
            image = image.resize(target_size, Image.Resampling.LANCZOS)
        box = (
            round(x_bounds[0] * image.width),
            round((1 - y_bounds[1]) * image.height),
            round(x_bounds[1] * image.width),
            round((1 - y_bounds[0]) * image.height),
        )
        image.crop(box).save(path, format="PNG", dpi=(dpi, dpi))


def _crop_pdf(
    path: str,
    crop: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """Crop a PDF by changing its page boxes without rasterizing its content."""
    from PIL import PdfParser

    x_bounds, y_bounds = crop
    with PdfParser.PdfParser(filename=path, mode="r+b") as pdf:
        page = pdf.cached_objects[pdf.pages[0]]
        media_key = PdfParser.PdfName("MediaBox")
        left, bottom, right, top = map(float, page[media_key])
        width, height = right - left, top - bottom
        crop_box = PdfParser.PdfArray([
            left + x_bounds[0] * width,
            bottom + y_bounds[0] * height,
            left + x_bounds[1] * width,
            bottom + y_bounds[1] * height,
        ])
        page[media_key] = crop_box
        page[PdfParser.PdfName("CropBox")] = crop_box
        pdf.start_writing()
        pdf.write_catalog()
        pdf.write_xref_and_trailer()


def _subdivide_triangle(triangle: np.ndarray, divisions: int = 8) -> list[tuple]:
    """Split one triangle so vector depth sorting can interleave its pieces."""
    a, b, c = triangle
    faces = []
    for row in range(divisions):
        for column in range(divisions - row):
            p0 = a + ((b - a) * row + (c - a) * column) / divisions
            p1 = a + ((b - a) * (row + 1) + (c - a) * column) / divisions
            p2 = a + ((b - a) * row + (c - a) * (column + 1)) / divisions
            faces.append((p0, p1, p2))
            if column < divisions - row - 1:
                p3 = a + (
                    (b - a) * (row + 1) + (c - a) * (column + 1)
                ) / divisions
                faces.append((p1, p3, p2))
    return faces


def _save_vector_pdf(
    traces: list[go.BaseTraceType],
    path: str,
    crop: tuple[tuple[float, float], tuple[float, float]],
    render_width: int,
    render_height: int,
    theme: dict[str, str],
    camera_dict: dict,
    show_grid: bool,
    title: str,
) -> None:
    """Render Plotly's 3-D geometry as vector polygons and lines."""
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.colors import LightSource, to_rgba
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from plotly.colors import validate_colors

    def rgba(color, opacity=1.0):
        embedded_alpha = 1.0
        if isinstance(color, str) and color.startswith("rgba("):
            embedded_alpha = float(color.rstrip(")").rsplit(",", 1)[1])
        converted = validate_colors([color], colortype="tuple")[0]
        return to_rgba(converted, opacity * embedded_alpha)

    figure = Figure(
        figsize=(render_width / 100, render_height / 100),
        facecolor=theme["paper_bg"],
    )
    FigureCanvasPdf(figure)
    ax = figure.add_axes(
        [0.02, 0.02, 0.96, 0.92],
        projection="3d",
        computed_zorder=False,
    )
    ax.set_facecolor(theme["scene_bg"])

    # ponytail: vector sphere size scales with atom count * sphere_resolution²;
    # lower sphere_resolution for unusually large structures/PDFs.
    mesh_polygons, mesh_colours = [], []
    bounds = []
    for trace in traces:
        if (trace.visible in (False, "legendonly")
                or trace.name.startswith("click_targets_")):
            continue
        if trace.type == "mesh3d":
            vertices = np.column_stack((trace.x, trace.y, trace.z)).astype(float)
            triangles = np.column_stack((trace.i, trace.j, trace.k)).astype(int)
            opacity = 1.0 if trace.opacity is None else float(trace.opacity)
            if trace.name.startswith("poly_"):
                # Large transparent faces span a wide depth range. Splitting
                # them lets the painter sort front/back pieces around atoms.
                faces = [
                    face
                    for triangle in vertices[triangles]
                    for face in _subdivide_triangle(triangle)
                ]
            else:
                faces = vertices[triangles]
            mesh_polygons.extend(faces)
            mesh_colours.extend([rgba(trace.color, opacity)] * len(faces))
            bounds.append(vertices)
        elif trace.type == "scatter3d" and "lines" in (trace.mode or ""):
            polylines, current = [], []
            for point in zip(trace.x, trace.y, trace.z):
                if any(value is None for value in point):
                    if len(current) > 1:
                        polylines.append(np.asarray(current, dtype=float))
                    current = []
                else:
                    current.append(point)
            if len(current) > 1:
                polylines.append(np.asarray(current, dtype=float))
            if not polylines:
                continue
            opacity = 1.0 if trace.opacity is None else float(trace.opacity)
            linestyle = ":" if trace.line.dash == "dot" else "-"
            collection = Line3DCollection(
                polylines,
                colors=[rgba(trace.line.color, opacity)],
                linewidths=max(0.5, float(trace.line.width or 1) / 2),
                linestyles=linestyle,
                zorder=(
                    0 if trace.name == "unit_cell"
                    else 3 if trace.name.endswith("_edge")
                    else 2
                ),
            )
            ax.add_collection3d(collection)
            bounds.extend(polylines)

    if mesh_polygons:
        collection = Poly3DCollection(
            mesh_polygons,
            facecolors=mesh_colours,
            edgecolors=mesh_colours,
            linewidths=0,
            shade=True,
            lightsource=LightSource(azdeg=315, altdeg=45),
            zorder=4,
            zsort="average",
        )
        ax.add_collection3d(collection)

    if bounds:
        points = np.concatenate(bounds)
        minimum, maximum = points.min(axis=0), points.max(axis=0)
        largest_span = max(float(np.max(maximum - minimum)), 1e-9)
        spans = np.maximum(maximum - minimum, largest_span * 0.05)
        spans += largest_span * 0.1
        centre = (minimum + maximum) / 2
        ax.set_xlim(centre[0] - spans[0] / 2, centre[0] + spans[0] / 2)
        ax.set_ylim(centre[1] - spans[1] / 2, centre[1] + spans[1] / 2)
        ax.set_zlim(centre[2] - spans[2] / 2, centre[2] + spans[2] / 2)
    else:
        spans = np.ones(3)

    eye = (camera_dict or {}).get(
        "eye", {"x": 1.25, "y": 1.25, "z": 1.25},
    )
    azimuth, elevation, distance = _camera_eye_to_az_el_dist(eye)
    ax.view_init(elev=elevation, azim=90 - azimuth)
    ax.set_box_aspect(
        spans,
        zoom=max(0.25, min(1.5, 1.95 / max(distance, 1e-9))),
    )
    ax.set_title(title, color=theme["title_color"], family="monospace", pad=4)
    if show_grid:
        ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("z (Å)")
        ax.tick_params(colors=theme["text_color"])
        ax.grid(True, color=theme["grid_color"])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.label.set_color(theme["text_color"])
            axis.pane.set_facecolor(theme["panel_bg"])
            axis.pane.set_edgecolor(theme["line_color"])
    else:
        ax.set_axis_off()

    temporary = None
    if crop != ((0.0, 1.0), (0.0, 1.0)):
        temporary = tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False,
            dir=os.path.dirname(os.path.abspath(path)),
        )
        temporary.close()
    output_path = temporary.name if temporary else path
    try:
        figure.savefig(
            output_path, format="pdf", facecolor=figure.get_facecolor(),
            bbox_inches=None, pad_inches=0,
        )
        if temporary:
            _crop_pdf(output_path, crop)
            os.replace(output_path, path)
            temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary.name)


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------
def view_atoms(
    atoms,
    shapes: list[dict] | None = None,
    style: Literal["ball-and-stick", "spacefill", "sticks"] = "spacefill",
    show_cell: bool = True,
    show_grid: bool = False,
    theme: Literal["dark", "light"] = "dark",
    hide_elements: list[str] | None = None,
    save_png: str | None = None,
    save_html: str | None = None,
    save_gif: str | None = None,
    gif_duration: float = 3.6,
    gif_fps: int = 10,
    camera: dict | None = None,
    bond_tolerance: float = 1.2,
    atom_scale: float | dict[str, float] = 0.4,
    sphere_resolution: int | None = None,
    show_html: bool = False,
    save_pdf: str | None = None,
    save_crop: tuple[tuple[float, float], tuple[float, float]] = (
        (0.0, 1.0), (0.0, 1.0),
    ),
    save_aspect_ratio: tuple[float, float] | None = None,
    save_dpi: float = 200.0,
    radius_type: Literal["covalent", "ionic"] = "covalent",
    title: str | None = None,
    enable_measurements: bool = True,
) -> go.Figure:
    """
    Visualise an ASE Atoms object (or a trajectory) interactively with Plotly.

    Parameters
    ----------
    atoms : ase.Atoms or list[ase.Atoms]
        The structure to visualise. Pass a list of Atoms objects (e.g. a
        relaxation trajectory) to get a frame slider + play/pause button.
        In Jupyter: native Plotly animation (slider + play embedded in figure).
        In browser/HTML: custom JS toolbar slider + play button.
        Note: trajectories cannot be combined with save_gif (single
        structure only) — a ValueError is raised if both are given.
    title : str, optional
        Display title. Defaults to the first frame's chemical formula.
    shapes : list of dict, optional
        Polyhedron overlays. Each dict:

        - ``"indices"`` (list[int], required)
        - ``"faces"``   (list of 3-tuples, optional; auto convex hull if omitted)
        - ``"color"``   (str, default ``"steelblue"``)
        - ``"opacity"`` (float, default ``0.35``)
        - ``"edge_opacity"`` (float, default ``1``; use ``0`` to hide edges)
        - ``"name"``    (str, default ``"Shape N"``; equal names share one
          visibility checkbox)
        - ``"visible"`` (bool, default ``True``; any ``False`` member makes
          its entire named group initially hidden)
    style : str
        ``'spacefill'`` (default) | ``'ball-and-stick'`` | ``'sticks'``
    show_cell : bool
        Draw the unit cell wireframe box (default True).
    show_grid : bool
        Show background grid + axis labels (default False).
    theme : str
        ``"dark"`` (default) | ``"light"``
    hide_elements : list[str], optional
        Element symbols to omit from the rendered atoms, e.g. ``["Cu", "O"]``.
        Hides their spheres and bonds permanently and fits the cell box to
        the remaining atoms. Shape indices and vertices are unchanged.
        Interactive checkboxes in the HTML toolbar allow toggling visibility
        of the remaining elements and each named polyhedron group.
    enable_measurements : bool
        Enable atom distance measurements and their toolbar (default True).
    save_png : str, optional
        File path for static PNG (requires kaleido + Chrome).
    save_dpi : float
        PNG resolution in dots per inch (default ``200``). This controls both
        the exported pixel dimensions and the PNG's embedded DPI metadata.
    save_pdf : str, optional
        File path for a resolution-independent vector PDF (requires
        matplotlib; cropped PDFs also require Pillow). Unlike Plotly's
        WebGL PDF export, atoms and shapes remain vector geometry when zoomed.
    save_crop : ((float, float), (float, float))
        Normalized x and y ranges retained in PNG/PDF exports. Coordinates
        run left-to-right and bottom-to-top. Default ``((0, 1), (0, 1))``
        retains the full figure.
    save_aspect_ratio : (float, float), optional
        Width-to-height ratio of the uncropped PNG/PDF canvas. The default
        ``None`` retains the existing 4:3 canvas. Cropping happens afterward,
        so ``save_crop`` determines the final bounds without stretching them.
    save_html : str, optional
        File path for self-contained interactive HTML.
    save_gif : str, optional
        File path for a rotating GIF: the camera orbits the vertical (z)
        axis at constant elevation and distance, starting from the
        elevation/distance implied by `camera` (or Plotly's default view
        if `camera` is not given). Only supported for a single Atoms
        object — raises ValueError if `atoms` is a trajectory.
        Requires kaleido + Chrome (for rendering) and Pillow (for GIF
        assembly): ``pip install kaleido Pillow && plotly_get_chrome``.
    gif_duration : float
        Total loop duration in seconds for the rotation GIF (default 3.6).
    gif_fps : int
        Frames per second for the rotation GIF (default 10).
    camera : dict, optional
        ``{"azimuth": 45, "elevation": 30}`` or ``{"position": (x, y, z)}``
    bond_tolerance : float
        Multiplier applied to the selected radii for bond detection
        (default 1.2).
    atom_scale : float or dict[str, float]
        Sphere radius as a fraction of the radius selected by ``radius_type``.
        Pass a number for one global scale, or a mapping such as
        ``{"Li": 0.3, "O": 0.5}`` for element-specific scales. Elements
        omitted from a mapping use the default scale of 0.4.
    radius_type : str
        ``"covalent"`` (default) uses the original neutral/atomistic radius
        table. ``"ionic"`` uses representative oxidation-state- and
        coordination-specific ion radii for oxide structures. Ionic mode is
        available only when every element in the structure has an entry in
        ``IONIC_RADII``.
    sphere_resolution : int, optional
        Sphere mesh resolution. Defaults to 8 for interactive HTML/Jupyter
        output and 14 otherwise; pass a value to override it.
    show_html : bool
        Open in browser (default False).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    th = THEMES[theme]
    hidden_set: set[str] = set(hide_elements or [])
    if style not in ("ball-and-stick", "spacefill", "sticks"):
        raise ValueError(
            "style must be 'ball-and-stick', 'spacefill', or 'sticks'."
        )
    if radius_type not in ("covalent", "ionic"):
        raise ValueError("radius_type must be 'covalent' or 'ionic'.")

    # ── normalise input ───────────────────────────────────────────────────
    is_trajectory = isinstance(atoms, (list, tuple))
    frames_atoms  = list(atoms) if is_trajectory else [atoms]
    n_frames = len(frames_atoms)
    if n_frames == 0:
        raise ValueError("Empty atoms list passed to view_atoms().")

    radius_table = (
        IONIC_RADII if radius_type == "ionic" else COVALENT_RADII
    )
    if radius_type == "ionic":
        missing_radii = sorted({
            symbol
            for frame in frames_atoms
            for symbol in frame.get_chemical_symbols()
            if symbol not in IONIC_RADII
        })
        if missing_radii:
            raise ValueError(
                "No representative ionic radius is available for: "
                + ", ".join(missing_radii)
                + ". Add an oxidation-state/coordination-appropriate value "
                  "to IONIC_RADII before using radius_type='ionic'."
            )

    if save_gif and n_frames > 1:
        raise ValueError(
            "save_gif is not supported for trajectories (a list of Atoms). "
            "Pass a single Atoms object to generate a rotating GIF."
        )

    export_geometry = (
        _export_geometry(save_crop, save_aspect_ratio)
        if save_png or save_pdf else None
    )
    if save_png:
        try:
            save_dpi = float(save_dpi)
        except (TypeError, ValueError) as exc:
            raise ValueError("save_dpi must be a finite positive number.") from exc
        if not math.isfinite(save_dpi) or save_dpi <= 0:
            raise ValueError("save_dpi must be a finite positive number.")

    in_jupyter = _in_jupyter()
    needs_html = bool(save_html or show_html)
    first    = frames_atoms[0]
    n_atoms  = len(first)
    display_title = first.get_chemical_formula() if title is None else str(title)
    centre   = first.get_positions().mean(axis=0)
    eff_scale = 0.0 if style == "sticks" else atom_scale

    needs_compact = needs_html or in_jupyter
    if sphere_resolution is None:
        sphere_resolution = 8 if needs_compact else 14
    elements_ordered = []
    if needs_compact:
        all_symbols_set = {
            symbol
            for frame in frames_atoms
            for symbol in frame.get_chemical_symbols()
        } - hidden_set
        first_syms = list(dict.fromkeys(
            symbol for symbol in first.get_chemical_symbols()
            if symbol not in hidden_set
        ))
        elements_ordered = first_syms + sorted(all_symbols_set - set(first_syms))

    group_ids: dict[str, int] = {}
    group_visible: dict[int, bool] = {}
    shapes_meta = []
    for si, shape in enumerate(shapes or []):
        name = str(shape.get("name", f"Shape {si}"))
        group = group_ids.setdefault(name, len(group_ids))
        group_visible[group] = (
            group_visible.get(group, True) and bool(shape.get("visible", True))
        )
        shapes_meta.append({
            "idx": si,
            "group": group,
            "name": name,
            "color": shape.get("color", "steelblue"),
            "opacity": shape.get("opacity", 0.35),
            "edge_opacity": shape.get("edge_opacity", 1.0),
        })
    for shape_meta in shapes_meta:
        shape_meta["visible"] = group_visible[shape_meta["group"]]
    last_style_key = None
    batch_id = -1
    for shape_meta in shapes_meta:
        style_key = (
            shape_meta["group"], shape_meta["color"], shape_meta["opacity"],
            shape_meta["edge_opacity"],
        )
        if style_key != last_style_key:
            batch_id += 1
            last_style_key = style_key
        shape_meta["batch"] = batch_id

    # ── build per-frame traces ────────────────────────────────────────────
    positions_raw = first.get_positions()
    first_symbols = list(first.get_chemical_symbols())
    pos = positions_raw - centre
    first_traces = _build_frame_traces(
        pos=pos, positions_raw=positions_raw, symbols=first_symbols,
        style=style, eff_scale=eff_scale,
        sphere_resolution=sphere_resolution,
        bond_tolerance=bond_tolerance, shapes=shapes,
        show_cell=show_cell, cell=first.cell[:] if show_cell else None,
        centre=centre, cell_color=th["cell_color"],
        hide_elements=hidden_set,
        native_hover=not needs_compact,
        radius_table=radius_table,
        shapes_meta=shapes_meta if needs_compact else None,
    )
    hidden_shapes = {
        f"poly_{shape_meta['idx']}"
        for shape_meta in shapes_meta
        if not shape_meta["visible"]
    }
    for trace in first_traces:
        if trace.legendgroup in hidden_shapes:
            trace.visible = False
    frame_payloads = (
        [
            _frame_payload(
                frame_atoms, centre, bond_tolerance, shapes, show_cell,
                style != "spacefill", radius_table, hidden_set,
            )
            for frame_atoms in frames_atoms
        ]
        if needs_compact else []
    )

    # ── camera ────────────────────────────────────────────────────────────
    camera_dict: dict[str, Any] = {}
    if camera is not None:
        camera_dict = (
            _xyz_to_camera(camera["position"]) if "position" in camera
            else _az_el_to_camera(camera.get("azimuth", 45), camera.get("elevation", 20))
        )

    # ── axis style ────────────────────────────────────────────────────────
    if show_grid:
        axis_base: dict[str, Any] = {
            "visible": True,
            "tickfont":  {"color": th["text_color"]},
            "title":     {"font": {"color": th["text_color"]}},
            "showline":  True, "linecolor": th["line_color"],
            "zeroline":  False, "showbackground": True,
            "backgroundcolor": th["panel_bg"],
            "showgrid":  True, "gridcolor": th["grid_color"],
            "showspikes": False,
        }
    else:
        axis_base = {
            "visible": False, "showbackground": False,
            "showgrid": False, "showline": False,
            "zeroline": False, "showspikes": False,
        }

    # ── assemble figure (frame 0) ─────────────────────────────────────────
    fig = go.Figure(data=first_traces)
    fig.update_layout(
        paper_bgcolor=th["paper_bg"], plot_bgcolor=th["paper_bg"],
        uirevision="view_atoms",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        title={
            "text":  (f"<b>{escape(display_title)}</b>"
                      f"  \u00b7  {n_atoms} atoms"
                      + (f"  \u00b7  {n_frames} frames" if n_frames > 1 else "")),
            "font":  {"color": th["title_color"], "size": 18, "family": "monospace"},
            "x": 0.5,
        },
        scene={
            "xaxis":      {**axis_base, "title": "x (\u00c5)" if show_grid else ""},
            "yaxis":      {**axis_base, "title": "y (\u00c5)" if show_grid else ""},
            "zaxis":      {**axis_base, "title": "z (\u00c5)" if show_grid else ""},
            "bgcolor":    th["scene_bg"],
            "camera":     camera_dict or {},
            "aspectmode": "data",
            "uirevision": "view_atoms_camera",
        },
        hoverlabel={
            "bgcolor":     th["hover_bg"],  "font_color":  th["hover_text"],
            "bordercolor": th["hover_border"], "font_family": "monospace",
        },
        annotations=[{
            "x": 0.01, "y": 0.01, "xref": "paper", "yref": "paper",
            "xanchor": "left", "yanchor": "bottom",
            "text": "Az: \u2014  El: \u2014  |  eye: (\u2014, \u2014, \u2014)",
            "showarrow": False,
            "font": {"color": th["annot_color"], "size": 11, "family": "monospace"},
            "bgcolor": "rgba(0,0,0,0)", "bordercolor": "rgba(0,0,0,0)",
        }],
        autosize=True,
    )

    plotly_config = {
        "scrollZoom": True, "displayModeBar": True,
        "modeBarButtonsToAdd": ["resetCameraDefault3d"],
        "toImageButtonOptions": {"format": "png", "filename": "atoms", "scale": 2},
        "responsive": True,
    }

    if save_png:
        try:
            assert export_geometry is not None
            crop, render_width, render_height = export_geometry
            _save_png(fig, save_png, crop, render_width, render_height, save_dpi)
            print(f"PNG saved -> {save_png}")
        except Exception as exc:
            print(f"[view_atoms] PNG export failed: {exc}\n"
                  "  pip install kaleido Pillow && plotly_get_chrome")

    if save_pdf:
        try:
            assert export_geometry is not None
            crop, render_width, render_height = export_geometry
            export_title = (f"{display_title} - {n_atoms} atoms"
                            + (f" - {n_frames} frames" if n_frames > 1 else ""))
            _save_vector_pdf(
                first_traces, save_pdf, crop, render_width, render_height,
                th, camera_dict, show_grid, export_title,
            )
            print(f"PDF saved -> {save_pdf}")
        except Exception as exc:
            print(f"[view_atoms] PDF export failed: {exc}\n"
                  "  pip install matplotlib Pillow")

    if save_gif:
        _save_rotation_gif(
            fig=fig,
            camera_dict=camera_dict,
            gif_path=save_gif,
            duration_s=gif_duration,
            fps=gif_fps,
        )

    compact_js = ""
    if needs_compact:
        compact = {"separators": (",", ":")}
        compact_js = _build_js(
            frames_json=json.dumps(frame_payloads, **compact),
            n_frames=n_frames, theme=th,
            elements_json=json.dumps(elements_ordered, **compact),
            shapes_meta_json=json.dumps(shapes_meta, **compact),
            hidden_elements_json=json.dumps(sorted(hidden_set), **compact),
            style=style, eff_scale=eff_scale,
            sphere_resolution=sphere_resolution,
            centre_json=json.dumps(centre.tolist(), **compact),
            radius_table=radius_table,
            enable_measurements=enable_measurements,
        )

    if needs_html:
        elem_colors = {sym: _cpk_colour(sym) for sym in elements_ordered}

        def _render_html() -> str:
            div_str = fig.to_html(
                full_html=False, include_plotlyjs=True, include_mathjax=False,
                config=plotly_config, default_width="100%", default_height="100%",
            )
            return _wrap_html(
                plotly_div=div_str, js_block=compact_js, theme=th,
                n_frames=n_frames,
                elements=elements_ordered, elements_colors=elem_colors,
                shapes_meta=shapes_meta, hidden_elements=hidden_set,
                enable_measurements=enable_measurements,
            )

        html_str = _render_html()
        if save_html:
            with open(save_html, "w", encoding="utf-8") as fh:
                fh.write(html_str)
            print(f"HTML saved -> {save_html}")

        if show_html:
            tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w",
                                              encoding="utf-8")
            tmp.write(html_str); tmp.close()
            webbrowser.open("file://" + os.path.abspath(tmp.name))

    if needs_compact:
        if n_frames > 1:
            _add_jupyter_animation(fig, n_frames, th)
        _enable_notebook_measurements(
            fig,
            compact_js[compact_js.index("<script>") + 8:compact_js.rindex("</script>")],
            plotly_config,
        )

    return fig

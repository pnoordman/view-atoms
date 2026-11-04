"""Focused regression checks for view_atoms performance paths."""

import io
import re
from html import unescape
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ase import Atoms

import view_atoms as va


def viewer_document(html):
    if html.startswith('<iframe'):
        html = unescape(re.search(r'srcdoc="([^"]*)"', html).group(1))
    return html


def viewer_config(html):
    document = viewer_document(html)
    return json.loads(re.search(
        r'<script type="application/json" data-va-config>(.*?)</script>',
        document, re.S,
    ).group(1))


def test_original_sphere_geometry_and_normals() -> None:
    sphere = va._viewer_sphere_mesh(8)
    assert va._viewer_sphere_mesh(8) is sphere
    x, y, z, i, j, k = va._unit_sphere_mesh(8)
    assert np.array_equal(np.asarray(sphere["positions"]).reshape(-1,3), np.column_stack((x,y,z)))
    assert np.array_equal(np.asarray(sphere["indices"]).reshape(-1,3), np.column_stack((i,j,k)))
    normals = np.asarray(sphere["normals"]).reshape(-1,3)
    # Reference values from Plotly's original normals.vertexNormals routine.
    expected = [
        [0.42471153836257614, 0.20453029719011667, 0.8819225967810422],
        [0.877607291562536, 0.422633396896936, 0.22624423445389052],
        [0.5154429104341992, 0.5980970452810915, 0.613676242418712],
        [-0.8744281490067206, 0.4328887790578498, 0.21904957701507766],
    ]
    assert np.allclose(normals[[1,3,10,27]], expected, atol=1e-14)
    assert np.isfinite(normals).all()


def test_element_batched_atoms_and_continuous_playback() -> None:
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
    ])
    raw_positions = positions + np.array([10.0, 20.0, 30.0])
    symbols = ["H", "O", "H", "C", "O"]
    trace_kwargs = dict(
        pos=positions,
        positions_raw=raw_positions,
        symbols=symbols,
        style="spacefill",
        eff_scale=0.4,
        sphere_resolution=4,
        bond_tolerance=1.2,
        shapes=None,
        show_cell=False,
        cell=None,
        centre=np.zeros(3),
        cell_color="#000000",
        hide_elements={"O"},
    )
    traces = va._build_frame_traces(**trace_kwargs)

    meshes = [
        trace for trace in traces
        if trace.type == "mesh3d" and trace.legendgroup.startswith("elem_")
    ]
    hit_targets = [
        trace for trace in traces
        if trace.type == "scatter3d" and trace.legendgroup.startswith("elem_")
    ]
    assert {trace.legendgroup for trace in meshes} == {"elem_H", "elem_C"}
    assert {trace.legendgroup for trace in hit_targets} == {"elem_H", "elem_C"}
    assert len(meshes) == len(hit_targets) == 2

    atom_counts = {"elem_H": 2, "elem_O": 2, "elem_C": 1}
    sphere_vertices = len(va._sphere_mesh(0, 0, 0, 1, n=4)[0])
    for trace in meshes:
        assert len(trace.x) == atom_counts[trace.legendgroup] * sphere_vertices
        assert all(f"%{{customdata[{column}]" in trace.hovertemplate
                   for column in range(4))
        assert trace.text is None
        assert trace.meta is None
        expected_symbol = trace.legendgroup.removeprefix("elem_")
        expected_indices = [
            idx for idx, symbol in enumerate(symbols)
            if symbol == expected_symbol
        ]
        assert trace.customdata.shape == (len(trace.x), 4)
        for batch_index, atom_index in enumerate(expected_indices):
            start = batch_index * sphere_vertices
            expected_row = np.r_[atom_index, raw_positions[atom_index]]
            assert np.array_equal(
                trace.customdata[start:start+sphere_vertices],
                np.repeat(expected_row[None, :], sphere_vertices, axis=0),
            )
    assert all(trace.visible is not False for trace in meshes + hit_targets)
    for trace in hit_targets:
        assert trace.marker.opacity <= 0.01
        assert "%{text}" in trace.hovertemplate
        expected_symbol = trace.legendgroup.removeprefix("elem_")
        assert len(trace.customdata) == atom_counts[trace.legendgroup]
        assert {item["atom_symbol"] for item in trace.customdata} == {
            expected_symbol,
        }
        assert {item["atom_index"] for item in trace.customdata} == {
            idx for idx, symbol in enumerate(symbols) if symbol == expected_symbol
        }
        assert all("atom_index" in item and "atom_position" in item
                   for item in trace.customdata)
        for tip, item in zip(trace.text, trace.customdata):
            idx = item["atom_index"]
            assert f"<b>{expected_symbol}</b>" in tip
            assert f"Index: {idx}" in tip
            assert all(
                f"{axis}: {raw_positions[idx, column]:.4f}" in tip
                for column, axis in enumerate("xyz")
            )

    compact_traces = va._build_frame_traces(
        **trace_kwargs, native_hover=False,
    )
    compact_atoms = [
        trace for trace in compact_traces
        if trace.legendgroup.startswith("elem_")
    ]
    assert all(trace.hoverinfo == "none" for trace in compact_atoms)
    assert all(trace.text is None for trace in compact_atoms)
    assert all(trace.meta is None and trace.customdata is None
               for trace in compact_atoms)

    sticks_traces = va._build_frame_traces(**(
        trace_kwargs | {"style": "sticks", "eff_scale": 0.0}
    ))
    assert not any(
        trace.type == "mesh3d" and trace.legendgroup.startswith("elem_")
        for trace in sticks_traces
    )
    sticks_targets = [
        trace for trace in sticks_traces
        if trace.type == "scatter3d" and trace.legendgroup.startswith("elem_")
    ]
    assert len(sticks_targets) == 2
    assert sum(len(trace.customdata) for trace in sticks_targets) == 3

    shell_positions = np.array([
        [x, y, z]
        for x in (0.25, 0.75, 2.25, 2.75)
        for y in (0.25, 0.75, 2.25, 2.75)
        for z in (0.25, 0.75, 2.25, 2.75)
    ])
    central_positions = np.array([
        [x, y, z]
        for x in (1.25, 1.75)
        for y in (1.25, 1.75)
        for z in (1.25, 1.75)
    ])
    all_positions = np.vstack((shell_positions, central_positions))
    fitted_traces = va._build_frame_traces(
        pos=all_positions - 1.5,
        positions_raw=all_positions,
        symbols=["Nb"] * len(shell_positions) + ["H"] * len(central_positions),
        style="spacefill", eff_scale=0.4, sphere_resolution=4,
        bond_tolerance=1.2,
        shapes=[{"indices": list(range(len(shell_positions), len(all_positions)))}],
        show_cell=True, cell=np.eye(3) * 3, centre=np.full(3, 1.5),
        cell_color="#000000", hide_elements={"Nb"},
    )
    box = next(trace for trace in fitted_traces if trace.name == "unit_cell")
    assert min(value for value in box.x if value is not None) == -0.5
    assert max(value for value in box.x if value is not None) == 0.5
    shape = next(trace for trace in fitted_traces if trace.name == "poly_0_face")
    assert np.array_equal(
        np.column_stack((shape.x, shape.y, shape.z)), central_positions - 1.5,
    )

    frames = [
        Atoms("HO", positions=[[0, 0, 0], [0, 0, 1]]),
        Atoms("HO", positions=[[0, 0, 0], [0, 0, 2]]),
    ]
    payloads = [
        va._frame_payload(frame, frames[0].get_positions().mean(axis=0), 1.2, None, False, False)
        for frame in frames
    ]
    with patch("view_atoms._in_jupyter", return_value=False):
        figure = va.view_atoms(frames, show_cell=False, atom_scale={"H": 0.2})
    html = figure.to_html(full_html=False, include_plotlyjs=False)
    config = viewer_config(html)
    assert config["frames"] == json.loads(json.dumps(payloads))
    assert config["scale"] == {"H": 0.2}
    assert config["elements"] == ["H", "O"]
    assert "Plotly.restyle" not in html and "Plotly.relayout" not in html
    assert '<script src=' not in html
    assert '<iframe' in html
    assert 'id="va-traj-bar"' in viewer_document(html)
    assert config["radii"] == va.COVALENT_RADII
    atom_mesh = next(trace for trace in figure.data if trace.name == "atoms_H")
    assert config["atomLighting"] == atom_mesh.lighting.to_plotly_json()
    assert config["atomLightPosition"] == atom_mesh.lightposition.to_plotly_json()
    ionic = va.view_atoms(Atoms("LiO", positions=[[0,0,0],[1,1,1]]), radius_type="ionic")
    assert viewer_config(ionic.to_html())["radii"] == va.IONIC_RADII


def test_shape_name_grouping_and_initial_visibility() -> None:
    atoms = Atoms("H4", positions=[
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ])
    shapes = [
        {"indices": [0, 1, 2, 3], "name": "Site type A", "color": "red"},
        {"indices": [0, 1, 2, 3], "name": "Site type A", "color": "red"},
        {"indices": [0, 1, 2, 3], "name": "Site type A", "color": "blue",
         "visible": False},
        {"indices": [0, 1, 2, 3], "name": "Site type A", "color": "red"},
        {"indices": [0, 1, 2, 3], "color": "red", "label": "Ignored"},
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "shape-groups.html"
        figure = va.view_atoms(
            atoms, shapes=shapes, show_cell=False, save_html=str(path),
        )
        html = path.read_text()

    site_traces = [
        trace for trace in figure.data
        if trace.legendgroup == "poly_group_0"
    ]
    other_traces = [
        trace for trace in figure.data
        if trace.legendgroup == "poly_group_1"
    ]
    assert len(site_traces) == 6
    assert len(other_traces) == 2
    assert all(trace.visible is False for trace in site_traces)
    assert all(trace.visible is not False for trace in other_traces)
    site_faces = [
        trace for trace in site_traces
        if trace.type == "mesh3d"
    ]
    assert [trace.color for trace in site_faces] == ["red", "blue", "red"]
    assert [len(trace.x) for trace in site_faces] == [8, 4, 4]
    assert np.asarray(site_faces[0].x).dtype == np.float32
    assert np.asarray(site_faces[0].i).dtype == np.uint32
    atom_mesh = next(trace for trace in figure.data if trace.name == "atoms_H")
    assert np.asarray(atom_mesh.x).dtype == np.float32
    assert html.count('id="va-poly-group-0"') == 1
    assert html.count('id="va-poly-group-1"') == 1
    assert '>Site type A</label>' in html
    assert '>Shape 4</label>' in html
    assert "Ignored" not in html
    assert 'id="va-poly-group-0" checked' not in html
    assert 'id="va-poly-group-1" checked' in html
    config = viewer_config(html)
    assert [shape["group"] for shape in config["shapes"]] == [0, 0, 0, 0, 1]
    assert [shape["visible"] for shape in config["shapes"]] == [False] * 4 + [True]


def test_measurements_can_be_disabled() -> None:
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "no-measurements.html"
        figure = va.view_atoms(
            atoms, show_cell=False, save_html=str(path),
            enable_measurements=False,
        )
        html = path.read_text()

    assert '<div id="va-toolbar">' not in html
    assert viewer_config(html)["measurements"] is False
    assert viewer_config(figure.to_html(full_html=False, include_plotlyjs=False))["measurements"] is False


def test_html_export_contract() -> None:
    atoms = Atoms("O2", positions=[[0,0,0],[1,0,0]])
    title = '</script><script>window.unexpected=true</script> & "atoms"'
    with patch("view_atoms._in_jupyter", return_value=False):
        figure = va.view_atoms(atoms, title=title, show_cell=False)
    document = figure.to_html(div_id="custom-viewer", config={"scrollZoom": False})
    assert viewer_config(document)["title"].startswith(title)
    assert "<script>window.unexpected=true</script>" not in document
    assert 'id="custom-viewer"' in document
    assert viewer_config(document)["plotlyConfig"]["scrollZoom"] is False
    fragment = figure.to_html(full_html=False, default_width=500, default_height=400)
    assert "width:500px;height:400px" in fragment
    output = io.StringIO()
    figure.write_html(output)
    assert viewer_config(output.getvalue())["frames"] == viewer_config(document)["frames"]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "viewer.html"
        figure.write_html(path)
        assert path.read_text().startswith("<!DOCTYPE html>")
    with patch("plotly.graph_objects.Figure.show") as native_show:
        static_figure = va.view_atoms(atoms)
        static_figure.show(renderer="json", validate=False)
        native_show.assert_called_once_with(renderer="json", validate=False)
    empty = va.view_atoms(Atoms(), show_cell=False)
    assert viewer_config(empty.to_html())["centre"] == [0,0,0]
    invalid = va.view_atoms(Atoms("O", positions=[[float("nan"),0,0]]), show_cell=False)
    try:
        invalid.to_html()
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite coordinates produced invalid viewer JSON")


def test_optimized_paths() -> None:
    positions = np.array([[0, 0, 0], [0, 0, 0.6], [4, 0, 0], [4.9, 0, 0]])
    symbols = ["H", "H", "O", "O"]
    assert va._get_bonds(positions, symbols) == [(0, 1), (2, 3)]
    assert va._get_bonds(positions, symbols, hidden={"O"}) == [(0, 1)]

    ionic_atoms = Atoms(
        "LiO", positions=[[0, 0, 0], [4, 0, 0]], cell=[8, 8, 8],
    )
    covalent_figure = va.view_atoms(
        ionic_atoms, show_cell=False, radius_type="covalent",
    )
    ionic_figure = va.view_atoms(
        ionic_atoms, show_cell=False, radius_type="ionic",
    )
    assert covalent_figure.layout.title.text.startswith("<b>LiO</b>")
    unit_x = va._unit_sphere_mesh(14)[0]

    def rendered_radius(figure, symbol):
        mesh = next(trace for trace in figure.data
                    if trace.name == f"atoms_{symbol}")
        return np.ptp(np.asarray(mesh.x)) / np.ptp(unit_x)

    assert rendered_radius(covalent_figure, "Li") > rendered_radius(
        covalent_figure, "O",
    )
    assert rendered_radius(ionic_figure, "Li") < rendered_radius(
        ionic_figure, "O",
    )
    assert np.isclose(
        rendered_radius(ionic_figure, "Li"), va.IONIC_RADII["Li"] * 0.4,
    )
    assert np.isclose(
        rendered_radius(ionic_figure, "O"), va.IONIC_RADII["O"] * 0.4,
    )
    scaled_figure = va.view_atoms(
        ionic_atoms, show_cell=False, radius_type="ionic",
        atom_scale={"Li": 0.2}, title="Custom <structure>",
    )
    assert scaled_figure.layout.title.text.startswith(
        "<b>Custom &lt;structure&gt;</b>"
    )
    assert np.isclose(
        rendered_radius(scaled_figure, "Li"), va.IONIC_RADII["Li"] * 0.2,
    )
    assert np.isclose(
        rendered_radius(scaled_figure, "O"), va.IONIC_RADII["O"] * 0.4,
    )
    assert va._get_bonds(
        np.array([[0, 0, 0], [0, 0, 2.7]]), ["Zr", "O"],
    ) == [(0, 1)]
    assert va._get_bonds(
        np.array([[0, 0, 0], [0, 0, 2.7]]), ["Zr", "O"],
        radius_table=va.IONIC_RADII,
    ) == []
    try:
        va.view_atoms(Atoms("H"), show_cell=False, radius_type="ionic")
    except ValueError as exc:
        assert "No representative ionic radius is available for: H" in str(exc)
    else:
        raise AssertionError("Missing ionic radius was silently accepted")
    try:
        va.view_atoms(ionic_atoms, radius_type="metallic")
    except ValueError as exc:
        assert "radius_type" in str(exc)
    else:
        raise AssertionError("Invalid radius_type was accepted")

    va._unit_sphere_mesh.cache_clear()
    va._sphere_mesh(0, 0, 0, 1, 14)
    va._sphere_mesh(1, 2, 3, 2, 14)
    assert va._unit_sphere_mesh.cache_info().hits == 1

    shape_positions = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    ])
    shape_traces = va._build_frame_traces(
        pos=shape_positions,
        positions_raw=shape_positions,
        symbols=["H"] * 4,
        style="spacefill",
        eff_scale=0.4,
        sphere_resolution=4,
        bond_tolerance=1.2,
        shapes=[{
            "indices": [0, 1, 2, 3],
            "opacity": 0.25,
            "edge_opacity": 0,
        }],
        show_cell=False,
        cell=None,
        centre=np.zeros(3),
        cell_color="#000000",
        hide_elements=set(),
    )
    assert next(trace for trace in shape_traces
                if trace.name == "poly_0_edge").opacity == 0
    assert len(va._subdivide_triangle(np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
    ]))) == 64

    crop, render_width, render_height = va._export_geometry(
        ((0.1, 0.9), (0.2, 0.8)), None,
    )
    assert crop == ((0.1, 0.9), (0.2, 0.8))
    assert (render_width, render_height) == (1200, 900)
    assert va._export_geometry(((0, 1), (0, 1)), (16, 9))[1:] == (1200, 675)
    try:
        va._export_geometry(((0, 1.1), (0, 1)), (4, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid export crop was accepted")

    class FakePngFigure:
        def __init__(self):
            self.scales = []

        def to_image(self, format, width, height, scale):
            from PIL import Image

            self.scales.append(scale)
            output = io.BytesIO()
            Image.new(
                "RGB", (round(width * scale), round(height * scale)), "white",
            ).save(output, format="PNG")
            return output.getvalue()

    with tempfile.TemporaryDirectory() as directory:
        from PIL import Image

        png_path = Path(directory) / "dpi.png"
        va._save_png(
            FakePngFigure(), str(png_path),
            ((0.1, 0.9), (0.2, 0.8)), 400, 300, 300,
        )
        with Image.open(png_path) as image:
            assert image.size == (960, 540)
            assert abs(image.info["dpi"][0] - 300) < 1

        high_dpi_figure = FakePngFigure()
        va._save_png(
            high_dpi_figure, str(png_path),
            ((0.1, 0.9), (0.2, 0.8)), 400, 300, 600,
        )
        assert high_dpi_figure.scales == [3.0]
        with Image.open(png_path) as image:
            assert image.size == (1920, 1080)
            assert abs(image.info["dpi"][0] - 600) < 1

    with tempfile.TemporaryDirectory() as directory:
        pdf_path = Path(directory) / "vector.pdf"
        with patch.dict(os.environ, {
            "MPLCONFIGDIR": directory,
            "XDG_CACHE_HOME": directory,
        }):
            va._save_vector_pdf(
                shape_traces, str(pdf_path),
                ((0.1, 0.9), (0.2, 0.8)), 400, 300,
                va.THEMES["light"], {}, False, "Vector check",
            )
        assert b"/Subtype /Image" not in pdf_path.read_bytes()

    frames = [
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.6]]),
        Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.2]]),
    ]
    original_jupyter = va._in_jupyter
    original_builder = va._build_frame_traces
    original_payload = va._frame_payload
    trace_calls, trace_resolutions, payload_calls = [], [], []

    def counted_builder(**kwargs):
        trace_calls.append(kwargs["native_hover"])
        trace_resolutions.append(kwargs["sphere_resolution"])
        return original_builder(**kwargs)

    def counted_payload(*args, **kwargs):
        payload_calls.append(None)
        return original_payload(*args, **kwargs)

    try:
        va._build_frame_traces = counted_builder
        va._frame_payload = counted_payload
        va._in_jupyter = lambda: False
        va.view_atoms(frames, show_cell=False)
        assert trace_calls == [True]
        assert trace_resolutions == [14]
        assert not payload_calls

        trace_calls.clear(); trace_resolutions.clear()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.html"
            figure = va.view_atoms(
                frames, style="ball-and-stick", show_cell=False,
                save_html=str(path),
            )
            html = path.read_text()
            assert trace_calls == [False]
            assert trace_resolutions == [8]
            assert len(payload_calls) == 2
            assert html.count('id="va-traj-bar"') == 1
            assert '<meta name="viewport"' in html
            assert "height:100dvh" in html
            assert "@media (max-width: 600px), (pointer: coarse)" in html
            assert "window.__va_frame_traces" not in html
            assert len(figure.frames) == 0
            assert len(figure.layout.sliders) == 0
            returned_html = figure.to_html(
                full_html=False, include_plotlyjs=False,
            )
            assert len(viewer_config(returned_html)["frames"]) == 2
            assert 'id="va-traj-bar"' in viewer_document(returned_html)
            with patch("view_atoms.webbrowser.open") as browse:
                figure.show(renderer="browser")
            browser_path = Path(
                browse.call_args.args[0].removeprefix("file://"),
            )
            try:
                browser_html = browser_path.read_text()
            finally:
                browser_path.unlink()
            assert len(viewer_config(browser_html)["frames"]) == 2
            assert 'id="va-play"' in browser_html

        trace_calls.clear(); trace_resolutions.clear(); payload_calls.clear()
        va._in_jupyter = lambda: True
        figure = va.view_atoms(frames, style="ball-and-stick", show_cell=False)
        notebook_html = figure._repr_mimebundle_()["text/html"]
        assert trace_calls == [False]
        assert trace_resolutions == [8]
        assert len(payload_calls) == 2
        assert len(figure.frames) == 0
        assert len(figure.layout.sliders) == 0
        assert notebook_html.startswith('<iframe')
        assert 'id="va-traj-bar"' in viewer_document(notebook_html)
        with patch("IPython.display.display") as publish:
            from IPython.core.interactiveshell import InteractiveShell
            InteractiveShell.instance().display_formatter.format(figure)
            displayed_html = publish.call_args.args[0].data
            assert len(viewer_config(displayed_html)["frames"]) == 2
            assert displayed_html.startswith('<iframe')
    finally:
        va._build_frame_traces = original_builder
        va._frame_payload = original_payload
        va._in_jupyter = original_jupyter

    bonded = va._frame_payload(frames[0], np.zeros(3), 1.2, None,
                               False, True)
    unbonded = va._frame_payload(frames[1], np.zeros(3), 1.2, None,
                                 False, True)
    assert bonded["b"] == [(0, 1)] and unbonded["b"] == []

    base = np.array([
        [x * 2.7, y * 2.7, z * 2.7]
        for z in range(3) for y in range(8) for x in range(8)
    ])
    large_frames = [
        Atoms("Cu192", positions=base + [0, 0, frame * 0.001],
              cell=[24, 24, 10])
        for frame in range(200)
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "large.html"
        va._in_jupyter = lambda: False
        started = time.perf_counter()
        va.view_atoms(large_frames, save_html=str(path))
        assert time.perf_counter() - started < 30
        assert path.stat().st_size < 100_000_000

        va._in_jupyter = lambda: True
        started = time.perf_counter()
        figure = va.view_atoms(large_frames)
        notebook_html = figure._repr_mimebundle_()["text/html"]
        assert time.perf_counter() - started < 30
        assert len(viewer_config(notebook_html)["frames"]) == 200
        assert len(notebook_html) < 100_000_000
    va._in_jupyter = original_jupyter


if __name__ == "__main__":
    test_original_sphere_geometry_and_normals()
    test_element_batched_atoms_and_continuous_playback()
    test_shape_name_grouping_and_initial_visibility()
    test_measurements_can_be_disabled()
    test_html_export_contract()
    test_optimized_paths()
    print("view_atoms checks passed")

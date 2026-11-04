# view-atoms

An ASE atom viewer with instanced GPU rendering for interactive HTML and Jupyter
output. Static PNG, PDF and rotating GIF exports use the returned Plotly figure.

```python
from view_atoms import view_atoms

figure = view_atoms(trajectory, save_html="trajectory.html")
figure.show()                         # Browser, or an isolated Jupyter output
figure.write_html("another-copy.html")
```

Install the Python dependencies with `pip install ase numpy scipy plotly`.
PNG/GIF export also requires Kaleido, Chrome and Pillow. Vector PDF export uses
Matplotlib and Pillow. Keep `view_atoms.py` and `view_atoms.bundle.js` together.
The checked-in bundle embeds Three.js 0.187.0 and its controls. Generated HTML
works offline, with no Node.js installation or CDN access required.

Drag to rotate, right-drag to pan, and scroll or pinch to zoom. The Pan button
changes the primary drag gesture. Arrow keys rotate a focused canvas. Shift+click
two atoms, or tap them on a touchscreen, to measure their distance. Measurements
clear on frame changes. Atom visibility and named polyhedron visibility persist
through playback. Camera coordinates use the same z-up convention as the exports.

Playback advances every 250 ms while camera rendering follows the display's
refresh rate. Sphere geometry and instance buffers are reused across all frames,
including changes in atom count or element composition. Bonds, cell lines and
polyhedron buffers upload only changed data. A hidden tab does not accumulate
pending trajectory updates. Removed notebook outputs release GPU resources.

Interactive atoms reuse Plotly's sphere mesh, sine-weighted normals and original
Cook-Torrance lighting settings, preserving its softer surface appearance while
retaining GPU instancing. Small antialiasing and transparent-overlap differences
can remain between renderers. Atom coordinates, element colours, radii, connectivity
and polyhedron faces come from the same Python data used by the exports. Plotly figure
data and layout remain available for static exports; arbitrary Plotly traces or
layout extensions are not translated into the interactive viewer.

To rebuild after editing `viewer.js`, use Node.js and run:

```sh
npm ci --ignore-scripts
npm run build
```

Three.js is MIT licensed; see `THREE-LICENSE.txt`. The bundled renderer is pinned
by `package-lock.json`. Node dependencies are only needed when rebuilding it.

Run Python regression checks with `python test_view_atoms.py`. Browser tests use
Playwright: install it with `pip install playwright`, then run
`playwright install chromium` and `python test_viewer_browser.py`. They use the
full Chromium browser so hardware acceleration can be exercised. Performance
numbers depend on the browser and GPU, and are reported separately from correctness.

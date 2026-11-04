"""Browser regressions for GPU playback. Run directly with Python + Playwright."""

import json
import io
import math
import tempfile
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from playwright.sync_api import sync_playwright

import view_atoms as va


READY = "document.querySelector('.va-root')?.dataset.ready === 'true'"
ROOT = "document.querySelector('.va-root')"
VIEW = ROOT + ".viewAtoms"


def run_checks(page, directory):
    errors = []
    requests = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(request.url) if request.url.startswith("http") else None)
    positions = np.array([[-2, 0, 0], [2, 0, 0], [0, 3, 0],
                          [0, 0, 3], [0, .4, .4], [3, 3, 3]], dtype=float)
    frames = [
        Atoms("Li2O4", positions=positions, cell=[8, 8, 8]),
        Atoms("Li2O4", positions=positions + [.2, .1, .3], cell=[9, 8, 8]),
        Atoms("Li3O4", positions=np.vstack([positions, [-3, 2, 1]]), cell=[10, 8, 8]),
        Atoms("LiO4", positions=positions[:5] + [0, -.3, 0], cell=[8, 8, 8]),
    ]
    frames[1].positions[4] = [3, 1, 1]
    shapes = [dict(indices=[0,1,2,3,4], name="Coordination", opacity=.35)]
    figure = va.view_atoms(frames, shapes=shapes, style="ball-and-stick",
                           save_html=str(directory / "features.html"))
    page.goto((directory / "features.html").as_uri())
    page.wait_for_function(READY)
    page.wait_for_timeout(300)
    assert page.locator("canvas").count() == 1
    assert page.locator("#va-frame-label").inner_text() == "1 / 4"
    page.evaluate(f"""() => {{
      const v={VIEW};
      window.originalMatrix=v.scene.getObjectByName('atoms_Li').instanceMatrix.array;
      window.originalGeometry=v.scene.getObjectByName('atoms_Li').geometry;
    }}""")
    # Element membership and count may change without replacing GPU objects.
    for index, count in [(1,2),(2,3),(3,1),(0,2)]:
        result = page.evaluate(f"""i => {{
          const v={VIEW}; v.setFrame(i);
          const mesh=v.scene.getObjectByName('atoms_Li');
          return {{count:mesh.count, indices:mesh.userData.indices,
            matrixSame:mesh.instanceMatrix.array===originalMatrix,
            geometrySame:mesh.geometry===originalGeometry,
            translation:Array.from(mesh.instanceMatrix.array.slice(12,15)),
            faces:Array.from(v.scene.getObjectByName('poly_batch_0_face').geometry.index.array)}};
        }}""", index)
        assert result["count"] == count
        assert result["matrixSame"] and result["geometrySame"]
        centre = frames[0].get_positions().mean(axis=0)
        expected = frames[index].positions[result["indices"][0]] - centre
        assert np.allclose(result["translation"], expected)
        assert result["faces"] == np.asarray(va._frame_payload(
            frames[index], centre, 1.2, shapes, True, True,
        )["h"][0]["f"]).ravel().tolist()
    page.locator("#va-elem-Li").uncheck()
    page.locator("#va-poly-group-0").uncheck()
    page.evaluate(f"{VIEW}.setFrame(2)")
    assert page.evaluate(f"!{VIEW}.scene.getObjectByName('atoms_Li').visible")
    assert page.evaluate(f"!{VIEW}.scene.getObjectByName('poly_batch_0_face').visible")
    page.locator("#va-elem-Li").check()
    page.locator("#va-poly-group-0").check()
    assert page.evaluate(f"{VIEW}.scene.getObjectByName('poly_batch_0_face').visible")
    # Repeated static overlays do not upload their buffers again.
    assert page.evaluate(f"""() => {{
      const v={VIEW}; v.setFrame(0);
      const cell=v.scene.getObjectByName('unit_cell').geometry.attributes.instanceStart.data;
      const poly=v.scene.getObjectByName('poly_batch_0_face').geometry.attributes.position;
      const before=[cell.version,poly.version]; v.setFrame(0);
      return cell.version===before[0] && poly.version===before[1];
    }}""")
    # Orbit, pan and zoom stay active while trajectory frames advance.
    page.evaluate(f"{VIEW}.setFrame(0)")
    page.locator("#va-play").click()
    box = page.locator("canvas").bounding_box()
    x, y = box["x"] + box["width"]*.5, box["y"] + box["height"]*.5
    before = page.evaluate(f"{VIEW}.camera.position.toArray()")
    page.mouse.move(x,y)
    page.mouse.down()
    snapshots = []
    for step in range(40):
        page.mouse.move(x + step*3, y + 25*math.sin(step*.1))
        page.wait_for_timeout(20)
        if step % 5 == 0:
            snapshots.append(page.evaluate(f"({{camera:{VIEW}.camera.position.toArray(), frame:{VIEW}.frame}})"))
    page.mouse.up()
    after = page.evaluate(f"{VIEW}.camera.position.toArray()")
    assert not np.allclose(before, after)
    assert len({item["frame"] for item in snapshots}) > 1
    assert all(not np.allclose(a["camera"], b["camera"]) for a,b in zip(snapshots,snapshots[1:]))
    before = page.evaluate(f"{VIEW}.controls.target.toArray()")
    page.mouse.down(button="right")
    page.mouse.move(x+180,y+80,steps=8)
    page.mouse.up(button="right")
    assert not np.allclose(before, page.evaluate(f"{VIEW}.controls.target.toArray()"))
    before = page.evaluate(f"{VIEW}.camera.position.distanceTo({VIEW}.controls.target)")
    page.mouse.wheel(0,-200)
    page.wait_for_timeout(100)
    assert page.evaluate(f"{VIEW}.camera.position.distanceTo({VIEW}.controls.target)") < before
    page.locator("#va-play").click()
    assert not page.evaluate(f"{VIEW}.playing")
    page.locator("#va-reset").click()
    page.locator("#va-frame-slider").fill("3")
    assert page.evaluate(f"{VIEW}.frame") == 3
    assert page.locator("#va-frame-label").inner_text() == "4 / 4"
    # Theme switching changes only presentation, retaining camera and geometry.
    position = page.evaluate(f"{VIEW}.camera.position.toArray()")
    page.locator("#va-theme").click()
    assert page.locator("#va-theme").inner_text() == "Dark theme"
    assert np.allclose(page.evaluate(f"{VIEW}.camera.position.toArray()"), position)
    with page.expect_download() as download:
        page.locator("#va-download").click()
    assert download.value.suggested_filename == "atoms.png"
    from PIL import Image
    with Image.open(download.value.path()) as image:
        box = page.locator("canvas").bounding_box()
        assert image.size == (round(box["width"]*2), round(box["height"]*2))

    # Hover and measurements use raw coordinates and accurate atom picking.
    measurement = va.view_atoms(Atoms("O2", positions=[[-2,0,0],[2,0,0]]),
                                 show_cell=False, save_html=str(directory / "measure.html"))
    page.goto((directory / "measure.html").as_uri())
    page.wait_for_function(READY)
    def atom_screen(position):
        return page.evaluate(f"""p => {{
          const v={VIEW}, box=v.renderer.domElement.getBoundingClientRect();
          const p3=v.camera.position.clone().fromArray(p).project(v.camera);
          return {{x:box.x+(p3.x+1)*box.width/2,y:box.y+(1-p3.y)*box.height/2}};
        }}""", position)
    coords = [atom_screen([-2,0,0]), atom_screen([2,0,0])]
    page.mouse.move(**coords[0])
    page.wait_for_timeout(100)
    assert "Index: 0" in page.locator("#va-hover").inner_text()
    assert "x: -2.0000 Å" in page.locator("#va-hover").inner_text()
    for point in coords:
        page.keyboard.down("Shift")
        page.mouse.click(**point)
        page.keyboard.up("Shift")
    assert page.locator(".va-measure-label").inner_text() == "4.000 Å"
    page.locator("#va-clear").click()
    assert page.locator(".va-measure-label").count() == 0
    # Keyboard rotation, resize and iframe isolation work without Plotly.
    before = page.evaluate(f"{VIEW}.camera.position.toArray()")
    page.locator("canvas").focus()
    page.keyboard.press("ArrowLeft")
    assert not np.allclose(before,page.evaluate(f"{VIEW}.camera.position.toArray()"))
    page.set_viewport_size({"width":800,"height":650})
    page.wait_for_timeout(100)
    assert page.evaluate(f"{VIEW}.renderer.domElement.clientWidth") == 800
    notebook = measurement.to_html(full_html=False, default_height=400)
    page.set_content(notebook + notebook)
    for child in page.frames[1:]: child.wait_for_function(READY)
    assert len(page.frames) == 3
    first, second = page.frames[1:]
    first.locator("#va-theme").click()
    assert first.locator("#va-theme").inner_text() != second.locator("#va-theme").inner_text()
    assert first.evaluate("typeof Plotly") == "undefined"
    page.set_content("<div>Outputs removed</div>")
    # A removed standalone root also releases its context and stops playback.
    page.goto((directory / "features.html").as_uri())
    page.wait_for_function(READY)
    page.evaluate(f"window.removedViewer={VIEW}; removedViewer.play(); {ROOT}.remove()")
    page.wait_for_timeout(100)
    assert page.evaluate("!removedViewer.playing && !removedViewer.renderer.domElement.isConnected")
    # Sticks, the grid and disabled measurements share the same live controls.
    va.view_atoms(Atoms("H2", positions=[[-.3,0,0],[.3,0,0]]), style="sticks",
                  show_grid=True, show_cell=False, enable_measurements=False,
                  save_html=str(directory / "sticks.html"))
    page.goto((directory / "sticks.html").as_uri())
    page.wait_for_function(READY)
    assert page.locator("#va-toolbar").count() == 0
    assert page.locator(".va-axis-label").count() == 18
    assert page.evaluate(f"{VIEW}.scene.getObjectByName('bonds').geometry.instanceCount") == 1
    assert not page.evaluate(f"!!{VIEW}.scene.getObjectByName('atoms_H')")
    assert not requests, requests
    assert not errors, errors


def touch_checks(browser, directory):
    context = browser.new_context(viewport={"width":600,"height":800}, has_touch=True, is_mobile=True)
    page = context.new_page()
    page.goto((directory / "measure.html").as_uri())
    page.wait_for_function(READY)
    page.wait_for_timeout(100)
    coords = page.evaluate(f"""() => {{
      const v={VIEW}, box=v.renderer.domElement.getBoundingClientRect();
      return [[-2,0,0],[2,0,0]].map(position => {{
        const p=v.camera.position.clone().fromArray(position).project(v.camera);
        return {{x:box.x+(p.x+1)*box.width/2,y:box.y+(1-p.y)*box.height/2}};
      }});
    }}""")
    for point in coords: page.touchscreen.tap(**point)
    assert page.locator(".va-measure-label").inner_text() == "4.000 Å"
    page.locator("#va-clear").tap()
    cdp = context.new_cdp_session(page)
    before = page.evaluate(f"{VIEW}.camera.position.distanceTo({VIEW}.controls.target)")
    box = page.locator("canvas").bounding_box()
    x, y = box["x"]+box["width"]*.5, box["y"]+box["height"]*.5
    def touches(spread):
        return [{"id":0,"x":x-spread,"y":y},{"id":1,"x":x+spread,"y":y}]
    cdp.send("Input.dispatchTouchEvent", {"type":"touchStart","touchPoints":touches(30)})
    cdp.send("Input.dispatchTouchEvent", {"type":"touchMove","touchPoints":touches(70)})
    cdp.send("Input.dispatchTouchEvent", {"type":"touchEnd","touchPoints":[]})
    page.wait_for_timeout(100)
    assert page.evaluate(f"{VIEW}.camera.position.distanceTo({VIEW}.controls.target)") < before
    assert page.locator(".va-measure-label").count() == 0
    context.close()


def appearance_checks(page, directory):
    """Compare atom shading with native Plotly, independent of viewport framing."""
    import plotly.io as pio
    from PIL import Image, ImageFilter
    from scipy.ndimage import label, find_objects

    def atom_patch(png):
        image = Image.open(io.BytesIO(png)).convert("RGB")
        pixels = np.asarray(image, dtype=int)
        red, green, blue = pixels.transpose(2,0,1)
        # Isolate the copper sphere from labels, controls and either background.
        regions, count = label((red > green+15) & (green > blue+15))
        sizes = np.bincount(regions.ravel())
        assert count > 0 and sizes[1:].max() > 100
        slices = find_objects(regions)[sizes[1:].argmax()]
        ys, xs = slices
        crop = image.crop((xs.start,ys.start,xs.stop,ys.stop)).resize((64,64))
        return np.asarray(crop.filter(ImageFilter.GaussianBlur(1)), dtype=float)

    results = []
    for theme, azimuth, elevation, resolution in [
        ("dark",45,20,8), ("light",45,20,8),
        ("dark",135,45,14), ("light",225,-20,14),
    ]:
        figure = va.view_atoms(Atoms("Cu", positions=[[0,0,0]]), show_cell=False,
                               theme=theme, sphere_resolution=resolution,
                               camera={"azimuth":azimuth,"elevation":elevation},
                               enable_measurements=False)
        reference = directory / "appearance-reference.html"
        actual = directory / "appearance-actual.html"
        pio.write_html(figure, reference, include_plotlyjs=True,
                       config={"displayModeBar":False})
        figure.write_html(actual)
        patches = []
        for path in [reference,actual]:
            page.goto(path.as_uri())
            page.wait_for_function("!!(document.querySelector('.va-root')?.dataset.ready || document.querySelector('.js-plotly-plot')?._fullLayout)")
            page.wait_for_timeout(150)
            patches.append(atom_patch(page.screenshot()))
        y, x = np.mgrid[:64,:64]
        centre = ((x-31.5)**2 + (y-31.5)**2) < 24**2
        error = float(np.abs(patches[0]-patches[1])[centre].mean())
        results.append({"theme":theme,"azimuth":azimuth,"elevation":elevation,"meanRgbError":error})
        assert error < 6, results[-1]
    print("Plotly atom appearance comparison: " + json.dumps(results), flush=True)


def benchmark(page, directory):
    results = []
    page.set_viewport_size({"width":1100,"height":800})
    for count, with_shapes in [(192,False),(192,True),(768,False)]:
        base = np.array([[x*2.7,y*2.7,z*2.7] for z in range(math.ceil(count/64))
                         for y in range(8) for x in range(8)])[:count]
        frames = [Atoms("Cu"*count, positions=base+.12*np.sin(base+f*.3),
                         cell=[24,24,max(10,math.ceil(count/64)*2.7)]) for f in range(12)]
        shapes = [dict(indices=[i,i+1,i+8,i+64],name="Tetrahedra")
                  for i in range(48)] if with_shapes else None
        path = directory / f"benchmark-{count}-{with_shapes}.html"
        va.view_atoms(frames, shapes=shapes, save_html=str(path))
        page.goto(path.as_uri())
        page.wait_for_function(READY)
        page.wait_for_timeout(500)
        timings = page.evaluate(f"""() => {{
          const v={VIEW}; const durations=[];
          for(let i=0;i<100;i++) {{ const start=performance.now(); v.setFrame(i%12); durations.push(performance.now()-start); }}
          durations.sort((a,b)=>a-b);
          return {{median:durations[50],p95:durations[95],max:durations[99]}};
        }}""")
        page.wait_for_timeout(100)
        page.evaluate(f"""() => {{
          window.gaps=[]; window.longTasks=[]; window.frameEvents=0;
          new PerformanceObserver(list=>longTasks.push(...list.getEntries().map(e=>e.duration))).observe({{entryTypes:['longtask']}});
          {ROOT}.addEventListener('viewatoms:frame',()=>frameEvents++);
          let last=performance.now(); window.collect=true;
          function tick() {{ const now=performance.now(); gaps.push(now-last); last=now; if(collect)requestAnimationFrame(tick); }}
          requestAnimationFrame(tick);
        }}""")
        page.locator("#va-play").click()
        page.mouse.move(500,400)
        page.mouse.down()
        for step in range(90):
            page.mouse.move(500+120*math.sin(step*.07),400+80*math.cos(step*.07))
            page.wait_for_timeout(16)
        page.mouse.up()
        page.locator("#va-play").click()
        stats = page.evaluate(f"""() => {{
          collect=false; gaps.sort((a,b)=>a-b);
          const gl={VIEW}.renderer.getContext(); const ext=gl.getExtension('WEBGL_debug_renderer_info');
          return {{frames:frameEvents, refreshGapP95:gaps[Math.floor(gaps.length*.95)],
            refreshGapMax:gaps.at(-1), longTasks, drawCalls:{VIEW}.renderer.info.render.calls,
            renderer:ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):'unknown'}};
        }}""")
        assert stats["frames"] >= 4, stats
        # Generous CPU bound catches accidental mesh rebuilds without testing GPU speed.
        assert timings["p95"] < 50, timings
        results.append({"atoms":count,"polyhedra":48 if with_shapes else 0,
                        "frameUpdateMs":timings,"duringPlaybackAndDrag":stats})
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="view-atoms-browser-") as temporary, sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="chromium")
        page = browser.new_page(viewport={"width":1100,"height":800}, accept_downloads=True)
        directory = Path(temporary)
        run_checks(page,directory)
        touch_checks(browser,directory)
        appearance_checks(page,directory)
        print("Browser feature checks passed",flush=True)
        print(json.dumps(benchmark(page,directory),indent=2),flush=True)
        browser.close()

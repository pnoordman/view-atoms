/*!
Bundled Three.js and addons:
The MIT License

Copyright © 2010-2026 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

// Match Plotly/gl-mesh3d's Cook-Torrance lighting in its original RGB space.
const atomVertexShader = `
  uniform vec3 structureOrigin;
  uniform float structureScale;
  uniform mat4 legacyView;
  uniform vec3 legacyEye, legacyLight;
  varying vec3 surfaceNormal, lightDirection, eyeDirection;
  void main() {
    vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
    vec3 p = (world.xyz - structureOrigin) / structureScale;
    vec3 cameraCoordinate = (legacyView * vec4(p, 1.0)).xyz;
    surfaceNormal = normal;
    lightDirection = legacyLight - cameraCoordinate;
    eyeDirection = legacyEye - cameraCoordinate;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;
const atomFragmentShader = `
  uniform vec3 atomColor;
  uniform float ambient, diffuse, specular, roughness, fresnel;
  varying vec3 surfaceNormal, lightDirection, eyeDirection;
  void main() {
    vec3 n = normalize(surfaceNormal);
    vec3 l = normalize(lightDirection);
    vec3 v = normalize(eyeDirection);
    vec3 h = normalize(l + v);
    float nv = clamp(dot(n, v), 0.0, 1.0);
    float nl = max(dot(n, l), 0.0);
    float nh = max(dot(n, h), 0.0);
    float geometry = min(1.0, min(
      2.0 * nh * nv / max(dot(v, h), 0.000001),
      2.0 * nh * nl / max(dot(l, h), 0.000001)));
    float cosineSquared = pow(max(nh, 0.0001), 2.0);
    float variance = roughness * roughness;
    float distribution = exp((cosineSquared - 1.0) / (cosineSquared * variance))
      / (3.141592653589793 * variance * cosineSquared * cosineSquared);
    float reflection = geometry * distribution * pow(1.0 - nv, fresnel)
      / max(3.14159265 * nv, 0.000001);
    float brightness = min(ambient + diffuse * nl, 1.0);
    gl_FragColor = vec4(atomColor * brightness + specular * clamp(reflection, 0.0, 1.0), 1.0);
  }
`;

// Each document owns its renderer, controls, buffers and animation callback.
export function mount(root, config) {
  const host = root.querySelector('#va-viewport');
  const frames = config.frames;
  const elements = config.elements;
  let themeName = config.theme;
  let theme = config.themes[themeName];
  let currentFrame = 0;
  let playing = false;
  let deadline = 0;
  let raf = null;
  let disposed = false;
  let dirty = true;
  let firstAtom = null;
  let pointer = null;
  let hoverDirty = false;
  let dragging = false;
  let width = 1;
  let height = 1;
  const listeners = new AbortController();
  const on = (target, event, callback, options = {}) =>
    target.addEventListener(event, callback, { ...options, signal: listeners.signal });
  const scene = new THREE.Scene();
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  } catch (error) {
    host.textContent = 'The atom viewer requires WebGL 2. Enable hardware acceleration in your browser.';
    host.setAttribute('role', 'alert');
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.setAttribute('aria-label', 'Interactive atomic structure. Drag to rotate, right-drag to pan, scroll to zoom.');
  renderer.domElement.tabIndex = 0;
  host.prepend(renderer.domElement);
  const canvas = renderer.domElement;
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 10000);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false;
  controls.screenSpacePanning = true;
  controls.enableZoom = config.plotlyConfig.scrollZoom !== false;
  controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
  controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };
  const ambient = new THREE.AmbientLight(0xffffff, 0.9);
  const light = new THREE.DirectionalLight(0xffffff, 2.1);
  light.position.set(100, 200, 150);
  scene.add(ambient, light);
  const atomVisible = new Map(elements.map(sym => [sym, true]));
  const polyVisible = new Map(config.shapes.map(s => [s.group, s.visible]));
  const atomBatches = new Map();
  const lineObjects = [];
  const polyBatches = new Map();
  const measurements = [];
  const overlayLabels = [];
  const sphere = new THREE.BufferGeometry();
  sphere.setAttribute('position', new THREE.Float32BufferAttribute(config.sphere.positions, 3));
  sphere.setAttribute('normal', new THREE.Float32BufferAttribute(config.sphere.normals, 3));
  sphere.setIndex(new THREE.Uint32BufferAttribute(config.sphere.indices, 1));
  const atomUniforms = {
    structureOrigin: { value: new THREE.Vector3() }, structureScale: { value: 1 },
    legacyView: { value: new THREE.Matrix4() },
    legacyEye: { value: new THREE.Vector3() }, legacyLight: { value: new THREE.Vector3() },
  };
  for (const [key, value] of Object.entries(config.atomLighting)) atomUniforms[key] = { value };
  const inverseClip = new THREE.Matrix4();
  const lightingPoint = new THREE.Vector4();
  function updateAtomLighting() {
    // Plotly unprojects its light and eye before subtracting view-space vertices.
    const view = atomUniforms.legacyView.value.copy(camera.matrixWorld);
    view.elements[12] = (camera.position.x - origin.x) / viewScale;
    view.elements[13] = (camera.position.y - origin.y) / viewScale;
    view.elements[14] = (camera.position.z - origin.z) / viewScale;
    view.invert();
    inverseClip.multiplyMatrices(camera.projectionMatrix, view).invert();
    lightingPoint.set(0, 0, 0, 1).applyMatrix4(inverseClip);
    atomUniforms.legacyEye.value.set(lightingPoint.x, lightingPoint.y, lightingPoint.z).divideScalar(lightingPoint.w);
    const light = config.atomLightPosition;
    lightingPoint.set(light.x, light.y, light.z, 1).applyMatrix4(inverseClip);
    atomUniforms.legacyLight.value.set(lightingPoint.x, lightingPoint.y, lightingPoint.z).divideScalar(lightingPoint.w);
  }
  const matrix = new THREE.Matrix4();
  const vector = new THREE.Vector3();
  const raycaster = new THREE.Raycaster();
  const hitSphere = new THREE.Sphere();
  const hitPoint = new THREE.Vector3();
  const ndc = new THREE.Vector2();
  const capacities = new Map(elements.map(sym => [sym, 0]));
  for (const frame of frames) {
    const counts = new Map();
    for (const sym of frame.s) counts.set(sym, (counts.get(sym) || 0) + 1);
    for (const sym of elements) capacities.set(sym, Math.max(capacities.get(sym), counts.get(sym) || 0));
  }
  function atomRadius(sym, picking = false) {
    const scale = typeof config.scale === 'number' ? config.scale : (config.scale[sym] ?? 0.4);
    return (config.radii[sym] || config.defaultRadius) * (picking && config.style === 'sticks' ? 0.25 : scale);
  }
  for (const sym of elements) {
    if (config.style === 'sticks') continue;
    const material = new THREE.ShaderMaterial({
      uniforms: { ...atomUniforms,
        atomColor: { value: new THREE.Color(config.colors[sym] || '#FF69B4').convertLinearToSRGB() } },
      vertexShader: atomVertexShader, fragmentShader: atomFragmentShader, toneMapped: false,
    });
    const mesh = new THREE.InstancedMesh(sphere, material, capacities.get(sym));
    mesh.name = 'atoms_' + sym;
    mesh.count = 0;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.onBeforeRender = updateAtomLighting;
    mesh.userData.indices = [];
    // Bounds are recomputed after position updates, including cell crossings.
    scene.add(mesh);
    atomBatches.set(sym, mesh);
  }

  function createLines(name, color, linewidth, opacity = 1, dashed = false) {
    const geometry = new LineSegmentsGeometry();
    const material = new LineMaterial({ color, linewidth, transparent: opacity < 1,
      opacity, depthWrite: opacity >= 1, dashed, dashSize: 0.12, gapSize: 0.12 });
    const object = new LineSegments2(geometry, material);
    object.name = name;
    object.visible = false;
    object.frustumCulled = false;
    scene.add(object);
    lineObjects.push(object);
    return object;
  }
  function updateLines(object, coordinates) {
    const geometry = object.geometry;
    let buffer = geometry.attributes.instanceStart?.data;
    if (!buffer || buffer.array.length < coordinates.length) {
      geometry.dispose();
      geometry.setPositions(new Float32Array(Math.max(6, coordinates.length)));
      buffer = geometry.attributes.instanceStart.data;
      buffer.setUsage(THREE.DynamicDrawUsage);
    }
    let changed = geometry.instanceCount !== coordinates.length / 6;
    for (let i = 0; i < coordinates.length; i++) {
      const value = Math.fround(coordinates[i]);
      if (buffer.array[i] !== value) { buffer.array[i] = value; changed = true; }
    }
    geometry.instanceCount = coordinates.length / 6;
    if (changed) {
      buffer.needsUpdate = true;
      if (object.material.dashed) object.computeLineDistances();
    }
    object.visible = coordinates.length > 0 && object.material.opacity > 0;
  }
  const bonds = config.style === 'spacefill' ? null : createLines('bonds', theme.bond_color, 4);
  const cell = createLines('unit_cell', theme.cell_color, 2, 1, true);
  for (const meta of config.shapes) {
    if (polyBatches.has(meta.batch)) continue;
    const geometry = new THREE.BufferGeometry();
    const material = new THREE.MeshPhongMaterial({ color: meta.color, opacity: meta.opacity,
      transparent: meta.opacity < 1, depthWrite: meta.opacity >= 1,
      side: THREE.DoubleSide, flatShading: true, shininess: 0 });
    const face = new THREE.Mesh(geometry, material);
    face.name = 'poly_batch_' + meta.batch + '_face';
    face.frustumCulled = false;
    scene.add(face);
    polyBatches.set(meta.batch, { meta, face,
      edge: createLines('poly_batch_' + meta.batch + '_edge', meta.color, 3, meta.edge_opacity) });
  }
  function updateMesh(geometry, positions, indices) {
    let vertices = geometry.getAttribute('position');
    let topology = geometry.getIndex();
    if (!vertices || vertices.array.length !== positions.length) {
      geometry.dispose();
      vertices = new THREE.BufferAttribute(new Float32Array(positions.length), 3).setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute('position', vertices);
    }
    let changed = false;
    for (let i = 0; i < positions.length; i++) {
      const value = Math.fround(positions[i]);
      if (vertices.array[i] !== value) { vertices.array[i] = value; changed = true; }
    }
    if (!topology || topology.array.length !== indices.length) {
      topology = new THREE.BufferAttribute(new Uint32Array(indices), 1).setUsage(THREE.DynamicDrawUsage);
      geometry.setIndex(topology);
      changed = true;
    } else {
      for (let i = 0; i < indices.length; i++) {
        if (topology.array[i] !== indices[i]) { topology.array[i] = indices[i]; changed = true; }
      }
    }
    if (changed) {
      vertices.needsUpdate = true;
      topology.needsUpdate = true;
      geometry.computeVertexNormals();
    }
    geometry.setDrawRange(0, indices.length);
  }
  function updateBonds() {
    if (!bonds) return;
    const frame = frames[currentFrame];
    const coordinates = [];
    for (const [a, b] of frame.b) {
      if (atomVisible.get(frame.s[a]) && atomVisible.get(frame.s[b]))
        coordinates.push(...frame.p[a], ...frame.p[b]);
    }
    updateLines(bonds, coordinates);
  }
  function updateOverlays(frame) {
    const batches = new Map();
    frame.h.forEach((shape, i) => {
      const id = config.shapes[i].batch;
      if (!batches.has(id)) batches.set(id, { positions: [], indices: [], edges: [] });
      const batch = batches.get(id);
      const offset = batch.positions.length / 3;
      for (const position of shape.v) batch.positions.push(...position);
      const seen = new Set();
      for (const face of shape.f) {
        batch.indices.push(...face.map(index => index + offset));
        for (const [a, b] of [[face[0], face[1]], [face[1], face[2]], [face[0], face[2]]]) {
          const key = Math.min(a, b) + ',' + Math.max(a, b);
          if (!seen.has(key)) { seen.add(key); batch.edges.push(...shape.v[a], ...shape.v[b]); }
        }
      }
    });
    for (const [id, batch] of batches) {
      const objects = polyBatches.get(id);
      updateMesh(objects.face.geometry, batch.positions, batch.indices);
      updateLines(objects.edge, batch.edges);
      objects.face.visible = polyVisible.get(objects.meta.group) && batch.indices.length > 0;
      objects.edge.visible &&= polyVisible.get(objects.meta.group);
    }
    const coordinates = [];
    if (frame.c) {
      const { v, o } = frame.c;
      const corners = [0, 1, 2, 4, 3, 5, 6, 7].map(mask =>
        o.map((value, axis) => value - config.centre[axis]
          + v.reduce((sum, vec, index) => sum + ((mask & (1 << index)) ? vec[axis] : 0), 0)));
      for (const [a, b] of [[0,1],[0,2],[0,3],[1,4],[1,5],[2,4],[2,6],[3,5],[3,6],[4,7],[5,7],[6,7]])
        coordinates.push(...corners[a], ...corners[b]);
    }
    updateLines(cell, coordinates);
  }
  const playButton = root.querySelector('#va-play');
  const slider = root.querySelector('#va-frame-slider');
  const frameLabel = root.querySelector('#va-frame-label');
  const status = root.querySelector('#va-status');
  const tooltip = root.querySelector('#va-hover');
  const cameraLabel = root.querySelector('#va-camera');
  const touchMode = window.matchMedia('(pointer: coarse)').matches;
  const hint = () => (touchMode ? 'Tap' : 'Shift+click') + ' an atom to start measuring';
  if (status) status.textContent = hint();
  function clearMeasurements() {
    firstAtom = null;
    for (const item of measurements) {
      scene.remove(item.line);
      item.line.geometry.dispose();
      item.line.material.dispose();
      lineObjects.splice(lineObjects.indexOf(item.line), 1);
      item.label.element.remove();
      overlayLabels.splice(overlayLabels.indexOf(item.label), 1);
    }
    measurements.length = 0;
    if (status) status.textContent = hint();
    dirty = true;
  }
  function setFrame(index) {
    if (!Number.isFinite(index) || disposed) return;
    index = Math.max(0, Math.min(frames.length - 1, Math.trunc(index)));
    clearMeasurements();
    currentFrame = index;
    const frame = frames[index];
    const groups = new Map(elements.map(sym => [sym, []]));
    frame.s.forEach((sym, i) => groups.get(sym)?.push(i));
    for (const [sym, mesh] of atomBatches) {
      const indices = groups.get(sym);
      mesh.userData.indices = indices;
      mesh.count = indices.length;
      const radius = atomRadius(sym);
      indices.forEach((index, instance) => {
        matrix.makeScale(radius, radius, radius);
        matrix.setPosition(...frame.p[index]);
        mesh.setMatrixAt(instance, matrix);
      });
      mesh.instanceMatrix.needsUpdate = true;
      mesh.computeBoundingSphere();
      mesh.visible = atomVisible.get(sym) && mesh.count > 0;
    }
    updateBonds();
    updateOverlays(frame);
    tooltip.hidden = true;
    hoverDirty = false;
    if (slider) slider.value = index;
    if (frameLabel) frameLabel.textContent = (index + 1) + ' / ' + frames.length;
    dirty = true;
    requestDraw();
    root.dispatchEvent(new CustomEvent('viewatoms:frame', { detail: { frame: index } }));
  }

  // Camera coordinates use the same normalized, z-up convention as Plotly.
  const bounds = new THREE.Box3();
  const first = frames[0];
  first.p.forEach((position, i) => {
    if (!atomVisible.has(first.s[i])) return;
    const radius = config.style === 'sticks' ? 0 : atomRadius(first.s[i]);
    bounds.expandByPoint(vector.fromArray(position).addScalar(radius));
    bounds.expandByPoint(vector.fromArray(position).addScalar(-radius));
  });
  for (const shape of first.h) for (const position of shape.v) bounds.expandByPoint(vector.fromArray(position));
  if (first.c) {
    for (let mask = 0; mask < 8; mask++) {
      const p = first.c.o.map((value, i) => value - config.centre[i]
        + first.c.v.reduce((sum, v, j) => sum + ((mask & (1 << j)) ? v[i] : 0), 0));
      bounds.expandByPoint(vector.fromArray(p));
    }
  }
  if (bounds.isEmpty()) bounds.set(new THREE.Vector3(-1,-1,-1), new THREE.Vector3(1,1,1));
  for (const axis of ['x','y','z']) {
    if (bounds.max[axis] - bounds.min[axis] < 1e-6) { bounds.min[axis] -= .5; bounds.max[axis] += .5; }
  }
  const origin = bounds.getCenter(new THREE.Vector3());
  const spans = bounds.getSize(new THREE.Vector3());
  // Fit elongated structures and portrait viewports without changing atom radii.
  const aspect = Math.max(1, host.clientWidth) / Math.max(1, host.clientHeight);
  const viewScale = Math.max(
    Math.cbrt(Math.max(spans.x, 1) * Math.max(spans.y, 1) * Math.max(spans.z, 1)),
    Math.max(spans.x, spans.y, spans.z) * .6 / Math.min(1, aspect));
  atomUniforms.structureOrigin.value.copy(origin);
  atomUniforms.structureScale.value = viewScale;
  camera.near = Math.max(0.001, viewScale / 10000);
  camera.far = viewScale * 10000;
  function resetCamera() {
    const initial = config.camera;
    const eye = initial.eye || { x: 1.25, y: 1.25, z: 1.25 };
    const center = initial.center || { x: 0, y: 0, z: 0 };
    const up = initial.up || { x: 0, y: 0, z: 1 };
    camera.position.set(eye.x, eye.y, eye.z).multiplyScalar(viewScale).add(origin);
    controls.target.set(center.x, center.y, center.z).multiplyScalar(viewScale).add(origin);
    camera.up.set(up.x, up.y, up.z);
    camera.lookAt(controls.target);
    controls.update();
    dirty = true;
    requestDraw();
  }
  function addLabel(text, position, className) {
    const element = document.createElement('span');
    element.className = className;
    element.textContent = text;
    host.appendChild(element);
    const label = { element, position: new THREE.Vector3(...position) };
    overlayLabels.push(label);
    return label;
  }
  let grid = null;
  let gridBackground = null;
  if (config.showGrid) {
    const coordinates = [];
    const min = bounds.min;
    const max = bounds.max;
    const rawStep = Math.max(spans.x, spans.y, spans.z, 1) / 6;
    const power = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const step = power * [1,2,5,10].find(multiplier => multiplier * power >= rawStep);
    gridBackground = new THREE.Mesh(new THREE.BoxGeometry(spans.x, spans.y, spans.z),
      new THREE.MeshBasicMaterial({ color: theme.panel_bg, side: THREE.BackSide }));
    gridBackground.position.copy(origin);
    scene.add(gridBackground);
    for (let axis = 0; axis < 3; axis++) {
      const a = (axis + 1) % 3;
      const b = (axis + 2) % 3;
      const lo = min.toArray();
      const hi = max.toArray();
      const count = Math.min(50, Math.ceil((hi[axis] - lo[axis]) / step));
      for (let i = 0; i <= count; i++) {
        const value = lo[axis] + i * (hi[axis] - lo[axis]) / Math.max(1, count);
        for (const other of [a, b]) {
          const start = lo.slice(), end = lo.slice();
          start[axis] = end[axis] = value;
          end[other] = hi[other];
          coordinates.push(...start, ...end);
        }
      }
      const position = lo.slice();
      if (axis === 0) position[1] = hi[1] + viewScale * .12;
      if (axis === 1) position[0] = hi[0] + viewScale * .12;
      if (axis === 2) position[1] = hi[1] + viewScale * .12;
      position[axis] = (hi[axis] + lo[axis]) / 2;
      addLabel('xyz'[axis] + ' (Å)', position, 'va-axis-label');
      for (let i = 0; i <= 4; i++) {
        const point = lo.slice();
        if (axis === 0) point[1] = hi[1] + viewScale * .04;
        if (axis === 1) point[0] = hi[0] + viewScale * .04;
        if (axis === 2) point[1] = hi[1] + viewScale * .04;
        point[axis] += (hi[axis] - lo[axis]) * i / 4;
        const value = Math.abs(point[axis]) < .05 ? 0 : point[axis];
        addLabel(value.toFixed(1), point, 'va-axis-label');
      }
    }
    grid = createLines('grid', theme.grid_color, 1);
    updateLines(grid, coordinates);
  }
  function updateLabels() {
    const eye = camera.position.clone().sub(origin).divideScalar(viewScale);
    const relative = camera.position.clone().sub(controls.target);
    const azimuth = Math.atan2(relative.x, relative.y) * 180 / Math.PI;
    const elevation = Math.asin(THREE.MathUtils.clamp(relative.z / relative.length(), -1, 1)) * 180 / Math.PI;
    cameraLabel.textContent = `Az ${azimuth.toFixed(1)}°  El ${elevation.toFixed(1)}°  |  eye (${eye.x.toFixed(3)}, ${eye.y.toFixed(3)}, ${eye.z.toFixed(3)})`;
    for (const label of overlayLabels) {
      vector.copy(label.position).project(camera);
      label.element.hidden = vector.z < -1 || vector.z > 1 || Math.abs(vector.x) > 1 || Math.abs(vector.y) > 1;
      label.element.style.left = (vector.x + 1) * width / 2 + 'px';
      label.element.style.top = (1 - vector.y) * height / 2 + 'px';
    }
  }
  function pickAtom(point) {
    const box = canvas.getBoundingClientRect();
    ndc.set((point.x - box.left) / box.width * 2 - 1, -(point.y - box.top) / box.height * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    let nearest = Infinity;
    let selected = null;
    const frame = frames[currentFrame];
    frame.p.forEach((position, index) => {
      const sym = frame.s[index];
      if (!atomVisible.get(sym)) return;
      hitSphere.center.fromArray(position);
      hitSphere.radius = Math.max(0.05, atomRadius(sym, true));
      if (!raycaster.ray.intersectSphere(hitSphere, hitPoint)) return;
      const distance = hitPoint.distanceToSquared(camera.position);
      if (distance < nearest) { nearest = distance; selected = { index, sym, pos: position }; }
    });
    return selected;
  }
  function showHover() {
    const atom = pointer && pickAtom(pointer);
    tooltip.hidden = !atom;
    if (!atom) return;
    const raw = frames[currentFrame].r[atom.index];
    tooltip.textContent = `${atom.sym}\nIndex: ${atom.index}\nx: ${raw[0].toFixed(4)} Å\ny: ${raw[1].toFixed(4)} Å\nz: ${raw[2].toFixed(4)} Å`;
    const box = host.getBoundingClientRect();
    tooltip.style.left = Math.max(4, Math.min(pointer.x - box.left + 12, width - tooltip.offsetWidth - 4)) + 'px';
    tooltip.style.top = Math.max(4, Math.min(pointer.y - box.top + 12, height - tooltip.offsetHeight - 4)) + 'px';
  }
  function selectAtom(atom) {
    if (!atom) return;
    if (!firstAtom) {
      firstAtom = atom;
      status.textContent = `Selected: ${atom.sym} #${atom.index}. ${touchMode ? 'Tap' : 'Shift+click'} a second atom to measure`;
    } else if (firstAtom.index === atom.index) {
      firstAtom = null;
      status.textContent = hint();
    } else {
      const distance = vector.fromArray(firstAtom.pos).distanceTo(new THREE.Vector3(...atom.pos));
      const line = createLines('measure_line', theme.accent, 5);
      line.material.resolution.set(width, height);
      updateLines(line, [...firstAtom.pos, ...atom.pos]);
      const midpoint = atom.pos.map((value, i) => (value + firstAtom.pos[i]) / 2);
      const label = addLabel(distance.toFixed(3) + ' Å', midpoint, 'va-measure-label');
      measurements.push({ line, label });
      status.textContent = `${firstAtom.sym}#${firstAtom.index} ↔ ${atom.sym}#${atom.index}: ${distance.toFixed(4)} Å`;
      firstAtom = null;
    }
    dirty = true;
    requestDraw();
  }
  let down = null;
  let touchCount = 0;
  on(canvas, 'pointerdown', event => {
    if (event.pointerType === 'touch') touchCount++;
    if (touchCount > 1 && down) down.moved = true;
    if (touchCount <= 1) down = { x: event.clientX, y: event.clientY, moved: false,
      id: event.pointerId, selecting: config.measurements && (event.shiftKey || event.pointerType === 'touch') };
    dragging = true;
    tooltip.hidden = true;
    // Shift selection must not also pan the camera through OrbitControls.
    if (event.shiftKey && config.measurements) { event.stopImmediatePropagation(); canvas.setPointerCapture(event.pointerId); }
  }, { capture: true });
  on(canvas, 'pointermove', event => {
    pointer = { x: event.clientX, y: event.clientY };
    if (down && Math.hypot(pointer.x - down.x, pointer.y - down.y) > 5) down.moved = true;
    hoverDirty = !dragging;
    requestDraw();
  });
  on(window, 'pointerup', event => {
    if (event.pointerType === 'touch') touchCount = Math.max(0, touchCount - 1);
    if (down?.id === event.pointerId) {
      if (down.selecting && !down.moved) selectAtom(pickAtom({ x: event.clientX, y: event.clientY }));
      down = null;
    }
    dragging = touchCount > 0;
  });
  on(canvas, 'pointercancel', () => { down = null; dragging = false; touchCount = 0; });
  on(canvas, 'pointerleave', () => { pointer = null; tooltip.hidden = true; });
  controls.addEventListener('change', () => { dirty = true; tooltip.hidden = true; requestDraw(); });
  on(canvas, 'keydown', event => {
    if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)) return;
    const offset = camera.position.clone().sub(controls.target);
    const spherical = new THREE.Spherical().setFromVector3(offset.clone().applyQuaternion(
      new THREE.Quaternion().setFromUnitVectors(camera.up, new THREE.Vector3(0,1,0))));
    if (event.key === 'ArrowLeft') spherical.theta -= 0.08;
    if (event.key === 'ArrowRight') spherical.theta += 0.08;
    if (event.key === 'ArrowUp') spherical.phi -= 0.08;
    if (event.key === 'ArrowDown') spherical.phi += 0.08;
    spherical.makeSafe();
    offset.setFromSpherical(spherical).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0), camera.up));
    camera.position.copy(controls.target).add(offset);
    controls.update();
    event.preventDefault();
  });
  function setPlaying(value) {
    playing = value && frames.length > 1 && !disposed;
    deadline = performance.now() + 250;
    if (playButton) { playButton.textContent = playing ? '⏸ Pause' : '▶ Play'; playButton.setAttribute('aria-pressed', playing); }
    requestDraw();
  }
  if (playButton) on(playButton, 'click', () => setPlaying(!playing));
  if (slider) on(slider, 'input', () => { setFrame(Number(slider.value)); deadline = performance.now() + 250; });
  const clear = root.querySelector('#va-clear');
  if (clear) on(clear, 'click', () => { clearMeasurements(); requestDraw(); });
  for (const sym of elements) on(root.querySelector('#va-elem-' + sym), 'change', event => {
    atomVisible.set(sym, event.target.checked);
    const mesh = atomBatches.get(sym);
    if (mesh) mesh.visible = event.target.checked && mesh.count > 0;
    updateBonds();
    tooltip.hidden = true;
    dirty = true;
    requestDraw();
  });
  for (const group of polyVisible.keys()) on(root.querySelector('#va-poly-group-' + group), 'change', event => {
    polyVisible.set(group, event.target.checked);
    for (const { meta, face, edge } of polyBatches.values()) {
      if (meta.group !== group) continue;
      face.visible = event.target.checked && face.geometry.drawRange.count > 0;
      edge.visible = event.target.checked && edge.geometry.instanceCount > 0 && edge.material.opacity > 0;
    }
    dirty = true;
    requestDraw();
  });
  function applyTheme() {
    theme = config.themes[themeName];
    for (const [key, value] of Object.entries(theme)) root.style.setProperty('--' + key.replaceAll('_', '-'), value);
    scene.background = new THREE.Color(theme.scene_bg);
    if (bonds) bonds.material.color.set(theme.bond_color);
    cell.material.color.set(theme.cell_color);
    if (grid) grid.material.color.set(theme.grid_color);
    if (gridBackground) gridBackground.material.color.set(theme.panel_bg);
    for (const item of measurements) item.line.material.color.set(theme.accent);
    root.querySelector('#va-theme').textContent = themeName === 'dark' ? 'Light theme' : 'Dark theme';
    dirty = true;
    requestDraw();
  }
  on(root.querySelector('#va-theme'), 'click', () => { themeName = themeName === 'dark' ? 'light' : 'dark'; applyTheme(); });
  on(root.querySelector('#va-reset'), 'click', resetCamera);
  on(canvas, 'dblclick', resetCamera);
  on(root.querySelector('#va-pan'), 'click', event => {
    const pan = event.currentTarget.getAttribute('aria-pressed') !== 'true';
    event.currentTarget.setAttribute('aria-pressed', pan);
    controls.mouseButtons.LEFT = pan ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
    controls.touches.ONE = pan ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE;
  });
  on(root.querySelector('#va-download'), 'click', () => {
    renderer.render(scene, camera);
    updateLabels();
    const options = config.plotlyConfig.toImageButtonOptions || {};
    const scale = Number.isFinite(options.scale) && options.scale > 0 ? options.scale : 2;
    const snapshot = document.createElement('canvas');
    snapshot.width = Math.round(width * scale);
    snapshot.height = Math.round(height * scale);
    const context = snapshot.getContext('2d');
    context.scale(scale, scale);
    context.drawImage(canvas, 0, 0, width, height);
    context.textAlign = 'center';
    for (const label of overlayLabels) {
      if (label.element.hidden) continue;
      const measurement = label.element.className === 'va-measure-label';
      context.font = (measurement ? '13' : '12') + 'px monospace';
      context.fillStyle = measurement ? theme.accent : theme.text_color;
      context.fillText(label.element.textContent, parseFloat(label.element.style.left), parseFloat(label.element.style.top) - 3);
    }
    context.fillStyle = theme.title_color;
    context.font = 'bold 18px monospace';
    context.fillText(config.title, width / 2, 24);
    context.textAlign = 'left';
    context.fillStyle = theme.annot_color;
    context.font = '11px monospace';
    context.fillText(cameraLabel.textContent, 10, height - 10);
    const link = document.createElement('a');
    link.download = (options.filename || 'atoms') + '.png';
    link.href = snapshot.toDataURL('image/png');
    link.click();
  });
  if (config.plotlyConfig.displayModeBar === false) root.querySelector('#va-view-controls').hidden = true;

  function resize() {
    width = Math.max(1, host.clientWidth);
    height = Math.max(1, host.clientHeight);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    for (const object of lineObjects) object.material.resolution.set(width, height);
    dirty = true;
    requestDraw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  on(document, 'visibilitychange', () => { deadline = performance.now() + 250; if (!document.hidden) requestDraw(); });
  function requestDraw() {
    if (raf === null && !disposed) raf = requestAnimationFrame(draw);
  }
  function draw(now) {
    raf = null;
    if (disposed) return;
    if (!root.isConnected) { dispose(); return; }
    if (playing && now >= deadline) {
      setFrame((currentFrame + 1) % frames.length);
      deadline = now + 250;
    }
    controls.update();
    if (hoverDirty) { hoverDirty = false; showHover(); }
    if (dirty) {
      dirty = false;
      renderer.render(scene, camera);
      updateLabels();
    }
    if (playing && !document.hidden) requestDraw();
  }
  function dispose() {
    if (disposed) return;
    disposed = true;
    playing = false;
    cancelAnimationFrame(raf);
    observer.disconnect();
    removalObserver.disconnect();
    listeners.abort();
    controls.dispose();
    const geometries = new Set();
    const materials = new Set();
    scene.traverse(object => {
      if (object.geometry) geometries.add(object.geometry);
      if (object.material) materials.add(object.material);
    });
    geometries.add(sphere);
    for (const geometry of geometries) geometry.dispose();
    for (const material of materials) material.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    canvas.remove();
  }
  // Notebook outputs can be removed without navigating the containing document.
  const removalObserver = new MutationObserver(() => { if (!root.isConnected) dispose(); });
  removalObserver.observe(document.body, { childList: true, subtree: true });
  on(window, 'pagehide', dispose);
  root.viewAtoms = { setFrame, play: () => setPlaying(true), pause: () => setPlaying(false),
    resetCamera, dispose, renderer, scene, camera, controls,
    get frame() { return currentFrame; }, get playing() { return playing; } };
  resetCamera();
  setFrame(0);
  resize();
  applyTheme();
  root.dataset.ready = 'true';
}

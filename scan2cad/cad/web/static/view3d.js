// The 3D view: the plan as a model, path traced on the graphics card of whoever looks at it.
//
// Light comes from a sky with a sun in it, both as real light sources of real size, so shadows are soft and light
// bounces between walls and floors. The picture starts noisy. After FIRST samples per pixel a denoiser cleans it, and
// that picture stays up while more samples are gathered behind it for the final one. Without WebGPU the same model is
// drawn the simple way, with one shadow map.
import * as T from "./vendor/render3d.js";

const FIRST = 32, FINAL = 160;  // samples per pixel
const MAX_PIXELS = 1.6e6; // sharper than this takes too long on a laptop
const SUN_RADIUS = 1.1;   // degrees; the real one is 0.27, a larger one gives the soft shadows of a hazy day
const SUN_TO_SKY = 5;    // how much more light a surface facing the sun gets from it than from the whole sky
const SKY_W = 1024, SKY_H = 512;

// ---------- surfaces ----------

// The same numbers every time, so a plan always looks the same.
function randomizer(seed) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function texture(paint, size = 1024) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  paint(canvas.getContext("2d"), size, randomizer(7));
  const t = new T.CanvasTexture(canvas);
  t.colorSpace = T.SRGBColorSpace;
  t.wrapS = t.wrapT = T.RepeatWrapping;
  return t;
}

const hsl = (h, s, l, a = 1) => `hsl(${h} ${s}% ${l}% / ${a})`;

function planks(g, size, rnd) {  // 2.4 m square: 16 boards of 150 mm
  const rows = 16, h = size / rows;
  for (let r = 0; r < rows; r++) {
    const start = rnd() * size;
    for (let part = 0; part < 2; part++) {
      const w = size / 2, x0 = start + part * w, light = 51 + rnd() * 11, hue = 31 + rnd() * 4, sat = 23 + rnd() * 7;
      for (const x of [x0, x0 - size]) {  // the texture repeats, so a board that leaves on one side comes in on the other
        g.save();
        g.beginPath(); g.rect(x, r * h, w, h); g.clip();
        g.fillStyle = hsl(hue, sat, light); g.fillRect(x, r * h, w, h);
        const grain = randomizer(r * 10 + part + 1);
        for (let i = 0; i < 70; i++) {
          const y = r * h + grain() * h, bend = (grain() - 0.5) * 10;
          g.strokeStyle = hsl(hue - 4, sat + 6, light - 8 - grain() * 14, 0.10 + grain() * 0.16);
          g.lineWidth = 0.5 + grain() * 1.6;
          g.beginPath(); g.moveTo(x, y); g.bezierCurveTo(x + w * 0.3, y + bend, x + w * 0.6, y - bend, x + w, y + bend / 2); g.stroke();
        }
        g.fillStyle = hsl(26, 30, 24, 0.75); g.fillRect(x, r * h, 1.6, h);
        g.restore();
      }
    }
    g.fillStyle = hsl(26, 30, 24, 0.75); g.fillRect(0, r * h, size, 1.4);
  }
}

function tiles(g, size, rnd) {  // 1.2 m square: 4 x 4 tiles of 300 mm
  const n = 4, w = size / n;
  g.fillStyle = hsl(40, 5, 44); g.fillRect(0, 0, size, size);
  for (let i = 0; i < n * n; i++) {
    const x = (i % n) * w, y = Math.floor(i / n) * w;
    g.fillStyle = hsl(38, 7, 70 + rnd() * 6); g.fillRect(x + 2, y + 2, w - 4, w - 4);
  }
  speckle(g, size, rnd, 9000, 0.05, 2.5);
}

function speckle(g, size, rnd, count, strength, big) {
  for (let i = 0; i < count; i++) {
    g.fillStyle = rnd() < 0.5 ? `rgb(0 0 0 / ${rnd() * strength})` : `rgb(255 255 255 / ${rnd() * strength})`;
    const r = 0.5 + rnd() * big;
    g.beginPath(); g.arc(rnd() * size, rnd() * size, r, 0, 7); g.fill();
  }
}

const mineral = (h, s, l, strength) => (g, size, rnd) => {
  g.fillStyle = hsl(h, s, l); g.fillRect(0, 0, size, size);
  speckle(g, size, rnd, 500, strength * 0.12, 60);
  speckle(g, size, rnd, 26000, strength, 2);
};

// metres: how much of the world one repeat of the texture covers
const SURFACES = {
  plaster: { color: 0xe9e6e0, roughness: 0.92 },
  facade: { paint: mineral(36, 14, 74, 0.10), metres: 2.5, roughness: 0.95 },
  cut: { color: 0x38383a, roughness: 0.9 },
  frame: { color: 0xeeece7, roughness: 0.38 },
  door: { color: 0xe6e2da, roughness: 0.42 },
  front_door: { color: 0x2f4a46, roughness: 0.4 },
  metal: { color: 0x9a9a98, roughness: 0.32, metalness: 1 },
  wood: { paint: planks, metres: 2.4, roughness: 0.42 },
  tile: { paint: tiles, metres: 1.2, roughness: 0.22 },
  concrete: { paint: mineral(40, 3, 60, 0.12), metres: 3, roughness: 0.85 },
  ground: { paint: mineral(38, 6, 54, 0.12), metres: 4, roughness: 0.96 },
  cabinet: { color: 0xdedbd3, roughness: 0.4 },
  counter: { color: 0x3c3b3a, roughness: 0.22 },
  ceramic: { color: 0xf2f2f0, roughness: 0.1 },
};

const made = {};
function material(name) {
  if (made[name]) return made[name];
  if (name === "glass") {
    return made[name] = new T.MeshPhysicalMaterial({ color: 0xf4faf8, roughness: 0, transmission: 1, ior: 1.5, thickness: 0, side: T.DoubleSide });
  }
  const { paint, metres, ...rest } = SURFACES[name] || SURFACES.plaster;
  const m = new T.MeshStandardMaterial(rest);
  if (paint) m.map = texture(paint);
  return made[name] = m;
}

// ---------- model ----------

// Triangles in mm with Z up become a mesh in metres with Y up, around the middle of the building.
function toMesh(part, [cx, cy], turned) {
  const n = part.positions.length, src = part.positions, pos = new Float32Array(n), nor = new Float32Array(n), uv = new Float32Array(n / 3 * 2);
  const size = SURFACES[part.material]?.metres || 1;
  for (let i = 0; i < n; i += 3) {
    pos[i] = (src[i] - cx) / 1000; pos[i + 1] = src[i + 2] / 1000; pos[i + 2] = -(src[i + 1] - cy) / 1000;
  }
  for (let i = 0; i < n; i += 9) {
    const e = [0, 1, 2].map(k => pos[i + 3 + k] - pos[i + k]), f = [0, 1, 2].map(k => pos[i + 6 + k] - pos[i + k]);
    const v = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]], len = Math.hypot(...v) || 1;
    for (let k = 0; k < 9; k++) nor[i + k] = v[k % 3] / len;
    const level = Math.abs(v[1]) > 0.7 * len, tx = v[2] / len, tz = -v[0] / len;
    for (let k = 0; k < 3; k++) {
      const [x, y, z] = [pos[i + 3 * k], pos[i + 3 * k + 1], pos[i + 3 * k + 2]];
      const [a, b] = level ? (turned ? [z, x] : [x, z]) : [x * tx + z * tz, y];
      uv[(i / 3 + k) * 2] = a / size; uv[(i / 3 + k) * 2 + 1] = b / size;
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.BufferAttribute(pos, 3));
  g.setAttribute("normal", new T.BufferAttribute(nor, 3));
  g.setAttribute("uv", new T.BufferAttribute(uv, 2));
  const mesh = new T.Mesh(g, material(part.material));
  mesh.castShadow = part.material !== "glass";
  mesh.receiveShadow = true;
  if (part.material === "glass") mesh.visibleToShadowRays = false;  // sunlight goes through
  return mesh;
}

// ---------- sky ----------

function sunDirection(azimuth, height) {
  const a = azimuth * Math.PI / 180, h = height * Math.PI / 180;
  return new T.Vector3(Math.cos(h) * Math.sin(a), Math.sin(h), -Math.cos(h) * Math.cos(a));
}

// Sunlight is yellower the lower the sun stands.
function sunColor(height) {
  const low = Math.max(0, 1 - height / 45);
  return [1, 0.96 - 0.20 * low, 0.90 - 0.42 * low];
}

function sky(azimuth, height, withSun) {
  const data = new Uint16Array(SKY_W * SKY_H * 4), half = T.DataUtils.toHalfFloat, sun = sunDirection(azimuth, height), tint = sunColor(height);
  const rad = SUN_RADIUS * Math.PI / 180, edge = Math.PI / SKY_H / 2;  // half a pixel, to smooth the rim
  const bright = SUN_TO_SKY * 0.75 * Math.PI / (Math.PI * rad * rad);
  for (let j = 0; j < SKY_H; j++) {
    const up = ((j + 0.5) / SKY_H - 0.5) * Math.PI, y = Math.sin(up), r = Math.cos(up);
    for (let i = 0; i < SKY_W; i++) {
      const lon = ((i + 0.5) / SKY_W - 0.5) * 2 * Math.PI, x = Math.cos(lon) * r, z = Math.sin(lon) * r;
      const near = x * sun.x + y * sun.y + z * sun.z, glow = Math.pow(Math.max(0, near), 24) * 0.55 + Math.pow(Math.max(0, near), 3) * 0.18;
      const t = Math.pow(Math.max(0, y), 0.45);
      let c = y < 0 ? [0.50, 0.49, 0.47] : [0.98 - 0.62 * t + glow, 1.00 - 0.44 * t + glow * 0.95, 1.04 - 0.14 * t + glow * 0.85];
      if (withSun && near > 0.99) {
        const angle = Math.acos(Math.min(1, near)), cover = Math.min(1, Math.max(0, (rad - angle) / (2 * edge) + 0.5));
        c = c.map((v, k) => v + bright * tint[k] * cover);
      }
      const o = (j * SKY_W + i) * 4;
      for (let k = 0; k < 3; k++) data[o + k] = half(Math.min(65000, c[k]));
      data[o + 3] = half(1);
    }
  }
  const t = new T.DataTexture(data, SKY_W, SKY_H, T.RGBAFormat, T.HalfFloatType, T.EquirectangularReflectionMapping, T.RepeatWrapping, undefined, T.LinearFilter, T.LinearFilter);
  t.needsUpdate = true;
  return t;
}

// ---------- the view ----------

export class View3D {
  /** onStatus(text, done): what the view is busy with. */
  constructor(box, onStatus) {
    this.box = box;
    this.onStatus = onStatus;
    this.sun = { azimuth: 215, height: 42 };
    this.meshes = [];
    this.alive = true;
  }

  async start() {
    this.renderer = new T.WebGPURenderer({ antialias: true });
    this.renderer.toneMapping = T.NeutralToneMapping;
    this.renderer.toneMappingExposure = 0.4;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    await this.renderer.init();
    this.traced = !!this.renderer.backend.isWebGPUBackend;
    this.box.prepend(this.renderer.domElement);

    this.scene = new T.Scene();
    this.scene.backgroundIntensity = 2.2;  // the sky itself, as a camera set for the sunlit house would hardly show it
    this.camera = new T.PerspectiveCamera(32, 1, 0.1, 500);
    this.lamp = new T.DirectionalLight(0xffffff, 1);  // stands in for the sun in the simple picture
    this.lamp.castShadow = true;
    this.lamp.shadow.mapSize.set(4096, 4096);
    this.lamp.shadow.normalBias = 0.03;
    this.lamp.shadow.radius = 4;
    this.scene.add(this.lamp, this.lamp.target);
    this.controls = new T.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.maxPolarAngle = Math.PI / 2 - 0.02;  // never below the ground
    this.controls.enableDamping = false;
    this.controls.addEventListener("change", () => this.moved());

    if (this.traced) {
      const p = this.tracer = new T.WebGPUPathTracer(this.renderer);
      p.maxBounces = 8;
      p.maxSamples = FIRST;
      p.targetFrameTime = 30;
      p.transmissiveBackground = 0;
      const denoiser = new T.OIDNDenoiser({ initUNetFromURL: T.initUNetFromURL, auxWeightsUrl: new URL("./vendor/rt_hdr_alb_nrm.tza", import.meta.url).href });
      denoiser.addEventListener("error", (e) => console.warn("Denoising failed; the picture keeps its last grain.", e.error));
      p.setDenoiser(denoiser);
      p.addEventListener("progress", (e) => this.progress(e));
      p.addEventListener("complete", () => { this.settled = true; });
    } else {
      this.onStatus("Simple picture. This browser gives no access to WebGPU, which the realistic one needs.", true);
    }
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.box);
    this.resize();
    this.light();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  progress(e) {
    if (e.stage === "rendering") {
      const n = e.samples?.avg ?? 0;
      if (n >= this.tracer.maxSamples) return;
      if (this.still) this.onStatus(`Refining, ${Math.floor(100 * n / FINAL)} %`, false);
      else this.onStatus(`Rendering, ${Math.floor(100 * n / FIRST)} %`, false);
    } else if (!this.still) this.onStatus({ building: "Preparing the model…", compiling: "Preparing the graphics card…", denoising: "Removing the grain…" }[e.stage] || "", false);
  }

  /** Something changed, so the picture starts over. */
  restart() {
    this.dirty = true;
    this.settled = false;
    this.still = null;
    if (this.tracer) { this.tracer.maxSamples = FIRST; this.tracer.renderToCanvas = true; }
  }

  moved() {
    this.restart();
    if (this.ready) this.tracer.updateCamera();
  }

  resize() {
    const w = this.box.clientWidth, h = this.box.clientHeight;
    if (!w || !h) return;
    this.renderer.setPixelRatio(this.traced ? Math.min(window.devicePixelRatio, Math.sqrt(MAX_PIXELS / (w * h))) : window.devicePixelRatio);
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.moved();
  }

  /** Put another model in the view. The camera stays, unless keep is false. */
  async setModel(model, keep) {
    const [x0, y0, x1, y1] = model.bounds, mid = [(x0 + x1) / 2, (y0 + y1) / 2];
    for (const m of this.meshes) { this.scene.remove(m); m.geometry.dispose(); }
    this.meshes = model.parts.map(p => toMesh(p, mid, y1 - y0 > x1 - x0));
    this.radius = Math.max(2, Math.hypot(x1 - x0, y1 - y0) / 2000);
    const disc = new T.Mesh(new T.CircleGeometry(this.radius * 40, 96), material("ground"));
    disc.rotation.x = -Math.PI / 2;
    disc.position.y = (model.ground ?? 0) / 1000;
    const uv = disc.geometry.attributes.uv, k = this.radius * 80 / SURFACES.ground.metres;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * k, uv.getY(i) * k);
    disc.receiveShadow = true;
    this.meshes.push(disc);
    this.scene.add(...this.meshes);
    this.size = [(x1 - x0) / 1000, (y1 - y0) / 1000, model.heights.wall / 1000];
    if (!keep) this.look("corner");
    this.placeLamp();
    this.restart();
    if (this.tracer) {
      this.ready = false;
      await this.tracer.setScene(this.scene, this.camera);
      this.ready = true;
    }
  }

  /** "corner": from above at an angle. "top": straight down, like the drawing. */
  look(from) {
    const [w, d, h] = this.size, dir = from === "top" ? new T.Vector3(0, 1, 0.001) : new T.Vector3(0.52, 1.05, 0.9);
    dir.normalize();
    this.controls.target.set(0, from === "top" ? 0 : h * 0.2, 0);
    // Move back until all eight corners of the house are in the picture.
    const half = Math.tan(this.camera.fov * Math.PI / 360) * 0.9, wide = half * this.camera.aspect;
    const right = new T.Vector3(0, 1, 0).cross(dir).normalize(), up = dir.clone().cross(right);
    let far = 1;
    for (const x of [-w / 2, w / 2]) for (const z of [-d / 2, d / 2]) for (const y of [0, h]) {
      const p = new T.Vector3(x, y, z).sub(this.controls.target);
      far = Math.max(far, p.dot(dir) + Math.max(Math.abs(p.dot(right)) / wide, Math.abs(p.dot(up)) / half));
    }
    this.camera.position.copy(this.controls.target).addScaledVector(dir, far);
    this.controls.maxDistance = far * 4;
    this.controls.update();
    this.moved();
  }

  setSun(azimuth, height) {
    this.sun = { azimuth, height };
    this.light();
  }

  light() {
    this.plainSky?.dispose(); this.sunnySky?.dispose();
    this.plainSky = sky(this.sun.azimuth, this.sun.height, false);
    this.sunnySky = this.traced ? sky(this.sun.azimuth, this.sun.height, true) : null;
    this.placeLamp();
    this.restart();
    this.useSky(this.traced);
    if (this.ready) this.tracer.updateEnvironment();
  }

  useSky(sunny) {  // the sun is either in the sky or the lamp, never both
    this.scene.environment = this.scene.background = sunny ? this.sunnySky : this.plainSky;
    this.lamp.visible = !sunny;
  }

  placeLamp() {
    const r = this.radius || 10, dir = sunDirection(this.sun.azimuth, this.sun.height), c = this.lamp.shadow.camera;
    this.lamp.position.copy(dir).multiplyScalar(r * 3);
    this.lamp.color.setRGB(...sunColor(this.sun.height));
    this.lamp.intensity = SUN_TO_SKY * 0.75 * Math.PI;
    c.left = c.bottom = -r * 1.4; c.right = c.top = r * 1.4; c.near = 0.1; c.far = r * 7;
    c.updateProjectionMatrix();
  }

  frame() {
    if (!this.alive || !this.meshes.length) return;
    if (this.ready) this.tracer.renderSample();  // while it compiles this draws nothing, but it must be called to get on
    if ((!this.ready || this.tracer.compiling) && this.dirty) {  // until the graphics card is ready, or for good without WebGPU
      this.dirty = false;
      if (this.tracer) this.useSky(false);
      this.renderer.render(this.scene, this.camera);
      if (this.tracer) this.useSky(true);
    }
    if (this.settled) {
      this.settled = false;
      this.tracer.renderToCanvas = true;
      this.tracer.renderSample();  // puts the cleaned picture on the canvas
      this.still = this.grab();
      if (this.tracer.maxSamples < FINAL) {
        this.tracer.renderToCanvas = false;  // the picture stays while more samples come in
        this.tracer.maxSamples = FINAL;
      } else this.onStatus("Finished", true);
    }
  }

  /** The canvas as a PNG. It can only be read in the same moment as it was drawn. */
  grab() {
    return new Promise((done, fail) => this.renderer.domElement.toBlob(b => b ? done(b) : fail(new Error("The browser could not save the picture.")), "image/png"));
  }

  /** The best picture so far. */
  picture() {
    if (this.still) return this.still;
    this.dirty = true;
    this.frame();
    return this.grab();
  }

  stop() {
    this.alive = false;
    this.renderer?.setAnimationLoop(null);
    this.observer?.disconnect();
    this.controls?.dispose();
    this.tracer?.dispose();
    for (const m of this.meshes) m.geometry.dispose();
    this.plainSky?.dispose(); this.sunnySky?.dispose();
    this.renderer?.domElement.remove();
    this.renderer?.dispose();
  }
}

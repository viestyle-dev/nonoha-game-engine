// nge-viewpoint.js — the one place a page's camera is moved from: where the camera stands and where it looks, from a
// pointer, the wheel and keys. Used by the scene editor's view (editor/view-panel.js) and the host page (host/index.html).
//
// Two parts, as in the editor's panels:
// - Without the DOM (the tests use these): `Orbit` (the state: a point looked at, the distance to it and two angles;
//   a pointer's down/move/up, the wheel, walking `step(axes, dt)`, place(camera)), `KEYMAP` and `keyAxes` (which keys
//   are held -> how far to walk and turn).
// - With the DOM: `bindViewpoint(el, orbit, …)` turns a canvas's pointer and wheel events, and (when asked) the keys of a
//   page, into the calls above and says when the camera moved.
//
// The camera's values are the page's (not the engine's, not an API's). An input of the engine could later be fed from
// `keyAxes` and the pointer instead (the exit is the axes and the drags, not a camera).

/** The camera about a point: `target` [x, y, z], distance `r`, `theta` about the up axis and `phi` from it (radians).
 * down/move/up are a pointer's (page pixels): beyond `slop` px it is a drag, and up() says whether it was a press (true)
 * or a drag (false). A drag turns the camera about the point it looks at (`drag: 'orbit'`, the default) or about where
 * it stands (`drag: 'look'`: it looks around; the world follows the pointer). wheel(deltaY) brings it near (< 0) or
 * away. step(axes, dt) walks (keyAxes). place(camera) puts a camera with position.set and lookAt (a stand-in in tests). */
export class Orbit {
  constructor({ slop = 4, speed = 0.008, zoom = 0.0015, drag = 'orbit', walk = 1.5, climb = 1.0, turn = 1.5, run = 3 } = {}) {
    Object.assign(this, { slop, speed, zoom, drag, walk, climb, turn, run, target: [0, 0, 0], r: 5, theta: Math.PI / 4, phi: Math.PI / 3.2, _down: null, dragging: false, turns: 0 });
  }

  /** Look at `center` from far enough to see a ball of `radius`, from above and in front. */
  fit(center, radius, fovDeg = 45) {
    this.target = [...center];
    this.r = Math.max(radius, 0.5) / Math.sin((fovDeg * Math.PI) / 360) * 1.3;
    this.theta = Math.PI / 4;
    this.phi = Math.PI / 3.2;
  }

  /** Stand at `eye` and look at `target` (both [x, y, z]; not the same point). */
  lookFrom(eye, target) {
    const d = eye.map((v, i) => v - target[i]);
    this.target = [...target];
    this.r = Math.max(1e-6, Math.hypot(...d));
    this.phi = Math.acos(Math.min(1, Math.max(-1, d[1] / this.r)));
    this.theta = Math.atan2(d[0], d[2]);
  }

  down(x, y) { this._down = [x, y]; this._last = [x, y]; this.dragging = false; }

  move(x, y) {
    if (!this._down) return false;
    if (!this.dragging && Math.hypot(x - this._down[0], y - this._down[1]) <= this.slop) return false;
    this.dragging = true;
    const dx = (x - this._last[0]) * this.speed, dy = (y - this._last[1]) * this.speed;
    if (this.drag === 'look') this._turnAboutEye(dx, dy);
    else this._setAngles(this.theta - dx, this.phi - dy);
    this._last = [x, y];
    this.turns++;
    return true;
  }

  up(x, y) {
    if (!this._down) return false;
    const press = !this.dragging && Math.hypot(x - this._down[0], y - this._down[1]) <= this.slop;
    this._down = null;
    this.dragging = false;
    return press;
  }

  wheel(deltaY) { this.r = Math.min(1e4, Math.max(0.05, this.r * Math.exp(deltaY * this.zoom))); }

  /** Walk for `dt` seconds by `axes` (keyAxes: forward, right, up in -1..1; turn, pitch in -1..1; fast). Forward and right
   * are along the ground, as the camera faces; up is the up axis; turn and pitch look about where the camera stands.
   * Returns whether the camera moved. */
  step(axes, dt) {
    const { forward = 0, right = 0, up = 0, turn = 0, pitch = 0, fast = false } = axes ?? {};
    if (!(dt > 0) || !(forward || right || up || turn || pitch)) return false;
    const k = fast ? this.run : 1;
    if (turn || pitch) this._turnAboutEye(turn * this.turn * dt, pitch * this.turn * dt);
    const s = Math.sin(this.theta), c = Math.cos(this.theta), w = this.walk * k * dt;
    // forward along the ground is (-sin θ, 0, -cos θ): from the camera toward the point it looks at; right is (cos θ, 0, -sin θ)
    this.target = [
      this.target[0] + w * (-forward * s + right * c),
      this.target[1] + up * this.climb * k * dt,
      this.target[2] + w * (-forward * c - right * s),
    ];
    return true;
  }

  /** The camera's place: [x, y, z]. */
  position() {
    const [cx, cy, cz] = this.target, s = Math.sin(this.phi);
    return [cx + this.r * s * Math.sin(this.theta), cy + this.r * Math.cos(this.phi), cz + this.r * s * Math.cos(this.theta)];
  }

  place(camera) {
    camera.position.set(...this.position());
    camera.lookAt(...this.target);
  }

  _setAngles(theta, phi) {
    this.theta = theta;
    this.phi = Math.min(Math.PI - 0.05, Math.max(0.05, phi));
  }

  // look about where the camera stands: a + turns the view to the left / up (the world moves right / down)
  _turnAboutEye(dTheta, dPhi) {
    const eye = this.position();
    this._setAngles(this.theta + dTheta, this.phi + dPhi);
    const p = this.position(); // the same distance, the new angles: move the point looked at so the eye stays
    this.target = this.target.map((v, i) => v + eye[i] - p[i]);
  }
}

/** The keys a page walks with (KeyboardEvent.code: where the key is, not its letter, so other layouts walk the same).
 * Each entry: [axis, sign]; `fast` is held to run. */
export const KEYMAP = Object.freeze({
  KeyW: ['forward', 1], ArrowUp: ['forward', 1],
  KeyS: ['forward', -1], ArrowDown: ['forward', -1],
  KeyD: ['right', 1], KeyA: ['right', -1],
  KeyE: ['up', 1], KeyQ: ['up', -1],
  ArrowLeft: ['turn', 1], ArrowRight: ['turn', -1],
  PageUp: ['pitch', 1], PageDown: ['pitch', -1],
  ShiftLeft: ['fast', 1], ShiftRight: ['fast', 1],
});

/** The axes for the held keys (a Set of codes): { forward, right, up, turn, pitch } each -1, 0 or 1 (two opposite keys
 * cancel), and fast. */
export function keyAxes(held, keymap = KEYMAP) {
  const out = { forward: 0, right: 0, up: 0, turn: 0, pitch: 0, fast: false };
  for (const code of held ?? []) {
    const m = keymap[code];
    if (!m) continue;
    if (m[0] === 'fast') out.fast = true;
    else out[m[0]] += m[1];
  }
  for (const k of ['forward', 'right', 'up', 'turn', 'pitch']) out[k] = Math.max(-1, Math.min(1, out[k]));
  return out;
}

/** Bind `el`'s pointer and wheel to `orbit`. changed(): the camera moved (place it). press(event): a pointer went down and
 * up within the slop (not a drag). keys: an element or window whose keys walk (KEYMAP; none by default). reset(): a key
 * `resetKey` (KeyR) was pressed. Returns { held, tick(dt), dispose() }: tick walks for dt seconds by the held keys and
 * calls changed when the camera moved (call it each frame). Keys with Ctrl, Cmd or Alt, and keys typed into a field,
 * are not taken; the held keys are let go when the page loses focus. */
export function bindViewpoint(el, orbit, { changed = () => {}, press = null, keys = null, keymap = KEYMAP, reset = null, resetKey = 'KeyR' } = {}) {
  const held = new Set();
  const on = [];
  const listen = (target, type, fn, opts) => { target.addEventListener(type, fn, opts); on.push([target, type, fn, opts]); };
  el.style.touchAction = 'none';
  listen(el, 'pointerdown', (e) => { orbit.down(e.clientX, e.clientY); try { el.setPointerCapture(e.pointerId); } catch { /* a pointer the page made */ } });
  listen(el, 'pointermove', (e) => { if (orbit.move(e.clientX, e.clientY)) changed(); });
  listen(el, 'pointerup', (e) => { if (orbit.up(e.clientX, e.clientY) && press) press(e); });
  listen(el, 'wheel', (e) => { e.preventDefault(); orbit.wheel(e.deltaY); changed(); }, { passive: false });
  if (keys) {
    const typing = (e) => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName ?? '') || e.target?.isContentEditable;
    listen(keys, 'keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || typing(e)) return;
      if (e.code === resetKey && reset) { reset(); changed(); e.preventDefault(); return; }
      if (!keymap[e.code]) return;
      held.add(e.code);
      e.preventDefault();
    });
    listen(keys, 'keyup', (e) => { held.delete(e.code); });
    listen(keys, 'blur', () => held.clear());
  }
  return {
    held,
    tick(dt) { if (orbit.step(keyAxes(held, keymap), dt)) changed(); },
    dispose() { for (const [t, type, fn, opts] of on) t.removeEventListener(type, fn, opts); held.clear(); },
  };
}

// Where a page's camera starts, from the page's query: ?eye=x,y,z and ?target=x,y,z (metres, the World's axes). A value
// that is missing or is not three finite numbers is the fallback's. The page keeps the result for its reset.
export function startFrom(query, fallback) {
  const read = (name) => {
    const v = query.get(name)?.split(',').map(Number);
    return v && v.length === 3 && v.every(Number.isFinite) ? v : null;
  };
  return { eye: read('eye') ?? [...fallback.eye], target: read('target') ?? [...fallback.target] };
}

// nge-three.js — draw the local copy of a world with three.js.
//
// One drawn thing (an Activity) per entity ID: made when the ID comes, thrown away when it goes, made again when the
// same index comes with another version. Makers are registered per kind name (the catalog's "kinds" gives the name of
// each kind number). The appearing and disappearing are made here from t0 and duration on the PC clock: no command
// comes. A moved entity slides to its new place over `smoothS` seconds (the scene comes at 2 Hz at most).
//
// THREE is passed in (no import here), so the page decides which file it is.

const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const smooth = (x) => { const t = clamp01(x); return t * t * (3 - 2 * t); };

/**
 * How visible a timed thing is at `age` seconds of `duration` (0: no end): it grows in over `inS`, and shrinks out
 * over the last `outS`. Before t0 and after the end it is 0.
 */
export function envelope(age, duration, inS = 0.35, outS = 0.6) {
  if (age < 0) return 0;
  const grow = smooth(age / inS);
  if (!(duration > 0)) return grow;
  if (age >= duration) return 0;
  return Math.min(grow, smooth((duration - age) / outS));
}

/** A number (a kind, a clip) spread over [0, 1): the default box's hue, and the default sound's pitch (nge-audio.js). */
export const hueOf = (n) => ((n * 0.37) % 1 + 1) % 1;

/** The default maker: a small box, coloured by kind number. */
export function boxMaker({ THREE, row }) {
  const color = new THREE.Color().setHSL(hueOf(row.kind), 0.7, 0.55);
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color, transparent: true }));
  return {
    object: mesh,
    update({ visible }) { mesh.material.opacity = 0.25 + 0.75 * visible; },
    dispose() { mesh.geometry.dispose(); mesh.material.dispose(); },
  };
}

export class SceneView {
  /**
   * root: the THREE.Object3D whose space is the world.
   * smoothS: seconds to slide to a new place.
   */
  constructor(THREE, { root, smoothS = 0.5 } = {}) {
    this.THREE = THREE;
    this.root = root ?? new THREE.Group();
    this.smoothS = smoothS;
    this.makers = new Map();
    this.fallback = boxMaker;
    this.activities = new Map(); // index -> activity
    this.catalog = null;
    this.counts = { made: 0, thrown: 0 };
    this._q = new THREE.Quaternion();
  }

  /** Register the maker for a kind name: ({ THREE, row, catalog }) -> { object, update?(ctx), dispose?() }. */
  registerKind(name, maker) { this.makers.set(name, maker); return this; }

  setCatalog(catalog) { this.catalog = catalog; }

  kindName(kind) { return this.catalog?.kinds?.[kind] ?? null; }

  /** Apply a diff from SceneState.applyScene. localTime: seconds here, for the sliding. */
  apply(diff, localTime) {
    for (const row of diff.removed) this._throw(row);
    for (const row of diff.created) this._make(row, localTime);
    for (const row of diff.updated) this._retarget(row, localTime);
  }

  _make(row, localTime) {
    const maker = this.makers.get(this.kindName(row.kind)) ?? this.fallback;
    const made = maker({ THREE: this.THREE, row, catalog: this.catalog });
    const a = {
      id: row.id, row, made, object: made.object,
      from: { pos: row.pos.slice(), rot: row.rot.slice(), scale: row.scale.slice() },
      to: { pos: row.pos.slice(), rot: row.rot.slice(), scale: row.scale.slice() },
      since: localTime,
    };
    a.object.name = `nge:${row.id}`;
    a.object.userData.ngeId = row.id;
    this.root.add(a.object);
    this.activities.set(row.index, a);
    this.counts.made++;
    this._place(a, 1);
  }

  _throw(row) {
    const a = this.activities.get(row.index);
    if (!a || a.id !== row.id) return;
    this.root.remove(a.object);
    a.made.dispose?.();
    this.activities.delete(row.index);
    this.counts.thrown++;
  }

  _retarget(row, localTime) {
    const a = this.activities.get(row.index);
    if (!a) return this._make(row, localTime);
    const moved = !same(a.to.pos, row.pos) || !same(a.to.rot, row.rot) || !same(a.to.scale, row.scale);
    if (moved) {
      // slide from where it is drawn now
      const o = a.object;
      a.from = { pos: o.position.toArray(), rot: o.quaternion.toArray(), scale: a.lastScale ?? a.to.scale.slice() };
      a.to = { pos: row.pos.slice(), rot: row.rot.slice(), scale: row.scale.slice() };
      a.since = localTime;
    }
    a.row = row;
  }

  _place(a, k) {
    const { from, to } = a;
    const o = a.object;
    o.position.set(lerp(from.pos[0], to.pos[0], k), lerp(from.pos[1], to.pos[1], k), lerp(from.pos[2], to.pos[2], k));
    o.quaternion.fromArray(from.rot).slerp(this._q.fromArray(to.rot), k);
    a.lastScale = [lerp(from.scale[0], to.scale[0], k), lerp(from.scale[1], to.scale[1], k), lerp(from.scale[2], to.scale[2], k)];
  }

  /** Every frame. pcNow: the PC time now (null before the first signals). localTime: seconds here. */
  frame(pcNow, localTime) {
    for (const a of this.activities.values()) {
      const k = this.smoothS > 0 ? smooth((localTime - a.since) / this.smoothS) : 1;
      this._place(a, k);
      const age = pcNow === null ? 0 : pcNow - a.row.t0;
      const visible = pcNow === null ? 1 : envelope(age, a.row.duration);
      const s = a.lastScale;
      a.object.scale.set(s[0] * visible || 1e-6, s[1] * visible || 1e-6, s[2] * visible || 1e-6);
      a.object.visible = visible > 0;
      a.made.update?.({ age, visible, row: a.row, pcNow, localTime });
    }
  }

  clear() {
    for (const a of [...this.activities.values()]) this._throw(a.row);
  }
}

function lerp(a, b, k) { return a + (b - a) * k; }
function same(a, b) { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; }

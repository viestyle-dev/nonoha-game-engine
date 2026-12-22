// nge-fake-source.js — a source with no engine: it makes scene, signals and catalog in the form of docs/delivery.md,
// writes them as the engine's bytes, and reads them back with the given parser (NonohaClient.parsePortValuesBytes),
// so what the page receives went through the same reader as from the engine.
//
// Timing as documented: signals at 5 Hz; a scene when it changed (only what changed), 0.5 s apart at least; the whole
// scene (a keyframe) every 10 s; catalog at the start. Scenarios for testing what the receiver throws away:
//   staleEvery: k  — every k-th scene is followed by an old one (lower rev), as REST and WS can cross.
//   dropEvery: k   — every k-th scene that is a change is not delivered (the receiver mends at the next keyframe).
//   reuseIndex: true — a thing that ends comes back with the same index and the next version.
//   emptyEvery: k  — every k-th cycle has no thing at all (N = 0).

export const DT = { i16: 3, u16: 4, u32: 6, f32: 9, f64: 10, str: 13 };
const BYTES = { 3: 2, 4: 2, 6: 4, 9: 4, 10: 8 };

/** The engine's bytes of one port's values: count, then per value: type, ndim, shape (u16 each), size (u32), data (big endian). */
export function encodePortValues(values) {
  const enc = new TextEncoder();
  const parts = values.map((v) => {
    const inner = v.shape.slice(1);
    let data;
    if (v.dataType === DT.str) {
      data = enc.encode(v.array.map((s) => `${s}\0`).join(''));
    } else {
      const size = BYTES[v.dataType];
      data = new Uint8Array(v.array.length * size);
      const dv = new DataView(data.buffer);
      v.array.forEach((x, i) => {
        if (v.dataType === DT.i16) dv.setInt16(i * size, x);
        else if (v.dataType === DT.u16) dv.setUint16(i * size, x);
        else if (v.dataType === DT.u32) dv.setUint32(i * size, x);
        else if (v.dataType === DT.f32) dv.setFloat32(i * size, x);
        else dv.setFloat64(i * size, x);
      });
    }
    return { v, inner, data };
  });
  const total = 1 + parts.reduce((s, p) => s + 2 + 2 * p.inner.length + 4 + p.data.length, 0);
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  let o = 0;
  dv.setUint8(o++, values.length);
  for (const p of parts) {
    dv.setUint8(o++, p.v.dataType);
    dv.setUint8(o++, p.inner.length);
    for (const d of p.inner) { dv.setUint16(o, d); o += 2; }
    dv.setUint32(o, p.data.length); o += 4;
    out.set(p.data, o); o += p.data.length;
  }
  return out;
}

const steps = (x, step) => Math.max(-32767, Math.min(32767, Math.round(x / step)));

/** The transform of a row as the 10 i16 steps that are sent. */
export const trsSteps = (r) => [...r.pos.map((x) => steps(x, 0.001)), ...r.rot.map((x) => steps(x, 1 / 32767)), ...r.scale.map((x) => steps(x, 0.001))];

/**
 * scene values (before writing) from rows { id, kind, flags, t0, duration, pos, rot, scale, params }.
 * base 0: the rows are the whole scene (a keyframe). Otherwise: what is new or differs since rev `base`, and `removed` IDs.
 */
export function sceneValues(rev, rows, { base = 0, removed = [], epoch = 1, format = 2 } = {}) {
  const n = rows.length;
  return [
    { dataType: DT.u32, shape: [1, 4], array: [format, epoch, rev, base] },
    { dataType: DT.u32, shape: [removed.length], array: removed.map((id) => id >>> 0) },
    { dataType: DT.u32, shape: [n], array: rows.map((r) => r.id >>> 0) },
    { dataType: DT.u16, shape: [n, 2], array: rows.flatMap((r) => [r.kind, r.flags ?? 0]) },
    { dataType: DT.f32, shape: [n, 2], array: rows.flatMap((r) => [r.t0, r.duration]) },
    { dataType: DT.i16, shape: [n, 10], array: rows.flatMap(trsSteps) },
    { dataType: DT.f32, shape: [n, 4], array: rows.flatMap((r) => r.params ?? [0, 0, 0, 0]) },
  ];
}

export function signalsValues(rev, tick, time, globals = [0, 0, 0, 0]) {
  return [
    { dataType: DT.u32, shape: [1, 2], array: [rev, tick] },
    { dataType: DT.f64, shape: [1], array: [time] },
    { dataType: DT.f32, shape: [globals.length], array: globals },
  ];
}

export function catalogValues(doc) {
  return [{ dataType: DT.str, shape: [1], array: [JSON.stringify(doc)] }];
}

/**
 * The engine's own made-up catalog: the documented form with neutral kinds (the kinds' names are the
 * workspace's). A page or test gives its own `catalog` to fakeSource and FakeWorld; the fields it gives
 * are laid over this one (fakeCatalog).
 */
export const FAKE_CATALOG = Object.freeze({
  format: 2,
  kinds: ['none', 'a', 'b'],
  prefabs: [],
  scene: ['u32[4]', 'u32', 'u32', 'u16[2]', 'f32[2]', 'i16[10]', 'f32[4]'],
  steps: { pos: 0.001, rot: 1 / 32767, scale: 0.001 },
  limits: { max_public_entities: 64, scene_max_hz: 2, keyframe_s: 10, signals_hz: 5, globals_n: 4 },
});

/** The catalog sent: the given fields laid over FAKE_CATALOG (a field not given is the documented form's). */
export function fakeCatalog(catalog = {}) {
  return { ...FAKE_CATALOG, ...catalog };
}

/**
 * A little world on the catalog's first two kinds after 'none' (the second is the first again when there is one only):
 * every `spawnEvery` s a thing of the first kind appears on a ring (lives `life` s) with one of the second above it;
 * one of the second without end goes round the ring (its place changes every scene, so the receiver slides it).
 */
export class FakeWorld {
  constructor({ catalog = FAKE_CATALOG, spawnEvery = 1.5, life = 6, ring = 0.25, reuseIndex = true, emptyEvery = 0 } = {}) {
    Object.assign(this, { spawnEvery, life, ring, reuseIndex, emptyEvery });
    const kinds = fakeCatalog(catalog).kinds;
    if (!(kinds?.length >= 2)) throw new Error('FakeWorld: the catalog needs a kind besides index 0');
    this.kinds = [1, kinds.length > 2 ? 2 : 1]; // the indices of the ring's things and of the ones above
    this.versions = new Map();
    this.free = [];
    this.next = 1;
    this.alive = []; // { id, kind, t0, duration, pos, ... }
    this.lastSpawn = -Infinity;
    this.count = 0;
    this.walker = this._take();
  }

  _take() {
    const index = this.reuseIndex && this.free.length ? this.free.shift() : this.next++;
    const version = this.versions.get(index) ?? 0;
    return (version << 20) | index;
  }

  _give(id) {
    const index = id & 0xfffff;
    this.versions.set(index, ((id >>> 20) + 1) & 0xfff);
    this.free.push(index);
  }

  /** The rows at PC time `t`. */
  rows(t) {
    for (const e of this.alive.filter((e) => e.duration > 0 && t >= e.t0 + e.duration)) {
      this._give(e.id);
    }
    this.alive = this.alive.filter((e) => !(e.duration > 0 && t >= e.t0 + e.duration));
    if (t - this.lastSpawn >= this.spawnEvery) {
      this.lastSpawn = t;
      const a = (this.count++ * 2.4) % (2 * Math.PI);
      const pos = [Math.cos(a) * this.ring, 0, Math.sin(a) * this.ring];
      this.alive.push({ id: this._take(), kind: this.kinds[0], flags: 0, t0: t, duration: this.life, pos, rot: [0, 0, 0, 1], scale: [0.06, 0.06, 0.06], params: [a, 0, 0, 0] });
      this.alive.push({ id: this._take(), kind: this.kinds[1], flags: 0, t0: t, duration: this.life, pos: [pos[0], 0.06, pos[2]], rot: [0, 0, 0, 1], scale: [0.02, 0.02, 0.02], params: [1, 0, 0, 0] });
    }
    const cycle = Math.floor(t / (this.spawnEvery * 8));
    if (this.emptyEvery && cycle % this.emptyEvery === this.emptyEvery - 1) return [];
    const w = t * 0.6;
    const walker = { id: this.walker, kind: this.kinds[1], flags: 1, t0: 0, duration: 0, pos: [Math.cos(w) * this.ring * 1.4, 0.1, Math.sin(w) * this.ring * 1.4], rot: [0, Math.sin(w / 2), 0, Math.cos(w / 2)], scale: [0.03, 0.03, 0.03], params: [0, 0, 0, 0] };
    return [...this.alive, walker];
  }
}

/**
 * The source. parse: NonohaClient.parsePortValuesBytes. now: seconds (the fake PC clock starts at 0 when started).
 * Every message is counted in `sent` (bytes per port) like the engine would send. `catalog`: the fields laid over
 * FAKE_CATALOG (fakeCatalog); the default world is made on it.
 */
export function fakeSource(parse, { catalog: given = {}, world = new FakeWorld({ catalog: given }), staleEvery = 0, sceneMaxHz = 2, keyframeS = 10, signalsHz = 5, dropEvery = 0, epoch = 1, tickHz = 30, now = () => performance.now() / 1000, openDelayMs = 0 } = {}) {
  const catalog = fakeCatalog(given);
  let handlers = null, timer = null, startAt = 0, tick = 0, rev = 0;
  let lastScene = -Infinity, lastKeyframe = -Infinity, lastSignals = -Infinity, lastBody = null, sentRows = new Map(), scenes = 0, staleBytes = null;
  const sent = { scene: 0, signals: 0, catalog: 0, messages: 0 };
  const current = new Map(); // what REST would answer

  const send = (port, values) => {
    const bytes = encodePortValues(values);
    current.set(port, bytes);
    sent[port] += bytes.length; sent.messages++;
    const [parsed] = parse(new DataView(bytes.buffer), 0);
    handlers?.output(port, parsed);
  };

  const step = () => {
    const t = now() - startAt;
    tick++;
    const rows = world.rows(t);
    // what is sent of a row (the transform as its steps), so a move below one step is no change
    const rowKey = (r) => JSON.stringify([r.id, r.kind, r.flags, r.t0, r.duration, trsSteps(r), r.params]);
    const body = JSON.stringify(rows.map(rowKey));
    const changed = body !== lastBody;
    const keyframe = t - lastKeyframe >= keyframeS;
    if ((changed || keyframe) && t - lastScene >= 1 / sceneMaxHz) {
      const base = rev;
      if (changed) { rev++; lastBody = body; }
      const now = new Map(rows.map((r) => [r.id, rowKey(r)]));
      const values = keyframe
        ? sceneValues(rev, rows, { epoch })
        : sceneValues(rev, rows.filter((r) => sentRows.get(r.id) !== now.get(r.id)), { base, epoch, removed: [...sentRows.keys()].filter((id) => !now.has(id)) });
      sentRows = now;
      scenes++;
      if (!keyframe && dropEvery && scenes % dropEvery === 0) {
        // a change that does not reach the receiver (as `latest` drops one while the receiver is behind)
        current.set('scene', encodePortValues(values));
        sent.dropped = (sent.dropped ?? 0) + 1;
      } else {
        send('scene', values);
      }
      if (staleEvery && staleBytes && scenes % staleEvery === 0) {
        // an old scene comes after the new one
        handlers?.output('scene', parse(new DataView(staleBytes.buffer), 0)[0]);
        sent.stale = (sent.stale ?? 0) + 1;
      }
      staleBytes = encodePortValues(values);
      lastScene = t;
      if (keyframe) lastKeyframe = t;
    }
    if (t - lastSignals >= 1 / signalsHz - 1e-3) {
      send('signals', signalsValues(rev, tick, t));
      lastSignals = t;
    }
  };

  return {
    sent,
    get rev() { return rev; },
    /** The rows the fake world holds now (what a whole copy must equal). */
    rows: () => world.rows(now() - startAt),
    start(h) {
      handlers = h;
      startAt = now();
      setTimeout(() => {
        handlers?.opened();
        send('catalog', catalogValues(catalog));
        step();
        timer = setInterval(step, 1000 / tickHz);
      }, openDelayMs);
    },
    async fetchCurrent(port) {
      const bytes = current.get(port);
      return bytes ? parse(new DataView(bytes.buffer), 0)[0] : [];
    },
    stop() { clearInterval(timer); handlers?.closed(); handlers = null; },
  };
}

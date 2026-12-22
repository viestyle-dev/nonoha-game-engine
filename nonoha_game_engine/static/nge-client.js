// nge-client.js — receive the public state of a world (scene, signals, catalog) and keep a local copy.
//
// The form of the values is in docs/delivery.md (scene: 7 values, signals: 3, catalog: 1). The table of sounds
// (6 values) only passes through here ('sounds'): it is read with the same readTable in nge-audio.js, by what plays it.
// No DOM and no token here: the source (engineSource, or a fake one) brings the values in.
//
// A source is { start({ output(portName, values), opened(), closed() }), fetchCurrent(portName) -> Promise<values|[]>, stop() }.
// stop() says closed() at once and nothing more comes to those handlers; start() after stop() connects again (the same
// source, new handlers).
// It may also have fetchWhole() (the whole scene now), fetchFile(path) -> Promise<ArrayBuffer> (a file the catalog names)
// and fileStamp(path) -> Promise<string> (which bytes that file has now, without reading them).
// values are [{ dataType, shape, array }] as parsePortValuesBytes gives them (arrays may be reused: copy what you keep).

export const SCENE_FORMAT = 2;
export const INDEX_BITS = 20;
export const INDEX_MASK = (1 << INDEX_BITS) - 1;
// the transform comes as i16 steps: pos and scale 1 mm, rot 1/32767
export const POS_STEP = 0.001;
export const SCALE_STEP = 0.001;
export const ROT_STEP = 1 / 32767;

export const idIndex = (id) => id & INDEX_MASK;
export const idVersion = (id) => id >>> INDEX_BITS;

export const GLOBALS = 16;

const NO_REV = -1;
// how many changes a partial copy keeps, to catch a late whole scene up with (2 a second: 16 s)
const CATCH_UP_LOG = 32;

/** Put one read scene on `entities` (index -> row), answering what was created, removed and updated. */
function putScene(entities, scene, created, removed, updated) {
  for (const id of scene.removed) {
    const old = entities.get(idIndex(id));
    if (old && old.id === id) { removed.push(old); entities.delete(old.index); }
  }
  const seen = new Set();
  for (const row of scene.rows) {
    seen.add(row.index);
    const old = entities.get(row.index);
    // another version, or a thing made again in the same place (t0 and kind are set once when a thing is made)
    if (old && (old.version !== row.version || old.t0 !== row.t0 || old.kind !== row.kind)) {
      removed.push(old);
      created.push(row);
    } else if (old) {
      updated.push(row);
    } else {
      created.push(row);
    }
    entities.set(row.index, row);
  }
  if (scene.keyframe) {
    for (const [index, row] of entities) {
      if (!seen.has(index)) { removed.push(row); entities.delete(index); }
    }
  }
}

/** Learn the PC clock from the times in signals: the smallest (local - pc) in a window is the offset with the least delay. */
export class ClockSync {
  constructor({ window = 50 } = {}) {
    this.window = window;
    this.samples = [];
    this.offset = null;
    this.lastPc = null;
  }

  /** pcTime: seconds on the PC (signals v1). localTime: seconds here (performance.now() / 1000) when it came. */
  sample(pcTime, localTime) {
    if (this.lastPc !== null && pcTime < this.lastPc) this.samples = []; // the PC clock started again
    this.lastPc = pcTime;
    this.samples.push(localTime - pcTime);
    if (this.samples.length > this.window) this.samples.shift();
    this.offset = Math.min(...this.samples);
  }

  get ready() { return this.offset !== null; }

  /** The PC time now, from the local time. */
  pcNow(localTime) { return this.offset === null ? null : localTime - this.offset; }

  reset() { this.samples = []; this.offset = null; this.lastPc = null; }
}

/**
 * Read the head and the batches of one table message (scene, sounds: the PC makes both with one function,
 * snapshot.table_body): the count of values, the form's version, and that every batch after the IDs holds n rows of
 * its width. `before`: how many batches come between the head and the IDs (the scene's removed IDs). The arrays are
 * the reused ones: copy what you keep.
 */
export function readTable(values, what, format, widths, before = 0) {
  const count = 2 + before + widths.length;
  if (!values || values.length !== count) throw new Error(`${what}: ${count} values expected, got ${values ? values.length : 0}`);
  const head = values[0].array;
  const [f, epoch, rev, base] = [head[0], head[1] >>> 0, head[2] >>> 0, head[3] >>> 0];
  if (f !== format) throw new Error(`${what}: format ${f} is not ${format}`);
  const arrays = values.slice(1).map((v) => v.array);
  const ids = arrays[before];
  const n = ids.length;
  const cols = arrays.slice(before + 1);
  if (cols.some((c, i) => c.length !== widths[i] * n)) throw new Error(`${what}: the batches do not hold ${n} rows`);
  return { format: f, epoch, rev, base, n, ids, cols, before: arrays.slice(0, before) };
}

/**
 * Read one scene message (copies everything out of the reused arrays). keyframe: the rows are the whole scene
 * (base 0). Otherwise the rows are what is new or differs since rev `base`, and `removed` the IDs that went.
 */
export function readScene(values) {
  const { format, epoch, rev, base, n, ids, cols: [kf, time, trs, params], before: [gone] } =
    readTable(values, 'scene', SCENE_FORMAT, [2, 2, 10, 4], 1);
  const rows = new Array(n);
  for (let i = 0; i < n; i++) {
    const id = ids[i] >>> 0;
    const o = 10 * i;
    const q = [trs[o + 3], trs[o + 4], trs[o + 5], trs[o + 6]];
    const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1; // a unit rotation again (the steps moved it a little)
    rows[i] = {
      id,
      index: idIndex(id),
      version: idVersion(id),
      kind: kf[2 * i],
      flags: kf[2 * i + 1],
      t0: time[2 * i],
      duration: time[2 * i + 1],
      pos: [trs[o] * POS_STEP, trs[o + 1] * POS_STEP, trs[o + 2] * POS_STEP],
      rot: [q[0] / len, q[1] / len, q[2] / len, q[3] / len],
      scale: [trs[o + 7] * SCALE_STEP, trs[o + 8] * SCALE_STEP, trs[o + 9] * SCALE_STEP],
      params: [params[4 * i], params[4 * i + 1], params[4 * i + 2], params[4 * i + 3]],
    };
  }
  return { format, epoch, rev, base, keyframe: base === 0, n, rows, removed: Array.from(gone, (x) => x >>> 0) };
}

export function readSignals(values) {
  if (!values || values.length !== 3) throw new Error(`signals: 3 values expected, got ${values ? values.length : 0}`);
  const globals = Array.from(values[2].array); // the first few of the 16; the rest read as 0
  while (globals.length < GLOBALS) globals.push(0);
  return { rev: values[0].array[0], tick: values[0].array[1], time: Number(values[1].array[0]), globals };
}

export function readCatalog(values) {
  if (!values || values.length !== 1 || values[0].array.length < 1) throw new Error('catalog: 1 string expected');
  return JSON.parse(values[0].array[0]);
}

/**
 * The local copy. applyScene answers what changed: created, removed (an ID that is gone, or the same index with
 * another version: removed then created), updated (same ID, new values).
 *
 * A keyframe replaces everything. A change is put on top of what is here, whatever its base: its rows are whole
 * rows and its removed IDs are plain, so nothing wrong is drawn. When its base is not the local rev (a change was
 * missed, or this end has just come), the copy may lack things or keep things that went: `partial` is true until
 * the next keyframe. `epoch` names one run of the PC's world: another epoch means nothing of the old copy stays.
 */
export class SceneState {
  constructor() {
    this.epoch = null;
    this.rev = NO_REV;
    this.partial = true;
    this.entities = new Map(); // index -> row
    this._log = []; // the changes applied while partial
    this.catalog = null;
    this.signals = null;
  }

  /** Forget which world this copy is of, so the next scene starts it again (the PC started again). */
  forget() { this.epoch = null; this.rev = NO_REV; this.partial = true; this._log = []; }

  applyScene(values) {
    const scene = readScene(values);
    const sameWorld = this.epoch === scene.epoch;
    // a whole scene older than the copy, while the copy is partial: the changes that came since it are kept, so it
    // can still make the copy whole (an end that has just come reads the whole scene over REST while changes come
    // on the socket; the reply may be a rev or two behind them)
    if (sameWorld && scene.keyframe && this.partial && scene.rev < this.rev) {
      const caught = this._catchUp(scene);
      if (caught) return caught;
    }
    // an older one (REST and the socket can cross), or the same one again; a keyframe of the same rev still
    // completes a partial copy
    if (sameWorld && (scene.rev < this.rev || (scene.rev === this.rev && !(scene.keyframe && this.partial)))) {
      return { applied: false, keyframe: scene.keyframe, rev: scene.rev, base: scene.base, localRev: this.rev, partial: this.partial, created: [], removed: [], updated: [] };
    }
    const created = [], removed = [], updated = [];
    if (!sameWorld) {
      for (const row of this.entities.values()) removed.push(row);
      this.entities.clear();
      this._log = [];
      // the signals held are another world's: a tick is compared within one world only (applySignals). The world made
      // again sends its whole scene before its first signals, whose tick starts again; compared with the old world's,
      // they would make the copy forget the epoch it has just taken, until the next keyframe
      if (this.epoch !== null) this.signals = null;
    }
    const partial = !scene.keyframe && (!sameWorld || this.partial || scene.base !== this.rev);
    putScene(this.entities, scene, created, removed, updated);
    this.epoch = scene.epoch;
    this.rev = scene.rev;
    this.partial = partial;
    // the changes applied while partial (bounded): what a late whole scene is caught up with
    if (partial) { this._log.push(scene); if (this._log.length > CATCH_UP_LOG) this._log.shift(); } else this._log = [];
    return { applied: true, keyframe: scene.keyframe, rev: scene.rev, base: scene.base, localRev: this.rev, partial, created, removed, updated };
  }

  /** The whole scene `whole` (older than the copy) and then the kept changes after it, if they follow one another. */
  _catchUp(whole) {
    const after = this._log.filter((s) => s.rev > whole.rev);
    let rev = whole.rev;
    for (const s of after) { if (s.base !== rev) return null; rev = s.rev; }
    if (rev !== this.rev) return null;
    const entities = new Map();
    putScene(entities, whole, [], [], []);
    for (const s of after) putScene(entities, s, [], [], []);
    const created = [], removed = [], updated = [];
    for (const [index, old] of this.entities) {
      const row = entities.get(index);
      if (!row) removed.push(old);
      else if (old.id !== row.id || old.t0 !== row.t0 || old.kind !== row.kind) { removed.push(old); created.push(row); }
      else if (old !== row) updated.push(row);
    }
    for (const [index, row] of entities) if (!this.entities.has(index)) created.push(row);
    this.entities = entities;
    this.partial = false;
    this._log = [];
    return { applied: true, keyframe: true, caughtUp: after.length, rev: this.rev, base: 0, localRev: this.rev, partial: false, created, removed, updated };
  }

  applySignals(values) {
    const s = readSignals(values);
    // the tick went back with no scene of another epoch since the signals held: the PC's world was made again and
    // its scene has not come yet (it will carry another epoch)
    if (this.signals && s.tick < this.signals.tick) this.forget();
    this.signals = s;
    return s;
  }

  applyCatalog(values) {
    this.catalog = readCatalog(values);
    return this.catalog;
  }
}

/**
 * Wire a source to a SceneState and a ClockSync. Listeners: 'scene' (diff), 'signals', 'catalog', 'status', 'error',
 * and 'sounds' (the values of the table of sounds as they came, for what plays them: nge-audio.js connectSounds).
 * state.partial tells whether the copy is whole (false after a keyframe, true again when a change was missed).
 * restDelayMs: after the socket opens, how long to wait for scene / catalog before asking REST for the current value.
 */
export class NgeClient {
  constructor(source, { now = () => performance.now() / 1000, restDelayMs = 300 } = {}) {
    this.source = source;
    this.now = now;
    this.restDelayMs = restDelayMs;
    this.state = new SceneState();
    this.clock = new ClockSync();
    this.listeners = new Map();
    this.counts = { scene: 0, sceneStale: 0, keyframes: 0, gaps: 0, signals: 0, catalog: 0, sounds: 0, noSounds: 0, rest: 0, whole: 0, wholeMissing: 0, errors: 0 };
    this._gotSinceOpen = new Set();
    this._timer = null;
  }

  on(event, fn) { (this.listeners.get(event) ?? this.listeners.set(event, []).get(event)).push(fn); return this; }

  _emit(event, arg) { for (const fn of this.listeners.get(event) ?? []) fn(arg); }

  /** The PC time now (null until the first signals). */
  pcNow() { return this.clock.pcNow(this.now()); }

  start() {
    this.source.start({
      output: (portName, values) => this.receive(portName, values, 'ws'),
      opened: () => this._opened(),
      closed: () => { clearTimeout(this._timer); this._emit('status', 'closed'); },
    });
  }

  stop() { clearTimeout(this._timer); this.source.stop(); }

  receive(portName, values, via) {
    try {
      if (portName === 'scene') {
        this._gotSinceOpen.add('scene');
        const wasPartial = this.state.partial;
        const diff = this.state.applyScene(values);
        diff.via = via;
        if (diff.applied) {
          this.counts.scene++;
          if (diff.keyframe) this.counts.keyframes++;
          if (diff.partial && !wasPartial) this.counts.gaps++; // a change was missed: whole again at the next keyframe
          this._emit('scene', diff);
        } else {
          this.counts.sceneStale++;
        }
        return diff;
      }
      if (portName === 'signals') {
        const s = this.state.applySignals(values);
        this.clock.sample(s.time, this.now());
        this.counts.signals++;
        this._emit('signals', s);
        return s;
      }
      if (portName === 'catalog') {
        this._gotSinceOpen.add('catalog');
        const c = this.state.applyCatalog(values);
        this.counts.catalog++;
        this._emit('catalog', c);
        return c;
      }
      if (portName === 'sounds') {
        // a state as the scene is, but not kept here: the listener reads it at once (the arrays may be reused)
        this._gotSinceOpen.add('sounds');
        this.counts.sounds++;
        this._emit('sounds', values);
        return values;
      }
    } catch (error) {
      this.counts.errors++;
      this._emit('error', error);
    }
    return null;
  }

  _opened() {
    // a new connection: the clock offset is learnt again. The copy stays: a scene of another epoch (the PC started
    // again) throws it away, and a change whose base is not the local rev marks it partial until the next keyframe
    // (docs/delivery.md). The last signals are forgotten as well: a tick is compared within one
    // world and one connection only; across them the scenes' epoch tells (applyScene drops the signals held when a
    // scene of another epoch is applied, for the world made again within a connection)
    this.clock.reset();
    this.state.signals = null;
    this._gotSinceOpen = new Set();
    this._emit('status', 'open');
    clearTimeout(this._timer);
    this._timer = setTimeout(() => this.fillGaps(), this.restDelayMs);
    if (this.source.fetchWhole) this.fetchWhole();
  }

  /**
   * Ask for the whole scene now (the current value of the public graph's whole-scene twin), so a copy that has just
   * come, or that the PC started again, is whole without waiting for the next keyframe. Applied by the usual rules
   * (a keyframe: rev, epoch, and a late one caught up with the changes kept while partial). A source without it,
   * or an engine without the twin, leaves the copy to the keyframes as before.
   */
  async fetchWhole() {
    try {
      const values = await this.source.fetchWhole();
      if (values && values.length) { this.counts.whole++; this.receive('scene', values, 'whole'); }
    } catch {
      this.counts.wholeMissing++; // no twin (an older workspace): the next keyframe makes the copy whole
    }
  }

  /**
   * Ask REST for what has not come on the socket since it opened (catalog first: the scene's kinds are named there).
   * The table of sounds is asked for only when something listens for it; a public graph that gives no output
   * `sounds` is an end that does not sound, which is no error (counts.noSounds).
   */
  async fillGaps() {
    for (const port of this.listeners.has('sounds') ? ['catalog', 'scene', 'sounds'] : ['catalog', 'scene']) {
      if (this._gotSinceOpen.has(port)) continue;
      try {
        const values = await this.source.fetchCurrent(port);
        if (values && values.length) { this.counts.rest++; this.receive(port, values, 'rest'); }
      } catch (error) {
        if (port === 'sounds') { this.counts.noSounds++; continue; }
        this.counts.errors++;
        this._emit('error', error);
      }
    }
  }
}

/**
 * How long to wait before the next try to connect: the wait grows by twice from `baseMs` up to `maxMs`, and each wait
 * is spread at random over [half, one and a half] of it, so that many ends cut off at the same moment (the server
 * restarted, a relay or a Wi-Fi dropped them all) do not come back all in the same instant. `attempt` counts the tries
 * since the last open (0 for the first).
 */
export function reconnectDelayMs(attempt, { baseMs = 1000, maxMs = 8000, random = Math.random } = {}) {
  const d = Math.min(maxMs, baseMs * 2 ** Math.min(attempt, 16));
  return Math.round(d * (0.5 + random()));
}

/**
 * A source on the engine through the nonoha client (GraphClient). The token is the client's business, never ours.
 * `delivery` is how the engine sends while this end is behind: 'latest' (only the newest value of each output; the
 * scene, signals and catalog are all state) unless a caller asks for 'all' (an end that must not miss a one-off value).
 * An older client (nonoha-client 1.2.0) ignores the third argument and connects as 'all'.
 * `reconnectDelay(attempt)` gives the wait before each new try (reconnectDelayMs by default); the count of tries goes
 * back to 0 once the socket opens. `fullGraph` is the public graph whose output `scene` holds the whole scene (by
 * default `<graph>_full`); null to do without. `graph` (the public graph to connect to) has no default: the page names it.
 * `filesGraph` is the graph whose data folder holds the files the catalog names (sound files): the connected graph
 * unless the page names another one that is not hidden (the graph of a chain that plays the same files on the PC, so
 * that they are kept once). fetchFile(path) reads one through the client's data client (GET …/data/<path>?raw);
 * fileStamp(path) says which bytes are there now without reading them: "<size>:<modified>" from the data route's answer
 * on the file (GET …/data/<path>), so that a file asked for again is read only when it changed.
 */
export function engineSource(NonohaClient, { host = globalThis.location?.host, graph, fullGraph = `${graph}_full`, filesGraph = graph, delivery = 'latest', reconnectDelay = (n) => reconnectDelayMs(n), openTimeoutMs = 5000 } = {}) {
  if (typeof graph !== 'string' || !graph) throw new TypeError('engineSource: `graph` (the public graph\'s name) is needed');
  const client = new NonohaClient.GraphClient(host, graph, { delivery });
  // the twin that holds the whole scene as its current value; only read over REST (never connected)
  const full = fullGraph ? new NonohaClient.GraphClient(host, fullGraph) : null;
  let handlers = null;
  let stopped = false;
  let attempt = 0;
  let openTimer = null;
  let retryTimer = null;
  // live: a socket made by connect() whose close has not come. stale: sockets this source closed itself (stop, or a try
  // that did not open in time) whose close is still to come; that close is old news, not a cut of the socket now
  // (after stop() and start() it would otherwise cut the new one, through retry)
  let live = false;
  let stale = 0;
  const drop = () => {
    if (live) { stale++; live = false; }
    client.close();
    handlers?.closed();
  };
  // one new try at a time, after the wait; a close that comes while a try is already waiting adds nothing
  const retry = () => {
    if (stopped || retryTimer !== null) return;
    retryTimer = setTimeout(() => { retryTimer = null; client.close(); connect(); }, reconnectDelay(attempt++));
  };
  // a try that does not open within openTimeoutMs is given up and the next one waited for, without counting on its
  // close event (a server that is stopping may refuse the upgrade, and a socket may then report the error only)
  const connect = () => {
    if (stopped) return;
    client.connect();
    live = true;
    clearTimeout(openTimer);
    openTimer = setTimeout(() => { if (!stopped && !client.connected) { drop(); retry(); } }, openTimeoutMs);
  };
  client.addOutputCallback((data) => handlers?.output(data.portName, data.values));
  client.addOpenedCallback(() => { attempt = 0; clearTimeout(openTimer); handlers?.opened(); });
  client.addClosedCallback(() => {
    if (stale > 0) { stale--; return; }
    live = false;
    clearTimeout(openTimer);
    handlers?.closed();
    retry();
  });
  const stop = () => {
    stopped = true;
    clearTimeout(openTimer); clearTimeout(retryTimer); retryTimer = null;
    drop();
    handlers = null;
  };
  return {
    client,
    // again after stop(): a new connection with the tries counted from 0; the opened() that follows asks REST for what
    // has not come (NgeClient), as after any new connection
    start(h) { if (handlers) stop(); stopped = false; attempt = 0; handlers = h; NonohaClient.prepareEngine(host).finally(connect); },
    fetchCurrent: (portName) => client.fetchOutputValues(portName),
    fetchWhole: full ? () => full.fetchOutputValues('scene') : undefined,
    fetchFile: (path) => NonohaClient.graphDataClient(host, filesGraph).fetchFileRaw(path).then(({ blob }) => blob.arrayBuffer()),
    fileStamp: (path) => NonohaClient.graphDataClient(host, filesGraph).fetchPath(path).then((i) => `${i.size}:${i.modified}`),
    stop,
  };
}

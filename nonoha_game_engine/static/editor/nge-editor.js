// nge-editor.js — the scene editor page's keeper of what a World says and what the page asks of it. No DOM, no token.
//
// The World's graph has four ports for this (templates/world.vng): inputs `edit` (bundles {seq, ops}) and `select`
// (a JSON list of IDs), outputs `edited` (one reply {seq, ok, ids, errors[, epoch]} per bundle) and `inspect` (the
// Inspect doc as JSON, or an empty str when the graph stopped being hidden). The graph's `catalog` output names the
// types (schema), the prefabs and the resource table; its `scene_full` holds the whole scene (the 7 values of
// nge-client.js readScene), which the keeper keeps in a SceneState for the view (view-panel.js).
//
// - Every bundle gets a seq that is unique to this page (the page's id: when it opened and a random part, then a count).
//   `edited` reaches every page, so a reply is matched by its seq and one that is not ours is dropped.
// - A world built again (a reply with `epoch`, or an `inspect` of another epoch) has other IDs: the selection is
//   dropped and picked again by name paths (the names from the root down, as `overrides` names them) when the next
//   `inspect` lists them.
// - Values are not checked here: the World checks them (one place) and the reply's `errors` are shown as they come.
// - Words: the keeper holds keys only (EDITOR_TEXT); the page passes its own table (key -> sentence).
//   A key without a sentence is shown as the key.
//
// A port is { send(portName, texts) -> bool, start({ output(portName, texts), scene(values), opened(), closed() }), stop(),
// list(folder) -> Promise<listing> }: texts are the strs of one value (a batch); scene gets the values of `scene_full`
// as they come (not strs); list reads a folder of the graph's data
// folder (the World's), as the engine's REST gives it ({ type: 'directory', entries }). A folder not made yet is an
// empty listing, not a problem (the World makes it when it saves into it). engineEnd (below) makes one on the nonoha
// client (list through listFolder and the client's engineFetch, which holds the token); fixtureEnd one on fixed JSON
// (no engine: what is sent is only written down).
//
// Undo and redo are the World's (requests.py, history.py): every bundle carries `by`, the page's mark (the page part of
// its seqs, seqMaker's `page`), and the World keeps, for each by, the bundles that turn its changes back. undo() and
// redo() send {op:'undo'} and {op:'redo'} with it; the page keeps no stack. The counts of the page's by ("undo", "redo"
// of each reply that has them) are what the buttons show (`history`); a world built again (another epoch) has an
// empty history, so they go to 0. The reply of an undo or redo has `skipped`: the seqs of the page's bundles the World
// dropped on the way (another by changed the same after them; they are gone, on neither stack), and it undid the next
// one below if there was one. A reply with errors or skipped is lastErrors ({seq, errors, step, skipped}; `step` 'undo'
// or 'redo' when the bundle was only that op), and bandOf gives the band's words for it.

import { SceneState } from '../nge-client.js';

export const INSPECT_FORMAT = 1; // inspector.py FORMAT: a key added keeps it
export const STR = 13; // the nonoha port value type of a str (PortDataType.String)

export const EDITOR_TEXT = Object.freeze([
  'editor.no-graph', // no ?graph= in the address: nothing is connected
  'editor.connecting',
  'editor.connected',
  'editor.closed',
  'editor.not-hidden', // inspect is empty: the graph is not hidden (Inspect sends nothing)
  'editor.mode.edit',
  'editor.mode.run',
  'editor.entities', // {count}, {shown}
  'editor.left-out', // {n}
  'editor.types', // {n}
  'editor.prefabs', // {n}
  'editor.selected',
  'editor.errors', // {seq}
  'editor.fixture', // the page runs on fixed JSON (no engine)
  'editor.mode.to-run', // the switch's label while editing (panels.js)
  'editor.mode.to-edit', // the switch's label while running
  'editor.parent-outside', // {parent}: the entity's parent is not in Inspect's list (left out of it)
  'editor.none-selected',
  'editor.data', // the data folder panel's heading (data-panel.js)
  'editor.data.scenes', // {n}
  'editor.data.prefabs', // {n}
  'editor.data.add', // load a scene added to the world
  'editor.data.replace', // load a scene in place of the world
  'editor.data.place', // place a prefab at the top (nothing selected)
  'editor.data.place-under', // place a prefab under the selected entity
  'editor.data.name', // the name to save as (placeholder)
  'editor.data.save', // save the world as a scene of that name
  'editor.data.make-prefab', // save the selected entity's tree as a prefab of that name
  'editor.data.reload', // op reload
  'editor.data.refresh', // read the lists again
  'editor.data.cannot-list', // {problem}
  'editor.view.no-scene', // the view has no scene yet (scene_full has not come)
  'editor.undo', // {n}: the undo button (n bundles the World can undo for this page)
  'editor.redo', // {n}: the redo button
  'editor.undo-refused', // the band when the World refused an undo (the World's words are the band's title)
  'editor.redo-refused',
  'editor.undo-skipped', // {n}: the band when the World dropped n of this page's bundles on an undo (seqs: the title)
  'editor.redo-skipped', // {n}
  'editor.entity', // the heading of the selected entity's name, parent, child and destroy
  'editor.entity.name', // the name field's label
  'editor.entity.parent', // the parent field's label
  'editor.entity.top', // the parent choice of no parent
  'editor.entity.create-child', // make an entity under the selected one
  'editor.entity.create', // make an entity at the top (nothing selected)
  'editor.entity.destroy', // destroy the selected entity (or entities)
  'editor.selected-n', // {n}, {ids}: the fields panel's heading when many entities are selected
  'editor.mixed', // the placeholder of a field whose values differ among the selected entities
  'editor.not-listed', // {value}: the choice shown when a field's value is not a name of its list (the resource table's)
  'editor.selected-left-out', // {n}: the band when Inspect left selected entities out of its values (max_selected)
  'editor.not-drawn', // the title of the tree's mark on an entity the view does not draw
]);

export const STEPS = Object.freeze(['undo', 'redo']); // the ops of the World's history

/** The sentence of `key` in `text` with {name} filled from `values`; the key itself when the table has no sentence. */
export function say(text, key, values = {}) {
  const s = text && typeof text[key] === 'string' ? text[key] : key;
  return s.replace(/\{(\w+)\}/g, (m, k) => (k in values ? String(values[k]) : m));
}

/** The band's {text, title} for lastErrors: bundles the World dropped (skipped) are said first, with their seqs as the
 * title; then a refused undo or redo, shortly (the World's words are the title); then other errors whole. */
export function bandOf({ seq, errors = [], step = null, skipped = [] }, t) {
  const words = errors.map((e) => e.error).join('; ');
  const title = [skipped.length ? `seq ${skipped.join(', ')}` : '', words].filter(Boolean).join('; ');
  if (step && skipped.length) return { text: t(`editor.${step}-skipped`, { n: skipped.length }), title };
  if (step) return { text: t(`editor.${step}-refused`), title };
  return { text: `${t('editor.errors', { seq })}: ${words}`, title }; // no step: the errors whole (skipped only in the title)
}

/** Makes the seqs of one page: '<page id>-<count>', the page id from when it opened and a random part. */
export function seqMaker({ now = Date.now, random = Math.random } = {}) {
  const page = `${now().toString(36)}${Math.floor(random() * 36 ** 6).toString(36).padStart(6, '0')}`;
  let n = 0;
  const next = () => `${page}-${++n}`;
  next.page = page;
  return next;
}

/** The name path of `id` in `entities` (Inspect's list): the names from the root down joined with '/'; null when an
 * entity on the way has no name or is not in the list. */
export function namePath(byId, id) {
  const names = [];
  const seen = new Set();
  for (let e = byId.get(id); e; e = e.parent == null ? null : byId.get(e.parent)) {
    if (e.name == null || seen.has(e.id)) return null;
    seen.add(e.id);
    names.push(e.name);
    if (e.parent != null && !byId.has(e.parent)) return null;
  }
  return names.length ? names.reverse().join('/') : null;
}

function parse(text) {
  try { return JSON.parse(text); } catch { return undefined; }
}

export class EditorKeeper {
  /** port: see above; seq: a seqMaker (one per page). */
  constructor({ port, seq = seqMaker() } = {}) {
    this.port = port;
    this.nextSeq = seq;
    this.by = String(seq.page ?? ''); // the page's mark on every bundle: the World keeps its history by it
    this.pending = new Map(); // seq -> { ops, resolve }
    this.inspect = null; // the last Inspect doc, null when none or cleared
    this.catalog = null; // the last catalog doc
    this.scene = new SceneState(); // the whole scene as scene_full last said it (its epoch: scene.epoch)
    this.epoch = null; // the epoch of the world the IDs belong to
    this.selected = []; // the IDs asked for on `select`
    this._repick = null; // name paths to select again once the new world's inspect lists them
    this.hidden = null; // false after an empty inspect (the graph is not hidden)
    this.connected = false;
    this.counts = { sent: 0, replies: 0, foreign: 0, bad: 0 };
    this.lastErrors = null; // {seq, errors, step, skipped} of the last reply that had errors or skipped
    this.history = { undo: 0, redo: 0 }; // the counts of this page's by, as the last reply that had them said
    this._listeners = new Map();
  }

  on(event, f) { (this._listeners.get(event) ?? this._listeners.set(event, []).get(event)).push(f); return this; }
  _emit(event, ...a) { for (const f of this._listeners.get(event) ?? []) f(...a); }

  start() {
    this.port.start({
      output: (name, texts) => { for (const t of texts) this.receive(name, t); },
      scene: (values) => this.receiveScene(values),
      opened: () => { this.connected = true; this._emit('connection', true); },
      closed: () => { this.connected = false; this._emit('connection', false); },
    });
    return this;
  }

  stop() { this.port.stop(); }

  /** Send one bundle of ops (with the page's `by`); resolves with its reply (never, if the World never answers). */
  edit(ops) {
    const seq = this.nextSeq();
    const bundle = { seq, by: this.by, ops };
    return new Promise((resolve) => {
      this.pending.set(seq, { ops, resolve });
      this.counts.sent++;
      if (!this.port.send('edit', [JSON.stringify(bundle)])) {
        this.pending.delete(seq);
        resolve({ seq, ok: false, ids: {}, errors: [{ op: null, error: 'not connected' }], sent: false });
      }
    });
  }

  /** Ask the World to turn back this page's last bundle (one it has not turned back). */
  undo() { return this.edit([{ op: 'undo' }]); }

  /** Ask the World to apply again the last bundle this page turned back. */
  redo() { return this.edit([{ op: 'redo' }]); }

  get canUndo() { return this.history.undo > 0; }

  get canRedo() { return this.history.redo > 0; }

  _counts(undo, redo) {
    if (undo === this.history.undo && redo === this.history.redo) return;
    this.history = { undo, redo };
    this._emit('history', this.history);
  }

  /** Ask Inspect for these IDs whole. */
  select(ids) {
    this.selected = [...ids];
    this._repick = null;
    this.port.send('select', [JSON.stringify(this.selected)]);
    this._emit('selection', this.selected);
  }

  receive(name, text) {
    if (name === 'edited') return this._edited(text);
    if (name === 'inspect') return this._inspect(text);
    if (name === 'catalog') return this._catalog(text);
    return undefined;
  }

  /** The values of scene_full: applied to the SceneState; 'scene' is emitted with the diff (created, removed, updated). */
  receiveScene(values) {
    let diff;
    try { diff = this.scene.applyScene(values); } catch { this.counts.bad++; return; }
    if (diff.applied) this._emit('scene', diff);
  }

  _edited(text) {
    const reply = parse(text);
    if (!reply || typeof reply !== 'object') { this.counts.bad++; return; }
    const mine = this.pending.get(reply.seq);
    if (!mine) { this.counts.foreign++; return; } // another page's, or one the World sent itself (seq null)
    this.pending.delete(reply.seq);
    this.counts.replies++;
    const skipped = Array.isArray(reply.skipped) ? reply.skipped : [];
    if (reply.errors?.length || skipped.length) {
      const step = mine.ops.length === 1 && STEPS.includes(mine.ops[0]?.op) ? mine.ops[0].op : null;
      this.lastErrors = { seq: reply.seq, errors: reply.errors ?? [], step, skipped };
      this._emit('errors', this.lastErrors);
    }
    if (reply.epoch != null && reply.epoch !== this.epoch) this._newWorld(reply.epoch);
    if (Number.isInteger(reply.undo) && Number.isInteger(reply.redo)) this._counts(reply.undo, reply.redo);
    mine.resolve(reply);
    this._emit('reply', reply);
  }

  _inspect(text) {
    if (text === '') { // the graph stopped being hidden: what was shown does not stay
      this.inspect = null;
      this.hidden = false;
      this._emit('inspect', null);
      return;
    }
    const doc = parse(text);
    if (!doc || typeof doc !== 'object' || doc.format !== INSPECT_FORMAT || !Array.isArray(doc.entities)) { this.counts.bad++; return; }
    this.hidden = true;
    if (this.epoch !== null && doc.epoch !== this.epoch) this._newWorld(doc.epoch);
    this.epoch = doc.epoch;
    this.inspect = doc;
    this.byId = new Map(doc.entities.map((e) => [e.id, e]));
    if (this._repick) {
      const want = new Set(this._repick);
      const ids = doc.entities.filter((e) => want.has(namePath(this.byId, e.id))).map((e) => e.id);
      this._repick = null;
      if (ids.length) this.select(ids);
    }
    this._emit('inspect', doc);
  }

  _catalog(text) {
    const doc = parse(text);
    if (!doc || typeof doc !== 'object') { this.counts.bad++; return; }
    this.catalog = doc;
    this._emit('catalog', doc);
  }

  /** Another world (built again): its IDs are other ones. Drop the selection; keep the name paths to pick again. */
  _newWorld(epoch) {
    const paths = this.byId ? this.selected.map((id) => namePath(this.byId, id)).filter((p) => p !== null) : [];
    this.epoch = epoch;
    this.selected = [];
    this._counts(0, 0); // a world built again has an empty history
    this._repick = paths.length ? paths : null;
    this._emit('selection', this.selected);
  }

  /** The running state as Inspect last said it: true (run), false (edit), null (not known yet). */
  get running() { return this.inspect ? Boolean(this.inspect.running) : null; }

  /** Types of the catalog's schema: [[name, spec], …]. */
  get types() { return this.catalog?.schema ? Object.entries(this.catalog.schema) : []; }

  get prefabs() { return this.catalog?.prefabs ?? []; }
}

/** The listing of `folder` (a folder at the top of the data folder) through `get(path) -> Promise<Response>` (a GET
 * of the data folder's REST, path '' for the data folder itself). The data folder is read first and the folder only
 * when the data folder has it, so a folder not made yet is asked for by no request (no 404 on the page) and is an empty
 * listing; so is a data folder not made yet (the engine answers 404 "Not found" for a graph with no data folder). Any
 * other answer (401, 403, 500, 404 "Graph not found", or the folder gone between the two reads) is thrown as an Error
 * with the answer's `status` and `detail`; its message is the detail's sentence (an access refusal's `message`). */
export async function listFolder(get, folder) {
  const empty = { type: 'directory', path: folder, entries: [] };
  const read = async (p) => {
    const res = await get(p);
    if (res.ok) return res.json();
    const text = await res.text().catch(() => '');
    let detail = text;
    try { detail = JSON.parse(text)?.detail ?? text; } catch { /* not JSON: the text as it came */ }
    // the engine's detail is a sentence, or { reason, message } (access refused: 401, 403)
    const said = typeof detail === 'string' ? detail : (detail?.message ?? JSON.stringify(detail));
    throw Object.assign(new Error(said || `HTTP ${res.status}`), { status: res.status, detail });
  };
  let top;
  try { top = await read(''); } catch (e) { if (e.status === 404 && e.detail === 'Not found') return empty; throw e; }
  const there = Array.isArray(top?.entries) && top.entries.some((e) => e?.type === 'directory' && e.name === folder);
  return there ? read(folder) : empty;
}

/** A port on the engine: the graph's input and output ports through the nonoha client's GraphClient. */
export function engineEnd(NonohaClient, { host = globalThis.location?.host, graph } = {}) {
  if (typeof graph !== 'string' || !graph) throw new TypeError('engineEnd: `graph` is needed');
  const client = new NonohaClient.GraphClient(host, graph);
  const dataPath = `/node-flow/graphs/${encodeURIComponent(graph)}/data/`; // GET …/data/ and …/data/<folder>
  let handlers = null;
  const strs = (values) => (values?.[0]?.array ? [...values[0].array] : []);
  const got = (portName, values) => (portName === 'scene_full' ? handlers?.scene(values) : handlers?.output(portName, strs(values)));
  client.addOutputCallback((d) => got(d.portName, d.values));
  client.addOpenedCallback(() => {
    handlers?.opened();
    // what was sent before this page opened (the last value of each output; scene_full is only set when it changed)
    for (const p of ['catalog', 'inspect', 'scene_full']) client.fetchOutputValues(p).then((v) => got(p, v), () => {});
  });
  client.addClosedCallback(() => handlers?.closed());
  return {
    client,
    start(h) { handlers = h; (NonohaClient.prepareEngine?.(host) ?? Promise.resolve()).finally(() => client.connect()); },
    send: (portName, texts) => client.dispatchInput({ portName, values: [{ dataType: STR, shape: [texts.length], array: texts }] }),
    stop() { client.close(); },
    list: (folder) => listFolder((p) => NonohaClient.engineFetch(host, dataPath + p.split('/').map(encodeURIComponent).join('/')), folder),
  };
}

/** A port on fixed JSON: `docs` is { catalog, inspect, scene, data } (objects; scene: the 7 values of scene_full as
 * { dataType, shape, array }; data: folder -> listing); what is sent is kept
 * in `sent` (no World here). */
export function fixtureEnd(docs) {
  const sent = [];
  return {
    sent,
    start(h) {
      queueMicrotask(() => {
        h.opened();
        for (const p of ['catalog', 'inspect']) if (docs[p] !== undefined) h.output(p, [typeof docs[p] === 'string' ? docs[p] : JSON.stringify(docs[p])]);
        if (docs.scene !== undefined) h.scene?.(docs.scene);
      });
    },
    send(portName, texts) { sent.push([portName, ...texts]); return true; },
    stop() {},
    list: async (folder) => {
      if (docs.data?.[folder] === undefined) throw new Error(`no ${folder} in the fixed JSON`);
      return docs.data[folder];
    },
  };
}

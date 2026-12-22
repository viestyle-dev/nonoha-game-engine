// node --test tests/js
// The browser modules with the real parser of the nonoha client (read from nonoha-client-path.mjs: the copy in web/vendor,
// or NONOHA_CLIENT_IIFE) and three.js (the plugin's static/vendor).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { nonohaClientIife } from './nonoha-client-path.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const staticDir = path.join(root, 'nonoha_game_engine/static');

const ctx = { TextDecoder, TextEncoder, URLSearchParams, console };
vm.runInNewContext(fs.readFileSync(nonohaClientIife, 'utf8') + '\nthis.NonohaClient = NonohaClient;', ctx);
const parse = ctx.NonohaClient.parsePortValuesBytes;

const imp = (p) => import(pathToFileURL(p).href);
const { SceneState, NgeClient, ClockSync, readScene, readSignals, idIndex, idVersion, engineSource } = await imp(path.join(staticDir, 'nge-client.js'));
const { encodePortValues, sceneValues, signalsValues, catalogValues, fakeSource, FakeWorld, FAKE_CATALOG, trsSteps } = await imp(path.join(staticDir, 'nge-fake-source.js'));
const { SceneView, envelope } = await imp(path.join(staticDir, 'nge-three.js'));
const THREE = await imp(path.join(staticDir, 'vendor/three-0.187.0/three.module.js'));

const wire = (values) => { const b = encodePortValues(values); return parse(new DataView(b.buffer), 0)[0]; };
const id = (index, version) => ((version << 20) | index) >>> 0;
const row = (i, v, x = 0, extra = {}) => ({ id: id(i, v), kind: 1, flags: 0, t0: 1, duration: 6, pos: [x, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1], params: [0, 0, 0, 0], ...extra });
const scene = (rev, rows, opts) => wire(sceneValues(rev, rows, opts)); // a keyframe (base 0)
const change = (rev, base, rows, removed = [], epoch = 1) => wire(sceneValues(rev, rows, { base, removed, epoch }));

test('the parser reads the fake bytes in the documented form, N = 0 included', () => {
  for (const n of [0, 1, 3, 64]) {
    const rows = Array.from({ length: n }, (_, i) => row(i + 1, 0, i));
    const v = scene(5, rows);
    assert.equal(v.length, 7);
    assert.equal(JSON.stringify(v.map((x) => x.dataType)), JSON.stringify([6, 6, 6, 4, 9, 3, 9])); // u32[4], u32, u32, u16[2], f32[2], i16[10], f32[4]
    assert.equal(JSON.stringify(v.map((x) => x.shape)), JSON.stringify([[1, 4], [0], [n], [n, 2], [n, 2], [n, 10], [n, 4]]));
    const s = readScene(v);
    assert.equal(s.n, n);
    assert.equal(s.rows.length, n);
    assert.equal(s.keyframe, true);
  }
  const c = readScene(change(6, 5, [row(1, 0)], [id(2, 0), id(3, 1)], 77));
  assert.deepEqual([c.epoch, c.rev, c.base, c.keyframe, c.removed], [77, 6, 5, false, [id(2, 0), id(3, 1)]]);
  // one message: event, name length, "scene" (7 B) + the values; 76 B empty, 52 B per row, 4 B per removed ID
  const size = (values) => encodePortValues(values).length + 1 + 1 + 5;
  assert.equal(size(sceneValues(1, [])), 76);
  assert.equal(size(sceneValues(1, [row(1, 0), row(2, 0)])) - size(sceneValues(1, [row(1, 0)])), 52);
  assert.equal(size(sceneValues(2, [], { base: 1, removed: [1, 2, 3] })), 76 + 12);
  assert.equal(encodePortValues(signalsValues(1, 1, 0.5)).length + 1 + 1 + 7, 62);
});

test('the transform comes back from its steps within 0.5 mm, the rotation as a unit one', () => {
  const r = row(1, 0, 0, { pos: [1.23456, -0.00049, 31.9999], rot: [0.1, 0.7, -0.1, 0.7], scale: [0.12, 0.25, 2.5] });
  const back = readScene(scene(1, [r])).rows[0];
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(back.pos[i] - r.pos[i]) <= 0.00051, `pos ${back.pos[i]}`);
    assert.ok(Math.abs(back.scale[i] - r.scale[i]) <= 0.00051, `scale ${back.scale[i]}`);
  }
  assert.ok(Math.abs(Math.hypot(...back.rot) - 1) < 1e-12);
  const len = Math.hypot(...r.rot);
  for (let i = 0; i < 4; i++) assert.ok(Math.abs(back.rot[i] - r.rot[i] / len) < 1e-4);
  assert.deepEqual(trsSteps({ pos: [40, -40, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1] }).slice(0, 2), [32767, -32767]); // held at the edge
  const g = readSignals(wire(signalsValues(1, 1, 0.5, [0.25, 0, 0, 0.5])));
  assert.equal(g.globals.length, 16); // the ones that did not come read as 0
  assert.deepEqual(g.globals.slice(0, 5), [0.25, 0, 0, 0.5, 0]);
});

test('a change is put on top: its rows are made or updated, its removed IDs are thrown, the rest stays', () => {
  const st = new SceneState();
  assert.equal(st.partial, true);
  st.applyScene(scene(1, [row(1, 0), row(2, 0), row(3, 0)]));
  assert.equal(st.partial, false);
  let d = st.applyScene(change(2, 1, [row(1, 0, 0.5), row(4, 0)], [id(2, 0)]));
  assert.deepEqual([d.applied, d.keyframe, d.partial], [true, false, false]);
  assert.deepEqual(d.created.map((r) => r.id), [id(4, 0)]);
  assert.deepEqual(d.updated.map((r) => r.id), [id(1, 0)]);
  assert.deepEqual(d.removed.map((r) => r.id), [id(2, 0)]);
  assert.deepEqual([...st.entities.keys()].sort(), [1, 3, 4]); // 3 did not change: it stays
  // the same index comes back with the next version: its old ID is removed and the new row is made
  d = st.applyScene(change(3, 2, [row(3, 1)], [id(3, 0)]));
  assert.deepEqual([d.removed.map((r) => r.id), d.created.map((r) => r.id)], [[id(3, 0)], [id(3, 1)]]);
  // a removed ID of another version than the one here is not this thing: nothing goes
  d = st.applyScene(change(4, 3, [], [id(3, 0)]));
  assert.deepEqual(d.removed, []);
  assert.equal(st.entities.get(3).version, 1);
});

test('a missed change: the next one is still applied, the copy is partial until a keyframe makes it whole', () => {
  const st = new SceneState();
  st.applyScene(scene(1, [row(1, 0), row(2, 0)]));
  // rev 2 (row 3 comes, ID 2 goes) never arrives; rev 3 is based on it
  let d = st.applyScene(change(3, 2, [row(4, 0)]));
  assert.deepEqual([d.applied, d.partial, st.rev], [true, true, 3]);
  assert.deepEqual([...st.entities.keys()].sort(), [1, 2, 4]); // 4 is drawn at once; 3 is missing and 2 lingers
  d = st.applyScene(change(4, 3, [row(5, 0)])); // in step again, but still not known to be whole
  assert.equal(d.partial, true);
  assert.equal(st.applyScene(change(2, 1, [row(3, 0)], [id(2, 0)])).applied, false); // the missed one, late: thrown away
  d = st.applyScene(scene(4, [row(1, 0), row(3, 0), row(4, 0), row(5, 0)])); // the keyframe of the same rev mends it
  assert.deepEqual([d.applied, d.partial, st.partial], [true, false, false]);
  assert.deepEqual(d.created.map((r) => r.index), [3]);
  assert.deepEqual(d.removed.map((r) => r.index), [2]);
  assert.equal(st.applyScene(scene(4, [row(1, 0)])).applied, false); // whole already: the same rev again is nothing new
  assert.equal(st.entities.size, 4);
});

test('an end that has just come draws what a change brings, and is whole at the first keyframe', () => {
  const st = new SceneState();
  let d = st.applyScene(change(41, 40, [row(9, 0)], [id(8, 0)]));
  assert.deepEqual([d.applied, d.partial, d.created.length, d.removed.length], [true, true, 1, 0]);
  d = st.applyScene(scene(41, [row(7, 0), row(9, 0)]));
  assert.deepEqual([d.partial, d.created.map((r) => r.index), d.updated.map((r) => r.index)], [false, [7], [9]]);
});

test('another epoch (the PC started again): nothing of the old copy stays, whatever the rev', () => {
  const st = new SceneState();
  st.applyScene(scene(40, [row(0, 0), row(1, 0)], { epoch: 5 }));
  let d = st.applyScene(change(3, 2, [row(0, 0, 0, { t0: 0.4 })], [], 6)); // a change of the new world, a lower rev
  assert.deepEqual([d.applied, d.partial, st.epoch, st.rev], [true, true, 6, 3]);
  assert.deepEqual(d.removed.map((r) => r.index), [0, 1]);
  assert.deepEqual(d.created.map((r) => r.index), [0]);
  d = st.applyScene(scene(3, [row(0, 0, 0, { t0: 0.4 }), row(2, 0)], { epoch: 6 }));
  assert.deepEqual([d.partial, d.created.map((r) => r.index), d.updated.map((r) => r.index)], [false, [2], [0]]);
  assert.equal(st.applyScene(scene(40, [row(0, 0)], { epoch: 6 })).applied, true);
  assert.equal(st.applyScene(scene(39, [row(0, 0)], { epoch: 6 })).applied, false);
});

test('an ID is split into a 20-bit index and a 12-bit version', () => {
  assert.equal(idIndex(id(5, 4095)), 5);
  assert.equal(idVersion(id(5, 4095)), 4095);
  assert.equal(idVersion(id(0xfffff, 1)), 1);
});

test('a scene whose rev is not above the local one is thrown away', () => {
  const st = new SceneState();
  assert.ok(st.applyScene(scene(3, [row(1, 0)])).applied);
  assert.equal(st.applyScene(scene(2, [row(9, 0)])).applied, false); // older
  assert.equal(st.applyScene(scene(3, [row(9, 0)])).applied, false); // the same rev (a keyframe, and the copy is whole)
  assert.deepEqual([...st.entities.keys()], [1]);
  assert.ok(st.applyScene(scene(4, [row(1, 0), row(2, 0)])).applied);
  assert.equal(st.rev, 4);
});

test('IDs that come are made, IDs that go are thrown, the same index with another version is made again', () => {
  const st = new SceneState();
  let d = st.applyScene(scene(1, [row(1, 0), row(2, 0)]));
  assert.deepEqual(d.created.map((r) => r.id), [id(1, 0), id(2, 0)]);
  d = st.applyScene(scene(2, [row(1, 0, 0.5), row(3, 0)]));
  assert.deepEqual(d.created.map((r) => r.id), [id(3, 0)]);
  assert.deepEqual(d.removed.map((r) => r.id), [id(2, 0)]);
  assert.deepEqual(d.updated.map((r) => r.id), [id(1, 0)]);
  assert.equal(d.updated[0].pos[0], 0.5);
  d = st.applyScene(scene(3, [row(1, 1), row(3, 0)])); // index 1 again, version 1
  assert.deepEqual(d.removed.map((r) => r.id), [id(1, 0)]);
  assert.deepEqual(d.created.map((r) => r.id), [id(1, 1)]);
  d = st.applyScene(scene(4, [])); // N = 0: everything goes
  assert.equal(d.applied, true);
  assert.deepEqual(d.removed.map((r) => r.id).sort(), [id(1, 1), id(3, 0)].sort());
  assert.equal(st.entities.size, 0);
});

test('the rows are copies: the parser reusing its arrays does not change them', () => {
  const st = new SceneState();
  const v = scene(1, [row(1, 0, 0.25)]);
  st.applyScene(v);
  v[5].array[0] = 99;
  assert.equal(st.entities.get(1).pos[0], 0.25);
});

test('after the PC starts again (the tick goes back, or a new connection) the next scene is taken', () => {
  const st = new SceneState();
  st.applySignals(wire(signalsValues(40, 900, 30)));
  st.applyScene(scene(40, [row(1, 0)]));
  st.applySignals(wire(signalsValues(1, 3, 0.1))); // restarted
  assert.equal(st.epoch, null);
  assert.ok(st.applyScene(scene(1, [row(7, 0)], { epoch: 2 })).applied);
  assert.deepEqual([...st.entities.keys()], [7]);
});

test('the clock offset is the smallest delay in the window, and starts again when the PC clock goes back', () => {
  const c = new ClockSync({ window: 5 });
  c.sample(10.0, 110.08); c.sample(10.1, 110.15); c.sample(10.2, 110.29);
  assert.ok(Math.abs(c.offset - 100.05) < 1e-9);
  assert.ok(Math.abs(c.pcNow(111) - 10.95) < 1e-9);
  c.sample(0.1, 120.2); // restarted
  assert.ok(Math.abs(c.offset - 120.1) < 1e-9);
});

test('after the PC starts again, the same ID with another t0 or kind is made again, not moved', () => {
  const st = new SceneState();
  st.applyScene(scene(30, [row(0, 0, 0, { t0: 50 }), row(1, 0, 0, { t0: 50 })]));
  // made again in the same world (a keyframe after a gap): the same index and version, another t0 or kind
  const d = st.applyScene(scene(31, [row(0, 0, 0, { t0: 0.4 }), row(1, 0, 0, { t0: 50, kind: 2 })]));
  assert.deepEqual(d.removed.map((r) => r.index), [0, 1]);
  assert.deepEqual(d.created.map((r) => r.index), [0, 1]);
  assert.deepEqual(d.updated, []);
  const same = st.applyScene(scene(32, [row(0, 0, 0.1, { t0: 0.4 }), row(1, 0, 0, { t0: 50, kind: 2 })]));
  assert.equal(same.updated.length, 2); // a thing that only moved is still the same thing
});

test('a new connection forgets the clock offset and keeps the copy (docs/delivery.md)', () => {
  let h;
  const client = new NgeClient({ start(x) { h = x; }, async fetchCurrent() { return []; }, stop() {} }, { now: () => 100, restDelayMs: 1e6 });
  client.start();
  try {
    h.opened();
    h.output('signals', wire(signalsValues(7, 300, 30)));
    h.output('scene', scene(7, [row(1, 0)]));
    assert.ok(client.clock.ready);
    h.closed();
    h.opened();
    assert.equal(client.clock.ready, false);
    assert.equal(client.pcNow(), null);
    assert.equal(client.receive('scene', scene(7, [row(1, 0)]), 'rest').applied, false); // the same world, the same rev: nothing new
    assert.equal(client.receive('scene', change(8, 7, [row(2, 0)]), 'ws').partial, false); // nothing was missed: it goes on whole
    assert.equal(client.receive('scene', change(12, 11, [row(3, 0)]), 'ws').partial, true); // changes were missed while away
    assert.deepEqual([client.counts.gaps, client.counts.keyframes, client.state.entities.size], [1, 1, 3]);
    h.closed();
    h.opened();
    const d = client.receive('scene', scene(1, [row(1, 0, 0, { t0: 0.2 })], { epoch: 2 }), 'ws'); // the PC started again meanwhile
    assert.deepEqual([d.applied, d.removed.length, d.created.length, client.state.rev], [true, 3, 1, 1]);
  } finally {
    client.stop(); // the REST timer must not keep the test running
  }
});

test('catalog and scene missing after the socket opens are filled from REST, an older REST answer is thrown away', async () => {
  const restScene = scene(5, [row(1, 0)]);
  const calls = [];
  let h;
  const source = {
    start(x) { h = x; },
    async fetchCurrent(port) { calls.push(port); return port === 'scene' ? restScene : wire(catalogValues(FAKE_CATALOG)); },
    stop() {},
  };
  const client = new NgeClient(source, { restDelayMs: 10 });
  client.start();
  h.opened();
  await new Promise((r) => setTimeout(r, 40));
  assert.deepEqual(calls, ['catalog', 'scene']);
  assert.equal(client.state.rev, 5);
  assert.equal(client.state.catalog.kinds[1], 'a');
  h.output('scene', scene(6, [row(1, 0), row(2, 0)]));
  assert.equal(client.receive('scene', restScene, 'rest').applied, false); // REST came late
  assert.equal(client.state.entities.size, 2);
});

test('the socket bringing them first means no REST', async () => {
  const calls = [];
  let h;
  const client = new NgeClient({ start(x) { h = x; }, async fetchCurrent(p) { calls.push(p); return []; }, stop() {} }, { restDelayMs: 10 });
  client.start();
  h.opened();
  h.output('catalog', wire(catalogValues(FAKE_CATALOG)));
  h.output('scene', scene(1, []));
  await new Promise((r) => setTimeout(r, 30));
  assert.deepEqual(calls, []);
});

test('SceneView makes, throws, makes again, slides 0.5 s and fades from t0 / duration', () => {
  const rootObj = new THREE.Group();
  const view = new SceneView(THREE, { root: rootObj });
  view.setCatalog(FAKE_CATALOG);
  let made = 0;
  view.registerKind('a', () => { made++; return { object: new THREE.Object3D() }; });
  const st = new SceneState();
  view.apply(st.applyScene(scene(1, [row(1, 0, 0), row(2, 0, 0, { kind: 9 })])), 0);
  assert.equal(made, 1); // kind 9 has no name: the default box
  assert.equal(rootObj.children.length, 2);
  view.apply(st.applyScene(scene(2, [row(1, 0, 1)])), 10);
  assert.equal(rootObj.children.length, 1);
  view.frame(1 + 1, 10.25);
  const o = rootObj.children[0];
  assert.ok(o.position.x > 0.3 && o.position.x < 0.7, `half way: ${o.position.x}`);
  view.frame(1 + 1, 10.5);
  assert.equal(o.position.x, 1);
  view.apply(st.applyScene(scene(3, [row(1, 1, 1)])), 11); // made again
  assert.equal(made, 2); // the first 'a', then the same index with version 1
  assert.equal(rootObj.children[0].userData.ngeId, id(1, 1));
  view.frame(1 + 7, 12); // after t0 + duration
  assert.equal(rootObj.children[0].visible, false);
  assert.equal(envelope(-1, 6), 0);
  assert.equal(envelope(3, 6), 1);
  assert.equal(envelope(3, 0), 1);
  assert.ok(envelope(0.1, 6) > 0 && envelope(0.1, 6) < 1);
});

test('the fake source keeps the documented pace and its scenarios reach the receiver', async () => {
  let t = 0;
  const src = fakeSource(parse, { world: new FakeWorld({ spawnEvery: 1, life: 3, emptyEvery: 2 }), staleEvery: 3, now: () => t });
  const client = new NgeClient(src, { now: () => t, restDelayMs: 1 });
  let recreated = 0, removed = 0, sawEmpty = false;
  client.on('scene', (d) => {
    removed += d.removed.length;
    recreated += d.created.filter((c) => d.removed.some((r) => r.index === c.index)).length;
    if (client.state.entities.size === 0) sawEmpty = true;
    // every change arrived, so the copy is whole and is what the fake world holds
    assert.equal(d.partial, false);
    assert.deepEqual([...client.state.entities.values()].map((r) => r.id).sort(), src.rows().map((r) => r.id).sort());
  });
  // drive it by hand: start, then step its timer callback at 30 Hz for 20 s
  const realSetInterval = globalThis.setInterval, realSetTimeout = globalThis.setTimeout;
  let stepFn = null;
  globalThis.setTimeout = (fn) => { fn(); return 0; };
  globalThis.setInterval = (fn) => { stepFn = fn; return 0; };
  try {
    client.start();
    for (let i = 0; i < 600; i++) { t += 1 / 30; stepFn(); }
  } finally {
    globalThis.setInterval = realSetInterval; globalThis.setTimeout = realSetTimeout;
  }
  assert.ok(client.counts.signals >= 98 && client.counts.signals <= 101, `signals ${client.counts.signals}`);
  assert.ok(client.counts.scene >= 10 && client.counts.scene <= 41, `scene ${client.counts.scene}`);
  assert.ok(client.counts.keyframes >= 1); // at 0 s (the one at 10 s has the same rev while the scene is empty: nothing new)
  assert.equal(client.counts.gaps, 0);
  assert.equal(client.state.partial, false);
  assert.ok(client.counts.sceneStale >= 3, `old ones thrown ${client.counts.sceneStale}`);
  assert.ok(recreated > 0, 'same index, another version');
  assert.ok(removed > 0);
  assert.ok(sawEmpty, 'N = 0');
  assert.equal(client.counts.errors, 0);
});

test('changes that do not arrive (as latest drops them) are mended at the next keyframe', () => {
  let t = 0;
  const src = fakeSource(parse, { world: new FakeWorld({ spawnEvery: 1, life: 3 }), dropEvery: 4, now: () => t });
  const client = new NgeClient(src, { now: () => t, restDelayMs: 1 });
  const realSetInterval = globalThis.setInterval, realSetTimeout = globalThis.setTimeout;
  let stepFn = null, wholeAfterKeyframes = 0, partialSeen = 0;
  const ids = () => [...client.state.entities.values()].map((r) => r.id).sort();
  client.on('scene', (d) => {
    if (d.partial) partialSeen++;
    if (d.keyframe) { assert.equal(d.partial, false); assert.deepEqual(ids(), src.rows().map((r) => r.id).sort()); wholeAfterKeyframes++; }
  });
  globalThis.setTimeout = (fn) => { fn(); return 0; };
  globalThis.setInterval = (fn) => { stepFn = fn; return 0; };
  try {
    client.start();
    for (let i = 0; i < 950; i++) { t += 1 / 30; stepFn(); } // 31.7 s
  } finally {
    globalThis.setInterval = realSetInterval; globalThis.setTimeout = realSetTimeout;
  }
  assert.ok(src.sent.dropped >= 5, `dropped ${src.sent.dropped}`);
  assert.ok(client.counts.gaps >= 3 && partialSeen > 0, `gaps ${client.counts.gaps}`);
  assert.equal(wholeAfterKeyframes, 4); // 0, 10, 20, 30 s: whole again each time
  assert.equal(client.counts.errors, 0);
});

test('the engine source connects with delivery latest unless asked otherwise (docs/delivery.md)', () => {
  const made = [];
  const fake = {
    GraphClient: class {
      constructor(...args) { made.push(args); }
      addOutputCallback() {} addOpenedCallback() {} addClosedCallback() {} close() {}
    },
  };
  engineSource(fake, { host: 'h:8000', graph: 'view' });
  engineSource(fake, { host: 'h:8000', graph: 'view', delivery: 'all' });
  assert.deepEqual(made.filter((a) => a[1] === 'view'), [['h:8000', 'view', { delivery: 'latest' }], ['h:8000', 'view', { delivery: 'all' }]]);
  // and the twin that holds the whole scene, only read over REST
  assert.deepEqual(made.filter((a) => a[1] !== 'view').map((a) => a[1]), ['view_full', 'view_full']);
  made.length = 0;
  const s = engineSource(fake, { host: 'h:8000', graph: 'targets', fullGraph: null });
  assert.deepEqual(made.map((a) => a[1]), ['targets']);
  assert.equal(s.fetchWhole, undefined);
});

test('the engine source has no default graph: without `graph` it is an error and nothing connects', () => {
  const made = [];
  const fake = { GraphClient: class { constructor(...args) { made.push(args); } addOutputCallback() {} addOpenedCallback() {} addClosedCallback() {} close() {} } };
  assert.throws(() => engineSource(fake, { host: 'h:8000' }), TypeError);
  assert.throws(() => engineSource(fake), TypeError);
  assert.throws(() => engineSource(fake, { host: 'h:8000', graph: '' }), TypeError);
  assert.deepEqual(made, []);
});

// A GraphClient as the nonoha client's: one socket at a time; its open and close come later (as a browser's do), and
// a socket closed by close() still says closed afterwards.
function fakeSockets() {
  const sockets = [];
  const ports = new Map([['catalog', wire(catalogValues(FAKE_CATALOG))]]);
  class GraphClient {
    constructor(host, graph) { this.graph = graph; this.out = []; this.op = []; this.cl = []; this.socket = null; this.asked = []; }
    addOutputCallback(f) { this.out.push(f); } addOpenedCallback(f) { this.op.push(f); } addClosedCallback(f) { this.cl.push(f); }
    connect() { if (this.socket) return; this.socket = { state: 0 }; sockets.push(this.socket); }
    close() { const s = this.socket; if (!s) return; this.socket = null; if (s.state < 2) { s.state = 2; s.closeLater = true; } }
    get connected() { return this.socket?.state === 1; }
    async fetchOutputValues(port) { this.asked.push(port); return ports.get(port) ?? []; }
    // the test's hands: the newest socket opens, says something, or an old one's close arrives
    open() { this.socket.state = 1; for (const f of this.op) f(); }
    send(port, values) { for (const f of this.out) f({ portName: port, values }); }
    closeArrives(s) { s.closeLater = false; s.state = 3; for (const f of this.cl) f(true, 1005, ''); }
  }
  return { sockets, NonohaClient: { GraphClient, prepareEngine: async () => {} } };
}
const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));

test('the engine source connects again when started after stop, and values and the catalog come again', async () => {
  const { sockets, NonohaClient } = fakeSockets();
  const src = engineSource(NonohaClient, { host: 'h:8000', graph: 'g', fullGraph: null, reconnectDelay: () => 5, openTimeoutMs: 1000 });
  const client = new NgeClient(src, { restDelayMs: 5 });
  const status = [];
  client.on('status', (s) => status.push(s));
  const sig = (n) => wire(signalsValues(n, n, n / 10));
  client.start();
  await settle();
  src.client.open();
  src.client.send('signals', sig(1));
  await settle(20); // REST fills the catalog
  assert.deepEqual([client.counts.signals, client.counts.catalog], [1, 1]);
  client.stop();
  assert.deepEqual(status, ['open', 'closed']); // closed at once, from stop
  client.start();
  await settle();
  assert.equal(sockets.length, 2, 'a new socket after stop');
  // the first socket's close arrives only now: old news, it neither says closed nor cuts the new socket
  src.client.closeArrives(sockets[0]);
  await settle(20);
  assert.equal(src.client.socket, sockets[1]);
  assert.deepEqual(status, ['open', 'closed']);
  src.client.open();
  src.client.send('signals', sig(2));
  src.client.send('signals', sig(3));
  await settle(20);
  assert.equal(client.counts.signals, 3, 'signals come again');
  assert.equal(client.counts.catalog, 2, 'the catalog is asked for again over REST after the new open');
  assert.deepEqual(src.client.asked, ['catalog', 'scene', 'catalog', 'scene']);
  assert.deepEqual(status, ['open', 'closed', 'open']);
  // a cut of the socket now (not old news) is still a cut: it says closed and tries again
  src.client.closeArrives(sockets[1]);
  assert.deepEqual(status, ['open', 'closed', 'open', 'closed']);
  await settle(20);
  assert.equal(sockets.length, 3, 'tried again after the cut');
  client.stop();
  src.client.closeArrives(sockets[2]);
  await settle(20);
  assert.equal(sockets.length, 3, 'nothing after stop');
  assert.equal(client.counts.errors, 0);
});

test('the whole scene read when the socket opens makes a new end whole at once', async () => {
  let h;
  const calls = [];
  const client = new NgeClient({
    start(x) { h = x; },
    async fetchCurrent(p) { calls.push(p); return p === 'catalog' ? wire(catalogValues(FAKE_CATALOG)) : []; },
    async fetchWhole() { calls.push('whole'); return scene(7, [row(1, 0), row(2, 0)], { epoch: 1 }); },
    stop() {},
  }, { restDelayMs: 10 });
  client.start();
  h.opened();
  await new Promise((r) => setTimeout(r, 30));
  assert.deepEqual(calls, ['whole', 'catalog']); // the view's scene is not asked for: the whole one came
  assert.equal(client.state.partial, false);
  assert.equal(client.state.entities.size, 2);
  assert.equal(client.counts.whole, 1);
  // a change on top follows on
  h.output('scene', change(8, 7, [row(3, 0)]));
  assert.equal(client.state.partial, false);
});

test('a connection again to a PC that started again: the whole scene of the new run is kept when the new run\'s first signals come after it', async () => {
  let h, epoch = 1;
  const client = new NgeClient({
    start(x) { h = x; },
    async fetchCurrent(p) { return p === 'catalog' ? wire(catalogValues(FAKE_CATALOG)) : []; },
    async fetchWhole() { return scene(epoch === 1 ? 40 : 1, [row(epoch === 1 ? 1 : 7, 0)], { epoch }); },
    stop() {},
  }, { restDelayMs: 5 });
  client.start();
  h.opened();
  await settle(20);
  h.output('signals', wire(signalsValues(40, 900, 30)));
  assert.deepEqual([client.state.epoch, client.state.partial], [1, false]);
  // the PC stops and starts again: the socket closes, a new one opens; REST brings the new run's whole scene first
  h.closed();
  epoch = 2;
  h.opened();
  await settle(20);
  assert.deepEqual([client.state.epoch, client.state.partial, [...client.state.entities.keys()]], [2, false, [7]]);
  h.output('signals', wire(signalsValues(1, 3, 0.1))); // a smaller tick than the old run's: not a restart of this run
  assert.deepEqual([client.state.epoch, client.state.partial, client.state.rev], [2, false, 1]);
  h.output('scene', change(2, 1, [row(8, 0)], [], 2)); // a change of the new run follows on
  assert.deepEqual([client.state.partial, [...client.state.entities.keys()].sort()], [false, [7, 8]]);
  assert.equal(client.counts.errors, 0);
});

test('a world made again within one connection: its whole scene is kept when its first signals, the tick gone back, come after it', () => {
  const st = new SceneState();
  st.applySignals(wire(signalsValues(40, 900, 30)));
  st.applyScene(scene(40, [row(1, 0)], { epoch: 1 }));
  assert.equal(st.signals.tick, 900); // the first scene of a copy leaves the signals held
  // the world is made again: its whole scene comes first, then its signals, whose tick starts again
  st.applyScene(scene(1, [row(7, 0)], { epoch: 2 }));
  assert.equal(st.signals, null); // the signals held were the old world's
  st.applySignals(wire(signalsValues(1, 1, 0.02)));
  assert.deepEqual([st.epoch, st.partial, st.rev, [...st.entities.keys()]], [2, false, 1, [7]]);
  st.applySignals(wire(signalsValues(1, 2, 0.22)));
  assert.deepEqual([st.epoch, st.partial], [2, false]);
  // the other order (the signals first): the tick goes back with no scene of another epoch, so the copy forgets its
  // world; the whole scene that follows is taken, and the signals after it are the same world's
  st.applySignals(wire(signalsValues(1, 0, 0)));
  assert.deepEqual([st.epoch, st.partial, st.rev], [null, true, -1]);
  st.applyScene(scene(1, [row(9, 0)], { epoch: 3 }));
  assert.deepEqual([st.epoch, st.partial, st.signals.tick, [...st.entities.keys()]], [3, false, 0, [9]]);
  st.applySignals(wire(signalsValues(1, 1, 0.2)));
  assert.deepEqual([st.epoch, st.partial], [3, false]);
});

test('a whole scene that comes after newer changes is caught up with them (REST and the socket cross)', () => {
  const st = new SceneState();
  // the socket brings changes 11 and 12 before the REST reply (rev 10) is back
  st.applyScene(change(11, 10, [row(3, 0)], [id(1, 0)]));
  st.applyScene(change(12, 11, [row(4, 0)]));
  assert.equal(st.partial, true);
  const d = st.applyScene(scene(10, [row(1, 0), row(2, 0)]));
  assert.equal(d.applied, true);
  assert.equal(d.caughtUp, 2);
  assert.equal(st.partial, false);
  assert.equal(st.rev, 12);
  assert.deepEqual([...st.entities.keys()].sort(), [2, 3, 4]); // 1 went in 11; 2 from the whole one; 3, 4 from the changes
  assert.deepEqual(d.created.map((r) => r.index), [2]); // 3 and 4 were already drawn
  // a gap among the kept changes: no catching up, the next keyframe mends it
  const st2 = new SceneState();
  st2.applyScene(change(11, 10, [row(3, 0)]));
  st2.applyScene(change(13, 12, [row(4, 0)]));
  assert.equal(st2.applyScene(scene(10, [row(1, 0)])).applied, false);
  assert.equal(st2.partial, true);
  // another epoch's whole scene is taken as it is (the PC started again)
  assert.equal(st2.applyScene(scene(1, [row(9, 0)], { epoch: 2 })).applied, true);
  assert.equal(st2.partial, false);
  assert.deepEqual([...st2.entities.keys()], [9]);
});

test('without the twin (an older workspace) the copy waits for the keyframe as before', async () => {
  let h;
  const client = new NgeClient({ start(x) { h = x; }, async fetchCurrent() { return []; },
    async fetchWhole() { throw new Error('404'); }, stop() {} }, { restDelayMs: 5 });
  client.start();
  h.opened();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(client.counts.wholeMissing, 1);
  assert.equal(client.counts.errors, 0);
  assert.equal(client.state.partial, true);
});

// The one-file bundle for pages (static/nge-view.bundle.js, built by the plugin's web/): what a page imports is
// there, the parser in it reads the documented bytes, and it is up to date with the modules (when web/ is installed).
test('bundle: nge-view.bundle.js holds three.js parts, the client and the nge modules, and matches the sources', async (t) => {
  const distFile = path.join(staticDir, 'nge-view.bundle.js');
  const kit = await imp(distFile);
  for (const k of ['WebGLRenderer', 'Scene', 'Mesh', 'Group', 'Quaternion', 'MeshStandardMaterial', 'TorusGeometry', 'IcosahedronGeometry', 'GridHelper', 'AxesHelper'])
    assert.equal(typeof kit.THREE[k], 'function', k);
  assert.equal(typeof kit.NonohaClient.GraphClient, 'function');
  assert.equal(typeof kit.NgeClient, 'function');
  assert.equal(typeof kit.engineSource, 'function');
  const values = kit.NonohaClient.parsePortValuesBytes(new DataView(encodePortValues(sceneValues(5, [row(1, 0)])).buffer), 0)[0];
  const st = new kit.SceneState();
  const view = new kit.SceneView(kit.THREE, {});
  const first = st.applyScene(values);
  assert.equal(first.created.length, 1);
  view.apply(first, 0);
  view.apply(st.applyScene(wire(sceneValues(6, [row(1, 0), row(2, 0)]))), 0);
  assert.equal(view.activities.size, 2);
  const src = fs.readFileSync(distFile);
  assert.ok(!/https?:\/\/(cdn|unpkg|esm\.sh)/.test(src.toString('latin1')), 'no outside CDN in the bundle');
  const webDir = path.join(staticDir, '../../web');
  const esbuildDir = path.join(webDir, 'node_modules/esbuild');
  // not installed here: the freshness check is skipped, and says so (node --test counts it in "# skipped")
  if (!fs.existsSync(esbuildDir)) return t.skip('web/node_modules is missing: run npm ci in the plugin\'s web/');
  const { execFileSync } = await import('node:child_process');
  const before = src.toString('latin1');
  execFileSync(process.execPath, ['build.mjs'], { cwd: webDir, stdio: 'pipe' });
  assert.equal(fs.readFileSync(distFile).toString('latin1'), before, 'nge-view.bundle.js is stale: run npm run build in the plugin\'s web/ and commit');
});

// Waits before a new try: twice as long each time up to a cap, spread over [0.5, 1.5) of it, back to the first after an open
test('reconnectDelayMs grows, is capped and spread', async () => {
  const { reconnectDelayMs } = await imp(path.join(staticDir, 'nge-client.js'));
  assert.equal(reconnectDelayMs(0, { random: () => 0 }), 500);
  assert.equal(reconnectDelayMs(0, { random: () => 0.999 }), 1499);
  assert.equal(reconnectDelayMs(2, { random: () => 0.5 }), 4000);
  assert.equal(reconnectDelayMs(30, { random: () => 0.5 }), 8000);
  assert.equal(reconnectDelayMs(30, { random: () => 0.999 }), 11992);
});

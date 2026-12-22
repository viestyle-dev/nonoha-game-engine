// Run: node --test tests/js/editor.test.mjs   (Node 22; no browser, no engine)
// The scene editor page's keeper (static/editor/nge-editor.js) on a port that only writes down what is sent.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
// import() takes a URL: a bare Windows path (D:\...) reads as the scheme "d:"
const imp = (p) => import(pathToFileURL(path.join(here, p)).href);
const { EditorKeeper, seqMaker, fixtureEnd, listFolder, INSPECT_FORMAT, STEPS, bandOf, say, EDITOR_TEXT } = await imp('../../nonoha_game_engine/static/editor/nge-editor.js');
const { selectIds, undrawnIds, commonOf, sendable, treeRows, fieldsOf, fieldsKey, fieldValue, nameChoices, setOps, nameOps, parentOps, destroyOps, childOps, freeName, nameOf, parentChoices, modeOps, switchTo } = await imp('../../nonoha_game_engine/static/editor/panels.js');
const { pickFiles, dataLists, DATA_FOLDERS, fileOf, loadOps, placeOps, saveOps, prefabOps, reloadOps } = await imp('../../nonoha_game_engine/static/editor/data-panel.js');
const { pickedId, markedIds, drawnIds, strayMarks } = await imp('../../nonoha_game_engine/static/editor/view-panel.js');
const { Orbit } = await imp('../../nonoha_game_engine/static/nge-viewpoint.js');
const fixture = (f) => JSON.parse(fs.readFileSync(path.join(here, 'fixtures/editor', f), 'utf8'));

/** A keeper on a port whose outputs the test gives by hand. */
function keeperOnHand(seq = seqMaker()) {
  const port = fixtureEnd({});
  const k = new EditorKeeper({ port, seq });
  let h;
  port.start = (handlers) => { h = handlers; handlers.opened(); };
  k.start();
  return { k, port, out: (name, doc) => h.output(name, [typeof doc === 'string' ? doc : JSON.stringify(doc)]) };
}
const sentBundles = (port) => port.sent.filter(([p]) => p === 'edit').map(([, t]) => JSON.parse(t));

test('every bundle has a seq of its own, and two pages never make the same one', () => {
  const { k, port } = keeperOnHand(seqMaker({ now: () => 1000, random: () => 0.25 }));
  k.edit([{ op: 'mode', mode: 'run' }]);
  k.edit([{ op: 'mode', mode: 'edit' }]);
  k.edit([]);
  const seqs = sentBundles(port).map((b) => b.seq);
  assert.equal(new Set(seqs).size, 3);
  assert.deepEqual(sentBundles(port)[0].ops, [{ op: 'mode', mode: 'run' }]); // the form of a bundle: {seq, ops}
  // another page opened at the same moment differs by its random part
  const a = seqMaker({ now: () => 1000, random: () => 0.25 }), b = seqMaker({ now: () => 1000, random: () => 0.5 });
  assert.notEqual(a(), b());
  assert.notEqual(seqMaker().page, seqMaker().page);
});

test("a reply is matched by its seq; another page's reply (and the World's own, seq null) is dropped", async () => {
  const { k, port, out } = keeperOnHand();
  const p = k.edit([{ op: 'create', ref: 'a' }]);
  const [{ seq }] = sentBundles(port);
  const replies = [];
  k.on('reply', (r) => replies.push(r));
  out('edited', { seq: 'someone-else-1', ok: true, ids: { a: 9 }, errors: [] });
  out('edited', { seq: null, ok: true, ids: {}, errors: [] });
  assert.equal(replies.length, 0);
  out('edited', { seq, ok: false, ids: {}, errors: [{ op: 0, error: 'create: no' }] });
  const reply = await p;
  assert.equal(reply.seq, seq);
  assert.deepEqual(k.lastErrors, { seq, errors: [{ op: 0, error: 'create: no' }], step: null, skipped: [] }); // shown as they come
  assert.deepEqual(k.counts, { sent: 1, replies: 1, foreign: 2, bad: 0 });
  out('edited', { seq, ok: true, ids: {}, errors: [] }); // the same seq again is no longer ours
  assert.equal(k.counts.foreign, 3);
});

test('a world built again (a reply with epoch, or an inspect of another epoch) drops the selection and picks it again by name path', async () => {
  const { k, port, out } = keeperOnHand();
  const doc = fixture('inspect.json');
  out('inspect', doc);
  k.select([3]); // ground/car/wheel
  assert.deepEqual(JSON.parse(port.sent.at(-1)[1]), [3]);
  // the reply of a load replace: a new epoch
  const p = k.edit([{ op: 'load', path: 'scenes/a.scene.json', replace: true }]);
  out('edited', { seq: sentBundles(port)[0].seq, ok: true, ids: {}, errors: [], epoch: 7 });
  await p;
  assert.deepEqual(k.selected, []);
  // the new world's inspect: other IDs, the same names; the selection follows the name path
  const again = { ...doc, epoch: 7, entities: doc.entities.map((e) => ({ ...e, id: e.id + 100, parent: e.parent == null ? null : e.parent + 100 })), selected: {} };
  out('inspect', again);
  assert.deepEqual(k.selected, [103]);
  assert.deepEqual(JSON.parse(port.sent.at(-1)[1]), [103]);
  // an inspect of another epoch with no reply (built again by someone else): dropped as well
  k.select([104]); // no name on the way: cannot be picked again
  out('inspect', { ...again, epoch: 8 });
  assert.deepEqual(k.selected, []);
});

test('inspect is read: the entities, running, and the selected values', () => {
  const { k, out } = keeperOnHand();
  assert.equal(k.running, null);
  const doc = fixture('inspect.json');
  assert.equal(doc.format, INSPECT_FORMAT);
  out('inspect', doc);
  assert.equal(k.running, false);
  assert.equal(k.inspect.count, 7);
  assert.equal(k.inspect.entities.length, 6); // #6 (the parent of #7) is left out of the list
  assert.deepEqual(k.inspect.selected['2'].Kind, { kind: 'box' });
  out('inspect', { ...doc, running: true });
  assert.equal(k.running, true);
  out('inspect', { ...doc, format: 2 }); // a format this page does not know is not taken
  assert.equal(k.running, true);
  assert.equal(k.counts.bad, 1);
});

test('catalog is read: the types of the schema, the prefabs, the resource table', () => {
  const { k, out } = keeperOnHand();
  out('catalog', fixture('catalog.json'));
  assert.deepEqual(k.types.map(([n]) => n), ['Transform', 'Parent', 'Kind', 'Velocity']);
  assert.deepEqual(k.types[0][1].fields.pos, { dtype: 'float32', shape: [3], default: [0, 0, 0] });
  assert.equal(k.types[2][1].fields.kind.names, 'kinds');
  assert.deepEqual(k.prefabs, ['car', 'wheel']);
  assert.deepEqual(k.catalog.kinds, ['none', 'box', 'ball']);
});

test('an empty str on inspect (the graph is no longer hidden) clears what was shown', () => {
  const { k, out } = keeperOnHand();
  const shown = [];
  k.on('inspect', (d) => shown.push(d));
  out('inspect', fixture('inspect.json'));
  out('inspect', '');
  assert.equal(k.inspect, null);
  assert.equal(k.hidden, false);
  assert.equal(k.running, null);
  assert.equal(shown.at(-1), null);
});

// the panels (static/editor/panels.js): what they show and what they send, without the DOM

test('panels: the fields come from the schema (a f32[3] is three inputs, a scalar one)', () => {
  const catalog = fixture('catalog.json');
  const fs = fieldsOf(catalog.schema.Transform, catalog);
  assert.deepEqual(fs.map((f) => [f.field, f.count, f.names]), [['pos', 3, null], ['rot', 4, null], ['scale', 3, null]]);
  const [parent] = fieldsOf(catalog.schema.Parent, catalog);
  assert.deepEqual([parent.count, parent.int, parent.shape], [1, true, []]);
  assert.deepEqual(fieldValue(fs[0], ['1', ' 2.5', '-3']), [1, 2.5, -3]);
  assert.equal(fieldValue(parent, ['4']), 4);
  // not checked here: a text that is not a number is sent as it is (the World refuses it)
  assert.deepEqual(fieldValue(fs[0], ['1', 'x', '']), [1, 'x', '']);
  assert.deepEqual(fieldsOf(undefined, catalog), []);
});

test('panels: a field with names picks a name of the resource table', () => {
  const catalog = fixture('catalog.json');
  const [kind] = fieldsOf(catalog.schema.Kind, catalog);
  assert.equal(kind.names, 'kinds');
  assert.deepEqual(kind.options, ['none', 'box', 'ball']);
  assert.equal(kind.count, 1);
  assert.equal(fieldValue(kind, ['ball']), 'ball'); // the name is sent; the World turns it into its number
  assert.deepEqual(fieldsOf(catalog.schema.Kind, { ...catalog, kinds: undefined })[0].options, []); // no table: no names
});

test('panels: one select for every field with names (Animator.clip, Sound.clip): the resource table\'s names, the mixed and the unlisted', () => {
  const catalog = {
    anims: ['a', 'b'], sounds: ['s'],
    schema: {
      Animator: { fields: { clip: { dtype: 'uint16', shape: [], default: 0, names: 'anims' }, speed: { dtype: 'float32', shape: [], default: 1 } } },
      Sound: { fields: { clip: { dtype: 'uint16', shape: [], default: 0, names: 'sounds' } } },
    },
  };
  const t = (k, v = {}) => say({ 'editor.mixed': 'M', 'editor.not-listed': '{value}?' }, k, v);
  const [clip] = fieldsOf(catalog.schema.Animator, catalog);
  assert.deepEqual([clip.names, clip.options], ['anims', ['a', 'b']]);
  assert.deepEqual(fieldsOf(catalog.schema.Sound, catalog)[0].options, ['s']); // the same path for the sounds
  const plain = (c) => [c.value, c.options.map((o) => `${o.label}${o.disabled ? '!' : ''}`)];
  assert.deepEqual(plain(nameChoices(clip, 'b', false, t)), ['b', ['a', 'b']]);
  assert.deepEqual(plain(nameChoices(clip, 'b', true, t)), ['', ['M!', 'a', 'b']]); // values differ: shown, not pickable
  assert.deepEqual(plain(nameChoices(clip, 7, false, t)), ['', ['7?!', 'a', 'b']]); // a number not in the list stays shown
  assert.deepEqual(plain(nameChoices(clip, 'gone', false, t)), ['', ['gone?!', 'a', 'b']]);
  assert.deepEqual(plain(nameChoices({ ...clip, options: [] }, 0, false, t)), ['', ['0?!']]); // no list: nothing to pick
  // two selected entities with other clips: the field is mixed; picking a name is one set bundle with both IDs
  const inspect = { entities: [{ id: 1 }, { id: 2 }], selected: { 1: { Animator: { clip: 'a', speed: 1 } }, 2: { Animator: { clip: 'b', speed: 1 } } } };
  const { ids, types } = commonOf(inspect);
  assert.deepEqual(types, [['Animator', { values: { speed: 1 }, mixed: ['clip'] }]]);
  assert.ok(sendable(ids, ['b']));
  assert.deepEqual(setOps(ids, 'Animator', 'clip', fieldValue(clip, ['b'])), [{ op: 'set', ids: [1, 2], type: 'Animator', values: { clip: 'b' } }]);
  assert.notEqual(fieldsKey(inspect, catalog), fieldsKey(inspect, { ...catalog, anims: ['a', 'b', 'c'] })); // a new name: built again
});

test('panels: changing a field makes a set bundle', async () => {
  const { k, port, out } = keeperOnHand();
  out('catalog', fixture('catalog.json'));
  out('inspect', fixture('inspect.json'));
  const [pos] = fieldsOf(k.catalog.schema.Transform, k.catalog);
  const ops = setOps([2], 'Transform', 'pos', fieldValue(pos, ['0', '1.5', '0']));
  assert.deepEqual(ops, [{ op: 'set', ids: [2], type: 'Transform', values: { pos: [0, 1.5, 0] } }]);
  const p = k.edit(ops);
  const [sent] = sentBundles(port);
  assert.deepEqual(sent.ops, ops);
  out('edited', { seq: sent.seq, ok: false, ids: {}, errors: [{ op: 0, error: 'set: Transform.pos: bad' }] });
  assert.deepEqual((await p).errors, [{ op: 0, error: 'set: Transform.pos: bad' }]); // the errors as the World sent them
});

test('panels: the tree follows the parents, and an entity whose parent is left out is shown too', () => {
  const doc = fixture('inspect.json');
  const rows = treeRows(doc).map(({ entity: e, depth, outside }) => [e.id, e.name, depth, outside]);
  assert.deepEqual(rows, [
    [1, 'ground', 0, null], [2, 'car', 1, null], [3, 'wheel', 2, null], [4, null, 2, null],
    [5, 'light', 0, null],
    [7, 'pole', 0, 6], // its parent #6 is not in the list (left_out 1)
  ]);
  // a ring of parents is not lost
  const ring = { ...doc, entities: [{ id: 1, name: 'a', parent: 2 }, { id: 2, name: 'b', parent: 1 }] };
  assert.deepEqual(treeRows(ring).map((r) => [r.entity.id, r.depth]), [[1, 0], [2, 1]]);
  assert.deepEqual(treeRows(null), []);
});

test('panels: the switch makes a mode bundle from the state Inspect said', () => {
  const { k, port, out } = keeperOnHand();
  assert.equal(switchTo(k.running), null); // not known yet: nothing to ask
  out('inspect', fixture('inspect.json')); // running false
  k.edit(modeOps(switchTo(k.running)));
  out('inspect', { ...fixture('inspect.json'), running: true });
  k.edit(modeOps(switchTo(k.running)));
  assert.deepEqual(sentBundles(port).map((b) => b.ops), [[{ op: 'mode', mode: 'run' }], [{ op: 'mode', mode: 'edit' }]]);
});

test('data panel: the .scene.json and .prefab.json files are picked out of the listings', async () => {
  const data = fixture('data.json');
  assert.deepEqual(pickFiles(data.scenes, DATA_FOLDERS.scenes), ['level.scene.json', 'start.scene.json']);
  assert.deepEqual(pickFiles(data.prefabs, DATA_FOLDERS.prefabs), ['car.prefab.json', 'wheel.prefab.json']); // not a folder, .bak, nor a bare suffix
  assert.deepEqual(pickFiles(undefined, '.scene.json'), []);
  const lists = dataLists(data, ['car', 'tree']); // catalog.prefabs: a name with no file is listed once, file false
  assert.deepEqual(lists.scenes, [{ name: 'level', path: 'scenes/level.scene.json' }, { name: 'start', path: 'scenes/start.scene.json' }]);
  assert.deepEqual(lists.prefabs, [
    { name: 'car', path: 'prefabs/car.prefab.json', file: true },
    { name: 'tree', path: 'prefabs/tree.prefab.json', file: false },
    { name: 'wheel', path: 'prefabs/wheel.prefab.json', file: true },
  ]);
  // the fixed port lists them as the engine's REST would; a folder not in its JSON is a problem (it has no data folder
  // to look in: an empty folder is written as an empty listing)
  const port = fixtureEnd({ data });
  assert.deepEqual(await port.list('scenes'), data.scenes);
  await assert.rejects(port.list('sounds'));
});

test('data panel: on the engine a folder not made yet is an empty list, asked for by no request; other answers are problems', async () => {
  const answer = (status, body) => ({ ok: status < 300, status, json: async () => body, text: async () => JSON.stringify(body) });
  const engine = (routes) => {
    const asked = [];
    return { asked, get: async (p) => { asked.push(p); return routes[p] ?? answer(404, { detail: 'Not found' }); } };
  };
  const dir = (...entries) => answer(200, { type: 'directory', entries });
  // the data folder has prefabs/ and no scenes/: scenes is empty without asking for it, prefabs is read
  const e1 = engine({ '': dir({ name: 'prefabs', type: 'directory' }, { name: 'scenes', type: 'file' }), prefabs: dir({ name: 'car.prefab.json', type: 'file' }) });
  assert.deepEqual(await listFolder(e1.get, 'scenes'), { type: 'directory', path: 'scenes', entries: [] }); // a file named scenes is not the folder
  assert.deepEqual(pickFiles(await listFolder(e1.get, 'prefabs'), DATA_FOLDERS.prefabs), ['car.prefab.json']);
  assert.deepEqual(e1.asked, ['', '', 'prefabs']);
  // a graph with no data folder yet (the engine's 404 "Not found" for …/data/): empty too
  const e2 = engine({});
  assert.deepEqual((await listFolder(e2.get, 'scenes')).entries, []);
  assert.deepEqual(e2.asked, ['']);
  // the rest is a problem with its status: refused, hidden, broken, no such graph, and the folder gone between the reads
  for (const [status, detail] of [[401, 'Not signed in'], [403, 'This graph is hidden'], [500, 'Internal Server Error'], [404, 'Graph not found']]) {
    await assert.rejects(listFolder(engine({ '': answer(status, { detail }) }).get, 'scenes'), (e) => e.status === status && e.message === detail);
  }
  await assert.rejects(listFolder(engine({ '': dir({ name: 'scenes', type: 'directory' }) }).get, 'scenes'), (e) => e.status === 404);
  // an access refusal's detail is { reason, message }: the message is said
  await assert.rejects(listFolder(engine({ '': answer(403, { detail: { reason: 'hidden', message: 'This graph is hidden' } }) }).get, 'scenes'),
    (e) => e.status === 403 && e.message === 'This graph is hidden' && e.detail.reason === 'hidden');
  // a body that is not JSON is said as it came
  await assert.rejects(listFolder(async () => ({ ok: false, status: 502, text: async () => 'Bad Gateway' }), 'scenes'), (e) => e.message === 'Bad Gateway');
});

test('data panel: load bundles (added, under a parent, replacing the world) and placing a prefab', () => {
  const { k, port } = keeperOnHand();
  k.edit(loadOps('scenes/level.scene.json'));
  k.edit(loadOps('scenes/level.scene.json', { parent: 4 }));
  k.edit(loadOps('scenes/level.scene.json', { replace: true, parent: 4 })); // replacing has no parent
  k.edit(placeOps('wheel', 7)); // a prefab is placed with load (prefabs/<name>.prefab.json) under the selected entity
  k.edit(placeOps('wheel')); // nothing selected: at the top
  assert.deepEqual(sentBundles(port).map((b) => b.ops), [
    [{ op: 'load', path: 'scenes/level.scene.json' }],
    [{ op: 'load', path: 'scenes/level.scene.json', parent: 4 }],
    [{ op: 'load', path: 'scenes/level.scene.json', replace: true }],
    [{ op: 'load', path: 'prefabs/wheel.prefab.json', parent: 7 }],
    [{ op: 'load', path: 'prefabs/wheel.prefab.json' }],
  ]);
});

test('data panel: save bundles (the world, the selected tree as a prefab with root)', () => {
  assert.deepEqual(saveOps('scenes/a.scene.json'), [{ op: 'save', path: 'scenes/a.scene.json' }]);
  assert.deepEqual(saveOps('scenes/a.scene.json', 0), [{ op: 'save', path: 'scenes/a.scene.json', root: 0 }]); // ID 0 is an ID
  assert.equal(fileOf('scenes', ' start '), 'scenes/start.scene.json');
  assert.equal(fileOf('prefabs', 'car.prefab.json'), 'prefabs/car.prefab.json'); // the suffix is not added twice
  assert.equal(fileOf('scenes', '  '), null);
  assert.deepEqual(prefabOps('car', 7), [{ op: 'save', path: 'prefabs/car.prefab.json', root: 7 }]);
  assert.equal(prefabOps('car', null), null); // nothing selected: no bundle
  assert.equal(prefabOps('', 7), null); // no name: no bundle
});

test('data panel: the reload bundle, and its errors come back as the World says them', async () => {
  const { k, port, out } = keeperOnHand();
  const replied = k.edit(reloadOps());
  const [b] = sentBundles(port);
  assert.deepEqual(b.ops, [{ op: 'reload' }]);
  let shown = null;
  k.on('errors', (e) => { shown = e; });
  const errors = [{ op: 0, error: 'reload: the graph has no data folder' }];
  out('edited', { seq: b.seq, ok: false, ids: {}, errors });
  assert.deepEqual((await replied).errors, errors);
  assert.deepEqual(shown, { seq: b.seq, errors, step: null, skipped: [] });
});

test('view: the pressed point gives the ID of the entity still drawn there (idIndex), through its parents', () => {
  const big = (1 << 20) | 3; // index 3, version 1
  const activities = new Map([[2, { id: 2 }], [3, { id: big }]]);
  const car = { userData: { ngeId: 2 }, parent: null };
  const part = { userData: {}, parent: car }; // a part of what a maker made
  assert.equal(pickedId([{ object: { userData: {}, parent: null } }, { object: part }], activities), 2); // the grid and such are passed over
  assert.equal(pickedId([{ object: { userData: { ngeId: big }, parent: null } }], activities), big);
  assert.equal(pickedId([{ object: { userData: { ngeId: 3 }, parent: null } }], activities), null); // index 3 is drawn with another version
  assert.equal(pickedId([], activities), null);
});

test('view: a press becomes the select bundle the keeper sends (the entity alone, or nothing beside every entity)', () => {
  const { k, port, out } = keeperOnHand();
  out('inspect', fixture('inspect.json'));
  k.scene.applyScene(fixture('scene.json'));
  const hit = (id) => [{ object: { userData: { ngeId: id }, parent: null } }];
  const press = (hits) => k.select(selectIds(pickedId(hits, new Map([...k.scene.entities].map(([i, r]) => [i, { id: r.id }])))));
  press(hit(3));
  press([]);
  assert.deepEqual(port.sent.filter(([p]) => p === 'select'), [['select', '[3]'], ['select', '[]']]);
  assert.deepEqual(k.selected, []);
});

test("view: Inspect's selected is shown, and no longer once the epoch changes; what the view does not draw is marked", async () => {
  const { k, port, out } = keeperOnHand();
  const doc = fixture('inspect.json');
  k.receiveScene(fixture('scene.json'));
  out('inspect', doc);
  const shown = () => markedIds({ inspect: k.inspect, epoch: k.epoch, sceneEpoch: k.scene.epoch });
  assert.deepEqual(shown(), [2]);
  const done = k.edit([{ op: 'load', path: 'scenes/level.scene.json', replace: true }]);
  const seq = JSON.parse(port.sent.at(-1)[1]).seq;
  out('edited', { seq, ok: true, ids: {}, errors: [], epoch: doc.epoch + 1 });
  await done;
  assert.deepEqual(shown(), []); // the old inspect still names 2, but its IDs are of the old world
  out('inspect', { ...doc, epoch: doc.epoch + 1 });
  assert.deepEqual(shown(), []); // the scene is still of the old world
  assert.deepEqual(markedIds({ inspect: k.inspect, epoch: k.epoch, sceneEpoch: null }), [2]);
  // the scene draws #1, #2, #3: the listed #4, #5, #7 are marked in the tree (nothing while no scene came)
  const drawn = drawnIds(new Map([...k.scene.entities].map(([i, r]) => [i, { id: r.id }])));
  assert.deepEqual([...undrawnIds(doc, drawn)], [4, 5, 7]);
  assert.deepEqual([...undrawnIds(doc, drawnIds(new Map()))], []);
  // a selected one not drawn gets a mark at its world place (Inspect's values); one without it has none
  const sel = { ...doc, selected: { 2: doc.selected['2'], 4: { Transform: { pos: [0, 0, 0] }, LocalToWorld: { pos: [0.5, 1, 0] } }, 5: { Transform: { pos: [0, 0, 0] } } } };
  assert.deepEqual(strayMarks(sel, drawn, [2, 4, 5]), [{ id: 4, pos: [0.5, 1, 0] }]);
});

/** Send `ops` from a keeper that has the fixed catalog and inspect, and answer them with `reply` (ok by default). */
async function sentAndAnswered(k, port, out, ops, reply = {}) {
  const p = k.edit(ops);
  const sent = sentBundles(port).at(-1);
  out('edited', { seq: sent.seq, ok: true, ids: {}, errors: [], ...reply });
  return p;
}

test('undo and redo: the buttons send {op: undo} and {op: redo} with the page\'s by, and every bundle carries the same by', () => {
  const seq = seqMaker({ now: () => 1000, random: () => 0.25 });
  const { k, port } = keeperOnHand(seq);
  assert.equal(k.by, seq.page); // the page part of its seqs
  k.edit(nameOps([3], 'rim'));
  k.undo();
  k.redo();
  const sent = sentBundles(port);
  assert.deepEqual(sent.map((b) => b.ops), [nameOps([3], 'rim'), [{ op: 'undo' }], [{ op: 'redo' }]]);
  assert.deepEqual(sent.map((b) => b.by), [seq.page, seq.page, seq.page]);
  assert.ok(sent.every((b) => b.seq.startsWith(`${b.by}-`)));
  assert.notEqual(new EditorKeeper({ port: fixtureEnd({}) }).by, k.by); // another page has another by
  assert.deepEqual(STEPS, ['undo', 'redo']);
});

test('undo and redo: the counts of the replies turn the buttons on and off; a world built again has none', async () => {
  const { k, port, out } = keeperOnHand();
  const seen = [];
  k.on('history', (h) => seen.push({ ...h }));
  assert.deepEqual([k.canUndo, k.canRedo], [false, false]);
  await sentAndAnswered(k, port, out, nameOps([3], 'rim'), { undo: 1, redo: 0 });
  assert.deepEqual([k.canUndo, k.canRedo], [true, false]);
  await sentAndAnswered(k, port, out, [{ op: 'undo' }], { undone: k.nextSeq.page, undo: 0, redo: 1 });
  assert.deepEqual([k.canUndo, k.canRedo, k.history.redo], [false, true, 1]);
  out('edited', { seq: 'someone-else-1', ok: true, ids: {}, errors: [], undo: 5, redo: 5 }); // another page's counts
  assert.deepEqual(k.history, { undo: 0, redo: 1 });
  await sentAndAnswered(k, port, out, [{ op: 'select' }], { ok: false, errors: [{ op: 0, error: 'no' }] }); // no counts: kept
  assert.deepEqual(k.history, { undo: 0, redo: 1 });
  await sentAndAnswered(k, port, out, modeOps('run'), { epoch: 9 }); // built again: the reply has the epoch only
  assert.deepEqual(k.history, { undo: 0, redo: 0 });
  assert.deepEqual(seen, [{ undo: 1, redo: 0 }, { undo: 0, redo: 1 }, { undo: 0, redo: 0 }]);
});

test('undo and redo: a refused one keeps the counts the World sends and is marked as a step for the band', async () => {
  const { k, port, out } = keeperOnHand();
  await sentAndAnswered(k, port, out, nameOps([3], 'rim'), { undo: 1, redo: 0 });
  let shown = null;
  k.on('errors', (e) => { shown = e; });
  const errors = [{ op: 0, error: "undo of seq 'a-1': LocalTransform: no entity 3" }]; // an op of the item refused now
  const r = await sentAndAnswered(k, port, out, [{ op: 'undo' }], { ok: false, errors, skipped: [], undo: 1, redo: 0 });
  assert.equal(r.ok, false);
  assert.deepEqual(shown, { seq: r.seq, errors, step: 'undo', skipped: [] });
  assert.equal(k.canUndo, true); // the counts are the World's
  await sentAndAnswered(k, port, out, setOps([2], 'Kind', 'kind', 'x'), { ok: false, errors: [{ op: 0, error: 'bad' }], undo: 1, redo: 0 });
  assert.equal(shown.step, null); // another bundle's errors are shown whole
});

test('bandOf: skipped with no step (a bundle that was not only undo or redo) is said by its errors, the seqs in the title', () => {
  const t = (key, v) => `${key}${v?.seq ?? ''}`;
  assert.deepEqual(bandOf({ seq: 's', errors: [{ op: 1, error: 'bad' }], step: null, skipped: ['x-2'] }, t), { text: 'editor.errorss: bad', title: 'seq x-2; bad' });
});

test('undo and redo: the bundles the World dropped (skipped) are said on the band, with or without one undone below', async () => {
  const { k, port, out } = keeperOnHand();
  await sentAndAnswered(k, port, out, nameOps([3], 'rim'), { undo: 3, redo: 0 });
  const shown = [];
  k.on('errors', (e) => shown.push(e));
  // two dropped, the one below undone: ok, no errors, but the band says it
  const r1 = await sentAndAnswered(k, port, out, [{ op: 'undo' }], { undone: 'x-1', skipped: ['x-3', 'x-2'], undo: 0, redo: 1 });
  assert.deepEqual(shown, [{ seq: r1.seq, errors: [], step: 'undo', skipped: ['x-3', 'x-2'] }]);
  assert.deepEqual([k.canUndo, k.canRedo], [false, true]); // the counts are those after the drop
  const t = (key, values) => say({ 'editor.undo-skipped': '{n} dropped', 'editor.redo-skipped': 'r{n}' }, key, values);
  assert.deepEqual(bandOf(shown[0], t), { text: '2 dropped', title: 'seq x-3, x-2' });
  // a redo that dropped all it had: the World's words follow the seqs in the title
  const errors = [{ op: 0, error: 'redo: there is nothing to redo' }];
  const r2 = await sentAndAnswered(k, port, out, [{ op: 'redo' }], { ok: false, errors, skipped: ['x-1'], undo: 0, redo: 0 });
  assert.deepEqual(bandOf(shown[1], t), { text: 'r1', title: 'seq x-1; redo: there is nothing to redo' });
  assert.equal(shown[1].seq, r2.seq);
  // no skipped: a refused step is said shortly, other errors whole
  assert.deepEqual(bandOf({ seq: 's', errors, step: 'redo', skipped: [] }, (key) => key), { text: 'editor.redo-refused', title: errors[0].error });
  assert.deepEqual(bandOf({ seq: 's', errors: [{ op: 0, error: 'bad' }], step: null }, (key, v) => `${key}${v ? v.seq : ''}`), { text: 'editor.errorss: bad', title: 'bad' });
  assert.ok(EDITOR_TEXT.includes('editor.undo-skipped') && EDITOR_TEXT.includes('editor.redo-skipped'));
  await sentAndAnswered(k, port, out, [{ op: 'undo' }], { ok: false, errors: [{ op: 0, error: 'undo: there is nothing to undo' }], skipped: [], undo: 0, redo: 0 });
  assert.deepEqual(shown[2].skipped, []); // an empty skipped is not a drop
  await sentAndAnswered(k, port, out, [{ op: 'select' }], { ok: true }); // no errors, no skipped: nothing to say
  assert.equal(shown.length, 3);
});

test('entity panel: the bundles of the name field, the parent field, "make a child" and destroy', () => {
  assert.equal(nameOf('  rim '), 'rim');
  assert.equal(nameOf('   '), null); // an empty field takes the name off
  assert.deepEqual(nameOps([3], nameOf('')), [{ op: 'name', ids: [3], name: null }]);
  assert.deepEqual(parentOps([3], null), [{ op: 'parent', ids: [3], parent: null }]);
  assert.deepEqual(destroyOps([3]), [{ op: 'destroy', ids: [3] }]);
  // a child: create with a ref and the parent, then the name on the ref (create has no name)
  assert.deepEqual(childOps(2, 'entity'), [
    { op: 'create', ref: 'new', components: {}, parent: 2 },
    { op: 'name', ids: ['new'], name: 'entity' },
  ]);
  assert.deepEqual(childOps(null, null), [{ op: 'create', ref: 'new', components: {} }]); // at the top, no name
  assert.deepEqual(childOps(0, 'a', 'b')[0].parent, 0); // ID 0 is an ID
});

test('entity panel: a new name is free among the listed siblings, and the parents offered make no loop', () => {
  const doc = fixture('inspect.json');
  assert.equal(freeName(doc, 2, 'wheel'), 'wheel2'); // car has a wheel
  assert.equal(freeName(doc, 3, 'wheel'), 'wheel'); // the wheel has no child
  assert.equal(freeName({ entities: [{ id: 1, name: 'entity', parent: null }, { id: 2, name: 'entity2', parent: null }] }, null), 'entity3');
  // car (#2): not itself nor what is under it (wheel #3, #4); the top first
  assert.deepEqual(parentChoices(doc, 2, 'top').map((c) => c.id), [null, 1, 5, 7]);
  // pole (#7): its parent #6 is left out of the list, and is offered where it is
  assert.deepEqual(parentChoices(doc, 7).map((c) => c.id), [null, 1, 2, 3, 4, 5, 6]);
  assert.equal(parentChoices(doc, 7).at(-1).label, '#6');
  assert.deepEqual(parentChoices(null, 1), [{ id: null, label: '—' }]);
});

test("entity panel: the page's bundles carry the page's by, and the World's reply gives the child's ID by its ref", async () => {
  const { k, port, out } = keeperOnHand();
  out('inspect', fixture('inspect.json'));
  const r = await sentAndAnswered(k, port, out, childOps(2, freeName(k.inspect, 2)), { ids: { new: 9 }, undo: 1, redo: 0 });
  const sent = sentBundles(port).at(-1);
  assert.equal(sent.by, k.by);
  assert.deepEqual(sent.ops[1], { op: 'name', ids: ['new'], name: 'entity' });
  assert.equal(r.ids.new, 9); // the page selects it (index.html)
  await sentAndAnswered(k, port, out, destroyOps([9]), { undo: 0, redo: 0 }); // destroy empties the World's history
  assert.equal(k.canUndo, false);
});

test('panels: an inspect that only changes values keeps the fields (the same key); another entity, type or schema builds them again', () => {
  const catalog = fixture('catalog.json');
  const doc = fixture('inspect.json');
  const key = fieldsKey(doc, catalog);
  const moved = structuredClone(doc);
  moved.selected['2'].Transform.pos = [3, 0.5, 0];
  moved.tick = 43;
  assert.equal(fieldsKey(moved, catalog), key); // the inputs stay, what is typed and where stays
  const other = structuredClone(doc);
  other.selected = { 3: { Transform: doc.selected['2'].Transform } };
  assert.notEqual(fieldsKey(other, catalog), key);
  const lessTypes = structuredClone(doc);
  delete lessTypes.selected['2'].Velocity;
  assert.notEqual(fieldsKey(lessTypes, catalog), key);
  const schema = structuredClone(catalog);
  schema.schema.Transform.fields.extra = { dtype: 'float32', shape: [] };
  assert.notEqual(fieldsKey(doc, schema), key);
  assert.notEqual(fieldsKey(null, catalog), key);
});

/** Inspect's doc with two entities selected: car (#2) and wheel (#3); they share Transform (scale the same, pos not)
 * and Kind (different kinds); only car has Velocity. */
function twoSelected() {
  const doc = fixture('inspect.json');
  doc.selected['3'] = { Transform: { pos: [0.4, 0, 0.3], rot: [0, 0, 0, 1], scale: [1, 1, 1] }, Parent: { parent: 2 }, Kind: { kind: 'ball' } };
  return doc;
}

test('many selected: Shift (or Cmd, Ctrl) on a row adds or takes off one; a plain press is the entity alone', () => {
  const { k, port, out } = keeperOnHand();
  out('inspect', fixture('inspect.json'));
  const press = (id, add) => k.select(selectIds(id, k.selected, add));
  press(2, false);
  press(3, true); // added
  press(5, true);
  press(3, true); // taken off
  assert.deepEqual(k.selected, [2, 5]);
  press(null, true); // beside every entity with Shift: the selection stays
  assert.deepEqual(k.selected, [2, 5]);
  press(1, false);
  assert.deepEqual(port.sent.filter(([p]) => p === 'select').map(([, t]) => t), ['[2]', '[2,3]', '[2,3,5]', '[2,5]', '[2,5]', '[1]']);
});

test('many selected: the fields are the types every selected entity has', () => {
  const doc = twoSelected();
  const { ids, types } = commonOf(doc);
  assert.deepEqual(ids, [2, 3]);
  assert.deepEqual(types.map(([type]) => type), ['Transform', 'Parent', 'Kind']); // Velocity is car's only
  assert.deepEqual(commonOf(fixture('inspect.json')).types.map(([type]) => type), ['Transform', 'Parent', 'Kind', 'Velocity']);
  const catalog = fixture('catalog.json');
  assert.notEqual(fieldsKey(doc, catalog), fieldsKey(fixture('inspect.json'), catalog)); // the panel is built again
  assert.deepEqual(commonOf(null), { ids: [], types: [] });
});

test('many selected: a field whose values differ is empty, the ones they share keep their value', () => {
  const doc = twoSelected();
  const of = (type) => commonOf(doc).types.find(([x]) => x === type)[1];
  assert.deepEqual(of('Transform'), { values: { rot: [0, 0, 0, 1], scale: [1, 1, 1] }, mixed: ['pos'] });
  assert.deepEqual(of('Kind'), { values: {}, mixed: ['kind'] });
  assert.deepEqual(of('Parent'), { values: {}, mixed: ['parent'] });
  // one entity has nothing mixed
  assert.deepEqual(commonOf(fixture('inspect.json')).types[0][1].mixed, []);
  // an empty input of a mixed field is not sent with many selected (it would write '' to every one)
  assert.equal(sendable([2, 3], ['', '1', '0']), false);
  assert.equal(sendable([2, 3], ['0', '1', '0']), true);
  assert.equal(sendable([2], ['', '1', '0']), true); // one entity: the World says what is wrong, as before
});

test('many selected: a change is one set bundle with every selected ID, and the parent and destroy are one bundle each', () => {
  const { k, port, out } = keeperOnHand();
  out('catalog', fixture('catalog.json'));
  out('inspect', twoSelected());
  const { ids } = commonOf(k.inspect);
  const [, , scale] = fieldsOf(k.catalog.schema.Transform, k.catalog);
  k.edit(setOps(ids, 'Transform', 'scale', fieldValue(scale, ['2', '2', '2'])));
  k.edit(parentOps(ids, 1));
  k.edit(destroyOps(ids));
  const sent = sentBundles(port);
  assert.equal(sent.length, 3);
  assert.deepEqual(sent[0].ops, [{ op: 'set', ids: [2, 3], type: 'Transform', values: { scale: [2, 2, 2] } }]);
  assert.deepEqual(sent[1].ops, [{ op: 'parent', ids: [2, 3], parent: 1 }]);
  assert.deepEqual(sent[2].ops, [{ op: 'destroy', ids: [2, 3] }]);
  assert.ok(sent.every((b) => b.by === k.by));
  // the parents offered to both: none of them nor under one (#4 is under car)
  assert.deepEqual(parentChoices(k.inspect, ids).map((c) => c.id), [null, 1, 5, 7]);
});

test('view: a drag of more than 4 px turns the camera and selects nothing; a press does not turn it', () => {
  const camera = { at: null, look: null, position: { set(...p) { camera.at = p; } }, lookAt(...p) { camera.look = p; } };
  const orbit = new Orbit();
  orbit.fit([1, 0, 0], 2);
  orbit.place(camera);
  const before = camera.at;
  const picks = [];
  const pointer = (moves) => {
    orbit.down(100, 100);
    for (const [x, y] of moves) if (orbit.move(x, y)) orbit.place(camera);
    const [x, y] = moves.at(-1) ?? [100, 100];
    if (orbit.up(x, y)) picks.push('press');
  };
  pointer([[102, 101], [102, 102]]); // within 4 px: a press
  assert.deepEqual(picks, ['press']);
  assert.deepEqual(camera.at, before);
  pointer([[104, 100], [120, 90], [140, 80]]); // beyond 4 px: a drag
  assert.deepEqual(picks, ['press']); // no second press: nothing selected
  assert.notDeepEqual(camera.at, before);
  assert.deepEqual(camera.look, [1, 0, 0]); // it turns about the point it looks at
  const r = Math.hypot(...camera.at.map((v, i) => v - [1, 0, 0][i]));
  assert.ok(Math.abs(r - orbit.r) < 1e-9);
  orbit.wheel(-200); // the wheel brings it near
  assert.ok(orbit.r < r);
});


// data-panel.js — the scene editor page's panel of the data folder: the scenes and prefabs in it, and the bundles that
// read them (load, as added or replacing the world), place a prefab, save (the world, or the selected entity as a
// prefab) and read the resources again (reload). The DOM is built here; the keeper (nge-editor.js) stays without it.
//
// Like panels.js, a part without the DOM (what to show, what to send: dataLists, pickFiles, loadOps, placeOps,
// saveOps, prefabOps, reloadOps; the tests use these) and a part that builds the DOM from it (drawData).
//
// - The lists come from the engine's REST of the graph's data folder (the World's data folder is its graph's):
//   GET …/data/scenes/ and …/data/prefabs/ give { type: 'directory', entries: [{ name, type }] }. The page reads them
//   with the port's `list(folder)` (on the engine: nge-editor.js listFolder through the client's engineFetch, which
//   holds the token). A folder not made yet is an empty list (the World makes it on the first save into it); only a
//   listing that cannot be read (401, 403, 500, …) is the panel's problem.
// - Paths are of the data folder, as the ops take them: scenes/<name>.scene.json, prefabs/<name>.prefab.json.
//   A prefab named N (catalog.prefabs) is prefabs/N.prefab.json (requests.py PREFAB_FOLDER); the page makes the path.
// - Placing a prefab is op load with `parent` (the selected entity, or none: at the top). Values and paths are not
//   checked here: the World checks them and the reply's `errors` are shown as they come (the keeper's 'errors').
// - Words: keys only (in the keeper's EDITOR_TEXT); the page passes `t(key, values)`.

export const DATA_FOLDERS = Object.freeze({ scenes: '.scene.json', prefabs: '.prefab.json' });

/** The names of the files in a listing (`{ entries }` or a list of entries) that end with `suffix`, sorted. */
export function pickFiles(listing, suffix) {
  const entries = Array.isArray(listing) ? listing : listing?.entries;
  if (!Array.isArray(entries)) return [];
  return entries
    .filter((e) => e && e.type === 'file' && typeof e.name === 'string' && e.name.endsWith(suffix) && e.name.length > suffix.length)
    .map((e) => e.name)
    .sort();
}

/** The path of the prefab named `name` in the data folder. */
export const prefabPath = (name) => `prefabs/${name}${DATA_FOLDERS.prefabs}`;

/** What the panel shows: { scenes: [{ name, path }], prefabs: [{ name, path, file }] } from the two listings and the
 * catalog's prefab names. A prefab is listed once; `file` is false for a name the catalog has but the folder not. */
export function dataLists({ scenes, prefabs } = {}, catalogPrefabs = []) {
  const strip = (f, s) => f.slice(0, -s.length);
  const sceneRows = pickFiles(scenes, DATA_FOLDERS.scenes).map((f) => ({ name: strip(f, DATA_FOLDERS.scenes), path: `scenes/${f}` }));
  const files = new Set(pickFiles(prefabs, DATA_FOLDERS.prefabs).map((f) => strip(f, DATA_FOLDERS.prefabs)));
  const names = [...new Set([...files, ...catalogPrefabs.filter((n) => typeof n === 'string')])].sort();
  return { scenes: sceneRows, prefabs: names.map((name) => ({ name, path: prefabPath(name), file: files.has(name) })) };
}

/** The file name a typed name makes in a folder: the suffix added when it is not there; null for an empty name. */
export function fileOf(folder, text) {
  const s = String(text ?? '').trim();
  const suffix = DATA_FOLDERS[folder];
  if (!s || !suffix) return null;
  return `${folder}/${s.endsWith(suffix) ? s : s + suffix}`;
}

/** One bundle reading the file `path`: added to the world (under `parent` when given) or, with `replace`, the world
 * built again from it (no parent then: the World refuses both). */
export function loadOps(path, { replace = false, parent = null } = {}) {
  const op = { op: 'load', path };
  if (replace) op.replace = true;
  else if (parent != null) op.parent = parent;
  return [op];
}

/** One bundle placing the prefab named `name` under `parent` (the selected entity; null: at the top). */
export function placeOps(name, parent = null) {
  return loadOps(prefabPath(name), { parent });
}

/** One bundle writing the world to `path`, or only the tree under `root` (an ID) when given. */
export function saveOps(path, root = null) {
  const op = { op: 'save', path };
  if (root != null) op.root = root;
  return [op];
}

/** One bundle writing the tree under `root` as the prefab named by `text` (null without a name or a root). */
export function prefabOps(text, root) {
  const path = fileOf('prefabs', text);
  return path && root != null ? saveOps(path, root) : null;
}

/** One bundle reading the resources and the prefabs' files again. */
export function reloadOps() {
  return [{ op: 'reload' }];
}

const el = (doc, tag, props = {}, kids = []) => {
  const n = doc.createElement(tag);
  for (const [k, v] of Object.entries(props)) if (k === 'class') n.className = v; else n[k] = v;
  n.append(...kids);
  return n;
};

/** Draw the panel into `box`. lists: dataLists(…) (or null while not read); problem: why the lists cannot be read (or
 * null); selected: the selected entity's ID (or null); send(ops); refresh() reads the lists again. */
export function drawData(box, lists, { problem = null, selected = null, send, refresh, t }) {
  const d = box.ownerDocument;
  const button = (key, onclick, props = {}) => el(d, 'button', { type: 'button', textContent: t(key), onclick, ...props });
  const parts = [];
  if (problem) parts.push(el(d, 'p', { class: 'dim', textContent: t('editor.data.cannot-list', { problem }) }));

  const row = (name, actions) => el(d, 'li', { class: 'file' }, [el(d, 'span', { textContent: name }), el(d, 'span', { class: 'acts' }, actions)]);
  parts.push(el(d, 'h3', { textContent: t('editor.data.scenes', { n: lists?.scenes.length ?? 0 }) }));
  parts.push(el(d, 'ul', {}, (lists?.scenes ?? []).map((s) => row(s.name, [
    button('editor.data.add', () => send(loadOps(s.path))),
    button('editor.data.replace', () => send(loadOps(s.path, { replace: true }))),
  ]))));
  parts.push(el(d, 'h3', { textContent: t('editor.data.prefabs', { n: lists?.prefabs.length ?? 0 }) }));
  parts.push(el(d, 'ul', {}, (lists?.prefabs ?? []).map((p) => row(p.name, [
    button(selected == null ? 'editor.data.place' : 'editor.data.place-under', () => send(placeOps(p.name, selected))),
  ]))));

  // the name being typed stays when the panel is drawn again (a selection, the lists read again)
  const name = el(d, 'input', { type: 'text', placeholder: t('editor.data.name'), value: box.querySelector('.save input')?.value ?? '' });
  const save = () => { const path = fileOf('scenes', name.value); if (path) send(saveOps(path)); };
  const prefab = () => { const ops = prefabOps(name.value, selected); if (ops) send(ops); };
  parts.push(el(d, 'div', { class: 'save' }, [
    name,
    button('editor.data.save', save),
    button('editor.data.make-prefab', prefab, { disabled: selected == null }),
  ]));
  parts.push(el(d, 'div', { class: 'acts' }, [
    button('editor.data.reload', () => send(reloadOps())),
    button('editor.data.refresh', refresh),
  ]));
  box.replaceChildren(...parts);
}

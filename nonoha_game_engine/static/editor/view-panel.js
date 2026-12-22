// view-panel.js — the scene editor page's view: the World's whole scene (scene_full, kept by the keeper in a SceneState)
// drawn with the SceneView of nge-three.js, an entity picked by pressing it, the selected ones shown, the camera turned
// by dragging and brought near by the wheel. The DOM and WebGL are used here only; the keeper (nge-editor.js) stays
// without them.
//
// Like panels.js and data-panel.js, a part without the DOM (what was pressed, what to show: pickedId, markedIds,
// drawnIds, strayMarks; the tests use these) and a part that draws (drawView). How the camera turns is the page's one
// viewpoint part (../nge-viewpoint.js: Orbit and bindViewpoint), shared with the host page. What a press
// selects is panels.js selectIds (one rule for the tree and the view).
//
// - Drawing is the SceneView's (one drawer for every page): kinds are drawn by the makers
//   registered for them, or the SceneView's box. The view draws what the scene has (the World's scene form decides
//   which entities); an entity it does not draw is marked in the tree (drawnIds, panels.js undrawnIds), and when such an
//   entity is selected a small mark is drawn at its world place (strayMarks: Inspect's values of it).
// - The camera: a drag of more than 4 px turns it about the point it looks at (Orbit; a drag is not a press, so it
//   selects nothing), the wheel brings it near or takes it away (nge-viewpoint.js; no OrbitControls in the vendored
//   three.js). The keys do not walk here. Moving an entity by holding it is not here: values are changed in the fields.
// - The selected entity is shown from Inspect's `selected`, as the fields and the data folder panel show it, and only
//   while the IDs are of the world the page knows (a world built again has other IDs: the mark goes at once, and comes
//   back when Inspect says the entity picked again by name path).
// - Words: keys only (the keeper's EDITOR_TEXT); the page passes `t(key, values)`.

import { idIndex } from '../nge-client.js';
import { Orbit, bindViewpoint } from '../nge-viewpoint.js';

/** The ID of what was pressed: `hits` are the raycaster's (nearest first, { object }), `activities` the SceneView's
 * (index -> { id }). The first hit whose object (or a parent of it) is an entity that is still drawn; null when none. */
export function pickedId(hits, activities) {
  for (const hit of hits ?? []) {
    for (let o = hit.object; o; o = o.parent) {
      const id = o.userData?.ngeId;
      if (id === undefined) continue;
      return activities.get(idIndex(id))?.id === id ? id : null;
    }
  }
  return null;
}

/** The IDs the SceneView draws (its activities): null while it has none (no scene came: nothing is marked undrawn). */
export function drawnIds(activities) {
  return activities?.size ? new Set([...activities.values()].map((a) => a.id)) : null;
}

/** Where Inspect places a selected entity in the world: the type and field of its world place in Inspect's values. */
export const WORLD_PLACE = Object.freeze(['LocalToWorld', 'pos']);

/** The marks for selected entities the view does not draw: [{ id, pos }] from Inspect's values (WORLD_PLACE); one
 * without them has no mark (it is marked in the tree only). `drawn` as drawnIds (null: no scene yet, no mark). */
export function strayMarks(inspect, drawn, ids) {
  if (!inspect?.selected || drawn == null) return [];
  const out = [];
  for (const id of ids) {
    if (drawn.has(id)) continue;
    const pos = inspect.selected[String(id)]?.[WORLD_PLACE[0]]?.[WORLD_PLACE[1]];
    if (Array.isArray(pos) && pos.length === 3 && pos.every(Number.isFinite)) out.push({ id, pos });
  }
  return out;
}

/** The IDs to show as selected: Inspect's `selected`, while its epoch is the keeper's (the world the page knows) and,
 * once a scene came, the scene's. [] otherwise. */
export function markedIds({ inspect, epoch, sceneEpoch = null }) {
  if (!inspect?.selected || inspect.epoch !== epoch) return [];
  if (sceneEpoch !== null && sceneEpoch !== inspect.epoch) return [];
  return Object.keys(inspect.selected).map(Number);
}

/** Draw the view into `el` (an element of the page). THREE is passed in (the page's import map names the file).
 * pick(id | null, add): a press (add: Shift, Cmd or Ctrl held). Returns { apply(diff, epoch), mark(ids, inspect),
 * setCatalog(catalog), empty(text), drawn(), orbit, view } (view: the SceneView; drawn(): drawnIds of it). Without WebGL the element says `t('editor.view.no-scene')` and nothing is drawn. */
export function drawView(el, THREE, SceneView, { pick, t }) {
  el.textContent = '';
  const note = document.createElement('div');
  note.className = 'view-note';
  el.append(note);
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch (e) {
    note.textContent = `${t('editor.view.no-scene')} (${e.message ?? e})`;
    return { apply() {}, mark() {}, setCatalog() {}, empty() {}, drawn: () => null, orbit: null, view: null };
  }
  renderer.setPixelRatio(globalThis.devicePixelRatio ?? 1);
  el.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x161925);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(3, 6, 4);
  scene.add(sun);
  const grid = new THREE.GridHelper(10, 20, 0x3d4565, 0x262a3a);
  scene.add(grid);
  const root = new THREE.Group();
  scene.add(root);
  const view = new SceneView(THREE, { root, smoothS: 0.25 });
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
  const marks = new Map(); // id -> BoxHelper
  const strays = new THREE.Group(); // the marks of selected entities the view does not draw
  scene.add(strays);
  const strayGeometry = new THREE.OctahedronGeometry(1);
  const strayMaterial = new THREE.MeshBasicMaterial({ color: 0xffd24a, depthTest: false, transparent: true, opacity: 0.85 });
  const orbit = new Orbit();
  const box = new THREE.Box3();
  let fitted = false;
  let shownEpoch = null;

  const resize = () => {
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  const place = () => {
    orbit.place(camera);
    camera.near = orbit.r / 100; camera.far = orbit.r * 10;
    camera.updateProjectionMatrix();
  };
  // the camera looks at every entity from above and in front; then the drags and the wheel move it (Orbit)
  const fit = () => {
    root.updateMatrixWorld(true);
    box.setFromObject(root);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3());
    orbit.fit([c.x, c.y, c.z], box.getSize(new THREE.Vector3()).length() / 2, camera.fov);
    place();
    grid.position.y = box.min.y;
    fitted = true;
  };

  const ray = new THREE.Raycaster();
  const at = new THREE.Vector2();
  const canvas = renderer.domElement;
  bindViewpoint(canvas, orbit, {
    changed: place,
    press: (e) => { // a drag turned the camera: it is not a press
      const r = canvas.getBoundingClientRect();
      at.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(at, camera);
      pick(pickedId(ray.intersectObjects(root.children, true), view.activities), Boolean(e.shiftKey || e.metaKey || e.ctrlKey));
    },
  });

  new ResizeObserver(resize).observe(el);
  resize();
  const t0 = performance.now();
  renderer.setAnimationLoop(() => {
    view.frame(null, (performance.now() - t0) / 1000);
    for (const helper of marks.values()) helper.update();
    strays.children.forEach((m) => m.scale.setScalar(orbit.r * 0.015)); // the same size on the screen, near or far
    renderer.render(scene, camera);
  });

  const mark = (ids, inspect = null) => {
    strays.clear();
    for (const { pos } of strayMarks(inspect, drawnIds(view.activities), ids)) {
      const m = new THREE.Mesh(strayGeometry, strayMaterial);
      m.position.set(...pos);
      m.renderOrder = 10;
      strays.add(m);
    }
    const want = new Set(ids);
    for (const [id, helper] of marks) {
      const a = view.activities.get(idIndex(id));
      if (!want.has(id) || !a || a.id !== id || helper.object !== a.object) { scene.remove(helper); helper.dispose(); marks.delete(id); }
    }
    for (const id of want) {
      const a = view.activities.get(idIndex(id));
      if (marks.has(id) || !a || a.id !== id) continue;
      const helper = new THREE.BoxHelper(a.object, 0xffd24a);
      scene.add(helper);
      marks.set(id, helper);
    }
  };

  return {
    view,
    orbit,
    drawn: () => drawnIds(view.activities),
    apply(diff, epoch) {
      view.apply(diff, (performance.now() - t0) / 1000);
      note.textContent = view.activities.size ? '' : t('editor.view.no-scene');
      // the camera is placed for the first scene of each world (not on each change: scene_full is always whole)
      if (!fitted || epoch !== shownEpoch) { shownEpoch = epoch; view.frame(null, Infinity); fit(); }
    },
    mark,
    setCatalog(catalog) { view.setCatalog(catalog); },
    empty() { note.textContent = t('editor.view.no-scene'); },
  };
}

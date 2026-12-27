# The browser modules

ES modules in `nonoha_game_engine/static/`, served by the engine under `/plugins/nonoha_game_engine/static/`. They receive
the values described in [delivery.md](delivery.md), draw them with three.js and play the sounds.

```mermaid
flowchart LR
  S["source<br/>engineSource or your own"] -->|values| C["NgeClient"]
  C -->|"scene diffs, catalog"| V["SceneView"]
  C -->|"sounds, catalog"| P["SoundPlayer"]
  C -->|"pcNow()"| V
  C -->|"pcNow()"| P
```

## A page of your own

Import everything from the bundle:

```html
<canvas id="view"></canvas>
<script type="module">
  import { THREE, NonohaClient, NgeClient, engineSource, SceneView }
    from '/plugins/nonoha_game_engine/static/nge-view.bundle.js';

  const now = () => performance.now() / 1000;
  const client = new NgeClient(engineSource(NonohaClient, { graph: 'face' }), { now });

  const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('view') });
  renderer.setSize(innerWidth, innerHeight);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x223344, 1.2));
  const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.01, 100);
  camera.position.set(1, 1, 2);
  camera.lookAt(0, 0, 0);

  const view = new SceneView(THREE);
  scene.add(view.root);
  client.on('catalog', (catalog) => view.setCatalog(catalog));
  client.on('scene', (diff) => view.apply(diff, now()));
  client.on('error', (error) => console.error(error));
  client.start();

  renderer.setAnimationLoop(() => {
    view.frame(client.pcNow(), now());
    renderer.render(scene, camera);
  });
</script>
```

The exports of `nge-view.bundle.js`:

| From | Exports |
| --- | --- |
| three.js 0.187.0 | `THREE` (a subset; the list is in [`web/nge-view-entry.js`](../web/nge-view-entry.js)) |
| nonoha-client-js 1.2.0 | `NonohaClient` |
| `nge-client.js` | `NgeClient`, `engineSource`, `SceneState`, `ClockSync` |
| `nge-three.js` | `SceneView`, `envelope`, `boxMaker`, `hueOf` |
| `nge-audio.js` | `readSounds`, `SoundState`, `SoundPlayer`, `connectSounds`, `beepMaker`, `SOUND_FORMAT`, `SOUND_TEXT` |

The modules can also be imported one by one. `nge-host.js` (every tick), `nge-viewpoint.js` (moving a camera with pointer
and keys) and `nge-fake-source.js` (a source without an engine, for tests) are not in the bundle.

## Receiving: NgeClient

`new NgeClient(source, { now, restDelayMs = 300 })`. `now()` gives local seconds (default `performance.now() / 1000`).

| Member | Meaning |
| --- | --- |
| `start()`, `stop()` | Connect, disconnect. `start()` after `stop()` connects again |
| `on(event, fn)` | Listen; returns the client |
| `pcNow()` | The world's `now`, estimated from `signals`; `null` before the first |
| `state` | The local copy, a `SceneState`: `entities` (index to row), `epoch`, `rev`, `partial`, `catalog`, `signals` |
| `counts` | Numbers of messages, gaps and errors, for debugging |

| Event | Argument |
| --- | --- |
| `scene` | The diff: `created`, `removed`, `updated` (rows), and `keyframe`, `rev`, `partial` |
| `signals` | `rev`, `tick`, `time`, `globals` (16 numbers) |
| `catalog` | The parsed JSON |
| `sounds` | The values of the table as they came |
| `status` | `'open'` or `'closed'` |
| `error` | An `Error`: a value that could not be read, or a request that failed |

A row has `id`, `index`, `version`, `kind`, `flags`, `t0`, `duration`, `pos`, `rot`, `scale` and `params`, in real units
(not steps).

When the connection opens, the client reads the whole scene from the source (`fetchWhole`). After `restDelayMs` it asks
for the catalog and the scene if they have not come, and for `sounds` if something listens to it. A graph without an
output `sounds` answers 404; the client counts it in `counts.noSounds` and raises no error.

### Sources

A source brings values in. Pass any object of this shape to `NgeClient`:

| Member | Meaning |
| --- | --- |
| `start({ output, opened, closed })` | Connect. Call `output(portName, values)`, `opened()` and `closed()` |
| `stop()` | Disconnect. Calls `closed()` and nothing after it |
| `fetchCurrent(portName)` | Promise of the current values of an output, or `[]` |
| `fetchWhole()` | Optional. Promise of the whole scene |
| `fetchFile(path)`, `fileStamp(path)` | Optional. A file the catalog names, as an `ArrayBuffer`, and a string that changes when the file does |

`values` is `[{ dataType, shape, array }]`, as the nonoha client gives them. The arrays may be reused; copy what you keep.

`engineSource(NonohaClient, options)` is the source for an engine. It reconnects by itself, waiting longer after each
failed try.

| Option | Default | Meaning |
| --- | --- | --- |
| `graph` | required | The public graph to connect to |
| `host` | `location.host` | The engine |
| `fullGraph` | `<graph>_full` | The graph whose output `scene` is the whole scene; `null` for none |
| `filesGraph` | `graph` | The graph whose data folder holds the sound files |
| `delivery` | `'latest'` | `'latest'`: a client that falls behind gets the newest value only. `'all'`: every value. Engine 1.3.0 and the client in the bundle do not have this choice yet and always send every value |
| `reconnectDelay` | 1 s doubling to 8 s, spread at random | Function from the number of the try to milliseconds |
| `openTimeoutMs` | 5000 | When a try that does not open is given up |

Tokens are the nonoha client's business. No module here holds one.

## Drawing: SceneView

`new SceneView(THREE, { root, smoothS = 0.5 })` keeps one three.js object per entity.

| Member | Meaning |
| --- | --- |
| `root` | The group the objects are added to. Pass a `THREE.Group` of your own, or leave it out and `SceneView` makes one. `SceneView` does not add it to a scene |
| `registerKind(name, maker)` | How a kind is drawn. Without a maker, a coloured box |
| `setCatalog(catalog)` | Gives the kinds their names |
| `apply(diff, localTime)` | Make, remove and move objects |
| `frame(pcNow, localTime)` | Call for every frame |
| `clear()` | Remove every object |

A moved entity slides to its new place over `smoothS` seconds. An entity grows in at `t0` and shrinks out before
`t0 + duration`; no message is sent for either. Positions are used as they come: right-handed, Y up, as in three.js.

Positions are in the space of `root`. `SceneView` moves the objects inside `root` and never moves `root` itself. To put
the world somewhere in your page (turned, scaled, moved), make your own group, pass it as `root`, and set its position,
rotation and scale whenever you like. `root` is the only way to place the world: the engine does not decide where it
goes. The pages below use the space of their scene as it is.

A maker gets `{ THREE, row, catalog }` and returns `{ object, update?, dispose? }`. `update` is called for every frame with
`{ age, visible, row, pcNow, localTime }`, where `visible` goes from 0 to 1. Register the makers before the scene comes.

A module of makers can be given to the pages below as `?kinds=`:

```js
export default (registerKind, THREE) => {
  registerKind('ball', ({ row }) => {
    const object = new THREE.Mesh(new THREE.SphereGeometry(0.5), new THREE.MeshStandardMaterial({ color: 0x66aaff }));
    return { object, dispose() { object.geometry.dispose(); object.material.dispose(); } };
  });
};
```

## Poses: nge-pose.js

`nge-pose.js` draws the poses of `PoseBundle` ([delivery.md](delivery.md#pose)) on the bones of a skinned model. It
imports nothing, so a page uses it with the three.js it loads itself (the bundle's `THREE` has no `SkinnedMesh`) and
loads the model the catalog's `model_defs` names with its own loader:

| Export | What it does |
| --- | --- |
| `readPoseBundle(bytes)` | `{ tick, time, rows }`; `rows` maps an ID to `{ model, count, rot, expressions, film, soak, flush, fold, dents, drops, pale, jiggle }` (`rot`: `Float32Array`, 4 per joint; `flush`: each joint's flush, empty when none flushes; `dents`: `{ joint, point, radius, depth, pressed, slot }` in metres of the joint's frame; `pressed` while a press or a grab holds it; `slot` the same for the same dent from bundle to bundle, though the joint it is on may change; `pale`: `{ slot, drained, joint, point, radius }`, `drained` 1 where the blood is all out, below 0 where there is more than at rest; `jiggle`: `{ joint, shift }`, metres the joint's flesh stands off where its bone holds it, in the model's frame, for the joints that sway) |
| `PoseTrack` | `push(bundle)` keeps the last bundles by time; `sample(id, time, out, root?)` takes the pose at `time` between the two around it (nlerp per joint), and the root's offset into `root` (3 numbers, lerp); `surface(id, time)` takes the expressions, each joint's water (`film`, `soak`; empty: dry), the dents (each toward the later bundle's of the same slot) and the drops the same way (a drop that falls only in the later bundle is drawn where its fall had put it at `time`, back along its path: `fallenBack`) |
| `jointOrder(gltf)` | The node numbers of the joints in the order of the engine's joint table (`skeleton.joint_table`) |
| `facesBack(json)` | Whether the model faces -Z (VRM 0.x): the engine turns it half round about Y to the model's frame, so the page turns its scene too (`scene.rotation.y = Math.PI`) |
| `PoseRig` | `PoseRig.fromGltf(gltf)` takes the joints' nodes of a model GLTFLoader loaded; `apply(rot, count?, root?)` writes rest × pose on each bone and puts the root bones `root` (metres, the model's frame: the loaded scene's, as the page turns it) off their rest places; `reset()` |

```js
import { PoseRig, PoseTrack, readPoseBundle } from '/plugins/nonoha_game_engine/static/nge-pose.js';

const track = new PoseTrack();
client.addOutputCallback(({ portName, values }) => {          // the graph sends PoseBundle.bundle to .pose
  if (portName === 'pose') track.push(readPoseBundle(values[0].array));
});
const rig = await PoseRig.fromGltf(await loader.loadAsync(file)); // file: model_defs[model].file
const rot = new Float32Array(256 * 4);
const root = [0, 0, 0];                                       // where the hips stand off their rest place
renderer.setAnimationLoop(() => {
  const now = client.pcNow();                                  // the engine time, from the signals
  if (now !== null) rig.apply(rot, track.sample(id, now - delay, rot, root), root);
  renderer.render(scene, camera);
});
```

- `time` is `now` of the step, the clock `signals` carry, so a page draws every bundle the same `delay` behind the
  engine and two pages show the same tick at the same moment.
- A rotation is relative to the joint's rest rotation, as the model was loaded: `PoseRig` keeps the rest rotations it
  found and writes rest × pose.

## Sound: SoundPlayer

```js
const player = new SoundPlayer({ audioContext: new AudioContext(), clock: client });
const sound = connectSounds(client, player);   // before client.start()
sound.onNeedsStart((needed) => { button.hidden = !needed; });
button.onclick = () => sound.start();
```

A browser starts audio only from a person's action, so a page needs the button. `onNeedsStart` says when to show it: once
a table of sounds has come while the `AudioContext` is not running. A graph without the output `sounds` never asks.

- Sounds are scheduled on the world's clock. A client that joins late starts a loop at the place it has reached and skips
  a sound that is over.
- `connectSounds` fetches the files named in `sound_defs`. Until a file is ready, or when there is none, a tone at `hz`
  plays.
- `player.registerSound(name, maker)` gives a clip your own sound; the maker returns an `AudioBuffer`.
- Options of `SoundPlayer`: `lateS` (0.75) is how late a sound may still start from its beginning, `aheadS` (30) how far
  ahead one is scheduled, `destination` the audio node to play into. `aheadS` has to be longer than `keyframe_s` of
  `Sounds`.
- The flag `positional` is read into the row, and the player does not use it: every voice plays without a position.

## The pages

Open the files themselves, with `index.html` in the address. `?graph=` is always required. How to set the graphs up is in
the [README](../README.md#minimal-use).

### view

`view/index.html` draws a public graph and plays its sounds.

| Query | Meaning |
| --- | --- |
| `graph` | The public graph |
| `files` | The graph whose data folder holds the sound files (default: `graph`) |
| `kinds` | URL of a module of makers |
| `text` | URL of a module whose default export maps text keys to sentences. Without it the keys are shown |

### editor

`editor/index.html` edits a world: a tree of entities, their components, a view, undo and redo, scenes and prefabs.

| Query | Meaning |
| --- | --- |
| `graph` | The World's graph itself (the hidden one), with the ports of the template `world.vng` |
| `kinds`, `text` | As for view. The text keys are `EDITOR_TEXT` in `editor/nge-editor.js` |
| `source=fixture`, `fixtures` | Run on JSON files in the folder `fixtures`, without an engine |

It needs a token with the access level `full`, because the graph is hidden.

### host

`host/index.html` is for trying a renderer that draws every tick, on the machine that runs the engine:

`/plugins/nonoha_game_engine/static/host/index.html?graph=<a public graph>`

It shows the number of the tick it draws and tells the engine which tick it has shown. It opens with the template
`face.vng` too, and then draws at the rate of the delivery. To see every tick, the graph needs:

- a `Delivery` whose `scene_max_hz` and `signals_hz` are as high as the tick rate;
- an input `presented` (`u32[3]`, `f64`) connected to a `Presented` node;
- for `clock=frame`, an input `advance` (`bool`) connected to `World.tick`.

| Query | Meaning |
| --- | --- |
| `graph` | The public graph |
| `clock` | `engine` (default): the engine's clock steps the world. `frame`: each display frame sends `advance` |
| `eye`, `target` | Where the camera starts and what it looks at, as `x,y,z` (default `0,1.6,6.5` and `0,0.3,0`) |
| `far` | How far the camera sees (default 100) |
| `drag` | `look` (default): a drag turns the camera where it stands. `orbit`: about the point it looks at |
| `probe` | A kind name; the drawn x of its first entity is recorded with each frame |
| `kinds` | As for view |

## Changing the bundle

A page that needs another three.js class needs a new bundle: add the class in
[`web/nge-view-entry.js`](../web/nge-view-entry.js) and build as described in the
[README](../README.md#development-and-tests).

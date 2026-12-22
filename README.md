# nonoha-game-engine

A [nonoha](https://hub.nonoha.dev) engine plugin that runs a small game world inside a node graph and delivers its
public state to browsers.

- **An ECS world as a node.** The `World` node owns entities and typed components (NumPy columns). System nodes are
  chained after it and run once per tick: `SpawnerSystem`, `TimedSystem`, `LifetimeSystem`, `HierarchySystem`,
  `AnimationSystem`, `Articulation` (joints solved as one body with MuJoCo, the extra `physics`), and your own
  computation between `Query` (read columns) and `Write` (write them back).
- **Delivery of the public state.** `Delivery` sends the scene (quantized rows, changes and keyframes), signals and a
  catalog as binary port values; `Sounds` / `SoundLookup` send a table of sounds; `Presented` and
  `SignalsHeartbeat` support clients that present frames themselves.
- **Editing.** `Inspect` and the world's `edit` input serve a scene editor page (create, change, undo/redo, save and
  load scenes and prefabs as JSON in the graph's data folder).
- **Browser modules** (served from the plugin's static folder): a client that rebuilds the scene from the delivered
  values, a three.js view, a Web Audio player and a scene editor.

Status: 0.1.0, pre-release. The plugin is not yet listed in the nonoha Hub registry, and node names, port layouts and
the wire format may still change.

## Requirements

- nonoha engine `>=1.3.0, <2.0.0` (nonoha-core 1.3.0)
- Python 3.11 or newer; `numpy`

## Install

Use [nonoha Hub](https://hub.nonoha.dev) or the `nonoha` CLI that comes with it. The plugin is not in the registry
yet, so there are two ways to add it to a workspace.

**From git.** This needs you to be signed in to nonoha Hub with nonoha Cloud access (fetching from git repositories
is part of it). Register the repository once, then add it to the workspace:

```bash
nonoha git add https://github.com/viestyle-dev/nonoha-game-engine.git
nonoha plugin add <workspace> https://github.com/viestyle-dev/nonoha-game-engine.git main --git
```

In the Hub app the same is done from the workspace editor's **Add** list after registering the repository under
*Cloud › Plugins › Add from Git*. Hub builds the plugin and installs it into the workspace's environment; code added
from git is not reviewed by the registry.

**As a bundled plugin.** This works without nonoha Cloud access. Put a copy of this repository, without its `.git`
folder, in the workspace's `plugins/` folder under the name `nonoha-game-engine`, and declare it:

```bash
nonoha ws info <workspace>     # prints the workspace's path
# copy this repository into <that path>/plugins/ as a folder named nonoha-game-engine (leave out .git)
nonoha plugin unlink <workspace> nonoha-game-engine
```

The plugin is then part of the workspace and is installed when the workspace's engine starts.

## Minimal use

1. Add the plugin to a workspace (above) and **Start** the workspace in nonoha Hub (or `nonoha ws run <workspace>`).
2. Copy the three template graphs from `nonoha_game_engine/templates/` (`world.vng`, `face.vng`, `face_full.vng`)
   into the `graphs/` folder of your flow and list them in the flow. `world.vng` is the hidden graph that holds the
   `World` node and its systems; the two faces are public graphs that name the hidden one in `graph_name` and expose
   its outputs.
3. Open the pages the engine serves from the plugin's static folder:
   - view: `/plugins/nonoha_game_engine/static/view/index.html?graph=<a public graph>`
   - scene editor: `/plugins/nonoha_game_engine/static/editor/index.html?graph=<the World's graph>#nonoha-token=<token>`

   `?graph=` is required. Tokens and access levels are the engine's; reaching the pages from another device is
   nonoha Hub's remote access.

The template world is empty. To see something, save this as `world.vng/data/scenes/first.scene.json` and load it from
the list of scenes in the scene editor; the view page then shows a box:

```json
{"format": 1, "entities": [{"id": 1, "name": "box", "components": {
  "LocalTransform": {"scale": [0.3, 0.3, 0.3]}, "Renderable": {"kind": 0}, "Params": {}}}]}
```

Two things to know about the pages:

- **view:** the page asks once for the output `sounds`. A graph that has none, such as the template `face.vng`, answers
  404, and the browser's console shows it. This is not an error; the page draws as usual.
- **scene editor:** the World's graph needs a data folder (`world.vng/data/`). Create an empty one if it is missing;
  without it the page gets a 404 when it lists the files.

A third page, for a renderer that draws every tick, is described in [docs/browser.md](docs/browser.md#host).

Your own page can import everything it needs from one file,
`/plugins/nonoha_game_engine/static/nge-view.bundle.js` (`NgeClient`, `SceneView`, `SoundPlayer`, a subset of `THREE`,
`NonohaClient`). See [docs/browser.md](docs/browser.md#a-page-of-your-own).

## Development and tests

```bash
git clone https://github.com/viestyle-dev/nonoha-game-engine.git
cd nonoha-game-engine

uv sync                      # Python 3.11+, installs pytest and nonoha-core (dev group)
uv run pytest                # Python tests

cd web && npm ci && cd ..    # esbuild and three.js, used to rebuild the bundle (Node.js 22+)
node --test tests/js/*.test.mjs
```

`uv run pytest` reports 11 tests as skipped: they load a whole flow with the engine itself (`nonoha_engine`), which is
not a dependency of this package. To run them too, use the environment of a nonoha-engine checkout (1.3.0 or newer):

```bash
git clone --recurse-submodules --branch v1.3.0 https://github.com/viestyle-dev/nonoha-engine.git ../nonoha-engine
(cd ../nonoha-engine && uv sync)
PYTHONPATH=. ../nonoha-engine/.venv/bin/python -m pytest
```

The JavaScript tests run without `npm ci` too; the one that rebuilds the bundle and compares it with the committed
file is then skipped. After changing a module that goes into the bundle, run `npm run build` in `web/` and commit
`nonoha_game_engine/static/nge-view.bundle.js`.

The tests read the nonoha client from `web/vendor/nonoha-client-js-1.2.0/`; set `NONOHA_CLIENT_IIFE=<file>` to test
against another build.

## Documentation

- [docs/world.md](docs/world.md): the world, its nodes and the order of a tick, components, files, editing, and how to add
  a system or a component type.
- [docs/delivery.md](docs/delivery.md): the delivered values (`scene`, `signals`, `catalog`, `sounds`): ports, types,
  limits, and what a receiver does.
- [docs/browser.md](docs/browser.md): the browser modules, how to write a page, and the query parameters of the pages.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions need a signed [CLA](CLA.md); see
[CONTRIBUTING.md](CONTRIBUTING.md).

Third-party software distributed in this repository:

| Software | Version | License | Where |
| --- | --- | --- | --- |
| [three.js](https://github.com/mrdoob/three.js) | 0.187.0 | MIT | `nonoha_game_engine/static/vendor/three-0.187.0/`, and in `nge-view.bundle.js` |
| [nonoha-client-js](https://github.com/viestyle-dev/nonoha-client-js) | 1.2.0 | Apache-2.0 | `web/vendor/nonoha-client-js-1.2.0/`, and in `nge-view.bundle.js` |

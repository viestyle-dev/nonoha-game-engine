# The world and its systems

How the plugin runs a world inside a node graph, and where you extend it. What the world sends to browsers is in
[delivery.md](delivery.md); the browser side is in [browser.md](browser.md).

## Overview

A `World` node owns the entities. Each `tick` it applies the queued requests and then sends a *step* on three outputs,
one after the other. Every system is a node with an input `step` and an output `step`; a system runs because it is
chained to one of those outputs.

```mermaid
flowchart LR
  C["clock"] -->|tick| W["World"]
  W -->|update| SP["SpawnerSystem"] --> TI["TimedSystem"] --> LI["LifetimeSystem"]
  W -->|late| H["HierarchySystem"]
  W -->|publish| D["Delivery"] --> I["Inspect"]
  D -->|"scene, signals, catalog"| F["public graph"]
```

This is the chain of the template `world.vng`. The order of the systems is the order of the edges.

A step carries numbers only, never the world itself: `u32[4]` (world number, epoch, tick, phase) and `f64[2]` (`now`,
`dt` in seconds). A system looks the world up by number and epoch; when that run of the world is gone, the chain stops.

## One tick

1. Queued requests (`spawn`, `edit`) are applied in the order they came. The replies to `edit` go out on `edited`.
2. `update` (phase 1): the systems that change the world. Not sent while the world is being edited (below).
3. Command components are taken off every entity; they last one `update`.
4. `late` (phase 2): systems that derive values, such as `HierarchySystem` (transforms).
5. `publish` (phase 3): nodes that read the world and send.

`now` is the seconds since the first tick of this run of the world, from a monotonic clock; it is not wall-clock time.
Each run is named by its **epoch**, a random non-zero u32. The world is built again, with a new epoch and `now` back at
0, when the engine restarts, when `capacity` changes, on `load` with `replace`, and when a run goes back to editing.
A request that builds the world again ends its tick: no step is sent until the next one.

## Nodes

| Node | Phase | What it does |
| --- | --- | --- |
| `World` | – | Owns the world; sends the steps |
| `SpawnerSystem` | update | Turns each `SpawnRequest` into the entities of its prefab |
| `TimedSystem` | update | Turns `Start` into `Timed`, and `Lifetime` when it has a duration |
| `LifetimeSystem` | update | Destroys entities whose time is over or whose parent is gone |
| `AnimationSystem` | update | Plays clips on entities with `Animator` |
| `HierarchySystem` | late | Computes `LocalToWorld` from `LocalTransform` and `Parent` |
| `Query` | update, late, publish | Sends rows of the world as columns |
| `Write` | update, late | Writes columns back by entity ID |
| `Delivery` | publish | Sends the public state ([delivery.md](delivery.md)) |
| `Sounds` | publish | Sends the table of sounds and the voices that start |
| `Presented` | publish | Matches what a renderer says it has shown with the world's ticks |
| `Inspect` | publish | Sends every component of the selected entities as JSON, for the editor. Only from a hidden graph |
| `SoundLookup` | – | Adds pitch and file to `Sounds.started`, for an audio chain in the graph |
| `SpawnList` | – | Sends a fixed list of spawn requests each time `trigger` turns true |
| `SignalsHeartbeat` | – | Passes `signals` on and repeats the last one when they stop |

### World ports and properties

| Port | Side | Types | Meaning |
| --- | --- | --- | --- |
| `tick` | in | `bool` | Advance one step |
| `spawn` | in | `str`, `f32[3]`, `f32[4]` | Prefab name, position, params; a batch. Ignored while editing |
| `edit` | in | `str` | Bundles of edits as JSON; a batch |
| `globals` | in | `f32[16]` | Values for the whole world; the last row is kept |
| `update`, `late`, `publish` | out | `u32[4]`, `f64[2]` | The step |
| `edited` | out | `str` | One JSON reply per bundle |

| Property | Default | Meaning |
| --- | --- | --- |
| `capacity` | 4096 | Rows of the world, 1 to 65535. Changing it builds the world again |
| `scene` | empty | Scene file loaded when the world starts |
| `resources` | `resources.json` | The resource table (below) |
| `mode` | `run` | How the world starts: `run` or `edit` |

## Entities and components

An entity is a u32 ID: the low 20 bits are its index, the high 12 bits its version. A destroyed index is used again with
the next version, so an old ID never names a new entity.

A component type is declared by a *spec*. Each field is one NumPy column with `capacity` rows.

```json
{"public": false, "persist": true, "command": false, "requires": ["LocalTransform"],
 "fields": {"speed": {"dtype": "f32", "default": 1.0},
            "axis": {"dtype": "f32", "shape": [3], "default": [0, 1, 0]}}}
```

| Key | Meaning |
| --- | --- |
| `fields` | Required (`{}` for a type with no field). `dtype` is a number type; `shape` and `default` are optional |
| `names` (in a field) | Key of a list of names in the resource table. Files and edits may then write the name instead of the number. Integer fields only |
| `requires` | Types an entity is given together with this one, with their defaults |
| `persist` | Written by `save`, and kept in the copy a run goes back to |
| `command` | Taken off every entity at the end of `update` |
| `public` | May be delivered. `scene` needs its source types to carry this mark; the mark alone does not add a type to `scene` |

The core types are in [`schema.json`](../nonoha_game_engine/schema.json):

| Type | Marks | Fields |
| --- | --- | --- |
| `LocalTransform` | persist | `pos`, `rot` (quaternion x, y, z, w), `scale`, relative to the parent |
| `Parent` | persist | `parent`: an entity ID |
| `LocalToWorld` | public | `pos`, `rot`, `scale` in the world; written by `HierarchySystem` |
| `Renderable` | public, persist | `kind` (a number of the list `kinds`), `flags` |
| `Timed` | public | `t0` (seconds of `now`), `duration` (0: no end) |
| `Params` | public, persist | `values`: four numbers for the drawing |
| `Lifetime` | – | `until`: when the entity is destroyed |
| `SpawnRequest`, `Start` | command | What `SpawnerSystem` and `TimedSystem` read |

`Sound` and `Animator` are declared by the nodes `Sounds` and `AnimationSystem`. `AnimationSystem` adds its type to the
world. `Sounds` runs only in `publish` and does not; a scene, a prefab or the op `register` has to declare `Sound`.

Scale is multiplied per axis down the tree, which is exact while parents are scaled evenly or are not rotated. Chains of
parents are followed to a depth of 16.

## Query and Write

Put your own nodes between a `Query` and a `Write` to compute on the world without writing a system.

- `Query` has the properties `include`, `exclude` (type names) and `fields` (`Type.field`, comma separated). Its outputs
  are `ids` (`u32`), one port per field named `Type_field`, and `step`. The data goes out before the step.
- `Write` has `fields` and `input_types`. Its inputs are `step`, `ids` and one port per field. The data is held, and
  written once when the step comes. Rows whose entity is gone, or does not have the type, are passed over.
- The fields of a core type know their port type. Other types need it written: `Rise.speed:f32`.
- `input_types` accepts data in another number type of the same kind, for example `f64[3]` into an `f32[3]` column.

Connect `Query.step` to `Write.step` so that the write comes after the data in the same tick.

## Files: scenes, prefabs, clips and the resource table

All files are JSON in the data folder of the World's graph (`world.vng/data/`). Paths are relative to it and cannot
leave it.

| File | Content |
| --- | --- |
| `resources.json` | The resource table |
| `<any>.scene.json` | A scene, for the property `scene` and the ops `load` and `save` |
| `prefabs/<name>.prefab.json` | A prefab: the same form with exactly one root |
| `anims/<name>.anim.json` | An animation clip |

The resource table lists the names behind numbers and goes out in the [catalog](delivery.md#catalog):

```json
{"format": 1, "kinds": ["none", "box", "ball"],
 "sounds": ["ping", {"name": "low", "hz": 110}, {"name": "bell", "file": "sounds/bell.wav"}],
 "anims": ["wave"]}
```

The position in a list is the number. Without the file the table is `{"kinds": ["none"]}`, and a world whose graph has a
data folder logs one warning.

A scene or prefab:

```json
{"format": 1,
 "components": {},
 "entities": [
   {"id": 1, "name": "table", "components": {"LocalTransform": {"pos": [0, 0.5, 0]},
                                             "Renderable": {"kind": "box"}, "Params": {}}},
   {"id": 2, "parent": 1, "prefab": "prefabs/lamp.prefab.json",
    "components": {"LocalTransform": {"pos": [0, 1, 0]}},
    "overrides": {"arm/bulb": {"Params": {"values": [1, 0, 0, 0]}}}}]}
```

- `id` and `parent` are numbers inside the file; a parent comes before its children.
- `components` at the top declares types that are not core types, as specs.
- `components` of an entity with `prefab` is laid over the prefab's root; `overrides` is laid over the entities under it,
  by path of names.
- `save` writes the `persist` types only, and writes an entity made from a prefab as `prefab` plus its differences.

The form of a clip, its tracks and its interpolation is described at the top of
[`anim.py`](../nonoha_game_engine/anim.py).

## Editing

`edit` takes bundles. The ops of a bundle are applied in order at the head of the next tick; a refused op is skipped and
named in the reply.

```json
{"seq": 1, "by": "me", "ops": [
  {"op": "create", "ref": "a", "components": {"LocalTransform": {"pos": [0, 1, 0]}, "Renderable": {"kind": 1}, "Params": {}}},
  {"op": "name", "ids": "a", "name": "first"}]}
```

```json
{"seq": 1, "ok": true, "ids": {"a": 0}, "errors": [], "undo": 1, "redo": 0}
```

| Op | Keys |
| --- | --- |
| `register` | `name`, `spec` |
| `create` | `components`, `ref`, `parent` |
| `destroy` | `ids` |
| `add`, `set` | `ids`, `type`, `values` |
| `remove` | `ids`, `type` |
| `parent` | `ids`, `parent` (`null` takes it off) |
| `name` | `ids`, `name` (`null` takes it off) |
| `load` | `path`, `replace`, `parent`, `ref` |
| `save` | `path`, `root` |
| `reload` | – (reads the resource table, prefabs and clips again) |
| `mode` | `mode`: `edit` or `run` |
| `undo`, `redo` | – |

`ids` is an ID, a `ref` of the same bundle, or a list of them. `by` marks who sent the bundle; each `by` has its own undo
history of up to 100 bundles. `register`, `destroy`, `load`, `reload` and `mode` cannot be undone and empty the history.

In mode `edit` no `update` is sent, so nothing moves by itself, while `late` and `publish` still run. Going from `edit` to
`run` copies the world; going back to `edit` builds the world again from that copy.

## Extending

**A kind of thing.** Add its name to `kinds` in the resource table and give it a drawing in the browser
([browser.md](browser.md#drawing-sceneview)). Put the thing itself in a prefab. No Python is needed.

**A component type.** Declare it in a scene or prefab (`components`), with the op `register`, or in a system's
`COMPONENTS`. A type that exists already with the same form is accepted; with another form it is refused.

**A system.** Inherit `SystemNode` in your own plugin and register it like any node:

```python
from nonoha_game_engine.system_node import SystemNode


class RiseSystem(SystemNode):
    """Raise every entity that has Rise"""

    NODE_TYPE = "RiseSystem"
    COMPONENTS = {
        "Rise": {"persist": True, "fields": {"speed": {"dtype": "f32", "default": 1.0}}},  # declared: added if missing
        "LocalTransform": {},  # only named: the world must have it
    }

    def run(self, world, ctx):
        rows = world.view("Rise", "LocalTransform")
        world.col("LocalTransform", "pos")[rows, 1] += world.col("Rise", "speed")[rows] * ctx.dt


def register_nodes(registry):
    registry.register_node(RiseSystem.NODE_TYPE, RiseSystem)
```

- `PHASES` defaults to update. Import `PHASE_LATE` or `PHASE_PUBLISH` from `nonoha_game_engine.step` for the others.
- `world.view(*types, exclude=())` gives row indices, `world.col(type, field)` the whole column, `world.ids(rows)` the IDs.
- `ctx` holds `now`, `dt`, `tick`, `epoch`, `globals`, `resources` and `running`.
- An exception in `run` is logged and the step goes on. When `COMPONENTS` are not met, the system is skipped with one
  warning.

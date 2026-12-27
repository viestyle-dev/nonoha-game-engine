# The delivered values

The form of what a world sends: ports, types, and the rules a receiver follows. The Python side
([`snapshot.py`](../nonoha_game_engine/snapshot.py), [`publisher.py`](../nonoha_game_engine/publisher.py),
[`sound.py`](../nonoha_game_engine/sound.py)) and the browser side (`nge-client.js`, `nge-audio.js`) both follow this
page. The plugin is pre-release and the form may still change; `format` in each table's head names the version.

`tests/test_snapshot.py` and `tests/test_sound.py` read the tables below and compare them with the code.

## How to read the tables

A port carries several values at once; `#` is the position of the value. `Rows` is the length of its first axis: `1`, or
a batch of `N` entities, `R` removed entities or `G` globals. `u16[2]` with `N` rows is an array of shape `(N, 2)`.

Positions and rotations are sent as i16 *steps*: the number times the step is the value.

| Step | Value |
| --- | --- |
| `pos` | 0.001 |
| `rot` | 1/32767 |
| `scale` | 0.001 |

A value that does not fit is held at ±32767 steps, so `pos` and `scale` reach ±32.767.

## scene

The public entities. Sent by `Delivery`.

| # | Type | Rows | Content |
| --- | --- | --- | --- |
| 0 | `u32[4]` | 1 | Head: format (2), epoch, rev, base |
| 1 | `u32` | R | IDs that are gone |
| 2 | `u32` | N | IDs (low 20 bits index, high 12 bits version) |
| 3 | `u16[2]` | N | `Renderable`: kind, flags |
| 4 | `f32[2]` | N | `Timed`: t0, duration (0: no end) |
| 5 | `i16[10]` | N | `LocalToWorld` in steps: pos (3), rot (4; x, y, z, w), scale (3) |
| 6 | `f32[4]` | N | `Params`: values |

- An entity is in the scene when it has all four component types. At most `max_public_entities` are sent.
- **base 0 is a keyframe:** the rows are the whole scene, and value 1 is empty.
- **Any other base is a change** from the scene at rev `base`: whole rows of the entities that are new or differ, and the
  IDs that are gone.
- `rev` starts at 1 and goes up by one when the content differs from the scene sent before. A keyframe with nothing new
  keeps the rev. Values are compared in steps.
- `epoch` names one run of the world. IDs, revs, ticks and times are comparable within one epoch only.
- A world where one of the four types is missing or not `public` sends no `scene`.

## scene_full

The same form as [scene](#scene), always whole (base 0), at the rev of the last scene. `Delivery` sets it only when the
rev changed. It is meant to be read once as a current value, by a client that has just connected. The template
`face_full.vng` gives it as the output `scene` of a second public graph.

## signals

A small value at a steady rate: it carries the clock.

| # | Type | Rows | Content |
| --- | --- | --- | --- |
| 0 | `u32[2]` | 1 | rev of the last scene sent, tick |
| 1 | `f64` | 1 | `now`: seconds since the first tick of this run |
| 2 | `f32` | G | The first `globals_n` of the world's 16 globals; read the rest as 0 |

`Delivery` sends it at `signals_hz`, changed or not. The template's public graph adds `SignalsHeartbeat`: after
`timeout_s` (1 s) of silence it repeats the last signals, with the time moved on, at each tick of its own clock.

## catalog

One `str` holding a JSON object: what a client needs to read the numbers.

| # | Type | Rows | Content |
| --- | --- | --- | --- |
| 0 | `str` | 1 | The JSON text |

It is sent at the start of a run, and again when the resource table, the component types, the list of prefabs or the
limits change.

| Key | Content |
| --- | --- |
| `kinds` | Names by kind number |
| `prefabs` | Names of the files in `prefabs/`, sorted |
| `schema` | The specs of the world's component types |
| `format`, `scene` | Format and port types of `scene` |
| `steps` | The steps of `pos`, `rot`, `scale` |
| `limits` | The limits below, as they are set |
| `sounds`, `sound_defs` | When the resource table lists sounds: names by clip number, and for each `hz` and perhaps `file` |
| `models`, `model_defs` | When the resource table lists models: names by model number, and for each its `file` (a path in the data folder) and the values `Articulation` reads |
| any other key | Copied from the resource table as it is |

**Keys the engine does not know are passed through.** The engine does not read, check or change them, so an application
can put its own settings in `resources.json` and read them in its page. The keys `prefabs`, `schema`, `format`, `scene`,
`steps`, `limits` and, with `sounds` or `models`, `sound_defs` or `model_defs` are written by the engine and cannot be used this way.

## Limits

Properties of `Delivery`:

| Property | Default | Meaning |
| --- | --- | --- |
| `max_public_entities` | 64 | Most entities in one scene |
| `scene_max_hz` | 2 | Most scenes per second |
| `keyframe_s` | 10 | Seconds between keyframes |
| `signals_hz` | 5 | Signals per second |
| `globals_n` | 4 | How many globals go out (0 to 16) |

A changed scene waits until `1/scene_max_hz` seconds after the last one, so several changes may arrive as one.

## Message size

Bytes of one WebSocket message, before framing and TLS:

| Port | Bytes |
| --- | --- |
| `scene` | 76 + 4 R + 52 N |
| `signals` | 46 + 4 G |
| `sounds` | 69 + 30 N |

## sounds

The table of the sounds that are on. Sent by `Sounds`; a world without the component type `Sound` sends none.

| # | Type | Rows | Content |
| --- | --- | --- | --- |
| 0 | `u32[4]` | 1 | Head: format (2), epoch, rev, base (always 0) |
| 1 | `u32` | N | IDs |
| 2 | `u16[2]` | N | clip (a number of the list `sounds`), flags |
| 3 | `f64` | N | t0: when the voice starts, in seconds of `now` |
| 4 | `f32[2]` | N | gain, rate |
| 5 | `i16[3]` | N | `LocalToWorld` pos in steps |

- Flags: 1 loop, 2 positional, 4 mute.
- It is a state, not a command: always the whole table. A voice is named by (ID, t0), so a new t0 plays again, and a
  change of gain, rate or flags does not. A voice that leaves the table, or is muted, stops.
- A voice whose t0 is still ahead is in the table and waits.
- It goes out when it changed, at most `max_hz` (2) times a second, and again every `keyframe_s` (10) seconds. The first
  `max_sources` (32) rows are sent.

## started

The other output of `Sounds`, for an audio chain inside the graph: the voices whose t0 was reached at this step, once
each, while the world runs.

| # | Type | Rows | Content |
| --- | --- | --- | --- |
| 0 | `u32` | N | IDs |
| 1 | `u16` | N | clip |
| 2 | `f32` | N | gain |
| 3 | `f32` | N | rate |
| 4 | `f32[3]` | N | Position in the world |
| 5 | `f64` | N | t0 minus `now` (0 or below) |

## pose

The output `bundle` of `PoseBundle` (publish): the joints of every entity with `Articulated`, from its `JointPose`
([world.md](world.md#articulation)), as one `u8` value. Send it to a page through an output of the graph; a world with
no `Articulated` entity sends none. `static/nge-pose.js` reads it ([browser.md](browser.md#poses-nge-posejs)).

| Bytes | Type | Content |
| --- | --- | --- |
| 0 | `u32` | tick |
| 4 | `u16` | format (10) |
| 6 | `u16` | rows N |
| 8 | `f64` | time: `now` of the step, the time of `signals` |
| 16 | rows | N rows, each 24 + 8 J bytes and the surface |

| Bytes of a row | Type | Content |
| --- | --- | --- |
| 0 | `u32` | ID |
| 4 | `u16` | model (a number of the list `models`) |
| 6 | `u16` | joints J (`JointPose.count`) |
| 8 | `f32[3]`, `u32` | how far the root joints stand off their rest places (`JointPose.root`), x y z in metres of the model's frame; 0 |
| 24 | `i16[J, 4]` | each joint's rotation relative to its rest rotation, x y z w in steps of 1/32767, w 0 or more |
| 24 + 8 J | `u8`, `u8`, `u16`, `u8`, `u8`, `u16`, `u16`, `u16` | the surface: expressions E, dents D, wet joints W (J while any joint has water, else 0), drops P, pale spots S, flushed joints F (J while any joint flushes, else 0), folded joints K (J while any joint folds 0.1 mm or more, else 0), swaying joints G (those whose flesh sways 0.1 mm or more) |
| 36 + 8 J | `u8[E]` | each expression's weight (steps of 1/255), in the order of the model entry's `expressions` |
| 36 + 8 J + E | `u8[W]`, `u8[W]` | each joint's `JointWater.film`, then each joint's `soak` (steps of 1/255) |
| 36 + 8 J + E + 2 W | `u8[F]` | each joint's `JointBlood.flush` (steps of 1/255) |
| 36 + 8 J + E + 2 W + F | `u8[K]` | each joint's `JointFlesh.fold` (steps of 0.2 mm, at most 51 mm) |
| 36 + 8 J + E + 2 W + F + K | D × 14 bytes | each dent: joint `u16`, point `i16[3]` (mm, the joint's frame), radius `u16` (mm), depth `i16` (0.1 mm; below 0 it bulges), pressed `u8` (1 while a press or a grab holds it, however shallow; 0 while it comes back), a zero |
| 36 + 8 J + E + 2 W + F + K + 14 D | P × 18 bytes | each drop of `WaterDrops`: id `u8` (the same from bundle to bundle), falling `u8` (1: it fell off), joint `u16`, point `i16[3]` (0.1 mm, the joint's frame; falling, the model's), radius `u16` (0.01 mm), velocity `i16[3]` (mm/s, the same frame) |
| 36 + 8 J + E + 2 W + F + K + 14 D + 18 P | S × 12 bytes | each pale spot of `JointBlood`: slot `u8` (the same spot has the same slot from bundle to bundle; 0..5 a dent's, 6..10 a flush place's), drained `i8` (steps of 1/127: 1 the blood is all out, below 0 more than at rest), joint `u16`, point `i16[3]` (mm, the joint's frame), radius `u16` (mm) |
| 36 + 8 J + E + 2 W + F + K + 14 D + 18 P + 12 S | G × 5 bytes | each swaying joint of `JointFlesh`: joint `u16`, how far its flesh stands off where its bone holds it `i8[3]` (steps of 0.2 mm, the model's frame, at most 25.4 mm) |
| | | zeros to a multiple of 8 bytes |

- Little endian. A row starts on a multiple of 8. It goes out at every publish step (the bundled sample model, 154
  joints, no surface: 1,288 bytes).
- The surface comes from the entity's `Expressions` (`weight` f32[16]), `JointWater` and `WaterDrops`
  ([world.md](world.md#water)), `Dents` ([world.md](world.md#articulation)), `JointBlood` ([world.md](world.md#blood)) and `JointFlesh` ([world.md](world.md#flesh)) when the world has them; a world declares the first (a scene's type:
  `{"persist": true, "fields": {"weight": {"dtype": "f32", "shape": [16]}}}`). Only the dents that hold a joint are
  sent. A dry entity sends no water (W 0): the bundled sample model wet on every joint adds 308 bytes, and each drop
  18 (32 at most: 576). A pale spot adds 12 bytes (6 at most), a flush 1 byte a joint while any joint flushes (the
  bundled sample model: 154), a fold 1 byte a joint while any joint folds (154), and a swaying joint 5 bytes.

## stats

Sent by `Delivery` about once a second, for watching the load.

| # | Type | Rows | Content |
| --- | --- | --- | --- |
| 0 | `f32[8]` | 1 | Tick ms (last, mean, max), bytes per second to one client, entities alive, entities public, scenes per second, signals per second |

## What a receiver does

`SceneState` in [`nge-client.js`](../nonoha_game_engine/static/nge-client.js) is the reference.

1. Keep `epoch`, `rev` and a mark `partial`: the copy may lack something. It starts partial.
2. A scene of another epoch: drop every entity, then apply it.
3. In the same epoch, ignore a scene whose rev is not newer. One exception: a keyframe of the same rev completes a
   partial copy.
4. A keyframe replaces everything and clears `partial`.
5. A change is applied whatever its base is. When the base is not the local rev, a change was missed: set `partial` until
   the next keyframe.
6. Signals whose tick went back, with no scene of another epoch in between, mean that the world was built again: forget
   the epoch.
7. Compare ticks within one connection only.

The same index with another version, another `t0` or another `kind` is another thing: remove the old one and create the
new one.

A client that connects reads the whole scene from `scene_full` over REST, so that it does not wait for a keyframe. When
that answer is older than the changes already received, `SceneState` applies those changes on top of it.

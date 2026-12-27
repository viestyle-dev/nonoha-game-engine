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
| `Articulation` | update | Solves the joints of entities with `Articulated` as one body ([below](#articulation)) |
| `PoseBundle` | publish | Sends the `JointPose` of the `Articulated` entities as one bundle ([delivery.md](delivery.md#pose)) |
| `Viewers` | update | Keeps an entity per viewer of the pages (the input `viewer`) ([below](#viewers-and-touches)) |
| `RayHit` | update | Touches the `Articulated` entities with the pressing viewers' lines ([below](#viewers-and-touches)) |
| `Gaze` | update | Turns the neck, head and eyes of the `Articulated` entities with `Gaze` toward a viewer ([below](#gaze)) |
| `Water` | update | Pours water on the `Articulated` entities along lines; it lies on each joint, runs down, drips off, soaks in and dries, and drops slide down the bodies and fall ([below](#water)) |
| `Blood` | late | Blood under the skin of the `Articulated` entities: pale where a press or a grab holds it, coming back after it is let go, and a flush where the model shows it after moving ([below](#blood)) |
| `Flesh` | late | How the flesh of the `Articulated` entities moves with their bones: where a joint bends, how far the flesh pressed together on its inner side is pushed out, and how far soft flesh sways off its bone ([below](#flesh)) |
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

## Articulation

`Articulation` solves the joints of a skinned model (glTF, glb, VRM) as one physical body with MuJoCo: each joint is a
ball joint with a spring toward its target rotation and a damper, and forces push on the joints' bodies. Targets,
forces and the swing of a model's secondary motion (hair, cloth) are integrated in the same step, so a push on one
body moves the bodies hung on it. It needs the extra `physics` (`pip install nonoha-game-engine[physics]`, which
installs `mujoco-core`); without it the node warns once and does nothing. A nonoha Hub workspace lists `mujoco-core`
in its own dependencies, as Hub does not keep a plugin's extras.

The model is an entry of the resource table's list `models`:

```json
{"format": 1, "kinds": ["none"],
 "models": [{"name": "body", "file": "models/body.vrm", "springs": ["Skirt"],
             "gains": {"humanoid": [4, 1], "spring": [1.5, 0.3], "other": [3, 0.7]},
             "radii": {"humanoid": 0.035, "spring": 0.008, "other": 0.01},
             "gravity": {"spring": 0.2}}]}
```

| Key | Meaning |
| --- | --- |
| `file` | The model, a path in the data folder (`.glb`, `.gltf`, `.vrm`), or a list of paths: the first one that is in the data folder when the table is read, else the last (`["models/own.vrm", "models/body.vrm"]`: a file a user puts, then the one shipped) |
| `springs` | Parts of joint names that swing as springs, beside the joints the VRM lists for its secondary motion |
| `gains` | By kind (`humanoid`: a VRM humanoid bone, `spring`, `other`): the natural frequency (Hz) and damping ratio of a joint's spring, for the inertia of the bodies it carries. A `spring` joint also has an armature as large as that inertia (MuJoCo's inertia of the joint itself), and its spring is sized for both: a chain of light bodies hung from a head that turns fast stays stable in steps of 1/60 s, at the frequency given, and swings half as far for its parent's motion as without it |
| `bone_gains` | By a part of a VRM humanoid bone name: the frequency and damping ratio of that bone's spring instead of its kind's (the first part written that the name has). A finger carries little, so at the body's frequency its hand's swing flings it about; `{"Thumb": [12, 1], "Index": [12, 1], "Middle": [12, 1], "Ring": [12, 1], "Little": [12, 1]}` holds the fingers to their hand |
| `radii` | By kind: the radius (metres) of the capsule from a joint to its children (density 1000 kg/m³) |
| `gravity` | By kind: the part of gravity (0 to 1) the bodies feel. Not written: 0, and a joint holds its target |
| `contacts` | `true` (the arms, hands and fingers against the hips, spine, chest and thighs) or a list of pairs of groups, each a list of parts of VRM humanoid bone names: a body of one group is pushed out of a body of the other (below). Not written: no contacts |
| `fit` | The quantile (0 to 1, 0.5) of the skin's distance from a contact body's line taken as its radius (and from a touch body's joint, for one with no line) |
| `clearance` | Metres (0.02) a held body's target is kept from the bodies it is paired with (below); `null`: the targets are not held |
| `ground` | Parts of the names of the joints the model stands on (`["Foot", "Toes"]`): the root joints are placed each tick so they stand on the floor and a foot that bears does not slide (below). Not written: the roots are held at their rest places |
| `balance` | A part of the name of a joint high in the body (`"head"`; with `ground`): the roots are tilted so it leans over the feet as it does at rest (below). Not written: not tilted |

The kinds not written take the values above (`radii`, `gains`) and no gravity. The catalog carries `models` (the
names) and `model_defs` (the rest of each entry, with the one `file` taken), so a page loads the same file. The table is
read at the start and again on the request `reload`.

The model's frame faces +Z and its left is +X (VRM 1.0, glTF). A VRM 0.x model faces -Z: its root joints are turned half
round about Y when its joints are read, so clips (the VRM animation form), forces, capsules and gazes are in one frame
for every model. A page turns the scene of such a model the same way (`facesBack` of `nge-pose.js`).

| Type | Marks | Fields |
| --- | --- | --- |
| `Articulated` | persist | `model`: a number of `models`. Gives `JointTargets` and `JointPose` too |
| `JointTargets` | persist | `rot` f32[256, 4]: each joint's target rotation |
| `JointForces` | command | `joint` i16[4] (-1: none), `force` f32[4, 3]: newtons in the model's frame, on that joint's body, this tick; `at` u8[4] (1: at `point`), `point` f32[4, 3] (the model's frame, on the pose the tick starts from: `JointCapsules`), `impulse` f32[4] (newton-seconds of a strike the force gives over the tick; 0: a press) |
| `JointGrabs` | (none: written at every tick; `RayHit` gives it to every `Articulated` entity and writes the viewers' grabs) | `joint` i16[2] (-1: none), `point` f32[2, 3] (the point held, in the joint's frame), `to` f32[2, 3] (where the finger is, the model's frame) |
| `JointGravity` | (none: the system that gives it writes it every tick; `Water` gives it where the model's entry has `water.weight`) | `part` f32[256]: the part of its weight each joint's body feels on top of its kind's `gravity` (0 to 1; the sum is held to 1), from the tick after it is written. The springs and masses stay as they are |
| `JointPose` | public, persist | `rot` f32[256, 4]: each joint's rotation after the tick; `root` f32[3]: metres the root joints stand off their rest places in the model's frame (`ground`; 0 without it); `count`: the joints of the model |
| `JointCapsules` | (none: written every tick) | the touch bodies after the tick: `a` f32[256, 3] and `rot` f32[256, 4] (each joint's position and rotation in the model's frame, in the pose `JointPose` gives, as the pages draw it: not MuJoCo's bodies, a step behind after a step and only driven toward a constrained joint's rotation), `tip` and `base` f32[256, 3] (the end and the start of the capsule's line in the joint's frame; `base` 0: the joint), `across` f32[256, 3] and `thin` f32[256] (the section is `thin` times as thick along the unit `across` as it is wide; 1: round), `radius` f32[256] (the section's half width), `touch` u8[256] (1: a line may touch it), `count`, `time` f64 (the world's seconds of the tick the frames are of) |
| `Dents` | (none: written every tick) | `joint` i16[6] (-1: none), `point` f32[6, 3] (the joint's frame), `radius`, `depth` (m; below 0 it bulges), `speed` f32[6], `pressed` u8[6] (1: a press or a grab holds it in this tick), `struck` f32[6] (newton-seconds of a strike in this tick; 0 at the others): slots 0 to 3 are the forces', 4 and 5 the grabs' |
| `JointFlesh` | persist (`Flesh` gives it to every `Articulated` entity) | `fold` f32[256]: metres the flesh at each joint's bend is pushed out; `jiggle` f32[256, 3]: metres each joint's flesh stands off where its bone holds it, in the model's frame; the sway's state (`shift`, `shift_speed`, `centre`, `centre_speed` f32[256, 3] in the model's frame, `known` u8, `time` f64) |
| `JointBlood` | persist (`Blood` gives it to every `Articulated` entity) | pale spots, slot `k` following dent `k` of `Dents` (0..5), then the flush places (6..10: the cheeks and the ears by side, the nose): `joint` i16[11] (-1: none), `point` f32[11, 3] (the joint's frame), `radius` f32[11], `drained` f32[11] (1: the blood is all out; below 0, more than at rest), `owed` f32[11] (blood the skin held so owes; 0 at a flush place); `flush` f32[256] (0..1 for each joint); `effort` f32 (0..1, how warm the body is from moving) |

- A rotation is relative to the joint's rest rotation (x, y, z, w), so the identity is the rest pose. A row of zeros is
  read as the identity. The joints are in the order of the model's joint table: every joint of every skin, parents
  before children, then by node number (`skeleton.joint_table`). A root joint (a humanoid's hips) is fixed to the entity at its place and turned to its target
  rotation (a kinematic body), so a motion's tilt and sway of the hips turn the body; `JointPose` gives it as its turn.
- Ground: a motion file gives the joints' turns and not where the hips are, so with the roots held at their rest places a
  model whose legs bend or sway hangs from its hips, and its feet float, sink and slide. With `ground`, each ground
  joint's capsule gives two points (its ends lowered by its radius); a point's lift is its height above its height at
  rest. Each tick the roots are put so the lowest lift of the solved feet is 0, and the points of the targets within
  2 cm of their lowest bear: the roots move across the floor so the bearing points stay where they were, and that
  offset goes back to 0 in 10 s, so the model does not wander off its entity's place. A foot that bears is held where
  it was set down by a weld to the floor in the solver (MuJoCo's equality, its time constant one step), and the leg's
  targets are turned to the same place (a two-bone IK): the roots move at once and the legs' springs follow a little
  late, and without the weld the hips drag the feet in that lag. The weld holds the foot's place across the floor and
  its heading (its turn about the vertical) as they were when it was set down; its height and its tilt (onto the toes,
  the heel or a side) are the targets', and the foot's target is turned to the held heading, so the weld and the
  springs ask the same of it (a foot held at its tilt as set down was pressed into the floor by its springs, and the
  roots' height, which is the solved feet's, crept up and lifted the other foot). With `limits`, where the roots twist
  so far that the ankle would turn a held foot to its heading beyond the ankle's range about the vertical (less 5
  degrees), the hip's and knee's targets are twisted about the line from the hip to the foot by what is beyond, so the
  hip takes it and the foot stays (at the range's end the limits and the weld pulled against each other and the foot
  was dragged round). In the tick the roots move, a held foot's leg is also
  turned about its hip (and the foot back at the ankle) so the foot is where it was before they moved, the knee as it
  is: the weld alone took the foot back only in the step, and the feet slid where the hips start and stop moving. A
  leg cannot reach a foot held farther from its hip than the leg is long: where a motion stands on a straight leg and
  the foot is held off where the targets put it (the roots moved across the floor, a grab leaned the body), the roots
  come down so far that each held leg reaches its foot stretched no more than its targets stretch it, or 1.5 mm short
  of straight, whichever is straighter (`Ground.drop`, a few millimetres; it is in `JointPose.root`, and where a foot
  is held keeps its height on the floor). Without it the hips dragged the held foot after them against the weld. A
  foot the targets lift is let go at once.
  With `balance`, the roots are also tilted about the model's X so that joint leans over the middle of the feet as it
  does at rest (in 1 s, at most 10°): a motion's quick sway stays, its lasting lean (taken from a person of other
  proportions) is taken back, and the feet are turned back by the tilt so the soles keep their turn to the floor. `JointPose.root`
  carries the offset; a page puts the root joints that far off their rest places (`PoseRig.apply` of `nge-pose.js`).
- Write `JointTargets` and `JointForces` between a `Query` and a `Write` (or from a clip), before `Articulation` in the
  update chain.
- A clip's joint tracks (`{"joint": "leftUpperArm", "interp": "nlerp", ...}`, see [`anim.py`](../nonoha_game_engine/anim.py))
  name a joint by its VRM humanoid bone or its node name, with rotations in the model's frame. `Articulation` writes
  them to the targets of an entity whose `Animator` plays the clip, made relative to each joint's rest rotation, so one
  clip plays on any model with those joints. The other joints keep their targets. A clip's joint tracks on a model are
  gathered once (`anim.TrackStack`, again when the clip is read again) and sampled together each tick, to the bit what
  each track gives alone (one at a time, they took half of the node's tick).
- A clip may play a motion file instead of holding tracks (`{"format": 1, "motion": {"file": ..., "animation": ...,
  "joints": ...}}`, see [`motion_files.py`](../nonoha_game_engine/motion_files.py)): an animation of a glTF, glb or VRM
  animation (`.vrma`), a BVH motion capture (`.bvh`, read as a glTF by [`bvh.py`](../nonoha_game_engine/bvh.py)),
  whose rest is a T-pose, or an MMD motion (`.vmd`, read by [`vmd.py`](../nonoha_game_engine/vmd.py) onto MMD's
  standard bones; `arms` is the A-pose of the model it was made for, the rotations only, not its IK). Each humanoid
  bone's turn from its rest becomes a joint track; a `.vrma` names its bones, a `.vmd` is matched by MMD's bone names,
  another file is given a joint map. `motion` may be a list of motions, of which the first whose file is there plays:
  a file a user puts before the shipped one, each with its own keys. `from` and `to` play a
  part of a long take, `front` turns it so the hips face +Z, and `loop` bends its end onto its start; joint `tracks`
  beside the motion fill the joints the file does not turn (the fingers of a capture without them). The elbows and the
  knees are put on their hinges: where a file bends one out of its hinge's plane (a capture whose upper arm is twisted
  otherwise than the model's at rest), the twist that takes the bend into the plane is moved to the bone above, so the
  elbow bends as a hinge and the forearm and the hand turn as in the file.
- Constraints: a model's joints with a VRM node constraint (`VRMC_node_constraint` 1.0: `roll`, `aim`, `rotation`; a
  twist bone, a sleeve or a shoulder that follows the arm) are given their rotation by it, from the solved pose, in the
  `JointPose` the node writes; their targets are not read. A constrained joint's body is driven toward that rotation,
  so the joints hung on it (a sleeve's springs) swing with it. Constraints are solved after the ones that turn their
  source (or, for an aim, what is above it); a constraint whose source or destination is not a joint of a skin is not
  read ([`joint_constraints.py`](../nonoha_game_engine/joint_constraints.py)).
- Grabs: a finger holds a point of a joint's body (`JointGrabs`, written at every tick it holds; taken off, it lets go).
  The targets of the grabbed joint and of up to 4 joints above it (not a root nor a constrained joint) are turned to
  bring the point toward the finger. A joint with limits that carries less than 0.1% of what the root carries (a
  finger's, `GRAB_LIGHT`) is not turned: it keeps its target, so a grab of a finger turns what a grab of its hand
  turns. The limbs hung on the deepest joint turned (the hand's other fingers) go with it. A point of a joint a node constraint swings is held on the joint it follows
  (`Body.follows`: an aim's source's parent, a rotation's source; through the rolls above it), fixed in that joint's
  frame where it was when the grab took it: a twist bone or a sleeve hung under the shoulder and swung by the upper arm
  turns the upper arm. Only an aim or a rotation within 1% of the model's size of the joint it follows (a VRM's sleeve
  and shoulder aims sit on the upper arm) is held so: about another place, the point held fixed would not move as the
  constrained joint does, and the joint is held as it is. The turns are made a pass a tick, a damped least squares step 0.6 of the way weighted by the
  inertia each joint carries (a hand turns before the chest), the limited joints put into their boxes after the pass;
  the turns are kept on the written targets from tick to tick, so a motion plays on under the grab and the passes of
  the ticks reach the finger. A humanoid limb hung off the grab's way on a joint it turns above the grabbed one (the
  other arm, the neck) keeps the turn in the model's frame its written target gives it, against that joint as it is
  solved: it hangs as it did, not swung with the chest the grab leans, nor with the lean the body's weight adds to it
  (the chest leans further than its target; against its target, the other arm still swung out 20° in the model's
  frame), as far as its limits let it: the turn kept is put into its box in the grab, so the clearance holds the limb
  out of the body from where it will be (from a turn out of its box, it held the arm out 35° and kept it so after the
  grab). What a joint's box stops of the turn kept, the humanoid joints hung on it take, into their boxes, and so on
  down the limb: a collarbone's narrow box (VRM's shoulder) stopped the turn on a chest the grab leans, and the other
  hand swung up to 19 cm off where it hung; with the upper arm taking the rest, it is within 5 cm, the most of it the
  clearance holding the arm out of the leaning chest. The joints' springs drive the body
  to those targets with its weight in the same steps as the rest, so a grab is a part of the targets and never drags
  a joint out of its limits (a pull on the point, MuJoCo's connect, did against the limits and made the body
  unstable). A finger more than 0.3 m off draws the point as from 0.3 m. Let go, the targets turn back to the written
  ones as `max_turn` lets; with `Clearance`, a limb let go in front of the body is held out of it on its way back.
  The clearance holds a target that lies in a body out on the side its limb comes from, so where a grab lets a limb go
  would decide where it rests (a waving hand let go 12 cm behind the hips stayed there, the motion's target in them):
  while a grab holds, a second clearance steps the targets as written each tick, its turns going on as with no grab,
  and the grab let go, the solver's clearance takes them, so the limb is held out where it would be had it not been
  grabbed. The second clearance is stepped only while a grab holds.
- A force with `at` acts at its point, so it turns the body too. Slot k of `JointForces` with `at` presses dent k at that
  point of its joint (though the joint moves in the tick): its depth goes toward `|force| × per_newton` (at most `most`) while the force acts and back to 0 after it, a spring of
  `hz` and `damping` in the same steps as the joints. Where a bone is under the point, `|force|` is the force as given,
  though the joint the skin rides on is light (a forearm's twist bone): the bone holds the skin up; where none is (hair,
  a hem), it is the force scaled to move the joint (below, "Forces on light bodies"), so a light strand gives way. A
  dent is spring-driven, so it sinks, comes back and wobbles a little. Slot g of
  `JointGrabs` presses dent 4 + g at the point it holds, toward `grip` metres while it holds (fingers that hold skin
  press into it; the grab pushes nothing). A model's entry gives `"dent": {"radius": 0.04, "per_newton": 0.0006,
  "most": 0.012, "grip": 0.007, "share": 0.5, "tip": 0.008, "hz": 4, "damping": 0.3}` (these are the defaults). A model
  is touched as one body: every joint that draws skin may be touched, with no list of its parts.
- Flesh: a dent goes at most `share` of the flesh under its point deep, and its radius is `tip` (what presses) and
  that flesh's depth, at most `radius`; the flesh stops a press, so while pressed it is never deeper than that (the
  spring's overshoot, and a press that slides from deep flesh onto thin, stop there): over a bone near the skin (the skull, a knuckle, an elbow, a collar bone, the
  back of a hand) it is small and shallow, where the flesh is deep (a cheek, an upper arm, a palm) wide and deep. The
  flesh's depth is found once from the model's own vertices (`flesh.flesh_depths`): each vertex is the flesh of the
  humanoid bone whose line is nearest it, a person's bone is a core in that bone's body (`flesh.PERSON` by VRM humanoid
  bone name: a share of the body's radius where the vertex is, wider at the bone's ends, moved toward the back of a
  hand and the front of a shin), and the head's is the skull (`SCALP` of the head's height, `CHEEK` of it in the face
  below the eyes). It is taken at the joint's vertex nearest the point. A joint with no bone under it (a spring: hair,
  a hem) or no vertices dents as deep and wide as the values give, as before.
- Time: the tick's `dt` is solved whole in each tick, in equal steps of at most `1 / hz` seconds (property `hz`, 60),
  so the solved body is the one of the tick's time at any rate of the world (a world of 44 ticks a second: two steps
  of 1/88 s each tick); at most `max_steps` (4) steps of `1 / hz` are taken in one tick and the time beyond is dropped.
- Turning speed: the targets the joints are driven toward turn toward the ones written (a clip, a gaze) at most
  `max_turn` radians per second (property `max_turn`, 4; 0: at once), starting from the rest pose. A clip that changes
  or a gaze that moves to another viewer then does not jerk the body: with targets that jump, the hair of a VRM
  character swung 160° to 177° and the solver went unstable; with 4 rad/s it swings 40° to 50° and a clip's own motion
  (a wave) is followed as before.
- Fading: when an entity's `Animator` changes its clip or its `t0`, its joint targets fade from the clip played
  before (which goes on playing at its own time) to the new one over `fade` seconds (property `fade`, 0: at once).
  Each joint's rotation is nlerp-ed by a smoothstep of the time gone, so the body is driven from one motion into the
  next and not toward a jump that only `max_turn` slows. A joint only the clip before names fades toward the target
  written to it; a change while fading fades from the clip that was coming in.
- Limits: a model's entry with `"limits": true` holds each VRM humanoid joint the solver turns in a person's range
  (`joint_limits.HUMAN`): a box of degrees about the model's X, Y and Z at rest (the T pose, facing +Z, palms down) on
  the joint's turn from rest, read as a twist about the axis the bone lies along (X for the arms, hands and fingers, Y
  for the spine, neck, head and legs, Z for the feet, toes, eyes and jaw) and a swing on the other two axes, so an
  elbow bent 120° whose forearm is turned 60° reads as a bend and a twist (not as a sideways bend, as its rotation
  vector would: 62° about Z). The fingers, the elbows and the knees do not bend backward (that
  side of their box is 0); the wrists and the neck stay within a person's reach; the hips have no limit; the right
  side is the left mirrored. A target outside is put on the box's edge before the joint is driven toward it, and after
  each step a joint a force or its own swing took out is put back on the edge, without the part of its angular velocity
  that turns it further out, so the pose has no joint outside its box. `"limits": {bone: [[lo, hi], [lo, hi], [lo, hi]]
  or null}` changes the boxes of some bones (null: no limit) and keeps the others' ([`joint_limits.py`](../nonoha_game_engine/joint_limits.py)).
- Contacts: with `contacts`, a body of one group is pushed out of a body of the other in the same steps as the
  springs (MuJoCo's contacts, frictionless), so a clip that holds an arm into the trunk (a motion captured from a
  slimmer person) or a push leaves it near the trunk's surface. A contact body is a capsule along the joint's body,
  fitted to the model's skin at rest: the vertices that follow the joint most (`JointTable.skin`, through the skin's
  inverse bind matrices), its radius their `fit` quantile of distance from its line (the kind's radius when fewer than
  12 follow it). A part ending with `*` (`Hand*`) makes its joint's body also take the skin of the joints below it that
  no group names, drawn on along its line to the 95th percentile of that skin: the fingers are held out by their hand's
  body, as light bodies of their own struck the thigh at each touch. A joint and its parent, and two bodies that touch
  already at rest, are not paired. The masses and springs stay those of `radii`. A contact pushes as a spring of
  0.02 s, damping ratio 2 (critically damped, a hand a clip holds on a thigh tapped it four times a second); a stiffer
  contact (MuJoCo's impedance 0.99) halved the ticks inside but doubled the arms' angular acceleration. In steps of
  1/60 s the contact is soft against a strong drive: an upper arm whose target lies 4.4 cm through the chest stays
  3 cm in it. Contacts add about 4% to the step.
- Clearance: with `contacts`, the targets are held out of the trunk before the joints are driven toward them, so an
  arm is not driven into the body and stopped there (each stop jerked the arm and flung the fingers: with contacts
  alone the arms' angular acceleration rose by half and the fingers' nearly tripled). The lower arms and hands are
  held, each by turning its hand, lower and upper arm: each step, points along the body's line in the target pose
  (MuJoCo's kinematics, not stepped) closer than `clearance` + 1 cm to touching are pushed out by weighted damped
  least squares, from 0 at the edge of that band smoothly to the whole way to `clearance` off. The turns are carried
  from step to step (at most 3 rad/s, back to 0 in 0.5 s when not needed), so a target found deep in the trunk is
  not solved at once in a direction that flips from tick to tick. A step is taken at each 1 / `hz` of the world's
  time, however its ticks cut it (at most `max_steps` in a tick), toward the targets blended from the tick before's
  to the tick's at that time: stepped at each tick by its time, a hand passing the hips into a motion behind the
  back went round them in one run and stayed on their side in another, at ticks of about 1/43 s. At a world of
  `hz` ticks a second, a step is a tick, as before. Going back alone, a turn takes its point the way
  the target came, through the body, where the push holds it: a hand whose target swung from before the hips to
  behind them (a motion changing from hands at the sides to hands behind the back) stayed 10 cm before them. So a
  held point whose own target (the pose without the turns) lies clear of the body more than 60° round it (wholly from
  90°) is also moved round the body toward that side, a share of the arc a step (the arc in 0.5 s), and its chain's
  turns do not go back meanwhile, for 2 s at most; the way round is the one that does not pass the body's side away
  from the top of its chain (the arm's shoulder: the arm would wrap round the body). Which points go round is found
  where the carried turns hold them, before any turn goes back, and the pushes where the turns have gone back. The
  hand comes round the hips' side and behind them in about 1.8 s. Where the bodies about a point push it against its
  way round (a hand at the waist's side between the hips below and the spine and chest beside it, its target behind
  the hips), the kept turns would hold it there for the whole motion: after 2 s they go back again (in 0.5 s), and the
  hand comes down out of that corner. MuJoCo's contacts then push out only what goes
  deeper than half the bodies' radii: a push, not each touch of a hand on a thigh. The upper arm (its contacts at its
  own pivot) is not held: what its own target puts into the chest is held back only by that core. With the motions
  of a model whose captured arms lie in its trunk, no body went more than 1 cm in, and the arms' and fingers' angular
  acceleration came back to that without contacts (within 3%); the step took about 4.4% more than without contacts
  (3.6% with contacts alone).
- End joints: a joint with no child joint that no vertex of the model follows (the `_end` bones at the ends of a VRM's
  chains: `JointTable.undrawn`, read from the skinned meshes' `JOINTS_n` and `WEIGHTS_n`) has no joint in the solver.
  Its body is fixed to its parent's and its rotation stays the rest (or its constraint's): its turn would not be seen,
  and the light body at the end of a chain swung out of control. A file with no skinned mesh has every joint solved.
- Forces on light bodies: a force (`JointForces`) is scaled down so that its torque on the joint it pushes, and on each
  joint above it, holds that joint at most `max_bend` radians from its target (property `max_bend`, 0.5; 0: as given).
  A touch of 12 N on a strand of a VRM character's hair (10 to 20 g) went unstable in 31 of its 67 touchable joints;
  with 0.5 none does, and a joint that carries the head or an arm takes the push as given. Only the joint's move is
  scaled: the dent of a press over a bone takes the push as given.
- Unstable steps: when MuJoCo finds a bad acceleration it puts the body back at rest. The node counts these per entity
  and says so when the count reaches 1, 2, 4, 8, ... (MuJoCo's own log says it once a run).
- `PoseBundle` (publish) sends the poses to the pages as one small value ([delivery.md](delivery.md#pose)); a page
  writes them on the bones of the same model with `static/nge-pose.js`.
- A model has 1 to 256 joints. The columns hold 256 joints for every row of the world (about 8 KB per row for the two
  `rot` fields), so a world that uses `Articulation` keeps its `capacity` to what it needs.

### Viewers and touches

A page sends what the person in front of it does; the world turns it into contacts and forces, so every page draws the
same reaction ([`touch.py`](../nonoha_game_engine/touch.py)).

- `Viewers` (update) takes on its input `viewer` (f32[12], a row per viewer, in the world's frame): number, eye x y z,
  touch (1 while a finger presses, 2 while it grabs, 0 else), the line under the finger (origin x y z, direction x y
  z), and the world's time of what the viewer sees when it sent the row (the poses its page draws, modulo 1000 s, so
  an f32 keeps a tenth of a millisecond however long the world runs; 0: not given). Each viewer is an
  entity with `Viewer` (`number`, `touch`, `origin`, `dir`, `seen`, `lag`: how many seconds the world it sees is
  behind the world's time, the nearest time with that remainder; 0 when not given or ahead) and `LocalTransform` at the eye, and `Renderable`
  of the kind named by the property `kind` (`viewer`) when the resource table has it. A viewer silent for `timeout`
  (2) seconds is taken out. These entities belong to a run: `Viewer` is not persist.
- `RayHit` (update, before `Articulation`) tests each pressing line against the drawn skin of the `Articulated`
  entities, or their `JointCapsules` where a model has none, on the pose its viewer sees: while a viewer is there, it
  keeps each entity's joint frames of the last `rewind` (0.5) seconds, by their `time`, and tests the line on those of
  the world's time `lag` seconds back, between the two kept ticks around it (the newest pose, the tick before's, when
  the lag is 0 or `rewind` is 0). A page draws a little behind the engine (between two bundles), so a hand that moves
  1.3 m/s is 13 cm off the line under the finger on the newest pose. The point hit is given where the same point of
  the joint's frame is now (the contact, the push, the dent and the press's point), and a grab's distance along the
  line where the viewer saw it.
- A model's drawn skin is the triangles of its file's skinned meshes (`JointTable.faces`, read once per model while a
  viewer is there), drawn on the pose the line is tested on as a page skins them: each vertex is at the sum of the
  places the joints it follows move it to, by its weights (its place in each joint's frame at rest, through the
  skin's `inverseBindMatrices`). A triangle carried as one piece by one joint would be up to 13 cm off the drawn skin
  where a shoulder bends (a VRM's sleeve tops and upper chest; on a VRM of 36,470 triangles, 7 to 11% of the lines
  that touch it would touch another joint or a place more than 1 cm off). The line touches the first triangle it
  crosses (either face), at the point it crosses it, and the joint the skin there follows most (its corners' weights
  by the share of the way the point is between them: cloth over a shoulder that follows the shoulder 0.5 and the
  upper chest 0.3 is the shoulder, though most of its corners follow the upper chest most). Every joint may be
  touched so, the trunk and a breast's joint as a hand (what is behind is not touched through it: a press on the
  chest does not touch the hair hanging behind it). The triangles a joint carries (two or three of their corners
  follow it most) are in leaves of 16 near one another and the leaves in blocks of 16; a leaf or block has a ball in
  the frame of each joint its vertices follow, and on a pose it is in the box about those balls where their joints
  are. The joints' frames are turned into the line's frame (the line is its third axis), where a box holds the line
  if its two sides across it hold 0: a line is tested on the triangles of the leaves whose boxes it passes, of the
  blocks whose boxes it passes, and only their vertices are drawn (a press on the head of a VRM of 50,008 vertices draws about 400 of them and tests
  about 280 of its 36,470 triangles, and gives what testing every triangle gives).
- A model without a skinned mesh of triangles is touched on its `JointCapsules`, each as wide as its radius plus
  `reach` (0 m), only the joints the model lets be touched. A joint's touch body is its contact body where `contacts`
  fits that to the skin (a hand's covers its fingers), else a capsule fitted to the vertices it follows most (when at
  least 12 follow it), along its body's line. Its line runs through the middle of their section (midway between
  their sides, the 0.05 and 0.95 quantiles of their offsets across the joint's line either way), and its section is
  as flat as theirs: `thin` times as thick across the way they spread least as it is wide (0.1 to 1), and its radius
  is half the distance between their sides the way they spread most. Where the section is stretched round, its line
  spans them: it begins where its round start covers the 0.05 quantile of those within its radius along the line and
  ends where its round end covers the 0.95 quantile, no further than its body's end. Else its body (`radii`). An end
  of a chain no vertex follows (`JointTable.undrawn` with no child: a VRM's end bone of hair or cloth, its body past
  the drawn tip) has no touch body (`touch` 0, radius 0): a line neither touches it nor is stopped by it.
- What the line touches is the viewer's contact: `Contacts` (`joint` i16[4], `point` f32[4, 3] in the model's frame, `viewer` u16[4], `since` f32[4]: when the touch began, `strike` f32[4]: newton-seconds of a strike at this tick, 0 for a press or a grab; a slot whose `joint` is -1 holds nothing) and a push of `push` (12) N
  along the line at the point (`JointForces` with `at`, in a free slot), which `Articulation` solves with the rest.
- A pressing finger swept fast onto the body strikes it. `RayHit` keeps a line of each pressing viewer to take the
  next sweep from (`ViewerLine` on the viewer: `origin`, `dir` f32[3], `seen` f64, `made` f64, `apart` f64). The
  finger's speed across the body is how fast the line's direction sweeps from the kept line to the newest at the
  distance it touches, in the model's frame, over the seconds between the view times the two lines were made at
  (`made`: the world's time the viewer saw as it sent the line, `seen` less `lag`; the ticks they came in are a tick
  off either way). A line made less than 0.03 s after the kept one is not taken and the kept one stays, so a sweep
  spans at least two frames of a 60 Hz page: over one frame, a finger's input a few milliseconds late reads as a fast
  sweep. The eye's own move is left out: a phone moved under a still finger does not strike; a line that came more
  than 0.25 s before, or a view time gone back, gives no sweep. At `strike_speed` (2.5 m/s) or more the press is a strike: `strike_mass` (0.4 kg) times the speed, at most
  `strike_most` (1.5 N s), along the sweep at the point, over the tick with the push (`JointForces.impulse`,
  `Contacts.strike`, `Dents.struck`). The hand bounces off: for `strike_s` (0.2 s) the viewer's line presses nothing
  (`ViewerLine.apart`), and the press after it is a new touch. No part of the body is named: its weight, joints and
  flesh give the answer.
  While it presses, the viewer keeps the point its press first touched (where the finger was put on the body):
  `ViewerPress` on the viewer (`entity` u32, `joint` i16, `point` f32[3] in the joint's frame, `since` f32), also
  after the line has left it (the push moved it, or a motion carried it on, and the line may be on another part
  behind it). A press is one touch till the finger is lifted: where its line enters the
  same entity again, the contact keeps its `since`.
- A grabbing line (touch 2) holds, where the grab begins, the point its press first touched, where that point is
  now (a press that goes on as a grab: the push has moved the body off the line, or a long press on a waving hand,
  which has left the line for the hair behind it), at that point's distance along the line, else the point the line
  enters first: `ViewerHold` on the viewer
  (`entity` u32, `joint` i16, `point` f32[3] in the joint's frame, `distance` f32: metres along the line). At each
  tick after, the finger is that far along the line, wherever the line has gone (a drag on a screen moves it on a
  sphere about the eye; a phone moved carries it), and `RayHit` writes it to the entity's `JointGrabs` (by the
  viewers' numbers, 2 at most) and to its `Contacts` (the point where it is now), with no push; its dent is a grab's
  (slot 4 + g, `grip`). A grab
  that begins off the bodies holds nothing until the finger is lifted; touch 0 or 1 lets go. A press that goes on as
  a grab keeps its `since` (one touch). How a page tells a grab from a press (a long press, a button) is the page's.
- A system reacts to a new touch by its `since` (read `Contacts` with a `Query`).

### Gaze

An entity looks at a viewer by turns on top of its targets, solved with the rest ([`gaze.py`](../nonoha_game_engine/gaze.py)).

- `Gaze` (update, after `Viewers`, before `Articulation`) reads the entity's `Gaze` (`viewer` i32: a viewer's number,
  -1 for the nearest; `weight` f32 0..1, 1 by default) and writes `JointTurns` (`rot` f32[256, 4], relative to each
  joint's rest rotation). `Articulation` solves each joint toward its target × its turn, so a clip's head and a gaze
  add up.
- The line from between the eyes (the VRM humanoid `leftEye` and `rightEye`, else `head`) to the viewer's eye, read
  with the turn of the joint above the neck taken off, gives a yaw and a pitch; the head turns that far, at most `yaw`
  (60) and `pitch` (30) degrees, the neck taking the part `neck` (0.4). The eyes take what is left by the model's VRM
  look-at range maps (type `bone`), read in the head's frame of the tick before.
- The turns are in the model's frame ([Articulation](#articulation)). A model without a humanoid `head` does not look
  (said once).
- Choose whom to look at between a `Query` and a `Write` (for example the viewer of a contact), before `Gaze`.

### Water

Water lies on an entity joint by joint, and runs, drips, soaks in and dries there ([`water.py`](../nonoha_game_engine/water.py)).

- `Water` (update, after `Articulation`: it reads the `JointCapsules` of the tick) takes lines that pour on its input
  `pour` (f32[8] a row: origin x y z and direction x y z in the world's frame, as a viewer's line; the seconds it pours;
  the stream's radius in metres, 0: the property `radius`, 0.05). Up to 8 lines pour at once.
- While a line pours, it puts `rate` (0.3) square metres a second of water on the joints whose capsules it enters
  first: those it enters within its radius past the first, the nearer the more. What is behind them stays dry.
- Each joint holds `JointWater`: `film` (water on the surface) and `soak` (water taken in), both 0..1 of what the
  joint's surface (its capsule's area) holds, and `drip` (square metres a second that left the joint this tick).
  - Film above `hold` (0.35) runs, 1/e of it left after `run_s` (0.4) seconds, to the joints next to it (parent and
    children) whose places are lower along the world's -Y, shared by how much lower; above 1 it runs at once. Where
    none is lower, it drips off. Water moves as areas, so a thin joint fills fast. A joint with no body (radius 0, the
    end of a strand) holds none: the one above it drips. A joint is as high as its capsule's middle, so water on a
    head runs to the strands that hang from it.
  - On the joints the model's entry names in `water.soak` (parts of joint or humanoid bone names: what cloth or hair
    covers), the film soaks in, 1/e left after `soak_s` (3) seconds, up to 1.
  - What soaks in weighs where the entry's `water.weight` names it (`{"Hair": 1}`: parts of joint or humanoid bone
    names to 0..1): the entity gets `JointGravity`, and a joint a part names (the first) feels its `soak` times that
    weight more of its weight, so a strand or a hem hangs lower while it is wet and rises as it dries. A joint no part
    names (the trunk under wet cloth) feels none more. Not written, or naming no joint, or 0 for each: nothing weighs
    and the entity gets no `JointGravity`. When the resource table is read again, the parts go back to 0 and are
    written as the table now gives, so an entry that weighs no more lets go of what it weighed.
  - A joint that soaks wicks: it draws water from each joint next to it that is wetter (that one's `soak` where it
    soaks too, its `film` where it does not), whatever their heights, 1/e of the difference left after `wick_s` (2)
    seconds. Water spreads along a strand and through cloth, and the hair over a wet head takes it in. A joint
    gives no more than that part of what it has, however many joints draw from it.
  - Film dries to 1/e of itself in `film_dry_s` (20) seconds, soak in `soak_dry_s` (90); below 0.0001 it is 0.
- Drops (`WaterDrops`, up to 32 an entity): each lies at a point of a joint's frame on its capsule, as a half sphere
  of a radius. A full film is 0.2 mm of water: a drop is film taken up, and what it takes up leaves the film.
  - Where the film runs (above `hold`), drops are born on the joint's capsule, `drop_births` (150) a second for each
    square metre of a film at its fullest, 1 to 1.8 times `drop_pin` (1.5 mm) in radius, from its film.
  - The water that drips off a joint gathers in a drop at the lowest point of its capsule.
  - A drop larger than `drop_pin` slides down the capsule along the world's down, the larger the faster up to
    `drop_speed` (0.08 m/s) down a wall (at twice `drop_pin`), and takes up the film it passes. At an end of its
    capsule it goes on to the capsule next to it (parent or child) it is within a quarter of the radius of, if it is no
    higher there and that is not the joint it came from; else it stays on the end's cap.
  - Where it hangs (its surface faces down, by a cosine of 0.7) and is `drop_fall` (2.5 mm) or larger, it falls: the
    model's frame, from rest under gravity (½ g t² after t, the same whatever the ticks), gone at the world's height 0
    or after 2 s. At most 12 fall at once (one
    more takes the place of the one that fell first).
  - Drops dry as the film does; below 0.3 mm they are gone. Two that meet on the body become one, where the lower one
    was. Where a drop is born and which way round its capsule is the same each run (a hash of the tick and the joint).
  - The drops on the capsules move in steps, at most `drop_hz` (20) a second of the world's time: a tick that reaches
    `1 / drop_hz` since the step before steps them over all that time (born, slid, gone on, merged, gathered). Between
    steps each drop on a capsule goes on along the way it slid in the step before (`drift`; 0 where it went on to
    another capsule), so its point moves every tick, and is taken back before the next step. Falling drops fall every
    tick. What drips off between steps is kept (`owed`) and gathers at the next step; `since` is the time since the
    step. With `drop_hz` at or above the tick rate, every tick is a step.
- `JointWater` and `WaterDrops` are kept with the world (`persist`). `PoseBundle` sends `film` and `soak` of each joint
  while any joint of the entity is wet, and the drops while there are any ([delivery.md](delivery.md#pose)).
- A model entry's `water` is `{"soak": [names]}`; another form, or a model whose joints are not read, stays dry (said
  once).

### Blood

The blood under the skin of an entity, which a page shows as the colour and strength of the light scattered under the
skin, not as paint on the texture ([`blood.py`](../nonoha_game_engine/blood.py)).

- `Blood` (late, after `Articulation`: it reads the `Dents` and `JointPose` of the tick) gives every `Articulated`
  entity `JointBlood`.
- Pale spots: while a press or a grab holds dent `k` (`Dents.pressed`), spot `k` is where the dent is and its blood
  goes out: `drained` goes toward 1, 1/e left in `drain_s` (0.15 s). The skin held so owes blood: `owed` grows by
  `drained / owe_s` (4 s) a second, up to 1. After the dent is let go the spot stays where it was and `drained` goes
  toward `-rush × owed` (`rush` 0.4) in `refill_s` (0.7 s) while `owed` fades in `owed_s` (4 s): a short press comes
  back to its colour, a long one turns redder than at rest for a while first. The spot is let go (joint -1) when
  `|drained|` and `rush × owed` are both under 0.01. A dent pressed again at another place takes its spot there. A
  strike (`Dents.struck`) makes its spot owe `strike_owe` (0.4) a newton-second more, up to 1: the hand is off at once,
  so the spot hardly pales and flushes red where it was struck, fading in `owed_s`.
- Flush: `effort` rises by `power / effort_full / warm_s` a second (`power`: the mean squared angular speed, rad²/s²,
  of the joints with a VRM humanoid bone name between this tick's pose and the one before; `effort_full` 1, `warm_s`
  20 s), up to 1, and falls to 1/e in `cool_s` (40 s). Each joint's `flush` is `effort` times the weight its name (or
  humanoid bone name) has in the model entry's `blood.flush` (`{"flush": {part: 0..1}}`, the first part it holds); 0
  elsewhere. An entry with no `blood` flushes nowhere; its pale spots still come. Another form is said once.
- Flush places: a face flushes first on the cheeks, the ears and the nose. When a model is read, the places of its head
  are found from its vertices and eyes at rest ([`flesh.py`](../nonoha_game_engine/flesh.py)'s `flush_places`: a
  cheek 0.17 of the head's height below its eye and 0.55 of the face's half width out, radius 0.18 of the height; an
  ear the middle of the vertices standing out at the side about the eyes' height and behind them (further out than 0.8
  of the outermost, from 0.30 of the height below the eyes to 0.12 above), radius 1.5 times the distance 95% of them
  are within, at most 0.3 of the height, so the whole ear flushes to its rim; the nose the front-most vertex in the
  middle below the eyes, 0.08), and those the entry's `blood.places` (`{"cheek" | "ear" | "nose": 0..1}`) weighs take the slots after the
  dents' (the head's joint, the point in its frame, the radius). At each step of the flush a place's `drained` is
  `-effort × weight`, blood above its joint's flush, so a page draws it as a pale spot past its colour; a place flushed
  less than 0.01 is let go. A model with no humanoid head, no head vertices or no `blood.places` has none.
- `PoseBundle` sends the spots that hold a joint, and each joint's flush while any joint flushes
  ([delivery.md](delivery.md#pose)).

### Flesh

Where a joint bends, the flesh on the inner side of the bend is pressed together between the bone above and the bone
below, and it gathers and bulges out instead of sinking into the bone ([`flesh_motion.py`](../nonoha_game_engine/flesh_motion.py)).
A page moves the skin by it where the bend's inner side is, which it finds from the pose it draws.

- `Flesh` (late, after `Articulation`: it reads the `JointPose` of the tick) gives every `Articulated` entity
  `JointFlesh`.
- The joints that fold have a VRM humanoid bone name, a humanoid bone above them and flesh under them
  (`flesh.flesh_depths`). The bone above runs from the humanoid joint above to the joint; the bone below, to the mean
  of the humanoid joints next below it (an end bone: on along the bone above).
- `bend = max(c0 - c, 0) / 2`, `c0` and `c` the cosines of the angle between the two bones at rest and now (the bone
  below turned by the joint's `JointPose` rotation): 0 at the rest's angle and opened past it, `sin²(θ/2)` for a
  joint straight at rest bent θ. A twist folds nothing. `c` is a quadratic form of the rotation (`qᵀ M q`, `M` made
  once per model from the two bones), so a tick turns no bone.
- The flesh of a joint is the upper quartile of the flesh depths of the vertices of its bone and the bone above within
  1.5 times its radius of it (the radius: the tenth quantile of their distances from the joint).
- `fold = gain × bend × flesh` (metres; `gain` 1). The bundled sample model's left elbow has 10.9 mm of flesh: bent
  90°, 5.4 mm; 135°, 9.3 mm.
- `PoseBundle` sends each joint's fold while any joint folds 0.1 mm or more ([delivery.md](delivery.md#pose)).

Soft flesh also sways on its bone: when the bone starts or stops it goes on a little and swings back, and where a
finger presses it and lets go it gives and springs back. A page moves the skin by `jiggle`, more where the flesh is
deep, which it finds from the model's vertices.

- The joints that sway are every humanoid joint with vertices of its own over a bone, by one rule: the model entry
  names no part. Every joint whose vertices are a swaying joint's flesh (a twist joint under it) carries its sway.
- The flesh of a joint is a mass on a spring to the bone (`jiggle_hz` 6, `jiggle_damping` 0.35) at its middle: on the
  bone, between the joint and the mean of the humanoid joints next below it, where the middle of its vertices is at
  rest. Its shift `x` (model's frame) goes `x'' = -ω² (x - x_press) - 2 ζ ω x' - a`, `a` the acceleration of the
  middle as the bone carries it, from `JointCapsules` (the joints' places after the tick and their time: run `Flesh`
  where the world has `Articulation`). Gravity is not in it: the flesh at rest already hangs under it. A tick solves
  the spring exactly, `a` held over it. It never stands off further than `jiggle_share` (0.3) of the joint's flesh
  (the upper quartile of its vertices' depths).
- A dent on a swaying joint, or on a joint whose vertices are its flesh (a forearm's twist bone), pushes the flesh's
  middle away from the dent's point by `jiggle_press` (0.3) of its depth, so the flesh gives under a press and swings
  back when it is let go.
- `jiggle = weight × x`, `weight = min(flesh / jiggle_depth, 1)` (`jiggle_depth` 0.02 m): flesh that deep or deeper
  sways fully, thinner flesh (a finger's) by its depth against it. A page moves the skin by it where the bones have put
  it. When the frames' time does not
  move on (a world held still), the sway is kept; after a gap of more than 0.25 s, it starts again from rest.
- `PoseBundle` sends the joints whose flesh sways 0.1 mm or more ([delivery.md](delivery.md#pose)).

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

"""Blood under the skin of the Articulated entities: ``Blood`` (late).

The colour of skin where light scatters under it is the blood in it. Two things move that blood here, and a page draws
both from these values (it turns the colour and the strength of the light scattered under the skin; it does not paint
the texture):

- Pale spots (``JointBlood``: ``joint``, ``point``, ``radius``, ``drained``; slot ``k`` follows dent ``k`` of
  ``Dents``, articulation.py). While a press or a grab holds dent ``k`` (``Dents.pressed``), the spot is where the dent
  is (its joint, point and radius) and the blood is pushed out of the skin there: ``drained`` goes toward 1, 1/e of
  what is left in ``drain_s``. The skin held so owes blood: ``owed`` grows by ``drained / owe_s`` a second, up to 1.
  After the dent is let go the spot stays where it was, and the blood comes back: ``drained`` goes toward
  ``-rush × owed`` (below 0: more blood than at rest, the skin redder than around it) in ``refill_s`` (1/e left), and
  ``owed`` fades in ``owed_s`` (1/e left), so a short press comes back pale to its colour and a long one flushes red
  for a while first. A spot with ``|drained|`` and ``rush × owed`` both under ``NONE`` and nothing holding it is let
  go (``joint`` -1). A dent pressed again at another place takes its spot there. A strike (``Dents.struck``: the
  newton-seconds of a finger swept fast onto the body, ``touch.RayHitSystem``) makes its spot owe ``strike_owe`` a
  newton-second more (up to 1): the hand is off at once, so the spot hardly pales and flushes red where it was struck,
  fading in ``owed_s``.
- Flush (``JointBlood.flush``, 0..1 for each joint). Moving warms the body and the skin fills with blood where the
  model's entry says it shows. ``effort`` (0..1) rises by ``power / effort_full / warm_s`` a second, ``power`` being
  the mean of the squared angular speeds (rad²/s²) of the joints with a VRM humanoid bone name between this tick's
  ``JointPose`` and the one before (each speed taken as ``2 sin(θ/2) / dt`` for the angle θ turned in the tick: the
  angle itself while it is small; at most ``BURST × effort_full``, so a jump of the pose, as the body's first steps from
  its rest pose to its first target, does not warm it), and falls to 1/e of itself in ``cool_s``. It is taken in steps, at most ``hz`` a
  second of the world's time (a tick that reaches ``1 / hz`` since the step before takes the pose then and now and the
  time between): a flush comes and goes over seconds, so it need not be taken every tick. Each joint's
  flush is ``effort`` times the
  weight of the first part of the model entry's ``blood.flush`` (``{part of a joint name or a humanoid bone name:
  0..1}``) its name holds; 0 where none does. An entry with no ``blood`` flushes nowhere (its pale spots still come).
- Flush places (``JointBlood`` slots ``MAX_DENTS`` on). A face flushes first on the cheeks, the ears and the nose, not
  all over as one joint does. When a model is read, the places of its head are found from its vertices and eyes at rest
  (``flesh.flush_places``), and those the entry's ``blood.places`` (``{"cheek" | "ear" | "nose": 0..1}``) weighs
  take the slots after the dents' (the cheeks and the ears by side, then the nose): the head's joint, the point in its
  frame and the radius. At each step of the flush the slot's ``drained`` is ``-effort × weight`` (blood above the
  joint's flush, as a pale spot past its colour, so a page draws it the same way); a place flushed less than ``NONE`` is
  let go (``joint`` -1). An entry with no ``blood.places`` has none.

The entity gets ``JointBlood`` the first tick it has ``JointPose``. Run it after ``Articulation`` (late), so it reads
the dents and the pose of the tick.
"""

from __future__ import annotations

import math
from typing import ClassVar, NamedTuple

import numpy as np
from nonoha_core.data_type import PropertyDataType

from .articulation import (
    ARTICULATED,
    DENTS,
    JOINT_POSE,
    MAX_DENTS,
    MAX_JOINTS,
    model_file,
    quat_rotate,
)
from .ecs import World
from .flesh import FLUSH_PLACES, flush_places
from .flesh_motion import rest_skin
from .skeleton import read_joint_table
from .step import PHASE_LATE
from .system_node import SystemNode
from .systems import Context

NONE = 0.01  # a spot drained less than this, and owing less than its rush would show, is let go
BURST = 4.0  # the power of a step is at most this many full efforts
MAX_PLACES = 5  # the flush places of a head: two cheeks, two ears and the nose
MAX_SPOTS = MAX_DENTS + MAX_PLACES  # a slot for each dent's pale spot, then one for each flush place
JOINT_BLOOD = {"persist": True, "fields": {"joint": {"dtype": "i16", "shape": [MAX_SPOTS], "default": [-1] * MAX_SPOTS},
                                           "point": {"dtype": "f32", "shape": [MAX_SPOTS, 3]},
                                           "radius": {"dtype": "f32", "shape": [MAX_SPOTS]},
                                           "drained": {"dtype": "f32", "shape": [MAX_SPOTS]},
                                           "owed": {"dtype": "f32", "shape": [MAX_SPOTS]},
                                           "flush": {"dtype": "f32", "shape": [MAX_JOINTS]},
                                           "effort": {"dtype": "f32"}}}


class ModelBlood(NamedTuple):
    """What is read of a model: its joints with a humanoid bone name (whose speeds make ``power``), each joint's flush
    weight (all 0: it flushes nowhere), whether any joint flushes, and its flush places: the head's joint (-1: none),
    each place's point (in that joint's frame, metres), radius and weight."""

    humanoid: np.ndarray
    weight: np.ndarray
    flushes: bool
    place_joint: int = -1
    place_point: np.ndarray = np.zeros((0, 3))
    place_radius: np.ndarray = np.zeros(0)
    place_weight: np.ndarray = np.zeros(0)


class BloodEntry(NamedTuple):
    """A model entry's ``blood``: the parts of joint names (or humanoid bone names) the flush shows on and the flush
    places (``flesh.FLUSH_PLACES``), each with its weight."""

    flush: dict[str, float]
    places: dict[str, float]


def mean_square_speed(before: np.ndarray, now: np.ndarray, dt: float) -> float:
    """The mean of the joints' squared angular speeds (rad²/s²) between two poses (count × 4 unit rotations, x y z w)
    ``dt`` seconds apart, each speed ``2 sin(θ/2) / dt`` for the angle θ turned (θ while it is small): ``1 - dot²`` is
    ``sin²(θ/2)``, so it takes no arc cosine."""
    dot = (before * now).sum(axis=1)  # a few joints: einsum costs more than it saves
    return 4.0 * max(float(len(dot)) - float(dot @ dot), 0.0) / (len(dot) * dt * dt)


def _weights(of, name: str) -> dict[str, float]:
    if not (isinstance(of, dict) and all(isinstance(k, str) and k and not isinstance(w, bool)
                                         and isinstance(w, int | float) and 0.0 <= w <= 1.0 for k, w in of.items())):
        raise ValueError(f"'blood.{name}' must be a dict of names to numbers from 0 to 1")
    return {k: float(w) for k, w in of.items()}


def blood_entry(blood) -> BloodEntry:
    """What a model entry's ``blood`` gives (``{"flush": {part: 0..1}, "places": {place: 0..1}}``, both optional);
    ValueError for another form."""
    if not isinstance(blood, dict) or set(blood) - {"flush", "places"}:
        raise ValueError("'blood' is a dict of 'flush' and 'places'")
    places = _weights(blood.get("places", {}), "places")
    if set(places) - set(FLUSH_PLACES):
        raise ValueError(f"'blood.places' names only {', '.join(FLUSH_PLACES)}")
    return BloodEntry(_weights(blood.get("flush", {}), "flush"), places)


class BloodSystem(SystemNode):
    """Blood under the skin of the Articulated entities: pale where a press or a grab holds it, coming back (redder
    after a long hold) when let go, and a flush where the model shows it after moving (JointBlood)"""

    NODE_TYPE = "Blood"
    PHASES = (PHASE_LATE,)
    COMPONENTS: ClassVar[dict] = {"Articulated": ARTICULATED, "JointPose": JOINT_POSE, "Dents": DENTS,
                                  "JointBlood": JOINT_BLOOD}
    PROPERTIES: ClassVar[dict] = {
        "drain_s": {"description": "Seconds the blood under a held dent takes to go out (1/e left)",
                    "data_type": "f64", "default_value": 0.15},
        "refill_s": {"description": "Seconds the blood takes to come back after a dent is let go (1/e left)",
                     "data_type": "f64", "default_value": 0.7},
        "owe_s": {"description": "Seconds a fully drained spot is held to owe all the blood it can (owed 1)",
                  "data_type": "f64", "default_value": 4.0},
        "owed_s": {"description": "Seconds what a spot owes takes to fade after it is let go (1/e left)",
                   "data_type": "f64", "default_value": 4.0},
        "rush": {"description": "How far below 0 drained goes after a spot owing 1 is let go (redder than at rest)",
                 "data_type": "f64", "default_value": 0.4},
        "strike_owe": {"description": "What a spot owes for each newton-second of a strike on it (owed is at most 1)",
                       "data_type": "f64", "default_value": 0.4},
        "effort_full": {"description": "Mean squared angular speed (rad²/s²) of the humanoid joints that is a full effort",
                        "data_type": "f64", "default_value": 1.0},
        "warm_s": {"description": "Seconds of a full effort that warm the body from rest to effort 1",
                   "data_type": "f64", "default_value": 20.0},
        "cool_s": {"description": "Seconds the effort takes to fall to 1/e of itself", "data_type": "f64",
                   "default_value": 40.0},
        "hz": {"description": "Steps a second of the world's time, at most, the effort and the flush are taken in",
               "data_type": "f64", "default_value": 10.0},
    }

    def __init__(self, name: str):
        super().__init__(name)
        self.drain_s, self.refill_s, self.owe_s, self.owed_s, self.rush = 0.15, 0.7, 4.0, 4.0, 0.4
        self.strike_owe = 0.4
        self.effort_full, self.warm_s, self.cool_s, self.hz = 1.0, 20.0, 40.0, 10.0
        self._models: dict[int, ModelBlood | None] = {}  # model -> what is read of it; None: not read
        self._read_at: tuple = ()  # (world, epoch, resources_rev) the models were read for
        # (world, entity) -> the world's time of its last step and its humanoid joints' JointPose then
        self._last: dict[tuple[int, int], tuple[float, np.ndarray]] = {}

    def set_properties(self, properties: dict[str, PropertyDataType]):
        names = ("drain_s", "refill_s", "owe_s", "owed_s", "rush", "strike_owe", "effort_full", "warm_s", "cool_s", "hz")
        values = {k: float(properties.get(k, getattr(self, k))) for k in names}  # type: ignore[arg-type]  # data_type f64
        if not (min(values["rush"], values["strike_owe"]) >= 0
                and min(v for k, v in values.items() if k not in ("rush", "strike_owe")) > 0):
            raise ValueError("rush and strike_owe must be 0 or more, and effort_full, hz and the seconds above 0")
        self.drain_s, self.refill_s, self.owe_s = values["drain_s"], values["refill_s"], values["owe_s"]
        self.owed_s, self.rush, self.effort_full = values["owed_s"], values["rush"], values["effort_full"]
        self.strike_owe = values["strike_owe"]
        self.warm_s, self.cool_s, self.hz = values["warm_s"], values["cool_s"], values["hz"]
        self.properties.update(properties)

    def run(self, world: World, ctx: Context) -> None:
        rows = world.view("Articulated", "JointPose")
        rows = rows[world.col("JointPose", "count")[rows] > 0]
        ids = world.ids(rows)
        lacking = ids[~world.has("JointBlood")[rows]]
        if len(lacking):
            world.add(lacking, "JointBlood")
        self._read_models(world, ctx, rows)
        dt = max(float(ctx.dt), 0.0)
        seen = set()
        for row, entity in zip(rows.tolist(), ids.tolist()):
            key = (ctx.world_id, int(entity))
            seen.add(key)
            self._spots(world, row, dt)
            self._flush(world, row, key, float(ctx.now))
        for key in [k for k in self._last if k[0] == ctx.world_id and k not in seen]:
            del self._last[key]

    def _spots(self, world: World, row: int, dt: float) -> None:
        joint = world.col("JointBlood", "joint")[row, :MAX_DENTS]
        held = world.col("Dents", "pressed")[row] if world.has("Dents")[row] else None
        if (held is None or not held.any()) and joint.max() < 0:
            return  # nothing pressed and no spot: nothing moves
        pressed = (held != 0) & (world.col("Dents", "joint")[row] >= 0) if held is not None \
            else np.zeros(MAX_DENTS, dtype=bool)
        drained = world.col("JointBlood", "drained")[row, :MAX_DENTS]
        owed = world.col("JointBlood", "owed")[row, :MAX_DENTS]
        if pressed.any():
            joint[pressed] = world.col("Dents", "joint")[row][pressed]
            world.col("JointBlood", "point")[row, :MAX_DENTS][pressed] = world.col("Dents", "point")[row][pressed]
            world.col("JointBlood", "radius")[row, :MAX_DENTS][pressed] = world.col("Dents", "radius")[row][pressed]
        if dt <= 0.0:
            return
        # every dent's slot at once (a few): a slot with no spot has 0 drained and 0 owed, and stays so
        goal = np.where(pressed, 1.0, -self.rush * owed)
        left = np.where(pressed, math.exp(-dt / self.drain_s), math.exp(-dt / self.refill_s))
        drained[:] = goal + (drained - goal) * left
        owed[:] = np.where(pressed, np.minimum(owed + drained * (dt / self.owe_s), 1.0),
                           owed * math.exp(-dt / self.owed_s))
        struck = world.col("Dents", "struck")[row] if held is not None else None
        if struck is not None and struck.any():  # a strike owes blood at once
            owed[:] = np.minimum(owed + struck * self.strike_owe, 1.0)
        shown = self.rush * owed < NONE  # what it owes would not show
        gone = ~pressed & (joint >= 0) & (np.abs(drained) < NONE) & shown
        if gone.any():
            joint[gone], drained[gone], owed[gone] = -1, 0.0, 0.0

    def _flush(self, world: World, row: int, key: tuple[int, int], now: float) -> None:
        last = self._last.get(key)
        if last is not None and 0.0 <= now - last[0] < 1.0 / self.hz - 1e-9:
            return  # between steps: the effort and the flush stay
        n = int(world.col("JointPose", "count")[row])
        model = self._models.get(int(world.col("Articulated", "model")[row]))
        flush = world.col("JointBlood", "flush")[row]
        if model is None or len(model.weight) != n:  # not read, or another model's joints: no power, no flush
            self._last.pop(key, None)
            flush[:] = 0.0
            world.col("JointBlood", "joint")[row, MAX_DENTS:] = -1
            world.col("JointBlood", "drained")[row, MAX_DENTS:] = 0.0
            return
        rot = world.col("JointPose", "rot")[row, model.humanoid]  # a copy: the pose of the next tick is written over
        self._last[key] = (now, rot)
        if last is None or now <= last[0]:
            return  # the first step, or the world's time went back: the next step takes the power
        dt = now - last[0]
        power = min(mean_square_speed(last[1], rot, dt), BURST * self.effort_full) if len(rot) else 0.0
        effort = world.col("JointBlood", "effort")
        effort[row] = min(float(effort[row]) * math.exp(-dt / self.cool_s) + power / self.effort_full * dt / self.warm_s,
                          1.0)
        if model.flushes:
            flush[:n] = float(effort[row]) * model.weight
        if model.place_joint >= 0:
            self._places(world, row, model, float(effort[row]))

    @staticmethod
    def _places(world: World, row: int, model: ModelBlood, effort: float) -> None:
        """The flush places' slots: each place flushed ``effort × weight``, as blood above the joint's flush."""
        k = len(model.place_weight)
        amount = effort * model.place_weight
        shown = amount >= NONE
        joint = world.col("JointBlood", "joint")[row, MAX_DENTS:MAX_DENTS + k]
        joint[:] = np.where(shown, model.place_joint, -1)
        world.col("JointBlood", "drained")[row, MAX_DENTS:MAX_DENTS + k] = np.where(shown, -amount, 0.0)
        world.col("JointBlood", "point")[row, MAX_DENTS:MAX_DENTS + k] = model.place_point
        world.col("JointBlood", "radius")[row, MAX_DENTS:MAX_DENTS + k] = model.place_radius

    def _read_models(self, world: World, ctx: Context, rows: np.ndarray) -> None:
        """Read each model of ``rows`` not read yet (once per reading of the resource table): its humanoid joints, the
        flush weights of its entry's ``blood`` and its head's flush places."""
        at = (ctx.world_id, ctx.epoch, ctx.resources_rev)
        if at != self._read_at:
            self._read_at = at
            self._models.clear()
        for model in set(world.col("Articulated", "model")[rows].tolist()) - self._models.keys():
            read = None
            try:
                entry = ctx.resources["model_defs"][int(model)]
                parts = blood_entry(entry.get("blood", {}))
                table = read_joint_table(model_file(ctx, int(model)))
                bone_of = {j: bone for bone, j in table.humanoid.items()}
                weight = np.array([next((w for part, w in parts.flush.items()
                                         if part in name or part in bone_of.get(i, "")), 0.0)
                                   for i, name in enumerate(table.names)], dtype=np.float32)
                read = ModelBlood(np.array(sorted(table.humanoid.values()), dtype=np.int64), weight, bool(weight.any()),
                                  *self._model_places(table, parts.places))
            except (OSError, ValueError, KeyError) as e:
                self._warn_once(f"model {model}", "model %d's joints are not read (its skin does not flush): %s",
                                model, e)
            self._models[int(model)] = read

    @staticmethod
    def _model_places(table, weights: dict[str, float]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """A model's flush places the entry weighs (ModelBlood's place_ fields): none without a humanoid head, with no
        vertices of its own, or with no weight."""
        head = table.humanoid.get("head", -1)
        if head < 0 or not any(weights.values()):
            return -1, np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        rest = rest_skin(table)
        points = np.concatenate([rest.placed[i] for i in range(len(table)) if rest.owner[i] == head]
                                or [np.zeros((0, 3))])
        eyes = {k: rest.positions[table.humanoid[k]] for k in ("leftEye", "rightEye") if k in table.humanoid}
        places = [p for p in flush_places(points, rest.positions[head], eyes) if weights.get(p.name, 0.0) > 0.0]
        if not places:
            return -1, np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        back = rest.rotations[head] * np.array([-1.0, -1.0, -1.0, 1.0])  # the model's frame to the head's at rest
        point = quat_rotate(np.broadcast_to(back, (len(places), 4)), np.array([p.point for p in places])
                            - rest.positions[head])
        return (head, point.astype(np.float32), np.array([p.radius for p in places], dtype=np.float32),
                np.array([weights[p.name] for p in places], dtype=np.float32))

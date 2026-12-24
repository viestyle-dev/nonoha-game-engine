"""Clips made from motion files: an animation of a glTF (``.gltf``, ``.glb``, ``.vrm``), a VRM animation (``.vrma``), a
BVH motion capture (``.bvh``, read as a glTF by ``bvh.gltf_of_bvh``) or an MMD motion (``.vmd``, read as a glTF by
``vmd.gltf_of_vmd``), turned into the joint tracks of ``anim`` (the VRM animation form).

A clip file (``anims/<name>.anim.json``) may name a motion file instead of holding tracks::

    {"format": 1, "motion": [{"file": "motions/mine.vrma"},
                             {"file": "motions/pack.glb", "animation": "Idle_Loop", "joints": "motions/pack.joints.json"}]}

``motion`` is one motion or a list of them, of which the first whose file is there is played (else the last: a file a
user may put, then the one shipped; the rule of the resource table's ``models``). Each motion's keys are of its own
file, so the part, the turn and the joint map of a shipped take are not put on a user's file.

- ``file``: the path of the motion file in the data folder.
- ``animation``: the name of the animation to take from a file that has several. A file with one animation (a
  ``.vrma`` has one) plays it, whatever the name.
- ``joints``: which node is which VRM humanoid bone (``{"hips": "pelvis", "leftUpperArm": "upperarm_l", ...}``), or
  the path of a JSON file in the data folder that holds that object, for a file with no humanoid of its own. A
  ``.vrma`` (``VRMC_vrm_animation``) and a VRM carry theirs, which is taken before ``joints``; a ``.bvh`` needs
  ``joints`` (its joint names are the node names). A ``.vmd`` is laid on MMD's standard bones and carries their
  humanoid, taken before ``joints``.
- ``arms``: for a ``.vmd``, the degrees the arms of the model it was made for lie below the horizontal at rest
  (``vmd.ARMS_DEG`` if not given); a file of another kind does not read it.

``clip_of_gltf(doc, buffers, animation, joints)`` makes the clip: for each humanoid bone, the turn of its node from
its rest rotation in the file's frame, Gd(t) = G(t) G_rest⁻¹ (G: the node's rotation in the file's frame), taken
relative to the nearest bone above it that is in the clip: Gd(above)⁻¹ Gd(bone). That is a rotation in the model's
frame of the joint at rest, the form ``anim`` reads, so the clip plays on any model whose rest is a T-pose (a VRM).

- The file's rest pose is a T-pose (the rule of a VRM animation): the upper arms lie within ``T_POSE_DEG`` of the
  model's left and right, else ``ClipError``. A file whose model faces -Z (its left bones at -X) is turned half round
  about Y, so the clip faces +Z with its left at +X.
- Only rotations are read: the nodes' translations (root motion, the hips' height) and scales are not. Samplers
  ``LINEAR`` and ``STEP`` are sampled as written; a ``CUBICSPLINE`` one by its values, without its tangents.
- The clip's times are every key of the rotations of the bones and the nodes above them, from the first (made 0).
- The elbows and the knees are put on their hinges (``HINGES``): where the file bends one out of its hinge's plane (a
  capture whose upper arm is twisted otherwise than the model's at rest), the turn about the bone's axis that takes the
  bend into the plane is moved from the elbow (knee) to the upper arm (leg), so the elbow bends as a hinge and every
  bone below turns as in the file. An elbow bent less than ``HINGE_FROM_DEG`` keeps its turn (its plane is not known),
  one bent ``HINGE_FULL_DEG`` or more is put on the hinge whole, and one between, in part.

A motion may also say how its clip is made of the file's animation, in this order:

- ``from``, ``to``: the part played, in seconds of the animation (from its first key); the turns at the ends are
  sampled, so a part of a long take (a motion capture) is a clip of its own.
- ``front``: ``true`` turns the clip about the vertical (Y) so the hips face +Z on the mean of their keys (a take
  whose actor faced elsewhere).
- ``loop``: seconds at the end over which each joint is bent onto its first turn (eased), so the clip ends where it
  starts and loops without a jump.

A clip doc that names a motion may hold ``tracks`` too: joint tracks (the form of ``anim``) of the joints the motion
file does not turn, such as the fingers of a file without them. A joint the file turns keeps the file's track, so a
user's file that has fingers plays its own; a joint whose track in the file stays within ``STILL_DEG`` of its rest
all the time (a VMD's unkeyed fingers) is not turned, and a track beside the motion takes its place. Their keys may run past the motion's end, where they are not reached.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import datafiles
from .anim import Clip, ClipError, Track, read_tracks, sample
from .articulation import CONJUGATE, quat_mul, quat_rotate, unit_rotations
from .bvh import gltf_of_bvh
from .skeleton import accessor, humanoid_nodes, read_buffers, read_chunks
from .vmd import ARMS_DEG, gltf_of_vmd

MOTION_SUFFIXES = (".glb", ".gltf", ".vrma", ".vrm", ".bvh", ".vmd")
JOINT_MAP_SUFFIXES = (".json",)
T_POSE_DEG = 25.0  # how far the rest of an upper arm may lie from the T-pose's
HALF_TURN_Y = np.array([0.0, 1.0, 0.0, 0.0])
IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
# a hinge: the bone above, the bone that bends, the bone's direction at rest and the side it bends to (model axes)
HINGES = tuple((f"{side}Upper{limb}", f"{side}Lower{limb}", along, toward)
               for limb, toward in (("Arm", (0.0, 0.0, 1.0)), ("Leg", (0.0, 0.0, -1.0)))
               for side in ("left", "right")
               for along in [((1.0 if side == "left" else -1.0), 0.0, 0.0) if limb == "Arm" else (0.0, -1.0, 0.0)])
HINGE_FROM_DEG = 5.0  # an elbow (knee) bent less is left as it is
HINGE_FULL_DEG = 20.0  # an elbow (knee) bent this much or more is put on its hinge whole
STILL_DEG = 0.01  # a joint of a motion file that never turns farther from its rest is not turned by the file


def motion_clip(data_dir: Path | None, motion, tracks=None) -> Clip:
    """The clip of the ``motion`` of a clip doc and its ``tracks`` (see above); ``ClipError`` with what is wrong
    otherwise."""
    if data_dir is None:
        raise ClipError("a motion file is read from the data folder, and there is none")
    motions = motion if isinstance(motion, list) else [motion]
    if not motions or not all(isinstance(m, dict) for m in motions):
        raise ClipError("'motion' is a JSON object with 'file', or a list of them")
    for m in motions:
        unknown = set(m) - {"file", "animation", "joints", "arms", "from", "to", "front", "loop"}
        if unknown:
            raise ClipError(f"'motion' has no {sorted(unknown)}")
    motion = _pick(data_dir, motions)
    start, stop, loop = (_seconds(motion, key) for key in ("from", "to", "loop"))
    front = motion.get("front", False)
    if not isinstance(front, bool):
        raise ClipError(f"'front' is true or false, got {front!r}")
    fill = () if tracks is None else read_tracks(tracks)
    if any(not t.joint for t in fill):
        raise ClipError("the 'tracks' beside a motion are joint tracks")
    clip = _read_motion(data_dir, motion)
    if start is not None or stop is not None:
        clip = part_of(clip, start or 0.0, clip.duration if stop is None else stop)
    if front:
        clip = facing_front(clip)
    if loop is not None:
        clip = closed_loop(clip, loop)
    still = math.cos(math.radians(STILL_DEG) / 2.0)
    turned = {t.joint for t in clip.tracks if np.any(np.abs(t.values[:, 3]) < still)}
    filled = tuple(t for t in fill if t.joint not in turned)
    held = {t.joint for t in filled}
    return Clip(clip.duration, tuple(t for t in clip.tracks if t.joint not in held) + filled)


def _seconds(motion: dict, key: str) -> float | None:
    value = motion.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ClipError(f"{key!r} is seconds of 0 or more, got {value!r}")
    return float(value)


def _read_motion(data_dir: Path, motion: dict) -> Clip:
    path = motion["file"]
    animation = motion.get("animation")
    if animation is not None and not isinstance(animation, str):
        raise ClipError("'animation' is the name of an animation of the file")
    joints = _joint_map(data_dir, motion.get("joints"))
    arms = motion.get("arms", ARMS_DEG)
    if isinstance(arms, bool) or not isinstance(arms, (int, float)):
        raise ClipError(f"'arms' is degrees, got {arms!r}")
    try:
        file = datafiles.resolve(data_dir, path, MOTION_SUFFIXES)
        if file.suffix.lower() == ".bvh":
            doc, buffers = gltf_of_bvh(file.read_text(encoding="utf-8"), file.stem)
        elif file.suffix.lower() == ".vmd":
            doc, buffers = gltf_of_vmd(file.read_bytes(), file.stem, float(arms))
        else:
            doc, binary = read_chunks(file)
            buffers = read_buffers(file, doc, binary)
    except ClipError as e:
        raise ClipError(f"{path!r}: {e}") from e
    except (OSError, ValueError) as e:
        raise ClipError(f"cannot read the motion file {path!r}: {e.__class__.__name__}") from e
    try:
        return clip_of_gltf(doc, buffers, animation, joints)
    except ClipError as e:
        raise ClipError(f"{path!r}: {e}") from e


def _pick(data_dir: Path, motions: list[dict]) -> dict:
    """The motion played: the first whose file is there, else the last; ``ClipError`` for a wrong ``file``."""
    for m in motions:
        p = m.get("file")
        if not isinstance(p, str) or not p:
            raise ClipError("'file' is the path of a motion file in the data folder")
        try:
            if datafiles.resolve(data_dir, p, MOTION_SUFFIXES).is_file():
                return m
        except ValueError as e:
            raise ClipError(f"'file' {p!r}: {e}") from e
    return motions[-1]


def _joint_map(data_dir: Path, joints) -> dict[str, str] | None:
    if joints is None:
        return None
    if isinstance(joints, str):
        try:
            joints = datafiles.read_json(datafiles.resolve(data_dir, joints, JOINT_MAP_SUFFIXES))
        except (OSError, ValueError) as e:
            raise ClipError(f"cannot read the joint map {joints!r}: {e.__class__.__name__}") from e
    if not isinstance(joints, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in joints.items()):
        raise ClipError("'joints' is an object of VRM humanoid bone -> node name, or the path of a file of one")
    return joints


def clip_of_gltf(doc: dict, buffers: list[bytes], animation: str | None = None,
                 joints: dict[str, str] | None = None) -> Clip:
    """The clip of one animation of a glTF ``doc`` (see above)."""
    nodes = doc.get("nodes", [])
    bones = _bones(doc, joints)
    chosen = _animation(doc, animation)
    parent = {c: i for i, node in enumerate(nodes) for c in node.get("children", [])}
    rest_local = unit_rotations(np.array([node.get("rotation", IDENTITY) for node in nodes], dtype=np.float64))
    rest_world, rest_at = _rest(nodes, parent, rest_local)

    turn = _turn(rest_at, bones)
    _refuse_unless_t_pose(rest_at, bones, turn)

    def chain(i: int) -> list[int]:
        up = [i]
        while up[-1] in parent:
            up.append(parent[up[-1]])
        return up[::-1]

    used = sorted({n for node in bones.values() for n in chain(node)})
    channels = {}
    for channel in chosen.get("channels", []):
        target = channel.get("target", {})
        if target.get("path") == "rotation" and target.get("node") in used:
            channels[target["node"]] = chosen["samplers"][channel["sampler"]]
    if not channels:
        raise ClipError("the animation turns none of the humanoid bones")
    keys = {n: _keys(doc, buffers, sampler) for n, sampler in channels.items()}
    times = np.unique(np.concatenate([t for t, _, _ in keys.values()]))
    times = times - times[0]
    duration = float(times[-1])
    if duration <= 0.0:
        raise ClipError("the animation has one time only")

    local = {n: np.broadcast_to(rest_local[n], (len(times), 4)) for n in used}
    first = min(float(t[0]) for t, _, _ in keys.values())
    for n, (t, values, interp) in keys.items():
        local[n] = _sample(t - first, values, interp, times)
    world: dict[int, np.ndarray] = {}
    for n in sorted(used, key=lambda k: len(chain(k))):  # a parent before its children
        world[n] = local[n] if n not in parent else quat_mul(world[parent[n]], local[n])

    def delta(node: int) -> np.ndarray:  # the node's turn from rest, in the clip's frame
        d = quat_mul(world[node], rest_world[node] * CONJUGATE)
        return quat_mul(quat_mul(turn, d), turn * CONJUGATE)

    node_bone = {node: name for name, node in bones.items()}
    tracks = []
    for name, node in bones.items():
        above = next((n for n in chain(node)[-2::-1] if n in node_bone), None)
        q = delta(node) if above is None else quat_mul(delta(above) * CONJUGATE, delta(node))
        tracks.append(Track("", "", "", "nlerp", times.astype(np.float64), _one_side(q), name))
    return Clip(duration, on_hinges(tuple(tracks)))


def on_hinges(tracks: tuple[Track, ...]) -> tuple[Track, ...]:
    """``tracks`` (joint tracks with the same times) with each elbow and knee put on its hinge (see above): the turn
    about the bone's axis that takes its bend into the hinge's plane, moved to the bone above."""
    by_joint = {t.joint: t for t in tracks}
    changed: dict[str, Track] = {}
    for upper, lower, along, toward in HINGES:
        if upper not in by_joint or lower not in by_joint:
            continue
        up, low = by_joint[upper], by_joint[lower]
        a, b = np.array(along), np.array(toward)
        d = quat_rotate(low.values, a)  # where the lower bone points, from the upper one
        across = d - np.outer(d @ a, a)
        bend = np.degrees(np.arctan2(np.linalg.norm(across, axis=1), d @ a))
        twist = np.arctan2(np.cross(b, across) @ a, across @ b)  # about the bone's axis, from the hinge's side
        u = np.clip((bend - HINGE_FROM_DEG) / (HINGE_FULL_DEG - HINGE_FROM_DEG), 0.0, 1.0)
        half = 0.5 * twist * u * u * (3.0 - 2.0 * u)
        moved = np.concatenate([np.sin(half)[:, None] * a, np.cos(half)[:, None]], axis=1)
        changed[upper] = Track("", "", "", "nlerp", up.times, _one_side(quat_mul(up.values, moved)), upper)
        changed[lower] = Track("", "", "", "nlerp", low.times, _one_side(quat_mul(moved * CONJUGATE, low.values)),
                               lower)
    return tuple(changed.get(t.joint, t) for t in tracks)


def part_of(clip: Clip, start: float, stop: float) -> Clip:
    """The part of ``clip`` from ``start`` to ``stop`` seconds, its times from 0: each track's keys between and its
    turns at the two ends."""
    if not 0.0 <= start < stop <= clip.duration:
        raise ClipError(f"'from' and 'to' are a part of the animation's {clip.duration:.3f} s, got {start} to {stop}")
    tracks = []
    for track in clip.tracks:
        inner = track.times[(track.times > start) & (track.times < stop)]
        times = np.concatenate([[start], inner, [stop]])
        values = _one_side(sample(track, times).astype(np.float64))
        tracks.append(Track("", "", "", "nlerp", times - start, values, track.joint))
    return Clip(stop - start, tuple(tracks))


def facing_front(clip: Clip) -> Clip:
    """``clip`` turned about Y so the hips face +Z on the mean of their keys."""
    hips = next((track for track in clip.tracks if track.joint == "hips"), None)
    if hips is None:
        raise ClipError("'front' turns the hips, and the clip has none")
    forward = quat_rotate(hips.values, np.array([0.0, 0.0, 1.0])).mean(axis=0)
    half = -0.5 * math.atan2(forward[0], forward[2])
    yaw = np.array([0.0, math.sin(half), 0.0, math.cos(half)])
    turned = Track("", "", "", "nlerp", hips.times, _one_side(quat_mul(yaw, hips.values)), "hips")
    return Clip(clip.duration, tuple(turned if track is hips else track for track in clip.tracks))


def closed_loop(clip: Clip, seconds: float) -> Clip:
    """``clip`` whose last ``seconds`` are bent onto its first turns: each joint is turned by an eased, growing part of
    the turn from its last key to its first, so the clip ends where it starts."""
    if not 0.0 < seconds <= clip.duration:
        raise ClipError(f"'loop' is seconds within the clip's {clip.duration:.3f} s, got {seconds}")
    tracks = []
    for track in clip.tracks:
        u = np.clip((track.times - (clip.duration - seconds)) / seconds, 0.0, 1.0)
        ease = u * u * (3.0 - 2.0 * u)
        gap = unit_rotations(quat_mul(track.values[0], track.values[-1] * CONJUGATE))
        gap = gap if gap[3] >= 0.0 else -gap  # the short way round
        half = np.arccos(np.clip(gap[3], -1.0, 1.0))
        axis = gap[:3] / max(math.sin(half), 1e-12)
        part = np.concatenate([axis * np.sin(ease * half)[:, None], np.cos(ease * half)[:, None]], axis=1)
        values = _one_side(quat_mul(part, track.values))
        tracks.append(Track("", "", "", "nlerp", track.times, values, track.joint))
    return Clip(clip.duration, tuple(tracks))


def _one_side(q: np.ndarray) -> np.ndarray:
    """Unit rotations ``q`` (n, 4), each on the side of the one before, so nlerp between them takes the short way."""
    q = unit_rotations(q)
    flip = np.einsum("ij,ij->i", q[1:], q[:-1]) < 0.0
    sign = np.cumprod(np.concatenate([[1.0], np.where(flip, -1.0, 1.0)]))
    return q * sign[:, None]


def _bones(doc: dict, joints: dict[str, str] | None) -> dict[str, int]:
    """VRM humanoid bone -> node of ``doc``."""
    extension = doc.get("extensions", {}).get("VRMC_vrm_animation")
    if extension is not None:
        bones = extension.get("humanoid", {}).get("humanBones", {})
        return {name: int(bone["node"]) for name, bone in bones.items()}
    own = humanoid_nodes(doc)
    if own:
        return own
    if joints is not None:
        index = {}
        for i, node in enumerate(doc.get("nodes", [])):
            index.setdefault(node.get("name"), i)
        missing = sorted(v for v in joints.values() if v not in index)
        if missing:
            raise ClipError(f"the joint map names nodes the file does not have: {missing[:5]}")
        return {bone: index[node] for bone, node in joints.items()}
    raise ClipError("the file has no humanoid (VRMC_vrm_animation or a VRM): give 'joints'")


def _animation(doc: dict, name: str | None) -> dict:
    animations = doc.get("animations", [])
    if len(animations) == 1:
        return animations[0]
    if name is None:
        raise ClipError(f"the file has {len(animations)} animations: name one with 'animation'")
    for a in animations:
        if a.get("name") == name:
            return a
    names = [a.get("name") for a in animations]
    raise ClipError(f"no animation {name!r} (the file has {names[:8]}{' ...' if len(names) > 8 else ''})")


def _rest(nodes: list, parent: dict[int, int], rest_local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each node's rest rotation and position in the file's frame (scales are not read)."""
    rotation = np.tile(IDENTITY, (len(nodes), 1))
    position = np.zeros((len(nodes), 3))
    done: set[int] = set()

    def visit(i: int):
        if i in done:
            return
        t = np.array(nodes[i].get("translation", (0.0, 0.0, 0.0)), dtype=np.float64)
        if i in parent:
            visit(parent[i])
            p = parent[i]
            rotation[i] = quat_mul(rotation[p], rest_local[i])
            position[i] = position[p] + quat_rotate(rotation[p], t)
        else:
            rotation[i], position[i] = rest_local[i], t
        done.add(i)

    for i in range(len(nodes)):
        visit(i)
    return rotation, position


def _turn(rest_at: np.ndarray, bones: dict[str, int]) -> np.ndarray:
    """The turn from the file's frame to the clip's: a half turn about Y when the file's left bones are at -X."""
    for left, right in (("leftUpperLeg", "rightUpperLeg"), ("leftUpperArm", "rightUpperArm")):
        if left in bones and right in bones:
            return HALF_TURN_Y if rest_at[bones[left], 0] < rest_at[bones[right], 0] else IDENTITY
    raise ClipError("the humanoid has no left and right upper legs or arms")


def _refuse_unless_t_pose(rest_at: np.ndarray, bones: dict[str, int], turn: np.ndarray) -> None:
    for side, out in (("left", 1.0), ("right", -1.0)):
        arm, elbow = bones.get(f"{side}UpperArm"), bones.get(f"{side}LowerArm")
        if arm is None or elbow is None:
            continue
        d = quat_rotate(turn, rest_at[elbow] - rest_at[arm])
        size = float(np.linalg.norm(d))
        if size < 1e-9:
            raise ClipError(f"the {side} upper arm has no length at rest")
        angle = math.degrees(math.acos(max(-1.0, min(1.0, out * float(d[0]) / size))))
        if angle > T_POSE_DEG:
            raise ClipError(f"the rest is not a T-pose: the {side} upper arm lies {angle:.0f}° from it "
                            f"(at most {T_POSE_DEG:.0f}°)")


def _keys(doc: dict, buffers: list[bytes], sampler: dict) -> tuple[np.ndarray, np.ndarray, str]:
    times = accessor(doc, buffers, sampler["input"]).reshape(-1).astype(np.float64)
    values = accessor(doc, buffers, sampler["output"]).astype(np.float64)
    interp = sampler.get("interpolation", "LINEAR")
    if interp == "CUBICSPLINE":
        values = values.reshape(len(times), 3, 4)[:, 1]  # in-tangent, value, out-tangent
    values = values.reshape(len(times), 4)
    if len(times) == 0 or np.any(np.diff(times) <= 0.0):
        raise ClipError("an animation's keys do not rise")
    return times, unit_rotations(values), interp


def _sample(t: np.ndarray, values: np.ndarray, interp: str, at: np.ndarray) -> np.ndarray:
    """The rotations of keys ``(t, values)`` at the times ``at``: nlerp between keys (``STEP``: the key before)."""
    i = np.clip(np.searchsorted(t, at, side="right") - 1, 0, len(t) - 1)
    if interp == "STEP" or len(t) == 1:
        return values[i]
    j = np.minimum(i + 1, len(t) - 1)
    span = np.where(j > i, t[j] - t[i], 1.0)
    w = np.clip((at - t[i]) / span, 0.0, 1.0)[:, None]
    a, b = values[i], values[j]
    b = np.where(np.einsum("ij,ij->i", a, b)[:, None] < 0.0, -b, b)
    return unit_rotations(a * (1.0 - w) + b * w)

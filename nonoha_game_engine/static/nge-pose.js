// The poses of the PoseBundle node (pose_bundle.py) on a page: read a bundle, keep the last ones by engine time, take
// the pose at a time between two of them, and write it on the bones of the same model. It imports nothing: a page
// gives it the bones of the model it loaded with its own three.js (GLTFLoader).
//
// The bundle (little endian): a head of 16 bytes (tick u32, format u16, rows u16, time f64: seconds since the world's
// first tick, the time of the signals), then each row: entity id u32, model u16, joints u16, where its root joints stand
// off their rest places as f32 x, y, z (metres in the model's frame) and u32 0, and per joint its rotation relative to the
// rest rotation as i16 x, y, z, w in steps of 1/32767; then the row's surface: expressions u8,
// dents u8, wet joints u16 (W: the row's joints, or 0 when it is dry), drops u8, pale spots u8, flushed joints u16 (F:
// the row's joints, or 0 when none flushes), folded joints u16 (K: the row's joints, or 0 when none folds), swaying
// joints u16 (J),
// each expression's weight u8 (1/255), each joint's film then each joint's soak u8 (1/255, W of each), each joint's
// flush u8 (1/255, F), each joint's fold u8 (0.2 mm, K: how far the flesh at its bend is pushed out), each dent (joint u16, point i16 x y z in
// mm of the joint's frame, radius u16 mm, depth i16 in 0.1 mm, pressed u8: 1 while a press or a grab holds it, and
// slot u8: the same dent has the same slot from bundle to bundle), each drop (id u8, falling u8, joint u16, point i16
// x y z in 0.1 mm of the joint's frame or, falling, of the model's, radius u16 in 0.01 mm, velocity i16 x y z in mm/s
// of the same frame), each pale spot (slot u8, drained i8 in 1/127: 1 the blood is all out, below 0 more than at
// rest, joint u16, point i16 x y z in mm of the joint's frame, radius u16 mm), each swaying joint (joint u16, how far
// its flesh stands off where its bone holds it i8 x y z in 0.2 mm of the model's frame), and zeros to a multiple of 8
// bytes.

export const POSE_FORMAT = 11;
export const POSE_HEAD_BYTES = 16;
export const POSE_ROW_BYTES = 24; // id, model, joints, the root's offset
export const POSE_SURFACE_BYTES = 12;
export const POSE_FOLD_STEP = 0.0002; // metres
export const POSE_DENT_BYTES = 14;
export const POSE_DROP_BYTES = 18;
export const POSE_PALE_BYTES = 12;
export const POSE_JIGGLE_BYTES = 5;
export const POSE_JIGGLE_STEP = 0.0002; // metres
export const POSE_ROT_STEP = 1 / 32767;

/** One bundle: { tick, time, rows: Map(id -> { model, count, root: [x, y, z], rot: Float32Array(count * 4), expressions:
 * Float32Array, film: Float32Array, soak: Float32Array (each joint's water, 0..1; empty: dry), flush: Float32Array
 * (each joint's flush, 0..1; empty: none flushes), fold: Float32Array (each joint's fold, metres; empty: none folds), dents: [{ joint, point: [x, y, z], radius, depth, pressed, slot }],
 * drops: [{ id, falling, joint, point: [x, y, z], radius, velocity: [x, y, z] }], pale: [{ slot, drained, joint,
 * point: [x, y, z], radius }], jiggle: [{ joint, shift: [x, y, z] }] (the joints whose flesh sways a step or more) })
 * } (metres, metres a second). Throws on another format or a length that does not match the rows. */
export function readPoseBundle(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < POSE_HEAD_BYTES) throw new Error(`a pose bundle is ${POSE_HEAD_BYTES} bytes or more`);
  const format = view.getUint16(4, true);
  if (format !== POSE_FORMAT) throw new Error(`pose bundle format ${format} (this page reads ${POSE_FORMAT})`);
  const tick = view.getUint32(0, true);
  const count = view.getUint16(6, true);
  const time = view.getFloat64(8, true);
  const rows = new Map();
  let at = POSE_HEAD_BYTES;
  for (let r = 0; r < count; r++) {
    if (at + POSE_ROW_BYTES > bytes.byteLength) throw new Error('the pose bundle ends inside a row');
    const id = view.getUint32(at, true);
    const model = view.getUint16(at + 4, true);
    const joints = view.getUint16(at + 6, true);
    const root = [view.getFloat32(at + 8, true), view.getFloat32(at + 12, true), view.getFloat32(at + 16, true)];
    at += POSE_ROW_BYTES;
    if (at + joints * 8 > bytes.byteLength) throw new Error('the pose bundle ends inside a row');
    const rot = new Float32Array(joints * 4);
    for (let i = 0; i < joints * 4; i++) rot[i] = view.getInt16(at + i * 2, true) * POSE_ROT_STEP;
    at += joints * 8;
    if (at + POSE_SURFACE_BYTES > bytes.byteLength) throw new Error('the pose bundle ends inside a row');
    const nExpressions = view.getUint8(at);
    const nDents = view.getUint8(at + 1);
    const nWet = view.getUint16(at + 2, true);
    const nDrops = view.getUint8(at + 4);
    const nPale = view.getUint8(at + 5);
    const nFlush = view.getUint16(at + 6, true);
    const nFold = view.getUint16(at + 8, true);
    const nJiggle = view.getUint16(at + 10, true);
    const size = POSE_SURFACE_BYTES + nExpressions + nWet * 2 + nFlush + nFold + nDents * POSE_DENT_BYTES
      + nDrops * POSE_DROP_BYTES + nPale * POSE_PALE_BYTES + nJiggle * POSE_JIGGLE_BYTES;
    const padded = size + ((8 - (size % 8)) % 8);
    if (at + padded > bytes.byteLength) throw new Error('the pose bundle ends inside a row');
    const expressions = new Float32Array(nExpressions);
    for (let i = 0; i < nExpressions; i++) expressions[i] = view.getUint8(at + POSE_SURFACE_BYTES + i) / 255;
    const film = new Float32Array(nWet);
    const soak = new Float32Array(nWet);
    for (let i = 0, w = at + POSE_SURFACE_BYTES + nExpressions; i < nWet; i++) {
      film[i] = view.getUint8(w + i) / 255;
      soak[i] = view.getUint8(w + nWet + i) / 255;
    }
    const flush = new Float32Array(nFlush);
    for (let i = 0, f = at + POSE_SURFACE_BYTES + nExpressions + nWet * 2; i < nFlush; i++) flush[i] = view.getUint8(f + i) / 255;
    const fold = new Float32Array(nFold);
    for (let i = 0, f = at + POSE_SURFACE_BYTES + nExpressions + nWet * 2 + nFlush; i < nFold; i++) {
      fold[i] = view.getUint8(f + i) * POSE_FOLD_STEP;
    }
    const firstDent = at + POSE_SURFACE_BYTES + nExpressions + nWet * 2 + nFlush + nFold;
    const dents = [];
    for (let i = 0, d = firstDent; i < nDents; i++, d += POSE_DENT_BYTES) {
      dents.push({
        joint: view.getUint16(d, true),
        point: [view.getInt16(d + 2, true) / 1000, view.getInt16(d + 4, true) / 1000, view.getInt16(d + 6, true) / 1000],
        radius: view.getUint16(d + 8, true) / 1000,
        depth: view.getInt16(d + 10, true) / 10000,
        pressed: view.getUint8(d + 12) === 1,
        slot: view.getUint8(d + 13),
      });
    }
    const drops = [];
    const firstDrop = firstDent + nDents * POSE_DENT_BYTES;
    for (let i = 0, d = firstDrop; i < nDrops; i++, d += POSE_DROP_BYTES) {
      drops.push({
        id: view.getUint8(d),
        falling: view.getUint8(d + 1) === 1,
        joint: view.getUint16(d + 2, true),
        point: [view.getInt16(d + 4, true) / 10000, view.getInt16(d + 6, true) / 10000, view.getInt16(d + 8, true) / 10000],
        radius: view.getUint16(d + 10, true) / 100000,
        velocity: [view.getInt16(d + 12, true) / 1000, view.getInt16(d + 14, true) / 1000, view.getInt16(d + 16, true) / 1000],
      });
    }
    const pale = [];
    for (let i = 0, p = firstDrop + nDrops * POSE_DROP_BYTES; i < nPale; i++, p += POSE_PALE_BYTES) {
      pale.push({
        slot: view.getUint8(p),
        drained: view.getInt8(p + 1) / 127,
        joint: view.getUint16(p + 2, true),
        point: [view.getInt16(p + 4, true) / 1000, view.getInt16(p + 6, true) / 1000, view.getInt16(p + 8, true) / 1000],
        radius: view.getUint16(p + 10, true) / 1000,
      });
    }
    const jiggle = [];
    const firstJiggle = firstDrop + nDrops * POSE_DROP_BYTES + nPale * POSE_PALE_BYTES;
    for (let i = 0, j = firstJiggle; i < nJiggle; i++, j += POSE_JIGGLE_BYTES) {
      jiggle.push({
        joint: view.getUint16(j, true),
        shift: [2, 3, 4].map((k) => view.getInt8(j + k) * POSE_JIGGLE_STEP),
      });
    }
    at += padded;
    rows.set(id, { model, count: joints, root, rot, expressions, film, soak, flush, fold, dents, drops, pale, jiggle });
  }
  if (at !== bytes.byteLength) throw new Error('the pose bundle has bytes after its rows');
  return { tick, time, rows };
}

/** Whether the model of a glTF JSON faces -Z (VRM 0.x; skeleton.faces_back). The engine's joint table turns such a
 * model half round about Y, to the model's frame that faces +Z: a page turns its scene the same way
 * (scene.rotation.y = Math.PI) before it draws the poses. */
export function facesBack(json) {
  const extensions = json?.extensions ?? {};
  return 'VRM' in extensions && !('VRMC_vrm' in extensions);
}

/** The node numbers of a glTF's joints in the order of the engine's joint table (skeleton.joint_table): every joint of
 * every skin, parents before children (by the number of joints above), then by node number. */
export function jointOrder(gltf) {
  const nodes = gltf.nodes ?? [];
  const joints = [...new Set((gltf.skins ?? []).flatMap((skin) => skin.joints))].sort((a, b) => a - b);
  const isJoint = new Set(joints);
  const parentOf = new Map();
  nodes.forEach((node, index) => (node.children ?? []).forEach((child) => parentOf.set(child, index)));
  const jointAbove = (node) => {
    let up = parentOf.get(node) ?? -1;
    while (up !== -1 && !isJoint.has(up)) up = parentOf.get(up) ?? -1;
    return up;
  };
  const depth = new Map();
  const depthOf = (node) => {
    if (!depth.has(node)) {
      const up = jointAbove(node);
      depth.set(node, up === -1 ? 0 : depthOf(up) + 1);
    }
    return depth.get(node);
  };
  return joints.map((node) => [depthOf(node), node]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(([, node]) => node);
}

/** out[o..o+4) = the normalized lerp from a[i..] to b[i..] by t, along the shorter way. */
function nlerpInto(out, o, a, b, i, t) {
  const s = a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3] < 0 ? -1 : 1;
  let x = a[i] + (s * b[i] - a[i]) * t;
  let y = a[i + 1] + (s * b[i + 1] - a[i + 1]) * t;
  let z = a[i + 2] + (s * b[i + 2] - a[i + 2]) * t;
  let w = a[i + 3] + (s * b[i + 3] - a[i + 3]) * t;
  const n = Math.hypot(x, y, z, w) || 1;
  out[o] = x / n; out[o + 1] = y / n; out[o + 2] = z / n; out[o + 3] = w / n;
}

/** The last bundles by engine time, and the pose of an entity at a time between two of them. */
export class PoseTrack {
  constructor({ keep = 16 } = {}) {
    this.keep = keep;
    this.bundles = [];
  }

  /** Keep a bundle (from readPoseBundle). A time before the last one's is a new run of the world: the rest goes. */
  push(bundle) {
    const last = this.bundles[this.bundles.length - 1];
    if (last && bundle.time < last.time) this.bundles = [];
    this.bundles.push(bundle);
    if (this.bundles.length > this.keep) this.bundles.splice(0, this.bundles.length - this.keep);
    return this;
  }

  /** Write the pose of entity `id` at engine time `time` into `out` (Float32Array, 4 per joint), and its root's offset
   * into `root` (3 numbers, metres; null: not written): between the two bundles around it, the first before them, the
   * last after them. Returns its joints (0: no bundle has the id). */
  sample(id, time, out, root = null) {
    let before = null;
    let after = null;
    for (const bundle of this.bundles) {
      const row = bundle.rows.get(id);
      if (!row) continue;
      if (bundle.time <= time) before = { time: bundle.time, row };
      else { after = { time: bundle.time, row }; break; }
    }
    const a = before ?? after;
    if (!a) return 0;
    const b = after && before && after.row.count === before.row.count ? after : a;
    const t = b === a ? 0 : (time - a.time) / (b.time - a.time);
    const count = Math.min(a.row.count, out.length >> 2);
    for (let j = 0; j < count; j++) nlerpInto(out, j * 4, a.row.rot, b.row.rot, j * 4, t);
    if (root) for (let k = 0; k < 3; k++) root[k] = a.row.root[k] + (b.row.root[k] - a.row.root[k]) * t;
    return count;
  }

  /** The surface of entity `id` at engine time `time`, between the two bundles around it as sample() takes them:
   * { expressions: Float32Array, film, soak: Float32Array (each joint's water; empty: dry), flush: Float32Array (each
   * joint's flush; empty: none), fold: Float32Array (each joint's, metres; empty: none), dents, drops, pale, jiggle }
   * (a joint's sway toward the later one's, one that sways in one bundle only from or to 0; a dent of the earlier
   * bundle, its depth toward the later one's
   * of the same slot (on the joint and at the point of the earlier one); a pale spot of the earlier bundle, its drained toward the later one's of the same slot on the
   * same joint; a drop of the earlier bundle, its point and
   * radius toward the later one's of the same id where it is on the same joint, or falls in both; one that falls in the
   * later one only, where its fall had put it at `time` (fallenBack)), or null when no bundle has the id. */
  surface(id, time) {
    let before = null;
    let after = null;
    for (const bundle of this.bundles) {
      const row = bundle.rows.get(id);
      if (!row) continue;
      if (bundle.time <= time) before = { time: bundle.time, row };
      else { after = { time: bundle.time, row }; break; }
    }
    const a = before ?? after;
    if (!a) return null;
    const b = after && before ? after : a;
    const t = b === a ? 0 : (time - a.time) / (b.time - a.time);
    const mix = (x, y) => x + (y - x) * t;
    const expressions = Float32Array.from(a.row.expressions, (w, i) => mix(w, b.row.expressions[i] ?? w));
    const dents = a.row.dents.map((dent) => {
      // the same dent is the same slot (a press keeps it while the joint it is on may change from bundle to bundle)
      const next = b.row.dents.find((d) => d.slot === dent.slot);
      return { ...dent, depth: next ? mix(dent.depth, next.depth) : dent.depth };
    });
    const water = (x, y) => {
      const n = Math.max(x.length, y.length);
      return Float32Array.from({ length: n }, (_, i) => mix(x[i] ?? 0, y[i] ?? 0)); // a dry row has none: 0
    };
    const drops = (a.row.drops ?? []).map((drop) => {
      const next = (b.row.drops ?? []).find((d) => d.id === drop.id);
      if (next && next.falling && !drop.falling) return fallenBack(drop, next, b.time - time);
      if (!next || next.falling !== drop.falling || next.joint !== drop.joint) return drop;
      return { ...drop, point: drop.point.map((v, k) => mix(v, next.point[k])), radius: mix(drop.radius, next.radius) };
    });
    const pale = (a.row.pale ?? []).map((spot) => {
      const next = (b.row.pale ?? []).find((p) => p.slot === spot.slot && p.joint === spot.joint);
      return { ...spot, drained: next ? mix(spot.drained, next.drained) : spot.drained };
    });
    const swaying = new Map();
    for (const sway of a.row.jiggle ?? []) swaying.set(sway.joint, [sway.shift, [0, 0, 0]]);
    for (const sway of b.row.jiggle ?? []) {
      const pair = swaying.get(sway.joint);
      if (pair) pair[1] = sway.shift;
      else swaying.set(sway.joint, [[0, 0, 0], sway.shift]);
    }
    if (b === a) for (const pair of swaying.values()) pair[1] = pair[0];
    const jiggle = [...swaying].map(([joint, [x, y]]) => ({ joint, shift: x.map((v, k) => mix(v, y[k])) }));
    return {
      expressions, film: water(a.row.film, b.row.film), soak: water(a.row.soak, b.row.soak),
      flush: water(a.row.flush ?? new Float32Array(0), b.row.flush ?? new Float32Array(0)),
      fold: water(a.row.fold ?? new Float32Array(0), b.row.fold ?? new Float32Array(0)), dents, drops, pale, jiggle,
    };
  }
}

/** The world's gravity a falling drop of Water gains speed by (drops.py GRAVITY), metres a second a second. */
export const DROP_GRAVITY = 9.81;

/**
 * A drop on a body in the earlier bundle (`drop`) that falls in the later one (`next`, `ahead` seconds after the time
 * asked): where its fall had put it at that time, back along its path from `next` (a drop falls from rest, so its
 * velocity is along the world's down and grows by DROP_GRAVITY), with its velocity then; `drop`, where it was, if it
 * still hung then. The later bundle can be a tick or more into the fall (bundles go out less often than the ticks), so
 * taking its point as it is would draw the drop that far down at once.
 */
export function fallenBack(drop, next, ahead) {
  const speed = Math.hypot(...next.velocity);
  if (ahead >= speed / DROP_GRAVITY) return drop;
  const down = next.velocity.map((v) => v / speed);
  return {
    ...next,
    point: next.point.map((p, k) => p - next.velocity[k] * ahead + 0.5 * DROP_GRAVITY * down[k] * ahead * ahead),
    velocity: next.velocity.map((v, k) => v - DROP_GRAVITY * down[k] * ahead),
  };
}

/** v turned by the inverse of the unit rotation q (x, y, z, w). */
function turnBack(q, [x, y, z]) {
  const [qx, qy, qz, qw] = [-q.x, -q.y, -q.z, q.w];
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  return [x + qw * tx + (qy * tz - qz * ty), y + qw * ty + (qz * tx - qx * tz), z + qw * tz + (qx * ty - qy * tx)];
}

/** The bones of a model in the joint table's order, and their rest rotations: a pose (relative to rest) is written as
 * bone.quaternion = rest × pose. A bone is anything with quaternion { x, y, z, w, set(x, y, z, w) }. The root bones
 * (`roots`: their numbers in `bones`; each also with position { x, y, z, set(x, y, z) } and parent) are put the root's
 * offset off their rest places: the offset is in the model's frame, the frame `top` (the model's scene, turned as the
 * page turns it) is in, and is taken into each root's parent's frame through the rotations and scales from `top` down. */
export class PoseRig {
  constructor(bones, { roots = [], top = null } = {}) {
    this.bones = bones;
    this.rest = new Float64Array(bones.length * 4);
    bones.forEach((bone, i) => {
      const q = bone.quaternion;
      this.rest.set([q.x, q.y, q.z, q.w], i * 4);
    });
    this.roots = roots.map((i) => ({ bone: bones[i], at: [bones[i].position.x, bones[i].position.y, bones[i].position.z] }));
    this.top = top;
  }

  /** The rig of a model GLTFLoader loaded: its joints' nodes in the joint table's order, the joints with no joint
   * above them its roots, under the loaded scene. */
  static async fromGltf(gltf) {
    const json = gltf.parser.json;
    const order = jointOrder(json);
    const isJoint = new Set(order);
    const parentOf = new Map();
    (json.nodes ?? []).forEach((node, index) => (node.children ?? []).forEach((child) => parentOf.set(child, index)));
    const hasJointAbove = (node) => {
      for (let up = parentOf.get(node); up !== undefined; up = parentOf.get(up)) if (isJoint.has(up)) return true;
      return false;
    };
    const roots = order.flatMap((node, i) => (hasJointAbove(node) ? [] : [i]));
    const bones = await Promise.all(order.map((index) => gltf.parser.getDependency('node', index)));
    return new PoseRig(bones, { roots, top: gltf.scene ?? null });
  }

  /** Write `count` joints of `rot` (4 per joint, relative to rest), and put the roots `root` (3 numbers, metres in the
   * model's frame; null: left where they are) off their rest places; a joint the rig does not have is passed over. */
  apply(rot, count = rot.length >> 2, root = null) {
    const n = Math.min(count, this.bones.length);
    const r = this.rest;
    for (let j = 0; j < n; j++) {
      const i = j * 4;
      const [rx, ry, rz, rw] = [r[i], r[i + 1], r[i + 2], r[i + 3]];
      const [qx, qy, qz, qw] = [rot[i], rot[i + 1], rot[i + 2], rot[i + 3]];
      this.bones[j].quaternion.set(
        rw * qx + rx * qw + ry * qz - rz * qy,
        rw * qy - rx * qz + ry * qw + rz * qx,
        rw * qz + rx * qy - ry * qx + rz * qw,
        rw * qw - rx * qx - ry * qy - rz * qz,
      );
    }
    if (root) for (const { bone, at } of this.roots) this.place(bone, at, root);
    return n;
  }

  /** Put `bone` `offset` (the model's frame) off `at` (its rest place, its parent's frame). */
  place(bone, at, offset) {
    const chain = [];
    if (this.top) for (let up = bone.parent; up; up = up === this.top ? null : up.parent) chain.unshift(up);
    let v = [offset[0], offset[1], offset[2]];
    for (const node of chain) {
      v = turnBack(node.quaternion, v);
      v = [v[0] / node.scale.x, v[1] / node.scale.y, v[2] / node.scale.z];
    }
    bone.position.set(at[0] + v[0], at[1] + v[1], at[2] + v[2]);
  }

  /** Put every bone back to its rest rotation, and the roots at their rest places. */
  reset() {
    this.bones.forEach((bone, j) => bone.quaternion.set(...this.rest.subarray(j * 4, j * 4 + 4)));
    for (const { bone, at } of this.roots) bone.position.set(...at);
  }
}

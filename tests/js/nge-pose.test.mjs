// nge-pose.js: the page side of the PoseBundle node. It reads the files tests/test_pose_bundle.py keeps equal to what
// the Python side makes (the bundle, the joint order), so the two sides cannot drift apart.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DROP_GRAVITY, PoseRig, PoseTrack, facesBack, fallenBack, jointOrder, readPoseBundle } from '../../nonoha_game_engine/static/nge-pose.js';
import * as THREE from '../../nonoha_game_engine/static/vendor/three-0.187.0/three.module.js';

const fixture = (name) => new URL(`./fixtures/pose/${name}`, import.meta.url);
const H = Math.SQRT1_2;
const near = (actual, expected, eps = 1e-4) =>
  assert.ok(actual.length === expected.length && expected.every((v, i) => Math.abs(actual[i] - v) < eps),
    `${[...actual]} is not near ${expected}`);
const dry = {
  expressions: new Float32Array(0), film: new Float32Array(0), soak: new Float32Array(0), flush: new Float32Array(0),
  fold: new Float32Array(0), dents: [], drops: [], pale: [], jiggle: [],
};
const bundleOf = (time, id, rot, surface = dry) =>
  ({ tick: 0, time, rows: new Map([[id, { model: 0, count: rot.length / 4, rot: Float32Array.from(rot), ...surface }]]) });

test('readPoseBundle reads the bundle the Python side makes', () => {
  const bytes = new Uint8Array(readFileSync(fixture('bundle.bin')));
  const { tick, time, rows } = readPoseBundle(bytes);
  assert.equal(tick, 7);
  assert.equal(time, 1.25);
  assert.deepEqual([...rows.keys()], [3, (1 << 20) | 5]);
  const a = rows.get(3);
  assert.equal(a.model, 0);
  assert.equal(a.count, 2);
  near(a.rot, [0, 0, H, H, 0, 0, 0, 1]);
  near(a.expressions, [1, 128 / 255]);
  near(a.film, [128 / 255, 1]);
  near(a.soak, [0, 64 / 255]);
  near(a.flush, [102 / 255, 0]);
  near(a.fold, [0, 0.0124], 1e-7); // metres, in steps of 0.2 mm
  assert.deepEqual(a.pale, [ // drained in 1/127, mm
    { slot: 0, drained: 95 / 127, joint: 1, point: [0.01, -0.02, 0.003], radius: 0.017 },
    { slot: 9, drained: -25 / 127, joint: 0, point: [0, 0.004, 0], radius: 0.009 }, // below 0: redder than at rest
  ]);
  assert.equal(a.jiggle.length, 1);
  assert.equal(a.jiggle[0].joint, 1);
  near(a.jiggle[0].shift, [0.002, -0.0034, 0.0254], 1e-9); // metres, in steps of 0.2 mm
  assert.equal(a.dents.length, 2);
  assert.deepEqual(a.dents[0], { joint: 1, point: [0.01, -0.02, 0.003], radius: 0.04, depth: 0.0015, pressed: true, slot: 0 });
  assert.deepEqual(a.dents[1], { joint: 0, point: [0, 0, 0], radius: 0.03, depth: -0.0002, pressed: false, slot: 3 }); // below 0: it bulges
  assert.deepEqual(a.drops, [ // 0.1 mm, 0.01 mm, mm/s
    { id: 9, falling: false, joint: 1, point: [0.0123, -0.05, 0], radius: 0.0021, velocity: [0, -0.04, 0.001] },
    { id: 200, falling: true, joint: 0, point: [0.1, 0.8, -0.02], radius: 0.0026, velocity: [0, -1.5, 0] },
  ]);
  const b = rows.get((1 << 20) | 5);
  assert.equal(b.model, 1);
  near(b.rot, [0, H, 0, H, 0, 0, 0, 1, 0.5, 0.5, 0.5, 0.5]); // -q is sent as q; zeros as the identity
  assert.equal(b.expressions.length, 0);
  assert.equal(b.film.length, 0); // dry: no joints' water
  assert.equal(b.soak.length, 0);
  assert.deepEqual(b.dents, []);
  assert.deepEqual(b.drops, []);
  assert.equal(b.flush.length, 0); // no joint flushes
  assert.equal(b.fold.length, 0); // no joint folds
  assert.deepEqual(b.pale, []);
  assert.deepEqual(b.jiggle, []); // no joint sways
  near(a.root, [0.012, -0.034, 0.0056], 1e-7); // metres, less than a millimetre kept
  near(b.root, [0, 0, 0]);
});

test('readPoseBundle reads a bundle that does not start on a multiple of 8, and refuses a broken one', () => {
  const bytes = new Uint8Array(readFileSync(fixture('bundle.bin')));
  const shifted = new Uint8Array(bytes.length + 3);
  shifted.set(bytes, 3);
  assert.equal(readPoseBundle(shifted.subarray(3)).rows.size, 2);
  assert.throws(() => readPoseBundle(bytes.subarray(0, bytes.length - 2)), /ends inside a row/);
  assert.throws(() => readPoseBundle(Uint8Array.from([...bytes, 0])), /bytes after its rows/);
  const other = bytes.slice();
  other[4] = 1;
  assert.throws(() => readPoseBundle(other), /format 1/);
  assert.throws(() => readPoseBundle(bytes.subarray(0, 8)), /16 bytes or more/);
});

test('jointOrder gives the joint table order of the Python side', () => {
  const { gltf, order } = JSON.parse(readFileSync(fixture('joints.json'), 'utf8'));
  assert.deepEqual(jointOrder(gltf), order);
  assert.deepEqual(jointOrder({ nodes: [{}] }), []);
});

test('PoseTrack takes the pose between the two bundles around a time, the shorter way', () => {
  const track = new PoseTrack({ keep: 3 });
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1]));
  track.push(bundleOf(2.0, 9, [0, 0, -H, -H])); // the same turn as (0, 0, H, H): the shorter way goes through it
  const out = new Float32Array(8);
  assert.equal(track.sample(9, 1.5, out), 1);
  const half = Math.sin(Math.PI / 8);
  near(out.subarray(0, 4), [0, 0, half, Math.cos(Math.PI / 8)]);
  track.sample(9, 0.5, out);
  near(out.subarray(0, 4), [0, 0, 0, 1]); // before the first: the first
  track.sample(9, 3.0, out);
  near(out.subarray(0, 4), [0, 0, -H, -H]); // after the last: the last, as it came
  assert.equal(track.sample(4, 1.5, out), 0); // an id no bundle has
});

test('PoseTrack takes the surface between the two bundles around a time', () => {
  const track = new PoseTrack();
  const dent = (depth) => ({ joint: 4, point: [0, 0.1, 0], radius: 0.04, depth, slot: 0 });
  const water = (film, soak) => ({ film: Float32Array.from(film), soak: Float32Array.from(soak) });
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1], { expressions: Float32Array.from([0, 1]), ...water([], []), dents: [dent(0.01)] }));
  track.push(bundleOf(2.0, 9, [0, 0, 0, 1], { expressions: Float32Array.from([1, 0]), ...water([1, 0.5], [0, 1]), dents: [] }));
  const s = track.surface(9, 1.25);
  near(s.expressions, [0.25, 0.75]);
  near(s.film, [0.25, 0.125]); // the earlier bundle was dry: 0 on each joint
  near(s.soak, [0, 0.25]);
  assert.deepEqual(s.dents, [dent(0.01)]); // gone in the later bundle: the earlier one's depth until then
  track.push(bundleOf(3.0, 9, [0, 0, 0, 1], { expressions: Float32Array.from([1, 0]), ...water([1], [1]), dents: [dent(0.004)] }));
  track.push(bundleOf(4.0, 9, [0, 0, 0, 1], { expressions: Float32Array.from([1, 0]), ...water([1], [1]), dents: [dent(0.002)] }));
  assert.equal(track.surface(9, 3.5).dents[0].depth, 0.003);
  assert.equal(track.surface(5, 1.5), null); // an id no bundle has
});

test('PoseTrack takes a dent toward the later bundle\'s of its slot, though the joint it is on changes', () => {
  // a press held on skin two joints share (a forearm's twist bones) is on one of them in one tick and on the other in
  // the next, while the dent it let go of comes back on the joint it is on now: paired by joint, the press took the
  // depth of the dent coming back and that one the press's, and the depth drawn jumped by millimetres a frame
  const track = new PoseTrack();
  const dent = (slot, joint, depth, pressed) => ({ joint, point: [0, 0.01 * joint, 0], radius: 0.02, depth, pressed, slot });
  const at = (time, dents) => track.push(bundleOf(time, 9, [0, 0, 0, 1], { ...dry, dents }));
  at(1.0, [dent(0, 83, 0.006, true), dent(1, 82, 0.001, false)]);
  at(2.0, [dent(0, 82, 0.007, true), dent(1, 83, 0.0005, false)]);
  const drawn = (time) => track.surface(9, time).dents.map((d) => [d.slot, d.joint, Math.round(d.depth * 1e5) / 1e5]);
  assert.deepEqual(drawn(1.5), [[0, 83, 0.0065], [1, 82, 0.00075]]); // each toward its own, where the earlier one is
  const deepest = [1.0, 1.25, 1.5, 1.75, 1.999].map((t) => Math.max(...track.surface(9, t).dents.map((d) => d.depth)));
  deepest.forEach((d, k) => assert.ok(k === 0 || d >= deepest[k - 1], `the press's depth goes back at ${k}: ${deepest}`));
  at(3.0, [dent(1, 83, 0.0, false)]); // the press let go: its slot is gone, the one coming back is still there
  assert.deepEqual(drawn(2.5), [[0, 82, 0.007], [1, 83, 0.00025]]);
});

test('PoseTrack takes the pale spots and the flush between the two bundles around a time', () => {
  const track = new PoseTrack();
  const spot = (slot, joint, drained) => ({ slot, drained, joint, point: [0, 0.02, 0], radius: 0.015 });
  const blood = (flush, pale) => ({ ...dry, flush: Float32Array.from(flush), pale });
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1], blood([], [spot(1, 4, 1), spot(2, 5, 0.5)])));
  track.push(bundleOf(2.0, 9, [0, 0, 0, 1], blood([0.4, 0.8], [spot(1, 4, 0.2), spot(2, 6, 0.9)])));
  const s = track.surface(9, 1.5);
  near(s.flush, [0.2, 0.4]); // the earlier bundle had none: 0 on each joint
  assert.equal(s.pale[0].drained, 0.6); // the same slot on the same joint: toward the later one's
  assert.equal(s.pale[1].drained, 0.5); // the slot is on another joint later: the earlier one's
  assert.deepEqual(track.surface(9, 0.5).pale.map((p) => p.slot), [1, 2]);
});

test('PoseTrack takes the fold between the two bundles around a time', () => {
  const track = new PoseTrack();
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1], { ...dry, fold: Float32Array.from([0.004, 0]) }));
  track.push(bundleOf(2.0, 9, [0, 0, 0, 1], dry)); // none folds a step: none sent
  near(track.surface(9, 1.25).fold, [0.003, 0], 1e-7); // toward 0 on each joint
  near(track.surface(9, 2.5).fold, []);
});

test('PoseTrack takes each joint\'s sway between the two bundles around a time, from or to 0 where one has none', () => {
  const track = new PoseTrack();
  const sway = (...joints) => ({ ...dry, jiggle: joints.map(([joint, shift]) => ({ joint, shift })) });
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1], sway([3, [0.004, 0, -0.002]], [5, [0, 0.002, 0]])));
  track.push(bundleOf(2.0, 9, [0, 0, 0, 1], sway([3, [0, 0.004, 0.002]], [7, [0.002, 0, 0]])));
  const s = new Map(track.surface(9, 1.25).jiggle.map(({ joint, shift }) => [joint, shift]));
  assert.deepEqual([...s.keys()].sort(), [3, 5, 7]);
  near(s.get(3), [0.003, 0.001, -0.001], 1e-9); // toward the later one's
  near(s.get(5), [0, 0.0015, 0], 1e-9); // swaying less than a step later: toward 0
  near(s.get(7), [0.0005, 0, 0], 1e-9); // from 0
  near(new Map(track.surface(9, 2.5).jiggle.map(({ joint, shift }) => [joint, shift])).get(7), [0.002, 0, 0], 1e-9);
});

test('PoseTrack moves a drop toward the later bundle\'s drop of the same id on the same joint', () => {
  const track = new PoseTrack();
  const drop = (id, joint, y, falling = false) =>
    ({ id, falling, joint, point: [0.05, y, 0], radius: 0.002 + y / 100, velocity: [0, -0.1, 0] });
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1], { ...dry, drops: [drop(1, 3, -0.1), drop(2, 3, -0.2), drop(3, 5, 0)] }));
  track.push(bundleOf(2.0, 9, [0, 0, 0, 1], { ...dry, drops: [drop(1, 3, -0.2), drop(2, 4, 0), drop(3, 5, 0.5, true)] }));
  const { drops } = track.surface(9, 1.5);
  near(drops[0].point, [0.05, -0.15, 0]); // the same joint: halfway
  near([drops[0].radius], [0.002 - 0.0015]);
  near(drops[1].point, [0.05, -0.2, 0]); // on another joint in the later one: where it was
  assert.equal(drops[2].falling, false); // fell in the later one, hung still at 1.5 (0.1 m/s is 0.01 s of fall)
  near(drops[2].point, [0.05, 0, 0]);
});

test('PoseTrack draws a drop that falls in the later bundle where its fall had put it, back along its path', () => {
  const track = new PoseTrack();
  const hung = { id: 4, falling: false, joint: 5, point: [0.01, -0.02, 0], radius: 0.003, velocity: [0, 0, 0] };
  const fell = { id: 4, falling: true, joint: 0, point: [0.1, 0.5, 0], radius: 0.003, velocity: [0, -0.3, 0] };
  track.push(bundleOf(1.0, 9, [0, 0, 0, 1], { ...dry, drops: [hung] }));
  track.push(bundleOf(1.05, 9, [0, 0, 0, 1], { ...dry, drops: [fell] }));
  const [falling] = track.surface(9, 1.03).drops; // 0.02 s before the later one, its fall began 0.0306 s before it
  assert.equal(falling.falling, true);
  near(falling.point, [0.1, 0.5 + 0.3 * 0.02 - 0.5 * DROP_GRAVITY * 0.02 * 0.02, 0]);
  near(falling.velocity, [0, -0.3 + DROP_GRAVITY * 0.02, 0]);
  const [still] = track.surface(9, 1.01).drops; // before its fall began: where it hung
  assert.equal(still.falling, false);
  near(still.point, hung.point);
  const [later] = track.surface(9, 1.05).drops; // at the later one: its point
  near(later.point, fell.point);
});

test('fallenBack goes back to where the drop began to fall, half its speed squared over the gravity above', () => {
  const fell = { id: 1, falling: true, joint: 0, point: [0, 0, 0], radius: 0.003, velocity: [0.6, -0.8, 0] };
  const hung = { id: 1, falling: false, joint: 3, point: [0, 0, 0], radius: 0.003, velocity: [0, 0, 0] };
  const start = fallenBack(hung, fell, 1 / DROP_GRAVITY - 1e-9); // its speed is 1: it began to fall 1/g before
  near(start.point, [-0.6 / (2 * DROP_GRAVITY), 0.8 / (2 * DROP_GRAVITY), 0]);
  near(start.velocity, [0, 0, 0], 1e-6);
  assert.equal(fallenBack(hung, fell, 1 / DROP_GRAVITY), hung);
});

test('PoseTrack keeps the last bundles and starts again when the time goes back', () => {
  const track = new PoseTrack({ keep: 2 });
  for (const t of [1, 2, 3]) track.push(bundleOf(t, 1, [0, 0, 0, 1]));
  assert.deepEqual(track.bundles.map((b) => b.time), [2, 3]);
  track.push(bundleOf(0.1, 1, [0, 0, 0, 1])); // a new run of the world
  assert.deepEqual(track.bundles.map((b) => b.time), [0.1]);
});

test('PoseRig writes rest × pose on the bones and puts the rest back', () => {
  const rest = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2);
  const bones = [new THREE.Bone(), new THREE.Bone()];
  bones[0].quaternion.copy(rest);
  const rig = new PoseRig(bones);
  const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 3);
  assert.equal(rig.apply(Float32Array.from([...turn.toArray(), 0, 0, 0, 1, 0, 0, 0, 1])), 2); // a third joint: passed over
  near(bones[0].quaternion.toArray(), rest.clone().multiply(turn).toArray(), 1e-6);
  near(bones[1].quaternion.toArray(), [0, 0, 0, 1], 1e-6);
  rig.reset();
  near(bones[0].quaternion.toArray(), rest.toArray(), 1e-6);
});

test('PoseTrack takes the root offset between the two bundles around a time', () => {
  const track = new PoseTrack();
  track.push({ tick: 0, time: 1, rows: new Map([[9, { model: 0, count: 1, root: [0, 0.01, 0], rot: Float32Array.from([0, 0, 0, 1]) }]]) });
  track.push({ tick: 1, time: 2, rows: new Map([[9, { model: 0, count: 1, root: [0.02, 0.03, 0], rot: Float32Array.from([0, 0, 0, 1]) }]]) });
  const root = [0, 0, 0];
  track.sample(9, 1.25, new Float32Array(4), root);
  near(root, [0.005, 0.015, 0]);
});

test('PoseRig puts a root its offset off its rest place, taken from the model frame into its parent frame', () => {
  const top = new THREE.Group();
  top.rotation.y = Math.PI; // a page turns a model that faces -Z half round
  const armature = new THREE.Group();
  armature.scale.set(0.5, 0.5, 0.5);
  const hips = new THREE.Bone();
  hips.position.set(0, 1.8, 0);
  const spine = new THREE.Bone();
  top.add(armature); armature.add(hips); hips.add(spine);
  const rig = new PoseRig([hips, spine], { roots: [0], top });
  rig.apply(Float32Array.from([0, 0, 0, 1, 0, 0, 0, 1]), 2, [0.1, -0.02, 0.03]);
  near(hips.position.toArray(), [-0.2, 1.76, -0.06], 1e-6); // turned back half round, scaled up twice
  top.updateMatrixWorld(true);
  near(hips.getWorldPosition(new THREE.Vector3()).toArray(), [0.1, 0.88, 0.03], 1e-6); // 0.9 at rest, 0.02 lower
  rig.apply(Float32Array.from([0, 0, 0, 1]), 1); // no offset: left where it is
  near(hips.position.toArray(), [-0.2, 1.76, -0.06], 1e-6);
  rig.reset();
  near(hips.position.toArray(), [0, 1.8, 0], 1e-6);
});

test('PoseRig.fromGltf takes the nodes of the joints in the joint table order', async () => {
  const { gltf, order } = JSON.parse(readFileSync(fixture('joints.json'), 'utf8'));
  const objects = gltf.nodes.map((node) => Object.assign(new THREE.Bone(), { name: node.name }));
  const rig = await PoseRig.fromGltf({ parser: { json: gltf, getDependency: async (kind, i) => (kind === 'node' ? objects[i] : null) } });
  assert.deepEqual(rig.bones.map((b) => b.name), order.map((i) => gltf.nodes[i].name));
  assert.deepEqual(rig.roots.map((r) => r.bone.name), [gltf.nodes[order[0]].name]); // the joints with none above
});

test('facesBack tells a VRM 0.x model (it faces -Z) from a VRM 1.0 and a plain glTF', () => {
  assert.equal(facesBack({ extensions: { VRM: {} } }), true);
  assert.equal(facesBack({ extensions: { VRMC_vrm: {} } }), false);
  assert.equal(facesBack({ extensions: { VRM: {}, VRMC_vrm: {} } }), false);
  assert.equal(facesBack({}), false);
});

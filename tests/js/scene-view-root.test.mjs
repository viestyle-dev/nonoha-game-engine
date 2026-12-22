// SceneView and the root it is given: the page places the world by moving its own root; SceneView only moves the
// objects inside it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { SceneView } from '../../nonoha_game_engine/static/nge-three.js';
import * as THREE from '../../nonoha_game_engine/static/vendor/three-0.187.0/three.module.js';

const row = (index, x) => ({ id: index, index, kind: 1, flags: 0, t0: 1, duration: 6, pos: [x, 0, 0], rot: [0, 0, 0, 1], scale: [1, 1, 1], params: [0, 0, 0, 0] });
const diff = ({ created = [], updated = [], removed = [] }) => ({ created, updated, removed });
const near = (v, xyz) => xyz.every((c, i) => Math.abs(v.getComponent(i) - c) < 1e-9);

test('SceneView never moves its root: the page places the world by moving the root it passed', () => {
  const root = new THREE.Group();
  root.position.set(5, 1, -2);
  root.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
  root.scale.setScalar(2);
  const before = new THREE.Matrix4().compose(root.position, root.quaternion, root.scale);
  const view = new SceneView(THREE, { root });
  assert.equal(view.root, root);

  view.apply(diff({ created: [row(1, 1)] }), 0);
  view.frame(2, 1);
  view.apply(diff({ updated: [row(1, 3)] }), 1);
  view.frame(2, 2);
  view.clear();
  view.apply(diff({ created: [row(2, 1)] }), 3);
  view.frame(2, 4);

  const after = new THREE.Matrix4().compose(root.position, root.quaternion, root.scale);
  assert.ok(after.equals(before), 'the root keeps the place the page gave it');
  assert.equal(root.parent, null); // not added to a scene either
  assert.equal(root.children.length, 1);

  // the entity at x = 1 in the world is drawn where the root puts it: doubled, turned a quarter about Y, then moved
  root.updateMatrixWorld(true);
  const p = root.children[0].getWorldPosition(new THREE.Vector3());
  assert.ok(near(p, [5, 1, -4]), `${p.toArray()}`);

  // moving the root moves the whole world, with no new scene
  root.position.x += 10;
  root.updateMatrixWorld(true);
  assert.ok(near(root.children[0].getWorldPosition(new THREE.Vector3()), [15, 1, -4]));
});

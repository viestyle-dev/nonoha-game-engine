// nge-viewpoint.js: the camera's state and its inputs without the DOM (Orbit, keyAxes, KEYMAP), and bindViewpoint with
// stand-ins for a canvas and a page.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Orbit, KEYMAP, keyAxes, bindViewpoint, startFrom } from '../../nonoha_game_engine/static/nge-viewpoint.js';

const near = (a, b, eps = 1e-9) => a.every((v, i) => Math.abs(v - b[i]) < eps);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const dir = (o) => { const d = sub(o.target, o.position()); const n = Math.hypot(...d); return d.map((v) => v / n); };

test('lookFrom: the camera stands at the eye and looks at the target', () => {
  const o = new Orbit();
  o.lookFrom([0, 1.6, 6.5], [0, 0.3, 0]);
  assert.ok(near(o.position(), [0, 1.6, 6.5]));
  assert.deepEqual(o.target, [0, 0.3, 0]);
  o.lookFrom([3, 0, 0], [0, 0, 0]);
  assert.ok(near(o.position(), [3, 0, 0]));
});

test('step: W walks toward where the camera looks, along the ground; D to its right; E up', () => {
  const o = new Orbit();
  o.lookFrom([0, 1.6, 6.5], [0, 0.3, 0]); // looking toward -z
  const eye0 = o.position();
  assert.equal(o.step(keyAxes(new Set(['KeyW'])), 1), true);
  const d = sub(o.position(), eye0);
  assert.ok(near(d, [0, 0, -o.walk]), `forward ${d}`); // along the ground: y does not change
  const eye1 = o.position();
  o.step(keyAxes(new Set(['KeyD'])), 1);
  assert.ok(near(sub(o.position(), eye1), [o.walk, 0, 0])); // right of looking toward -z is +x
  const eye2 = o.position();
  o.step(keyAxes(new Set(['KeyE'])), 0.5);
  assert.ok(near(sub(o.position(), eye2), [0, o.climb * 0.5, 0]));
  const eye3 = o.position();
  o.step(keyAxes(new Set(['KeyS', 'ShiftLeft'])), 1); // back, running
  assert.ok(near(sub(o.position(), eye3), [0, 0, o.walk * o.run]));
});

test('step: nothing held, or no time, moves nothing', () => {
  const o = new Orbit();
  const before = o.position();
  assert.equal(o.step(keyAxes(new Set()), 1), false);
  assert.equal(o.step(keyAxes(new Set(['KeyW'])), 0), false);
  assert.equal(o.step(keyAxes(new Set(['KeyW', 'KeyS'])), 1), false); // opposite keys cancel
  assert.ok(near(o.position(), before));
});

test('step: the arrows turn the camera where it stands (left is counter-clockwise from above)', () => {
  const o = new Orbit();
  o.lookFrom([0, 1, 5], [0, 1, 0]); // looking toward -z, level
  const eye = o.position();
  o.step(keyAxes(new Set(['ArrowLeft'])), Math.PI / 2 / o.turn); // a quarter turn
  assert.ok(near(o.position(), eye, 1e-9), 'the camera does not move');
  assert.ok(near(dir(o), [-1, 0, 0], 1e-9), `looks left (-x): ${dir(o)}`);
  o.step(keyAxes(new Set(['ArrowRight'])), Math.PI / o.turn); // half a turn back the other way
  assert.ok(near(dir(o), [1, 0, 0], 1e-9));
  // then W walks the new way
  const eye2 = o.position();
  o.step(keyAxes(new Set(['KeyW'])), 1);
  assert.ok(near(sub(o.position(), eye2), [o.walk, 0, 0], 1e-9));
});

test("a drag with drag 'look' turns the camera where it stands; with 'orbit' about the point it looks at", () => {
  const look = new Orbit({ drag: 'look' });
  look.lookFrom([0, 1, 5], [0, 1, 0]);
  const eye = look.position();
  look.down(100, 100); look.move(110, 100); look.move(160, 100);
  assert.ok(near(look.position(), eye, 1e-9));
  assert.ok(dir(look)[0] < 0, 'dragging right turns the view left (the world follows the pointer)');
  assert.equal(look.up(160, 100), false); // a drag, not a press

  const orbit = new Orbit();
  orbit.lookFrom([0, 1, 5], [0, 1, 0]);
  orbit.down(100, 100); orbit.move(110, 100); orbit.move(160, 100);
  assert.deepEqual(orbit.target, [0, 1, 0]);
  assert.ok(!near(orbit.position(), [0, 1, 5]));
  assert.ok(Math.abs(Math.hypot(...sub(orbit.position(), orbit.target)) - 5) < 1e-9);
});

test('looking up and down stops short of straight up and down', () => {
  const o = new Orbit({ drag: 'look' });
  o.lookFrom([0, 1, 5], [0, 1, 0]);
  o.step(keyAxes(new Set(['PageUp'])), 100);
  assert.ok(o.phi <= Math.PI - 0.05 + 1e-12 && Number.isFinite(o.position()[1]));
  o.step(keyAxes(new Set(['PageDown'])), 100);
  assert.ok(o.phi >= 0.05 - 1e-12);
});

test('keyAxes: the key map names only these axes; letters by their place (code)', () => {
  assert.deepEqual(new Set(Object.values(KEYMAP).map(([a]) => a)), new Set(['forward', 'right', 'up', 'turn', 'pitch', 'fast']));
  assert.deepEqual(keyAxes(new Set(['KeyW', 'KeyA', 'Unknown'])), { forward: 1, right: -1, up: 0, turn: 0, pitch: 0, fast: false });
  assert.deepEqual(keyAxes(new Set(['KeyW', 'ArrowUp'])).forward, 1); // two keys of one way do not walk faster
});

// stand-ins: an element and a page that keep their listeners
const target = () => {
  const ls = {};
  return { style: {}, ls, addEventListener(t, f) { (ls[t] ??= []).push(f); }, removeEventListener(t, f) { ls[t] = (ls[t] ?? []).filter((g) => g !== f); },
    fire(t, e = {}) { for (const f of ls[t] ?? []) f({ preventDefault() {}, target: {}, ...e }); }, setPointerCapture() {} };
};

test('bindViewpoint: pointer, wheel and held keys move the camera; a press is passed on; modifiers and fields are not taken', () => {
  const el = target(), page = target(), o = new Orbit({ drag: 'look' });
  o.lookFrom([0, 1, 5], [0, 1, 0]);
  let changed = 0, presses = 0, resets = 0;
  const vp = bindViewpoint(el, o, { changed: () => changed++, press: () => presses++, keys: page, reset: () => { resets++; o.lookFrom([0, 1, 5], [0, 1, 0]); } });
  el.fire('pointerdown', { clientX: 10, clientY: 10 }); el.fire('pointerup', { clientX: 11, clientY: 10 });
  assert.equal(presses, 1); assert.equal(changed, 0);
  el.fire('pointerdown', { clientX: 10, clientY: 10 }); el.fire('pointermove', { clientX: 40, clientY: 10 }); el.fire('pointerup', { clientX: 40, clientY: 10 });
  assert.equal(presses, 1); assert.equal(changed, 1);
  el.fire('wheel', { deltaY: -100 }); assert.equal(changed, 2);

  page.fire('keydown', { code: 'KeyW' });
  page.fire('keydown', { code: 'KeyD', metaKey: true }); // Cmd+D is the browser's
  page.fire('keydown', { code: 'KeyA', target: { tagName: 'INPUT' } }); // typed into a field
  assert.deepEqual([...vp.held], ['KeyW']);
  const eye = o.position();
  vp.tick(0.5);
  assert.equal(changed, 3);
  assert.ok(Math.hypot(...sub(o.position(), eye)) > 0.5 * o.walk * 0.99);
  page.fire('keyup', { code: 'KeyW' });
  vp.tick(0.5); assert.equal(changed, 3);
  page.fire('keydown', { code: 'KeyS' }); page.fire('blur'); // the page lost focus: let go
  assert.equal(vp.held.size, 0);
  page.fire('keydown', { code: 'KeyR' });
  assert.equal(resets, 1); assert.ok(near(o.position(), [0, 1, 5], 1e-9));
  vp.dispose();
  page.fire('keydown', { code: 'KeyW' }); assert.equal(vp.held.size, 0);
});

test('bindViewpoint without keys: the keys walk nothing (the scene editor)', () => {
  const el = target(), o = new Orbit();
  const vp = bindViewpoint(el, o, {});
  assert.equal(el.ls.keydown, undefined);
  assert.equal(vp.held.size, 0);
});

test('startFrom: the query gives the eye and the target; what is missing or not three numbers is the fallback', () => {
  const fallback = { eye: [0, 1.6, 6.5], target: [0, 0.3, 0] };
  const q = (text) => new URLSearchParams(text);
  assert.deepEqual(startFrom(q(''), fallback), fallback);
  assert.deepEqual(startFrom(q('eye=0.5,0.6,0.75&target=0,0.03,0'), fallback), { eye: [0.5, 0.6, 0.75], target: [0, 0.03, 0] });
  assert.deepEqual(startFrom(q('eye=1,2&target=a,b,c'), fallback), fallback);
  assert.deepEqual(startFrom(q('eye=1,2,3'), fallback), { eye: [1, 2, 3], target: [0, 0.3, 0] });
  const s = startFrom(q(''), fallback);
  s.eye[0] = 9;
  assert.equal(fallback.eye[0], 0); // the fallback is not handed out
  const o = new Orbit();
  o.lookFrom(...Object.values(startFrom(q('eye=0,1,2&target=0,1,0'), fallback)));
  assert.ok(near(o.position(), [0, 1, 2]));
});

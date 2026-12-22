// nge-host.js: a tick is whole when its signals have come (TickAssembler), and what a renderer counts and says for
// each display frame (Presenter). Run: node --test tests/js/nge-host.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { TickAssembler, Presenter, presentedValues, tickValues, PORT_U32, PORT_F64, PORT_BOOL } from '../../nonoha_game_engine/static/nge-host.js';

function fakeClient() {
  const listeners = new Map();
  return {
    state: { epoch: 7 },
    on(event, fn) { (listeners.get(event) ?? listeners.set(event, []).get(event)).push(fn); return this; },
    emit(event, arg) { for (const fn of listeners.get(event) ?? []) fn(arg); },
  };
}

test('TickAssembler: a scene is held until the signals of its tick, and current is the whole tick', () => {
  const client = fakeClient();
  const applied = [];
  let t = 10;
  const a = new TickAssembler(client, { apply: (diff, s) => applied.push([diff.rev, s.tick]), now: () => t });
  assert.equal(a.current, null);
  client.emit('scene', { rev: 5 });
  assert.deepEqual(applied, []); // not drawn yet: the tick's number has not come
  t = 10.5;
  client.emit('signals', { rev: 5, tick: 40, time: 3.25 });
  assert.deepEqual(applied, [[5, 40]]);
  assert.deepEqual(a.current, { epoch: 7, tick: 40, time: 3.25, rev: 5, at: 10.5 });
  // a tick with no change of the scene is whole as well; a scene newer than the signals waits for its own
  client.emit('signals', { rev: 5, tick: 41, time: 3.27 });
  client.emit('scene', { rev: 7 });
  client.emit('scene', { rev: 6 });
  client.emit('signals', { rev: 6, tick: 42, time: 3.29 });
  assert.deepEqual(applied, [[5, 40], [6, 42]]);
  assert.equal(a.current.tick, 42);
  client.emit('signals', { rev: 7, tick: 43, time: 3.3 });
  assert.deepEqual(applied.at(-1), [7, 43]);
  assert.deepEqual(a.counts, { ticks: 4, scenes: 3, held: 3, noScene: 1 });
  assert.deepEqual(a.arrivals.map((x) => x[0]), [40, 41, 42, 43]);
});

test('Presenter: counts the frames that repeat a tick and the ticks passed over, and says each newly shown tick', () => {
  const sent = [];
  const p = new Presenter({ send: (values) => { sent.push(values); return true; }, now: () => 0 });
  assert.deepEqual(p.frame(null, null, 1.0), { repeated: false, passedOver: 0 }); // nothing to show yet
  const tick = (n, epoch = 7) => ({ epoch, tick: n });
  p.frame(tick(10), 0.5, 1.1);
  p.frame(tick(10), 0.5, 1.2); // the same tick again
  p.frame(tick(13), 0.8, 1.3); // 11 and 12 were never shown
  p.frame(tick(2, 8), 0.1, 1.4); // another run of the world: its ticks start again, nothing was passed over
  assert.deepEqual(p.counts, { frames: 5, empty: 1, shown: 3, repeated: 1, passedOver: 2, sent: 3 });
  assert.deepEqual(p.frames, [[1.0, -1, null], [1.1, 10, 0.5], [1.2, 10, 0.5], [1.3, 13, 0.8], [1.4, 2, 0.1]]);
  assert.deepEqual(sent.map((v) => [Array.from(v[0].array), v[1].array[0]]), [[[7, 10, 0], 1.1], [[7, 13, 2], 1.3], [[8, 2, 0], 1.4]]);
  // a send that says it was not handed over (the socket is not open) is not counted as sent
  const q = new Presenter({ send: () => false });
  q.frame(tick(1), null, 0);
  assert.equal(q.counts.sent, 0);
  assert.equal(q.counts.shown, 1);
});

test('the values have the form the engine reads: u32[3] and f64 for presented, one bool for a tick', () => {
  const [head, time] = presentedValues(4000000000, 12, 3, 1.5);
  assert.deepEqual([head.dataType, head.shape, Array.from(head.array)], [PORT_U32, [1, 3], [4000000000, 12, 3]]);
  assert.deepEqual([time.dataType, time.shape, Array.from(time.array)], [PORT_F64, [1], [1.5]]);
  const [t] = tickValues();
  assert.deepEqual([t.dataType, t.shape, Array.from(t.array)], [PORT_BOOL, [1], [1]]);
});

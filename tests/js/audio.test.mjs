// node --test: static/nge-audio.js, the end that plays the table of sounds (docs/delivery.md).
// The AudioContext is a fixed stand-in that writes down what is started and stopped (no sound is made here).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { nonohaClientIife } from './nonoha-client-path.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const staticDir = path.resolve(here, '../../nonoha_game_engine/static');
const imp = (p) => import(pathToFileURL(p).href);
const audio = await imp(path.join(staticDir, 'nge-audio.js'));
const { readSounds, SoundState, SoundPlayer, beepMaker, BEEP_PERIOD_S, BEEP_TONE_S } = audio;
// a catalog as the PC sends it: the names of the clips and what each sounds like (8 clips, 100 Hz apart)
const TABLE = { sounds: [...'abcdefgh'], sound_defs: [...'abcdefgh'].map((_, i) => ({ hz: 100 * (i + 1) })) };
const { encodePortValues, DT } = await imp(path.join(staticDir, 'nge-fake-source.js'));

const LOOP = 1, POSITIONAL = 2, MUTE = 4;

/** The 6 values of a sounds message as the parser gives them (typed arrays). */
function soundValues(rev, rows, { epoch = 1, format = 2, base = 0 } = {}) {
  return [
    { dataType: DT.u32, shape: [1, 4], array: Uint32Array.from([format, epoch, rev, base]) },
    { dataType: DT.u32, shape: [rows.length], array: Uint32Array.from(rows.map((r) => r.id)) },
    { dataType: DT.u16, shape: [rows.length, 2], array: Uint16Array.from(rows.flatMap((r) => [r.clip ?? 0, r.flags ?? 0])) },
    { dataType: DT.f64, shape: [rows.length], array: Float64Array.from(rows.map((r) => r.t0)) },
    { dataType: DT.f32, shape: [rows.length, 2], array: Float32Array.from(rows.flatMap((r) => [r.gain ?? 1, r.rate ?? 1])) },
    { dataType: DT.i16, shape: [rows.length, 3], array: Int16Array.from(rows.flatMap((r) => r.pos ?? [0, 0, 0])) },
  ];
}

/** A fixed AudioContext: buffers hold their samples, sources write down start and stop. */
class FakeAudioContext {
  constructor({ currentTime = 5, sampleRate = 8000 } = {}) {
    this.currentTime = currentTime;
    this.sampleRate = sampleRate;
    this.destination = { name: 'destination' };
    this.log = [];
    this.resumed = 0;
  }
  createBuffer(channels, length, sampleRate) {
    const data = new Float32Array(length);
    return { numberOfChannels: channels, length, sampleRate, duration: length / sampleRate, getChannelData: () => data };
  }
  createBufferSource() {
    const log = this.log;
    const src = {
      buffer: null, loop: false, playbackRate: { value: 1 }, onended: null,
      connect(to) { src.to = to; return to; },
      start(when, offset) { log.push(['start', src.buffer, when, offset, src.loop, src.playbackRate.value]); },
      stop() { log.push(['stop', src.buffer]); },
    };
    return src;
  }
  createGain() {
    const g = { gain: { value: 1 }, connect(to) { g.to = to; return to; }, disconnect() { g.to = null; } };
    return g;
  }
  resume() { this.resumed++; return Promise.resolve(); }
}

const fakeClock = (pc) => ({ pc, pcNow() { return this.pc; } });
const kit0 = await imp(path.join(staticDir, 'nge-view.bundle.js')); // NonohaClient: the parser of the wire
const starts = (ctx) => ctx.log.filter((e) => e[0] === 'start').map(([, , when, offset, loop, rate]) => ({ when, offset, loop, rate }));

// The documented form: 6 values, format 2, always whole; a row per sound with its key (ID, t0) and its flags. The state
// answers what started and stopped by that key.
test('audio: readSounds reads the documented form, and SoundState starts and stops voices by (ID, t0)', () => {
  const id = (2 << 20) | 7; // index 7, version 2
  const t = readSounds(soundValues(4, [{ id, clip: 3, flags: LOOP | POSITIONAL, t0: 10.5, gain: 0.5, rate: 2, pos: [1000, -250, 3] }], { epoch: 9 }));
  assert.deepEqual(t, {
    format: 2, epoch: 9, rev: 4, n: 1,
    rows: [{ id, index: 7, version: 2, key: `${id}:10.5`, clip: 3, flags: 3, loop: true, positional: true, muted: false,
      t0: 10.5, gain: 0.5, rate: 2, pos: [1, -0.25, 0.003] }],
  });
  const st = new SoundState();
  const keys = (d) => Object.fromEntries(['started', 'stopped', 'updated'].map((k) => [k, d[k].map((r) => r.key)]));
  assert.deepEqual(keys(st.apply(readSounds(soundValues(1, [{ id: 1, t0: 1 }, { id: 2, t0: 1 }])))), { started: ['1:1', '2:1'], stopped: [], updated: [] });
  // the same table again (a keyframe): nothing new; a new gain is an update, not a new voice
  assert.deepEqual(keys(st.apply(readSounds(soundValues(1, [{ id: 1, t0: 1, gain: 0.25 }, { id: 2, t0: 1 }])))), { started: [], stopped: [], updated: ['1:1', '2:1'] });
  // a new t0 sounds again; a muted voice stops; a voice gone stops
  assert.deepEqual(keys(st.apply(readSounds(soundValues(2, [{ id: 1, t0: 2 }, { id: 2, t0: 1, flags: MUTE }])))), { started: ['1:2'], stopped: ['1:1', '2:1'], updated: [] });
  // an older rev of the same epoch (a late REST answer) is not applied
  const stale = st.apply(readSounds(soundValues(1, [])));
  assert.equal(stale.applied, false);
  assert.deepEqual(keys(stale), { started: [], stopped: [], updated: [] });
  // another epoch (the PC's world started again): the old voices stop, whatever the rev
  assert.deepEqual(keys(st.apply(readSounds(soundValues(0, [{ id: 1, t0: 2 }], { epoch: 2 })))), { started: ['1:2'], stopped: ['1:2'], updated: [] });
});

// A table not of the documented form is refused with a whole sentence (the player throws it to the page).
test('audio: readSounds refuses what is not the documented form', () => {
  const ok = soundValues(1, [{ id: 1, t0: 1 }, { id: 2, t0: 1 }]);
  assert.throws(() => readSounds(ok.slice(0, 5)), { message: 'sounds: 6 values expected, got 5' });
  assert.throws(() => readSounds(undefined), { message: 'sounds: 6 values expected, got 0' });
  assert.throws(() => readSounds(soundValues(1, [{ id: 1, t0: 1 }], { format: 1 })), { message: 'sounds: format 1 is not 2' });
  const short = soundValues(1, [{ id: 1, t0: 1 }, { id: 2, t0: 1 }]);
  short[4] = { ...short[4], array: short[4].array.slice(0, 3) };
  assert.throws(() => readSounds(short), { message: 'sounds: the batches do not hold 2 rows' });
  assert.throws(() => readSounds(soundValues(1, [], { base: 3 })), { message: 'sounds: base 3 is not 0' });
  const player = new SoundPlayer({ audioContext: new FakeAudioContext(), clock: fakeClock(0) });
  assert.throws(() => player.apply(soundValues(1, [], { format: 0 })), { message: 'sounds: format 0 is not 2' });
});

// PC time to the AudioContext's time with the clock of signals v1: a voice due later starts at its time there. Before
// the clock knows the PC time nothing is applied, and the next table starts what is on.
test('audio: SoundPlayer puts PC times on the AudioContext clock (signals v1)', () => {
  const ctx = new FakeAudioContext({ currentTime: 5 });
  const clock = fakeClock(null);
  const player = new SoundPlayer({ audioContext: ctx, clock });
  player.setCatalog(TABLE);
  assert.equal(player.audioTime(100), null);
  assert.equal(player.apply(soundValues(1, [{ id: 1, t0: 100.5 }])), null);
  assert.equal(player.counts.noClock, 1);
  assert.deepEqual(starts(ctx), []);
  clock.pc = 100;
  assert.equal(player.audioTime(99), 4);
  assert.equal(player.audioTime(100.5), 5.5);
  player.apply(soundValues(1, [{ id: 1, t0: 100.5, gain: 0.5, rate: 1.5 }]));
  assert.deepEqual(starts(ctx), [{ when: 5.5, offset: 0, loop: false, rate: 1.5 }]);
  assert.equal(player.playing.get('1:100.5').gain.gain.value, 0.5);
  assert.equal(player.playing.get('1:100.5').gain.to, ctx.destination);
  // the voice goes from the table: it stops
  player.apply(soundValues(2, []));
  assert.equal(ctx.log.at(-1)[0], 'stop');
  assert.equal(player.playing.size, 0);
  assert.deepEqual(player.counts, { started: 1, skipped: 0, stopped: 1, noClock: 1, held: 0, noTable: 0, unknown: 0 });
});

// t0 is f64 on the wire: after a long run (300000 s, 83 h) two t0 that are 1 ms apart are still two voices. In f32
// (format 1) the step there was 1/32 s and both were one key, so the second did not sound.
test('audio: two t0 a millisecond apart are two voices after a long run (t0 is f64)', () => {
  const plain = soundValues(1, [{ id: 1, t0: 300000.001 }, { id: 2, t0: 300000.002 }]);
  const wire = kit0.NonohaClient.parsePortValuesBytes(new DataView(encodePortValues(plain.map((v) => ({ ...v, array: Array.from(v.array) }))).buffer), 0)[0];
  assert.deepEqual(readSounds(wire).rows.map((r) => r.t0), [300000.001, 300000.002]);
  assert.equal(Math.fround(300000.001), Math.fround(300000.002)); // what f32 made of them
  const st = new SoundState();
  st.apply(readSounds(soundValues(1, [{ id: 1, t0: 300000.001 }])));
  const d = st.apply(readSounds(soundValues(2, [{ id: 1, t0: 300000.002 }])));
  assert.deepEqual([d.started.map((r) => r.key), d.stopped.map((r) => r.key)], [['1:300000.002'], ['1:300000.001']]);
});

// A voice far ahead is not put on the context (its clock and the PC's drift apart, and far sources would pile up):
// it waits in the player, and a table that comes when it is within aheadS puts it on the context at its time. Muted,
// given another t0 or gone from the table before that, it never sounds (as the PC's started does not send it).
test('audio: a voice more than aheadS ahead waits and is put on the context by a later table', () => {
  const ctx = new FakeAudioContext({ currentTime: 5 });
  const clock = fakeClock(100);
  const player = new SoundPlayer({ audioContext: ctx, clock });
  player.setCatalog(TABLE);
  assert.equal(player.aheadS, 30);
  player.apply(soundValues(1, [{ id: 1, t0: 160 }, { id: 2, t0: 170 }, { id: 3, t0: 180 }, { id: 4, t0: 129 }]));
  assert.deepEqual(starts(ctx), [{ when: 34, offset: 0, loop: false, rate: 1 }]); // only the one within 30 s
  assert.deepEqual([...player.waiting.keys()], ['1:160', '2:170', '3:180']);
  assert.equal(player.buffers.size, 1); // no buffer is made for a voice that waits
  // 10 s on (a keyframe: the same table): still more than 30 s ahead
  clock.pc = 110; ctx.currentTime = 15;
  player.apply(soundValues(1, [{ id: 1, t0: 160 }, { id: 2, t0: 170 }, { id: 3, t0: 180 }, { id: 4, t0: 129 }]));
  assert.equal(starts(ctx).length, 1);
  // 30 s on: voice 1 is 20 s ahead and goes on the context at its time; 2 was muted and 3 given another t0 meanwhile
  clock.pc = 140; ctx.currentTime = 45;
  player.apply(soundValues(2, [{ id: 1, t0: 160 }, { id: 2, t0: 170, flags: MUTE }, { id: 3, t0: 400 }]));
  assert.deepEqual(starts(ctx).slice(1), [{ when: 65, offset: 0, loop: false, rate: 1 }]);
  assert.deepEqual([...player.waiting.keys()], ['3:400']);
  assert.deepEqual([...player.playing.keys()], ['1:160']);
  player.apply(soundValues(3, []));
  assert.equal(player.waiting.size, 0);
  assert.deepEqual(player.counts, { started: 2, skipped: 0, stopped: 2, noClock: 0, held: 0, noTable: 0, unknown: 0 });
  // aheadS is the page's to choose
  const near = new SoundPlayer({ audioContext: new FakeAudioContext(), clock: fakeClock(100), aheadS: 1 });
  near.setCatalog(TABLE);
  near.apply(soundValues(1, [{ id: 1, t0: 102 }]));
  assert.equal(near.waiting.size, 1);
  near.stopAll();
  assert.equal(near.waiting.size, 0);
});

// A context that does not run has a clock that stands still (a browser makes it 'suspended' until a user's action):
// a voice put on it would sound late by as long as it stood. The table is held, and resume() applies the newest one
// once the context runs, on the clock as it is then.
test('audio: a suspended context holds the table and resume() applies the newest one', async () => {
  const ctx = new FakeAudioContext({ currentTime: 0 });
  ctx.state = 'suspended';
  ctx.resume = () => { ctx.resumed++; ctx.state = 'running'; ctx.currentTime = 0.01; return Promise.resolve(); };
  const clock = fakeClock(100);
  const player = new SoundPlayer({ audioContext: ctx, clock });
  player.setCatalog(TABLE);
  assert.equal(player.apply(soundValues(1, [{ id: 1, t0: 101 }])), null);
  assert.equal(player.apply(soundValues(2, [{ id: 1, t0: 101 }, { id: 2, t0: 101.5 }])), null);
  assert.deepEqual(starts(ctx), []);
  assert.equal(player.counts.held, 2);
  clock.pc = 100.6; // the person pressed 0.6 s later
  await player.resume();
  assert.equal(ctx.resumed, 1);
  const w = starts(ctx).map((s) => +s.when.toFixed(6));
  assert.deepEqual(w, [0.41, 0.91]); // still at t0 on the PC clock: 0.01 + (101 - 100.6), 0.01 + (101.5 - 100.6)
  assert.equal(player.counts.started, 2);
  // a context closed for good holds too
  ctx.state = 'closed';
  assert.equal(player.apply(soundValues(3, [])), null);
  assert.equal(player.counts.held, 3);
  // a context that renders (an OfflineAudioContext: 'suspended' until startRendering) is not held: its voices go on at once
  const off = new FakeAudioContext({ currentTime: 0 });
  off.state = 'suspended';
  off.startRendering = () => Promise.resolve();
  const offline = new SoundPlayer({ audioContext: off, clock: fakeClock(10) });
  offline.setCatalog(TABLE);
  assert.equal(offline.apply(soundValues(1, [{ id: 1, t0: 10.25 }])).started.length, 1);
  assert.deepEqual(starts(off), [{ when: 0.25, offset: 0, loop: false, rate: 1 }]);
  assert.equal(offline.counts.held, 0);
});

// A late join: a voice that does not loop is passed over when its length has gone by, and played from where it is
// otherwise; a looping voice starts where it is now. Within lateS (the pacing and the network) it starts from its beginning.
test('audio: a late end passes over voices that are over and shifts the looping ones', () => {
  const ctx = new FakeAudioContext({ currentTime: 5 });
  const player = new SoundPlayer({ audioContext: ctx, clock: fakeClock(100), lateS: 0.75 });
  player.setCatalog({ sounds: ['beep', 'long'], sound_defs: [{ hz: 300 }, { hz: 400 }] });
  player.registerSound('long', ({ audioContext }) => audioContext.createBuffer(1, 3 * audioContext.sampleRate, audioContext.sampleRate));
  assert.equal(player.bufferFor(0).duration, BEEP_PERIOD_S);
  player.apply(soundValues(1, [
    { id: 1, clip: 0, t0: 99 }, // 1 s late, the beep is 0.5 s: passed over
    { id: 2, clip: 0, t0: 99.5 }, // 0.5 s late, within lateS: from its beginning, now
    { id: 3, clip: 0, flags: LOOP, t0: 98.75 }, // looping, 1.25 s in: 0.25 s into the 0.5 s buffer
    { id: 4, clip: 1, t0: 99 }, // 1 s into a 3 s sound: from 1 s
    { id: 5, clip: 1, t0: 99, rate: 2 }, // at rate 2, 2 s into it
    { id: 6, clip: 1, t0: 98, rate: 2 }, // at rate 2, 4 s: past its 3 s, passed over
  ]));
  assert.deepEqual(starts(ctx), [
    { when: 5, offset: 0, loop: false, rate: 1 },
    { when: 5, offset: 0.25, loop: true, rate: 1 },
    { when: 5, offset: 1, loop: false, rate: 1 },
    { when: 5, offset: 2, loop: false, rate: 2 },
  ]);
  assert.equal(player.counts.skipped, 2);
  assert.deepEqual([...player.playing.keys()], ['2:99.5', '3:98.75', '4:99', '5:99']);
  // a passed-over voice is not started again by the next table (it stays the same voice)
  player.apply(soundValues(2, [{ id: 1, clip: 0, t0: 99 }]));
  assert.equal(starts(ctx).length, 4);
  assert.equal(player.playing.size, 0);
});

// registerSound: a clip whose name (the catalog's sounds) has a maker plays its buffer; the rest beep, at the pitch the
// catalog's sound_defs gives the clip. A muted voice makes nothing. resume() is the page's to call in a user's action.
test('audio: registerSound names a clip\'s sound, the rest get the default beep, a muted voice is silent', async () => {
  const ctx = new FakeAudioContext({ currentTime: 0, sampleRate: 8000 });
  const player = new SoundPlayer({ audioContext: ctx, clock: fakeClock(10) });
  player.setCatalog(TABLE);
  const bell = ctx.createBuffer(1, 16000, 8000);
  const asked = [];
  player.registerSound('bell', (a) => { asked.push([a.clip, a.name, a.audioContext === ctx, a.hz, a.def.file]); return bell; });
  player.setCatalog({ sounds: ['bell', 'hum'], sound_defs: [{ hz: 500, file: 'x/bell.wav' }, { hz: 250 }] });
  player.apply(soundValues(1, [
    { id: 1, clip: 0, t0: 10 }, { id: 2, clip: 1, t0: 10 }, { id: 3, clip: 0, t0: 10, flags: MUTE }, { id: 4, clip: 0, t0: 10.25 },
  ]));
  assert.deepEqual(asked, [[0, 'bell', true, 500, 'x/bell.wav']]); // made once per clip, given the clip's def
  const used = ctx.log.filter((e) => e[0] === 'start').map((e) => e[1]);
  assert.equal(used.length, 3);
  assert.equal(used[0], bell);
  assert.equal(used[2], bell);
  assert.equal(used[1].duration, BEEP_PERIOD_S);
  assert.equal(player.counts.started, 3);
  // the beep: the pitch of the clip's def (250 Hz: 250 x 0.15 s = 37.5 periods, so 75 zero crossings), then silence
  const data = used[1].getChannelData(0);
  const tone = Math.round(8000 * BEEP_TONE_S);
  assert.ok(Math.max(...data.slice(0, tone).map(Math.abs)) > 0.2);
  assert.equal(Math.max(...data.slice(tone).map(Math.abs)), 0);
  let crossings = 0;
  for (let i = 1; i < tone; i++) if ((data[i - 1] < 0) !== (data[i] < 0)) crossings++;
  assert.ok(Math.abs(crossings - 75) <= 1, `crossings ${crossings}`);
  assert.deepEqual(beepMaker({ audioContext: ctx, hz: 250 }).getChannelData(0), data);
  // a new catalog: the buffers are made again from the new names
  player.setCatalog({ sounds: ['hum', 'bell'], sound_defs: [{ hz: 250 }, { hz: 500 }] });
  assert.equal(player.bufferFor(1), bell);
  await player.resume();
  assert.equal(ctx.resumed, 1);
});

// What a clip sounds like is the catalog's: no catalog, no voice yet (the table is held and setCatalog applies it); a
// clip whose def names a file and has no maker beeps at the def's hz; a clip number outside the list has no sound.
test('audio: the catalog\'s sound_defs say what a clip sounds like; held without a catalog, silent outside the list', () => {
  const ctx = new FakeAudioContext({ currentTime: 0, sampleRate: 8000 });
  const player = new SoundPlayer({ audioContext: ctx, clock: fakeClock(10) });
  const made = [];
  player.fallback = (a) => { made.push([a.clip, a.name, a.hz, a.def.file ?? null]); return beepMaker(a); };
  const table = soundValues(1, [{ id: 1, clip: 0, t0: 10 }, { id: 2, clip: 1, t0: 10 }, { id: 3, clip: 5, t0: 10 }]);
  assert.equal(player.apply(table), null);
  assert.deepEqual([player.counts.noTable, player.counts.started, ctx.log.filter((e) => e[0] === 'start').length], [1, 0, 0]);
  player.setCatalog({ sounds: ['a', 'b'], sound_defs: [{ hz: 330 }, { hz: 440, file: 'x/b.wav' }] });
  assert.deepEqual(made, [[0, 'a', 330, null], [1, 'b', 440, 'x/b.wav']]);
  assert.deepEqual([player.counts.started, player.counts.unknown, player.playing.size], [2, 1, 2]);
  assert.deepEqual([player.soundDef(1), player.soundDef(5), player.bufferFor(5)], [{ hz: 440, file: 'x/b.wav' }, null, null]);
  // a catalog with no sounds at all: every clip is outside the list
  const bare = new SoundPlayer({ audioContext: new FakeAudioContext(), clock: fakeClock(10) });
  bare.setCatalog({ kinds: ['none'] });
  bare.apply(table);
  assert.deepEqual([bare.counts.started, bare.counts.unknown, bare.counts.noTable], [0, 3, 0]);
});

// The one-file bundle holds the sound end, and it reads the bytes of the wire as the module does.
// The joint of a page that sounds: the client's catalog and tables go to the player, and a clip whose def names a file
// gets the file's sound once it is fetched and decoded (the tone at its hz stands in until then).
test('audio: connectSounds joins a client to a player and gives a file clip its file\'s sound', async () => {
  const { NgeClient } = await imp(path.join(staticDir, 'nge-client.js'));
  const { connectSounds } = audio;
  const { catalogValues, signalsValues } = await imp(path.join(staticDir, 'nge-fake-source.js'));
  const parse = (v) => v; // the helpers give the values as the parser does
  const doc = { sounds: ['a', 'b', 'c'], sound_defs: [{ hz: 100 }, { hz: 200, file: 'x/b.bin' }, { hz: 300, file: 'x/c.bin' }] };
  const asked = [];
  let give;
  const source = { start(h) { this.h = h; }, stop() {}, fetchCurrent: async () => [],
                   fetchFile: (file) => { asked.push(file); return new Promise((ok, no) => { give = { ok, no }; }); } };
  let local = 0;
  const nge = new NgeClient(source, { now: () => local });
  const ctx = new FakeAudioContext({ currentTime: 5 });
  const fromFile = { duration: 2, file: true };
  ctx.decodeAudioData = (bytes) => Promise.resolve({ ...fromFile, bytes });
  const player = new SoundPlayer({ audioContext: ctx, clock: nge });
  const own = () => ({ duration: 1, own: true });
  player.registerSound('c', own); // the page's own sound for a name: its file is not asked for
  const joint = connectSounds(nge, player);
  nge.start();
  // the table comes before the clock knows the PC time: it is applied at the first signals
  source.h.output('catalog', parse(catalogValues(doc)));
  source.h.output('sounds', parse(soundValues(1, [{ id: 1, clip: 1, flags: LOOP, t0: 99 }, { id: 2, clip: 1, t0: 100 }])));
  await new Promise((r) => setTimeout(r, 0)); // the file is asked for after the catalog is set
  assert.deepEqual([nge.counts.sounds, player.counts.noClock, player.playing.size, asked], [1, 1, 0, ['x/b.bin']]);
  source.h.output('signals', parse(signalsValues(1, 1, 100)));
  assert.equal(joint.files.get('b').state, 'loading');
  const before = [...player.playing.values()].map((p) => p.source.buffer);
  assert.equal(before.length, 2);
  assert.ok(before.every((b) => !b.file && Math.abs(b.duration - BEEP_PERIOD_S) < 1e-9), 'the tone stands in until the file is there');
  give.ok(new ArrayBuffer(8));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([joint.files.get('b').state, joint.files.get('b').seconds, joint.files.has('c')], ['ready', 2, false]);
  // the looping voice goes on with the file's sound from where it is (1 s into it); the other ends with its tone
  const now = [...player.playing.values()].map((p) => [p.row.id, p.source.buffer.file === true]).sort();
  assert.deepEqual(now, [[1, true], [2, false]]);
  assert.deepEqual(starts(ctx).at(-1), { when: 5, offset: 1, loop: true, rate: 1 });
  // a new voice of the clip sounds the file; the page's own sound stays the page's
  source.h.output('sounds', parse(soundValues(2, [{ id: 1, clip: 1, flags: LOOP, t0: 99 }, { id: 2, clip: 1, t0: 100 }, { id: 3, clip: 1, t0: 100.5 }, { id: 4, clip: 2, t0: 100.5 }])));
  const by = new Map([...player.playing.values()].map((p) => [p.row.id, p.source.buffer]));
  assert.ok(by.get(3).file && by.get(4).own);
  // a catalog that names no file for the clip any more takes the file's sound away; one that fails is written down
  source.h.output('catalog', parse(catalogValues({ ...doc, sound_defs: [{ hz: 100 }, { hz: 200 }, { hz: 300, file: 'x/c.bin' }] })));
  assert.deepEqual([joint.files.size, player.makers.has('b'), player.makers.get('c') === own], [0, false, true]);
  source.h.output('catalog', parse(catalogValues(doc)));
  await new Promise((r) => setTimeout(r, 0));
  give.no(new Error('HTTP 404'));
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([joint.files.get('b').state, joint.files.get('b').error, player.makers.has('b')], ['failed', 'HTTP 404', false]);
  // a source with no files: nothing is asked for, the tones stand in
  const bare = connectSounds(new NgeClient({ start() {}, stop() {}, fetchCurrent: async () => [] }), new SoundPlayer({ audioContext: new FakeAudioContext(), clock: fakeClock(1) }));
  assert.equal(bare.files.size, 0);
});

// The world made again: the catalog comes again and may name a file whose bytes changed under the same path. Each
// file held is looked at again: its stamp (size and time, no bytes) first, its bytes only when the stamp differs; only
// bytes that differ are decoded and registered again, and a looping voice goes on with them from where it is.
test('audio: a catalog that comes again reads a file again only when its stamp changed, and registers only other bytes', async () => {
  const { NgeClient } = await imp(path.join(staticDir, 'nge-client.js'));
  const { connectSounds, fileMark } = audio;
  const { catalogValues, signalsValues } = await imp(path.join(staticDir, 'nge-fake-source.js'));
  const doc = { sounds: ['a', 'b'], sound_defs: [{ hz: 100 }, { hz: 200, file: 'x/b.bin' }] };
  const disk = new Map([['x/b.bin', new Uint8Array([1, 2, 3, 4])]]);
  const stamps = new Map([['x/b.bin', '4:1.5']]);
  let fail = false;
  const asked = [];
  const source = { start(h) { this.h = h; }, stop() {}, fetchCurrent: async () => [],
                   fileStamp: async (file) => stamps.get(file),
                   fetchFile: async (file) => { asked.push(file); if (fail) throw new Error('HTTP 404'); return disk.get(file).slice().buffer; } };
  const nge = new NgeClient(source, { now: () => 0 });
  const ctx = new FakeAudioContext({ currentTime: 5 });
  let decoded = 0;
  ctx.decodeAudioData = (bytes) => { decoded++; return Promise.resolve({ duration: bytes.byteLength, file: true }); };
  const player = new SoundPlayer({ audioContext: ctx, clock: nge });
  const joint = connectSounds(nge, player);
  const settle = () => new Promise((r) => setTimeout(r, 0));
  const again = async () => { source.h.output('catalog', catalogValues(doc)); await settle(); await settle(); };
  nge.start();
  source.h.output('catalog', catalogValues(doc));
  source.h.output('signals', signalsValues(1, 1, 100));
  source.h.output('sounds', soundValues(1, [{ id: 1, clip: 1, flags: LOOP, t0: 98.5 }]));
  await settle(); await settle();
  const b = joint.files.get('b');
  assert.deepEqual([b.state, b.seconds, b.asks, b.reads, b.stamp, b.mark, decoded], ['ready', 4, 1, 1, '4:1.5', fileMark(new Uint8Array([1, 2, 3, 4]).buffer), 1]);
  const first = player.makers.get('b');
  const n = starts(ctx).length;
  // the same stamp: looked at, not read, nothing decoded or registered, the voice goes on as it was
  await again();
  assert.deepEqual([b.asks, b.reads, decoded, player.makers.get('b') === first, starts(ctx).length], [2, 1, 1, true, n]);
  // other bytes under the same path (another stamp): read, decoded and registered; the looping voice goes on with them from where it is
  disk.set('x/b.bin', new Uint8Array([9, 9, 9, 9, 9, 9]));
  stamps.set('x/b.bin', '6:2.5');
  await again();
  assert.deepEqual([b.asks, b.reads, decoded, b.seconds, b.stamp, player.makers.get('b') !== first, joint.files.get('b') === b], [3, 2, 2, 6, '6:2.5', true, true]);
  assert.equal([...player.playing.values()][0].source.buffer.duration, 6);
  assert.deepEqual(starts(ctx).at(-1), { when: 5, offset: 1.5, loop: true, rate: 1 });
  // another stamp, the same bytes (the file written again as it was): read, not decoded, not registered again
  const second = player.makers.get('b');
  stamps.set('x/b.bin', '6:3.5');
  await again();
  assert.deepEqual([b.reads, decoded, b.stamp, player.makers.get('b') === second], [3, 2, '6:3.5', true]);
  // the file cannot be had again: the sound held stays, the error is written down
  fail = true;
  stamps.set('x/b.bin', '0:4.5');
  await again();
  assert.deepEqual([b.state, b.error, b.seconds, player.makers.get('b') === second], ['ready', 'HTTP 404', 6, true]);
  // a sound the page registered itself under the name since: its file is not looked at again
  fail = false;
  player.registerSound('b', () => ({ duration: 1, own: true }));
  const asks = b.asks;
  await again();
  assert.deepEqual([b.asks, player.makers.get('b')().own], [asks, true]);
  // without a fileStamp (a source that cannot say): the bytes are read each time and compared
  const plain = connectSounds(nge, new SoundPlayer({ audioContext: ctx, clock: nge }), { fetchFile: source.fetchFile, fileStamp: null });
  source.h.output('sounds', soundValues(2, [{ id: 1, clip: 1, flags: LOOP, t0: 98.5 }]));
  await settle(); await settle();
  await again();
  assert.deepEqual([plain.files.get('b').asks, plain.files.get('b').reads], [2, 2]);
});

// The start: a page shows its button only while a table of sounds has come and the context does not run (autoplay;
// iOS stops a running context again: 'interrupted'). A graph with no output sounds never asks for a start and no
// file is fetched for it.
// The PC started again (or its world made again): the new run's scene comes, of another epoch, and its world may have
// no Sound, so no table comes that would stop the old run's voices. The scene's epoch stops them, and the table held.
test('audio: a scene of another run stops the old run\'s voices and the table held; the new run\'s table starts its own', async () => {
  const { NgeClient } = await imp(path.join(staticDir, 'nge-client.js'));
  const { connectSounds } = audio;
  const { catalogValues, signalsValues, sceneValues } = await imp(path.join(staticDir, 'nge-fake-source.js'));
  const doc = { sounds: ['a'], sound_defs: [{ hz: 100 }] };
  const make = (ctx) => {
    const source = { start(h) { this.h = h; }, stop() {}, fetchCurrent: async () => [] };
    const nge = new NgeClient(source, { now: () => 0, restDelayMs: 0 });
    const player = new SoundPlayer({ audioContext: ctx, clock: nge });
    connectSounds(nge, player);
    nge.start();
    source.h.opened();
    source.h.output('catalog', catalogValues(doc));
    source.h.output('scene', sceneValues(1, [], { epoch: 7 }));
    source.h.output('signals', signalsValues(1, 1, 100));
    return { source, nge, player };
  };
  const ctx = new FakeAudioContext();
  const { source, nge, player } = make(ctx);
  source.h.output('sounds', soundValues(1, [{ id: 1, flags: LOOP, t0: 99 }], { epoch: 7 }));
  assert.deepEqual([player.playing.size, player.state.epoch], [1, 7]);
  // a scene of the same run changes nothing
  source.h.output('scene', sceneValues(2, [], { epoch: 7 }));
  assert.equal(player.playing.size, 1);
  // the engine started again: the connection opens again and the new run's whole scene comes (no table: no Sound)
  source.h.closed();
  source.h.opened();
  source.h.output('scene', sceneValues(1, [], { epoch: 9 }));
  assert.deepEqual([player.playing.size, player.counts.stopped, player.state.epoch, player.last], [0, 1, null, null]);
  assert.equal(ctx.log.filter((e) => e[0] === 'stop').length, 1);
  source.h.output('signals', signalsValues(1, 1, 3)); // the new run's clock: nothing of the old run is put back
  assert.equal(player.playing.size, 0);
  // the new run's table starts its own voices, as a first table does
  source.h.output('sounds', soundValues(1, [{ id: 1, flags: LOOP, t0: 2 }], { epoch: 9 }));
  assert.deepEqual([player.playing.size, player.state.epoch, nge.counts.sounds], [1, 9, 2]);
  // a table held while the context stands still is the old run's too: resume() does not start it after the new scene
  const still = new FakeAudioContext();
  still.state = 'suspended';
  const s = make(still);
  s.source.h.output('sounds', soundValues(1, [{ id: 1, flags: LOOP, t0: 99 }], { epoch: 7 }));
  assert.deepEqual([s.player.counts.held, s.player.last?.epoch], [1, 7]);
  s.source.h.output('scene', sceneValues(1, [], { epoch: 9 }));
  still.state = 'running';
  await s.player.resume();
  assert.deepEqual([s.player.playing.size, s.player.last], [0, null]);
  nge.stop(); s.nge.stop();
});

test('audio: connectSounds says when a start is needed, and start() resumes inside the person\'s action', async () => {
  const { NgeClient } = await imp(path.join(staticDir, 'nge-client.js'));
  const { connectSounds, SOUND_TEXT } = audio;
  const { catalogValues, signalsValues } = await imp(path.join(staticDir, 'nge-fake-source.js'));
  const make = () => {
    const asked = [];
    const source = { start(h) { this.h = h; }, stop() {}, fetchCurrent: async () => [], fetchFile: async (f) => { asked.push(f); return new ArrayBuffer(8); } };
    const nge = new NgeClient(source, { now: () => 0 });
    const ctx = new FakeAudioContext();
    ctx.state = 'suspended';
    ctx.decodeAudioData = async () => ({ duration: 1 });
    const heard = [];
    ctx.addEventListener = (type, fn) => { if (type === 'statechange') heard.push(fn); };
    ctx.resume = () => { ctx.resumed++; ctx.state = 'running'; heard.forEach((fn) => fn()); return Promise.resolve(); };
    const player = new SoundPlayer({ audioContext: ctx, clock: nge });
    const joint = connectSounds(nge, player);
    const said = [];
    joint.onNeedsStart((need) => said.push(need));
    nge.start();
    source.h.output('catalog', catalogValues({ sounds: ['a', 'f'], sound_defs: [{ hz: 100 }, { hz: 200, file: 'x/f.bin' }] }));
    source.h.output('signals', signalsValues(1, 1, 100));
    return { source, nge, ctx, heard, player, joint, said, asked };
  };
  // no table: no start is asked for, nothing sounds, no file is fetched
  const quiet = make();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual([quiet.said, quiet.joint.needsStart(), quiet.player.playing.size, quiet.asked, quiet.joint.files.size], [[false], false, 0, [], 0]);
  // a table while suspended: held, a start is needed; start() runs the context and applies the newest table
  const end = make();
  end.source.h.output('sounds', soundValues(1, [{ id: 1, clip: 0, flags: LOOP, t0: 99 }]));
  assert.deepEqual([end.said, end.player.counts.held, end.player.playing.size], [[false, true], 1, 0]);
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(end.asked, ['x/f.bin'], 'the file is fetched once the graph is known to sound');
  await end.joint.start();
  assert.deepEqual([end.ctx.resumed, end.joint.needsStart(), end.said.at(-1), end.player.playing.size], [1, false, false, 1]);
  // stopped again (iOS 'interrupted'): the start is needed again
  end.ctx.state = 'interrupted';
  end.heard.forEach((fn) => fn());
  assert.deepEqual([end.joint.needsStart(), end.said.at(-1)], [true, true]);
  assert.deepEqual(SOUND_TEXT, ['sound.start']);
});

// Whether an end sounds is the public graph's: the table is asked for over REST only when something listens for it,
// and a graph without the output is no error. The files are read in the data folder of the graph the page names.
test('audio: the client asks for the table only for a listener, and the source reads files from the named graph', async () => {
  const { NgeClient, engineSource } = await imp(path.join(staticDir, 'nge-client.js'));
  const asked = [];
  const source = { start(h) { this.h = h; }, stop() {}, fetchCurrent: async (port) => { asked.push(port); if (port === 'sounds') throw new Error('HTTP 404'); return []; } };
  const quiet = new NgeClient(source);
  await quiet.fillGaps();
  assert.deepEqual(asked, ['catalog', 'scene']);
  const errors = [];
  const listening = new NgeClient(source).on('sounds', () => {}).on('error', (e) => errors.push(e));
  asked.length = 0;
  await listening.fillGaps();
  assert.deepEqual([asked, listening.counts.noSounds, listening.counts.errors, errors.length], [['catalog', 'scene', 'sounds'], 1, 0, 0]);
  const read = [];
  const fake = {
    GraphClient: class { addOutputCallback() {} addOpenedCallback() {} addClosedCallback() {} close() {} },
    graphDataClient: (host, graph) => ({ fetchFileRaw: async (file) => { read.push([host, graph, file]); return { blob: { arrayBuffer: async () => new ArrayBuffer(3) } }; } }),
  };
  const same = await engineSource(fake, { host: 'h:8000', graph: 'p' }).fetchFile('x/a.bin');
  await engineSource(fake, { host: 'h:8000', graph: 'p', filesGraph: 'q' }).fetchFile('x/a.bin');
  assert.deepEqual([same.byteLength, read], [3, [['h:8000', 'p', 'x/a.bin'], ['h:8000', 'q', 'x/a.bin']]]);
});

test('audio: the bundle holds nge-audio.js and reads as the module', async () => {
  const kit = await imp(path.join(staticDir, 'nge-view.bundle.js'));
  for (const k of ['readSounds', 'SoundState', 'SoundPlayer', 'beepMaker']) assert.equal(typeof kit[k], 'function', k);
  const plain = soundValues(3, [{ id: 5, clip: 2, flags: LOOP | MUTE, t0: 2.25, gain: 0.75, rate: 0.5, pos: [10, 20, -30] }]);
  const values = kit.NonohaClient.parsePortValuesBytes(new DataView(encodePortValues(plain.map((v) => ({ ...v, array: Array.from(v.array) }))).buffer), 0)[0];
  const ctx = { TextDecoder, TextEncoder, URLSearchParams, console };
  vm.runInNewContext(fs.readFileSync(nonohaClientIife, 'utf8') + '\nthis.NonohaClient = NonohaClient;', ctx);
  const again = ctx.NonohaClient.parsePortValuesBytes(new DataView(encodePortValues(plain.map((v) => ({ ...v, array: Array.from(v.array) }))).buffer), 0)[0];
  assert.deepEqual(kit.readSounds(values), audio.readSounds(again));
  assert.deepEqual(audio.readSounds(again), audio.readSounds(plain));
  assert.equal('beepFrequency' in kit, false); // no pitch is written at this end
  assert.equal(kit.SOUND_FORMAT, 2);
});

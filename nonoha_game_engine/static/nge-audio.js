// nge-audio.js — play the table of sounds (`sounds`, format 2) on this end's clock.
//
// The table is a state with times, not a command (docs/delivery.md): it always holds every
// sound that is on. A voice is (ID, t0): a new t0 sounds again; clip, gain, rate and flags changing do not. A voice
// that leaves the table, or is muted, stops. Times are on the PC clock and are put on the AudioContext's clock with
// the clock the scene already uses (signals v1, nge-client.js ClockSync: `clock` is anything with pcNow(), such as an
// NgeClient).
//
// Sounds are AudioBuffers, one per clip. What a clip sounds like is read from the catalog and written nowhere here:
// "sounds" names each clip number and "sound_defs" says what it sounds like ({ hz } and, for a sound file, { file }
// too; the PC makes both from the resource table, and the PC's own audio chain reads the same list). A page registers
// a maker per clip name (its own buffer, such as a decoded file); the rest get a short beep at the def's hz, which
// also stands in for a file no maker was registered for. A clip number outside the list has no sound
// (counts.unknown). Until a catalog is set, tables are held (counts.noTable) and setCatalog applies the last one.
// AudioContext is passed in (no global here), so the page decides when to make it.
//
// Autoplay: a browser starts an AudioContext only from a user's action. The page calls resume() inside one (a tap, a
// click, a key); where is the page's choice. While the context is not running its clock stands still, so a voice put
// on it then would sound late by as long as it stood: tables are held (counts.held) and resume() applies the last one.
//
// A voice whose t0 is ahead waits, as it does on the PC (Sounds sends it on `started` at the step that reaches t0):
// within aheadS it is put on the context's clock at its time; farther ahead it only waits in the player (waiting)
// and each table that comes looks at it again. The table comes again at least every keyframe_s, so aheadS is longer
// than that; the two clocks drift apart only for aheadS, and no far source piles up on the context.
//
// connectSounds joins a player to a client: the catalog, the tables, and the sound files the catalog names (fetched
// through the source, decoded, registered under the clip's name). Whether an end sounds is decided by the public
// graph it connects to: one that gives no output `sounds` sends no table.

import { readTable, idIndex, idVersion, POS_STEP } from './nge-client.js';

export const SOUND_FORMAT = 2;
export const FLAG_LOOP = 1;
export const FLAG_POSITIONAL = 2;
export const FLAG_MUTE = 4;

/** The default beep: a tone of BEEP_TONE_S in a buffer of BEEP_PERIOD_S (a looping voice beeps once a period). */
export const BEEP_TONE_S = 0.15;
export const BEEP_PERIOD_S = 0.5;

/**
 * Read one sounds message (6 values, format 2, always whole: base 0). Copies out of the reused arrays.
 * A row: id, index, version, key "id:t0", clip, flags (loop, positional, muted), t0 (PC seconds), gain, rate, pos (m).
 */
export function readSounds(values) {
  const { format, epoch, rev, base, n, ids, cols: [cf, t0s, gr, pos] } = readTable(values, 'sounds', SOUND_FORMAT, [2, 1, 2, 3]);
  if (base !== 0) throw new Error(`sounds: base ${base} is not 0`);
  const rows = new Array(n);
  for (let i = 0; i < n; i++) {
    const id = ids[i] >>> 0;
    const flags = cf[2 * i + 1];
    const t0 = t0s[i]; // f64: two t0 a millisecond apart are two keys however long the run
    rows[i] = {
      id,
      index: idIndex(id),
      version: idVersion(id),
      key: `${id}:${t0}`,
      clip: cf[2 * i],
      flags,
      loop: (flags & FLAG_LOOP) !== 0,
      positional: (flags & FLAG_POSITIONAL) !== 0,
      muted: (flags & FLAG_MUTE) !== 0,
      t0,
      gain: gr[2 * i],
      rate: gr[2 * i + 1],
      pos: [pos[3 * i] * POS_STEP, pos[3 * i + 1] * POS_STEP, pos[3 * i + 2] * POS_STEP],
    };
  }
  return { format, epoch, rev, n, rows };
}

/**
 * The voices that sound, from whole tables. apply answers what started (a key not sounding before), stopped (a key
 * gone, muted, or of the old epoch) and updated (the same key, its gain or rate may differ). A table of an older rev
 * in the same epoch (a late REST answer) is not applied (applied: false).
 */
export class SoundState {
  constructor() { this.reset(); }

  reset() { this.epoch = null; this.rev = null; this.voices = new Map(); }

  apply(table) {
    const started = [], stopped = [], updated = [];
    if (this.epoch === table.epoch && this.rev !== null && table.rev < this.rev) {
      return { applied: false, epoch: table.epoch, rev: table.rev, started, stopped, updated };
    }
    if (this.epoch !== null && this.epoch !== table.epoch) { stopped.push(...this.voices.values()); this.voices.clear(); }
    this.epoch = table.epoch;
    this.rev = table.rev;
    const on = new Map();
    for (const row of table.rows) if (!row.muted) on.set(row.key, row);
    for (const [key, row] of this.voices) if (!on.has(key)) { stopped.push(row); this.voices.delete(key); }
    for (const [key, row] of on) { (this.voices.has(key) ? updated : started).push(row); this.voices.set(key, row); }
    return { applied: true, epoch: table.epoch, rev: table.rev, started, stopped, updated };
  }
}

/** The default maker: a short beep at hz (BEEP_TONE_S of sine, soft at both ends, then silence to BEEP_PERIOD_S). */
export function beepMaker({ audioContext, hz }) {
  const rate = audioContext.sampleRate;
  const buffer = audioContext.createBuffer(1, Math.round(rate * BEEP_PERIOD_S), rate);
  const data = buffer.getChannelData(0);
  const tone = Math.round(rate * BEEP_TONE_S);
  const w = 2 * Math.PI * hz / rate;
  for (let i = 0; i < tone; i++) data[i] = 0.3 * Math.min(1, i / (0.005 * rate), (tone - i) / (0.03 * rate)) * Math.sin(w * i);
  return buffer;
}

export class SoundPlayer {
  /**
   * audioContext: the page's AudioContext. clock: { pcNow() } (an NgeClient). lateS: how late a voice may start from
   * its beginning (the table's pacing, 1/max_hz, and the network); later than that is a late join (below).
   * aheadS: how far ahead a voice is put on the context's clock; one farther ahead waits for a later table (longer
   * than the table's keyframe_s, 10 s by default). destination: where voices go (default audioContext.destination).
   */
  constructor({ audioContext, clock, lateS = 0.75, aheadS = 30, destination } = {}) {
    this.audioContext = audioContext;
    this.clock = clock;
    this.lateS = lateS;
    this.aheadS = aheadS;
    this.destination = destination ?? audioContext.destination;
    this.state = new SoundState();
    this.makers = new Map();
    this.fallback = beepMaker;
    this.catalog = null;
    this.buffers = new Map(); // clip -> AudioBuffer
    this.playing = new Map(); // key -> { source, gain, row }
    this.waiting = new Map(); // key -> row: on (in the table), its t0 more than aheadS ahead, not on the context yet
    this.counts = { started: 0, skipped: 0, stopped: 0, noClock: 0, held: 0, noTable: 0, unknown: 0 };
    this.last = null; // the newest table, applied again by resume()
  }

  /**
   * Register the maker for a clip name: ({ audioContext, clip, name, def, hz, catalog }) -> AudioBuffer (made once per
   * clip); null takes it away. A looping voice of that clip that sounds already (with what stood in) goes on with
   * the new sound from where it is now; a voice that does not loop ends by itself with the sound it began with.
   */
  registerSound(name, maker) {
    if (maker) this.makers.set(name, maker); else this.makers.delete(name);
    this.buffers.clear();
    for (const { row } of [...this.playing.values()]) {
      if (row.loop && this.clipName(row.clip) === name) { this._stop(row.key); this._start(row); }
    }
    return this;
  }

  /** The catalog names the clips and says what each sounds like; the table held for want of it is applied now. */
  setCatalog(catalog) {
    this.catalog = catalog;
    this.buffers.clear();
    if (catalog && this.last) this.apply(this.last);
  }

  clipName(clip) { return this.catalog?.sounds?.[clip] ?? null; }

  /** What clip sounds like: the catalog's sound_defs[clip] ({ hz, file? }), null for a number outside the list. */
  soundDef(clip) { return this.catalog?.sound_defs?.[clip] ?? null; }

  /** The clip's buffer: the maker registered for its name, else the beep at its def's hz; null when it has no def. */
  bufferFor(clip) {
    let buffer = this.buffers.get(clip);
    if (!buffer) {
      const name = this.clipName(clip);
      const def = this.soundDef(clip);
      const maker = (name !== null && this.makers.get(name)) || (def ? this.fallback : null);
      if (!maker) return null;
      buffer = maker({ audioContext: this.audioContext, clip, name, def, hz: def?.hz, catalog: this.catalog });
      this.buffers.set(clip, buffer);
    }
    return buffer;
  }

  /** Call inside a user's action (autoplay rules). Once the context runs, the newest table is applied. */
  resume() {
    return Promise.resolve(this.audioContext.resume()).then(() => { if (this.last && !this.held()) this.apply(this.last); });
  }

  /**
   * The context's clock stands still ('suspended', 'interrupted', 'closed'); a context with no state counts as running.
   * A context that renders (an OfflineAudioContext: it has startRendering) is never held: its time is the render's, and
   * it is 'suspended' until the render starts, which is when its voices must already be on it.
   */
  held() {
    const ctx = this.audioContext;
    if (typeof ctx.startRendering === 'function') return false;
    return ctx.state !== undefined && ctx.state !== 'running';
  }

  /** A PC time on the AudioContext's clock (null until the clock knows the PC time). */
  audioTime(pcTime) {
    const now = this.clock.pcNow();
    return now === null || now === undefined ? null : this.audioContext.currentTime + (pcTime - now);
  }

  /**
   * Apply one table (the port's values, or what readSounds gave). Before the clock knows the PC time nothing is
   * applied (counts.noClock): the next table starts what is on then. While the context does not run, nothing is
   * applied either (counts.held): resume() applies the newest table. Without a catalog nothing is known of any clip:
   * the table is held too (counts.noTable) and setCatalog applies it.
   */
  apply(table) {
    const t = Array.isArray(table) ? readSounds(table) : table;
    this.last = t;
    if (this.clock.pcNow() === null || this.clock.pcNow() === undefined) { this.counts.noClock++; return null; }
    if (this.held()) { this.counts.held++; return null; }
    if (!this.catalog) { this.counts.noTable++; return null; }
    const d = this.state.apply(t);
    for (const row of d.stopped) this._stop(row.key);
    for (const row of d.updated) {
      const p = this.playing.get(row.key);
      if (p) { p.gain.gain.value = row.gain; p.source.playbackRate.value = row.rate; p.row = row; }
      else if (this.waiting.has(row.key)) this._start(row); // still ahead? looked at again with every table
    }
    for (const row of d.started) this._start(row);
    return d;
  }

  /** Stop every voice and forget the table (a page leaving, the source closed for good, another run of the world). */
  stopAll() {
    for (const key of [...this.playing.keys()]) this._stop(key);
    this.waiting.clear();
    this.state.reset();
    this.last = null;
  }

  /**
   * Start a voice. More than aheadS ahead: it waits (waiting), nothing is put on the context. Not yet due: at its
   * time. Due within lateS: now, from its beginning. Later (a late join): a looping
   * voice from where it is now ((now − t0) × rate, around its length); a voice that does not loop from where it is, or
   * not at all when that is past its length (counts.skipped). A clip with no sound (a number outside the catalog's
   * list) makes nothing (counts.unknown).
   */
  _start(row) {
    const ctx = this.audioContext;
    const age = this.clock.pcNow() - row.t0;
    if (-age > this.aheadS) { this.waiting.set(row.key, row); return; }
    this.waiting.delete(row.key);
    const buffer = this.bufferFor(row.clip);
    if (!buffer) { this.counts.unknown++; return; }
    const into = age * row.rate;
    let when = ctx.currentTime;
    let offset = 0;
    if (age < 0) when = ctx.currentTime - age;
    else if (row.loop) offset = buffer.duration > 0 ? into % buffer.duration : 0;
    else if (age > this.lateS) {
      if (into >= buffer.duration) { this.counts.skipped++; return; }
      offset = into;
    }
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.loop = row.loop;
    source.playbackRate.value = row.rate;
    const gain = ctx.createGain();
    gain.gain.value = row.gain;
    source.connect(gain);
    gain.connect(this.destination);
    source.onended = () => {
      if (this.playing.get(row.key)?.source === source) { this.playing.delete(row.key); gain.disconnect(); }
    };
    source.start(when, offset);
    this.playing.set(row.key, { source, gain, row });
    this.counts.started++;
  }

  _stop(key) {
    this.waiting.delete(key);
    const p = this.playing.get(key);
    if (!p) return;
    this.playing.delete(key);
    try { p.source.stop(); } catch { /* not started or already stopped */ }
    p.gain.disconnect();
    this.counts.stopped++;
  }
}

/** decodeAudioData as a promise (its callbacks too, for a browser whose decodeAudioData returns nothing). */
const decoderOf = (audioContext) => (bytes) => new Promise((resolve, reject) => {
  const p = audioContext.decodeAudioData(bytes, resolve, reject);
  if (p && typeof p.then === 'function') p.then(resolve, reject);
});

/**
 * What a file's bytes are, to tell whether a file asked for again is another one: its length and FNV-1a (32 bits).
 * Read before decoding (decodeAudioData takes the bytes away).
 */
export function fileMark(bytes) {
  const a = new Uint8Array(bytes);
  let h = 0x811c9dc5;
  for (let i = 0; i < a.length; i++) h = Math.imul(h ^ a[i], 0x01000193);
  return `${a.length}:${(h >>> 0).toString(16)}`;
}

/**
 * Join a player to a client (an NgeClient: on('catalog' | 'sounds' | 'signals'), pcNow(), source): the catalog goes to
 * player.setCatalog, each table of sounds to player.apply (a table that came before the clock knew the PC time is
 * applied when it does), and each clip whose def names a file gets that file's sound: fetchFile(def.file) (by default
 * the source's: the data folder of the public graph the page connected to, or of the graph the page named) ->
 * decode -> player.registerSound(the clip's name), once a table has come (a graph with no output sounds fetches no
 * file). Until then, and when the file cannot be had, the tone at the def's
 * hz stands in. A name the page registered a maker for itself is left alone. A catalog that names another file for a
 * clip, or none, takes the old sound away. Without a fetchFile (a source that has no files) every file's tone stands in.
 * A catalog that comes again (the world made again: a new epoch, the resource table read again, or the connection
 * made again) may name a file whose bytes changed under the same path: each file held is looked at again. With a
 * fileStamp (by default the source's: the file's size and time, read without its bytes) the file is read again only
 * when its stamp differs from the one taken before it was read; without one it is read again each time. Bytes read
 * again are compared by their mark (fileMark), and only bytes that differ are decoded and registered again (a looping
 * voice of the clip goes on with them from where it is; registerSound). Meanwhile, and when the file cannot be had
 * again, the sound held stays.
 * A scene of another epoch than the table's (the PC started again, or its world was made again) stops every voice and
 * drops the table held (player.stopAll): they are the old run's, and a new run whose world has no Sound sends no table
 * that would stop them. The new run's table, when it comes, starts its voices as the first table does.
 * Answers { files, needsStart, onNeedsStart, start }. files: clip name -> { file, state: 'loading' | 'ready' |
 * 'failed', seconds?, error?, stamp?, mark?, asks, reads }; asks counts the looks at the file, reads the times its
 * bytes were read (both 1 when fetched once). The
 * start (autoplay: a browser lets a context run only from a person's action):
 * needsStart() is true once a table of sounds has come (the graph gives the output `sounds`) while the context does
 * not run (not yet, or stopped again: iOS 'interrupted'); onNeedsStart(fn) calls fn(needsStart()) now and whenever it
 * may have changed; start() is player.resume(), to be called inside the person's action (a tap, a click, a key). A page
 * connected to a graph with no output `sounds` never needs a start and sounds nothing. Where the page puts its button
 * and what it says is the page's (the key in SOUND_TEXT).
 */
export function connectSounds(nge, player, { fetchFile = nge.source?.fetchFile, fileStamp = nge.source?.fileStamp, decode = decoderOf(player.audioContext) } = {}) {
  const files = new Map();
  let early = false;
  let heard = false; // a table of sounds has come: the graph gives the output sounds
  let catalogs = 0;
  const put = (table) => {
    const now = nge.pcNow();
    early = player.apply(table) === null && (now === null || now === undefined);
  };
  // look at the entry's file: its stamp first (taken before the bytes, so a change in between is seen next time), its
  // bytes when the stamp differs; a newer ask (or the entry gone) makes the answer of this one go unused
  const ask = (name, entry) => {
    const token = entry.token = {};
    entry.asks = (entry.asks ?? 0) + 1;
    const mine = () => files.get(name) === entry && entry.token === token;
    let stamp = null;
    Promise.resolve().then(() => (fileStamp ? Promise.resolve(fileStamp(entry.file)).catch(() => null) : null)).then((s) => {
      stamp = s;
      if (!mine() || (entry.state === 'ready' && stamp !== null && stamp === entry.stamp)) return null; // not changed: not read
      entry.reads = (entry.reads ?? 0) + 1;
      return fetchFile(entry.file);
    }).then((bytes) => {
      if (!bytes || !mine()) return;
      entry.stamp = stamp;
      const mark = fileMark(bytes);
      if (entry.state === 'ready' && mark === entry.mark) return; // the same bytes: the sound held stays
      return decode(bytes).then((buffer) => {
        if (!mine()) return;
        entry.state = 'ready';
        entry.mark = mark;
        entry.seconds = buffer.duration;
        delete entry.error;
        entry.maker = () => buffer;
        player.registerSound(name, entry.maker);
      });
    }).catch((error) => {
      if (!mine()) return;
      entry.error = String(error?.message ?? error);
      if (entry.state !== 'ready') entry.state = 'failed'; // a file asked for again that cannot be had: the sound held stays
    });
  };
  const load = (catalog, again = false) => {
    const wanted = new Map();
    (catalog?.sound_defs ?? []).forEach((def, clip) => {
      const name = catalog.sounds?.[clip];
      if (typeof name === 'string' && typeof def?.file === 'string' && def.file) wanted.set(name, def.file);
    });
    for (const [name, entry] of files) {
      if (entry.state !== 'failed' && wanted.get(name) === entry.file) continue;
      files.delete(name); // another file, no file any more, or one more try
      if (entry.maker && player.makers.get(name) === entry.maker) player.registerSound(name, null);
    }
    if (!fetchFile || !heard) return; // the files are fetched once the graph is known to sound (a table came)
    for (const [name, file] of wanted) {
      const held = files.get(name);
      // the same path: its bytes may have changed (unless the page registered a sound of its own under the name since)
      if (held) { if (again && (!held.maker || player.makers.get(name) === held.maker)) ask(name, held); continue; }
      if (player.makers.has(name)) continue;
      const entry = { file, state: 'loading' };
      files.set(name, entry);
      ask(name, entry);
    }
  };
  const watchers = [];
  const needsStart = () => heard && player.held();
  const tell = () => { const need = needsStart(); for (const fn of watchers) fn(need); };
  const catalog = (c) => { player.setCatalog(c); load(c, catalogs++ > 0); };
  nge.on('catalog', catalog);
  nge.on('sounds', (table) => { put(table); if (!heard) { heard = true; load(player.catalog); tell(); } });
  nge.on('signals', () => { if (early && player.last) put(player.last); });
  // the scene of another run (the PC started again, or its world was made again): the voices and the table held are
  // the old run's, and the new run may send no table (a world with no Sound sends none), so they stop now
  nge.on('scene', () => {
    const run = nge.state?.epoch, mine = player.last?.epoch ?? player.state.epoch;
    if (run !== null && run !== undefined && mine !== null && mine !== undefined && mine !== run) { player.stopAll(); early = false; }
  });
  player.audioContext.addEventListener?.('statechange', tell);
  if (nge.state?.catalog) catalog(nge.state.catalog); // joined after the catalog came
  const start = () => player.resume().finally(tell);
  return { files, needsStart, onNeedsStart(fn) { watchers.push(fn); fn(needsStart()); }, start };
}

/** The keys of the words a page shows for the sound (its own table gives the sentences). */
export const SOUND_TEXT = Object.freeze(['sound.start']);

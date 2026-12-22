// nge-host.js — for a renderer that draws every tick of a world (an end on the same machine as the engine, connected
// with the delivery 'all'), beside nge-client.js (which keeps the copy) and nge-three.js (which draws it).
//
// Two parts, no DOM and no socket here:
// - TickAssembler: the delivery sends a tick as separate values (catalog, scene, then signals, in that order within a
//   tick). Scene diffs are held back until the signals of the same tick have come, and only then given to what draws,
//   so that a picture never shows the scene of tick N+1 under the number of tick N. `current` is the tick that is
//   whole now: { epoch, tick, time, rev, at } (`at`: seconds here when it became whole).
// - Presenter: called once per display frame with the tick just drawn; it counts the frames that showed the same
//   tick again and the ticks passed over, keeps a record of every frame, and says each newly shown tick through
//   `send(values)` in the form the node `Presented` reads: u32[3] (epoch, tick, passed over), f64 (seconds here).
//
// The values are { dataType, shape, array } as the nonoha client's dispatchInput takes them (the first axis of
// `shape` is the batch).

export const PORT_BOOL = 0;
export const PORT_U32 = 6;
export const PORT_F64 = 10;

/** One `presented` (the input of the node Presented): the tick shown, how many were passed over, the time here. */
export function presentedValues(epoch, tick, passedOver, seconds) {
  return [
    { dataType: PORT_U32, shape: [1, 3], array: Uint32Array.of(epoch >>> 0, tick >>> 0, passedOver >>> 0) },
    { dataType: PORT_F64, shape: [1], array: Float64Array.of(seconds) },
  ];
}

/** One `true` (a World's `tick`: advance one step). */
export function tickValues() {
  return [{ dataType: PORT_BOOL, shape: [1], array: Uint8Array.of(1) }];
}

export class TickAssembler {
  /**
   * client: an NgeClient (its 'scene', 'signals' and 'catalog' are listened to). apply(diff, tick): give one scene
   * diff to what draws. now(): seconds here. keep: how many arrivals are kept in `arrivals` ([tick, time, at]).
   */
  constructor(client, { apply, now = () => performance.now() / 1000, keep = 20000 } = {}) {
    this.client = client;
    this.apply = apply;
    this.now = now;
    this.keep = keep;
    this.pending = [];
    this.current = null;
    this.arrivals = [];
    this.counts = { ticks: 0, scenes: 0, held: 0, noScene: 0 };
    client.on('scene', (diff) => { this.pending.push(diff); this.counts.held++; });
    client.on('signals', (s) => this._whole(s));
  }

  _whole(s) {
    // the scenes up to the signals' rev belong to this tick or to ticks before it; one that is newer (the whole
    // scene asked for over REST may be) waits for its own signals
    const rest = [];
    let applied = 0;
    for (const diff of this.pending) {
      if (diff.rev <= s.rev) { this.apply?.(diff, s); applied++; } else rest.push(diff);
    }
    this.pending = rest;
    this.counts.scenes += applied;
    if (!applied) this.counts.noScene++;
    this.counts.ticks++;
    const at = this.now();
    this.current = { epoch: this.client.state.epoch, tick: s.tick, time: s.time, rev: s.rev, at };
    this.arrivals.push([s.tick, s.time, at]);
    if (this.arrivals.length > this.keep) this.arrivals.shift();
  }
}

export class Presenter {
  /** send(values): say a newly shown tick (may be absent). now(): seconds here. keep: frames kept in `frames`. */
  constructor({ send = null, now = () => performance.now() / 1000, keep = 20000 } = {}) {
    this.send = send;
    this.now = now;
    this.keep = keep;
    this.last = null;
    this.frames = []; // [seconds here, tick (-1: nothing yet), what the page measured in the picture]
    this.counts = { frames: 0, empty: 0, shown: 0, repeated: 0, passedOver: 0, sent: 0 };
  }

  /**
   * One display frame has been drawn from `current` (a TickAssembler's, or null). `measure`: a number read from the
   * picture itself (where a thing was drawn), kept beside the tick. Answers { repeated, passedOver }.
   */
  frame(current, measure = null, at = this.now()) {
    const c = this.counts;
    c.frames++;
    this.frames.push([at, current ? current.tick : -1, measure]);
    if (this.frames.length > this.keep) this.frames.shift();
    if (!current || current.epoch === null) { c.empty++; return { repeated: false, passedOver: 0 }; }
    const last = this.last;
    if (last && last.epoch === current.epoch && last.tick === current.tick) { c.repeated++; return { repeated: true, passedOver: 0 }; }
    const passedOver = last && last.epoch === current.epoch ? Math.max(0, current.tick - last.tick - 1) : 0;
    c.shown++;
    c.passedOver += passedOver;
    this.last = { epoch: current.epoch, tick: current.tick };
    if (this.send && this.send(presentedValues(current.epoch, current.tick, passedOver, at)) !== false) c.sent++;
    return { repeated: false, passedOver };
  }
}

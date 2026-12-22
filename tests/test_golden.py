"""The golden record of a world: the bytes that go out on each port, tick by tick, for one fixed story.

The record (tests/golden/world-v1.json) was taken from the World node at a time when
it ran the systems and sent by itself. Now the story is told to the chain (chain.py: World -> the systems -> Delivery)
and the Delivery must send the same bytes. The record is written again only with GOLDEN_WRITE=1; say why in the commit.
"""

import json
import os
import pathlib
import tempfile

import numpy as np

from chain import edit, make_chain, names, put_prefabs, put_resources, resource_table

GOLDEN = pathlib.Path(__file__).parent / "golden" / "world-v1.json"
PORTS = ("scene", "scene_full", "signals", "catalog", "stats")
EPOCHS = [0x10000001 + i for i in range(16)]  # each new world takes the next one
CATALOG = {
    "kinds": ["none", "a", "b", "c"],
    "prefabs": [
        {"kind": "a", "duration": 3.0, "rot": [0, 0.7071068, 0, 0.7071068], "scale": [0.5, 0.5, 0.5],
         "children": [{"kind": "c", "pos": [0, 1.0, 0], "params": [9, 8, 7, 6]}]},
        {"kind": "b"},
    ],
    "extra": "x",
}
TICK = [np.array([True])]


def encode(port: str, values) -> list[dict]:
    """dtype, shape and the bytes of each value; a string value as the UTF-8 of each element; stats as [3:8] only."""
    out = []
    for v in values:
        a = np.asarray(v)
        if port == "stats":
            a = a[..., 3:8]
        if a.dtype.kind in "OUT":
            out.append({"dtype": "str", "shape": list(a.shape), "utf8": [str(s).encode("utf-8").hex() for s in a.ravel()]})
        else:
            out.append({"dtype": a.dtype.str, "shape": list(a.shape), "hex": a.tobytes().hex()})
    return out


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def fixed_urandom(monkeypatch):
    left = list(EPOCHS)
    real = os.urandom
    # only the 4 bytes of a world's epoch are fixed; other callers (random, uuid) keep the real ones
    monkeypatch.setattr(os, "urandom", lambda n: left.pop(0).to_bytes(4, "big") if n == 4 else real(n))


def story(monkeypatch, sender=None) -> dict:
    """The story, told to the World of a chain (made after the epochs are fixed). What is recorded is what the chain's
    Delivery sends, or what ``sender(chain)`` gives: another node that sends (test_delivery.py). The world is taken out
    of the table at the end."""
    fixed_urandom(monkeypatch)
    chain = make_chain()
    try:
        with tempfile.TemporaryDirectory() as folder:
            put_resources(folder, resource_table(CATALOG))  # the kinds and "extra" (read again on reload)
            put_prefabs(chain, folder, CATALOG)  # the prefabs as files p0, p1 of the data folder; spawned by name
            return _tell(chain, sender(chain) if sender else chain.delivery, folder)
    finally:
        chain.close()


def _tell(chain, sender, folder) -> dict:
    node = chain.world
    clock = node._clock = Clock()
    node._perf = sender._perf = lambda: 0.0  # the record holds no tick ms
    events, epochs, step = [], [], [0]
    for name in PORTS:
        sender.outputs[name].subscribe(1, lambda values, name=name: events.append(
            {"step": step[0], "port": name, "values": encode(name, values)}))

    def tick(dt=1 / 30, n=1):
        for _ in range(n):
            if node._t_start is not None:
                clock.t += dt
            step[0] += 1
            node.inputs["tick"].dispatch(TICK)
        if not epochs or epochs[-1] != node.epoch:
            epochs.append(node.epoch)

    def spawn(prefab, n, x=0.0):
        pos = np.array([[x + 0.25 * i, 0.125 * i, -0.5] for i in range(n)], dtype=np.float32)
        params = np.array([[i, 1, 2, 3] for i in range(n)], dtype=np.float32)
        node.inputs["spawn"].dispatch([names([prefab] * n), pos, params])

    def last_ids():
        return [e for e in events if e["port"] == "scene"][-1]["values"][2]

    tick()  # 1: the first keyframe (empty) and the catalog
    spawn(0, 1, x=1.5)  # prefab 0: an end after 3 s, one child
    spawn(1, 2, x=-1.0)  # prefab 1: no end
    tick(dt=0.6)
    ids = np.frombuffer(bytes.fromhex(last_ids()["hex"]), dtype=np.uint32)
    edit(node,
         {"op": "set", "ids": ids[-1:], "type": "Params", "values": {"values": [5, 6, 7, 8]}},
         {"op": "destroy", "ids": ids[-2:-1]},
         {"op": "destroy", "ids": [0x00300007]})  # an old ID: nothing happens
    tick(dt=0.6)
    tick(dt=0.1, n=40)  # 4 s: prefab 0 and its child end
    g = np.zeros((2, 16), dtype=np.float32)
    g[1, :5] = [0.5, -1.25, 3.0, 7.0, 99.0]  # the last row is kept; globals_n = 4 go out
    node.inputs["globals"].dispatch([g])
    tick(n=10)
    spawn(1, 70, x=-8.0)  # 70 public rows: the scene carries 64
    tick(dt=0.6)
    tick(n=630)  # 21 s with nothing changed: keyframes at 10 s
    put_resources(folder, resource_table({**CATALOG, "extra": "y"}))
    edit(node, {"op": "reload"})  # the catalog goes out again
    tick()
    node.set_properties({"capacity": 128})  # a new world: the next epoch, a keyframe from rev 1
    tick()
    spawn(0, 2, x=0.5)
    tick(dt=0.6)
    tick(n=40)
    return {"epochs": epochs, "events": events}


def same_as_record(got: dict):
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert got["epochs"] == want["epochs"]
    assert len(got["events"]) == len(want["events"])
    for g, w in zip(got["events"], want["events"]):
        assert g == w, f"first difference at step {w['step']}, port {w['port']}"


def test_the_chain_sends_the_recorded_bytes(monkeypatch):
    got = story(monkeypatch)
    assert got["epochs"] == EPOCHS[:2]  # the fixed epochs: the first world and the one made again
    if os.environ.get("GOLDEN_WRITE") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(got, indent=1) + "\n", encoding="utf-8")
    same_as_record(got)

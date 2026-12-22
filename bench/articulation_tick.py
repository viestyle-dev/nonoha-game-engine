"""The time of one tick of the node Articulation on one entity: the median microseconds of 600 ticks, for 5 runs.

    uv run python -I bench/articulation_tick.py [model.vrm|model.glb] [--springs PART ...]

Without a model it builds a tree of 140 joints (hips, a spine of 6, a head, 2 arms of 12, 2 legs of 6, 8 chains of 12 that
swing): about the joints of a VRM character. Compare two versions by running each in turn, several times, and taking
the medians.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

from nonoha_game_engine import requests, systems, worlds
from nonoha_game_engine.articulation import ArticulationSystem
from nonoha_game_engine.ecs import World
from nonoha_game_engine.schema import SCHEMA
from nonoha_game_engine.step import PHASE_UPDATE, make_step

HZ = 60.0


def tree_glb() -> bytes:
    """A glb of 140 joints in one skin; the 8 chains under the head are VRM spring joints."""
    nodes: list[dict] = []

    def add(name: str, offset, parent: int | None) -> int:
        nodes.append({"name": name, "translation": list(offset)})
        if parent is not None:
            nodes[parent].setdefault("children", []).append(len(nodes) - 1)
        return len(nodes) - 1

    def chain(name: str, parent: int, count: int, step) -> list[int]:
        out = []
        for i in range(count):
            parent = add(f"{name}{i}", step, parent)
            out.append(parent)
        return out

    spine = chain("Spine", add("Hips", (0, 1, 0), None), 6, (0, 0.08, 0))
    head = add("Head", (0, 0.1, 0), spine[-1])
    for side in (-1, 1):
        chain(f"Arm{side}", spine[-1], 12, (0.05 * side, 0, 0))
        chain(f"Leg{side}", 0, 6, (0.05 * side, -0.15, 0))
    springs = [joint for k in range(8) for joint in chain(f"Hair{k}", head, 12, (0.01 * (k - 4), -0.03, -0.01))]
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": list(range(len(nodes)))}],
           "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": {"hips": {"node": 0}, "head": {"node": head}}}},
                          "VRMC_springBone": {"springs": [{"joints": [{"node": n} for n in springs]}]}}}
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(body)) + struct.pack("<II", len(body), 0x4E4F534A) + body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("--springs", nargs="*", default=[])
    args = parser.parse_args()
    folder = Path(tempfile.mkdtemp())
    (folder / "models").mkdir()
    if args.model:
        shutil.copy(args.model, folder / "models" / "m.vrm")
    else:
        (folder / "models" / "m.vrm").write_bytes(tree_glb())
    (folder / "resources.json").write_text(json.dumps(
        {"format": 1, "kinds": ["none"], "models": [{"name": "m", "file": "models/m.vrm", "springs": args.springs}]}))
    ctx = systems.Context(data_dir=folder)
    requests.load_resources(ctx)
    entry = worlds.WorldEntry(World(16, SCHEMA), ctx, 7)
    world_id = worlds.put(entry)
    ctx.world_id = world_id
    node = ArticulationSystem("articulation")

    def tick() -> None:
        ctx.tick += 1
        ctx.dt = 1.0 / HZ
        ctx.now += 1.0 / HZ
        node.inputs["step"].dispatch(make_step(world_id, entry.epoch, ctx.tick, PHASE_UPDATE, ctx.now, 1.0 / HZ))

    tick()  # registers the types
    entity = entry.world.create()
    entry.world.add(entity, "Articulated", model=0)
    for _ in range(60):
        tick()
    runs = []
    for _ in range(5):
        times = []
        for _ in range(600):
            start = time.perf_counter()
            tick()
            times.append(time.perf_counter() - start)
        runs.append(statistics.median(times) * 1e6)
    joints = int(entry.world.col("JointPose", "count")[entry.world.indices(entity)][0])
    json.dump({"joints": joints, "median_us": round(statistics.median(runs), 1), "runs": [round(r, 1) for r in runs]},
              sys.stdout)
    print()
    shutil.rmtree(folder)


if __name__ == "__main__":
    main()

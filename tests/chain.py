"""The chain of a world, for the tests: World -> the four standard systems -> Delivery -> Inspect, in one graph.

    update  -> SpawnerSystem -> TimedSystem -> LifetimeSystem
    late    -> HierarchySystem
    publish -> Delivery -> Inspect

The graph is not hidden, so its ``Inspect`` sends nothing and warns once (a test that looks at it marks the graph,
``tests/test_inspect.py``).

The shape (the nodes, their names and the edges between them) is read from the template
``nonoha_game_engine/templates/world.vng/graph.json``: the nodes whose types this plugin registers, and the edges
between those nodes. The template's other nodes (what loads and clocks the graph) and its outputs are left out.

``make_chain`` activates the World as the engine does (``_do_activate``: the world is in the table of worlds);
``close`` takes it out again. ``edit(world, *ops)`` sends one bundle of the World's ``edit``.

Prefabs: ``prefab_doc`` writes a prefab given in a short form as a prefab file; ``put_prefabs(chain, folder, catalog)``
writes the catalog's prefabs as ``prefabs/p<i>.prefab.json`` of a data folder the World is given (``Folder``), and
``prefab_context(catalog)`` gives a ``Context`` whose prefab table holds them (for the systems called alone).
"""

import json
import pathlib
from typing import NamedTuple

import numpy as np

from nonoha_core.node import BaseNodeGraph
from nonoha_core.node_registry import NodeRegistry

import nonoha_game_engine
from nonoha_game_engine.delivery import DeliveryNode
from nonoha_game_engine.world_node import WorldNode

from nonoha_game_engine import datafiles, requests
from nonoha_game_engine.systems import Context

TEMPLATES = pathlib.Path(nonoha_game_engine.__file__).resolve().parent / "templates"


def _registry() -> NodeRegistry:
    registry = NodeRegistry()
    nonoha_game_engine.register_nodes(registry)
    return registry


def template(name: str) -> dict:
    return json.loads((TEMPLATES / f"{name}.vng" / "graph.json").read_text(encoding="utf-8"))


# this plugin's node types and how each is made, read once: registering makes a node of each type (to read its
# ports), and a World made then would draw an epoch from tests that fix the epochs they get
FACTORIES = {name: d.factory for name, d in _registry().node_definitions.items()}


def chain_of(graph: dict) -> tuple[dict[str, str], list[tuple[str, str, str, str]]]:
    """The nodes of this plugin's types in ``graph`` (name: type), and the edges between them, in the graph's order."""
    ours = set(FACTORIES)
    nodes = {name: node["type"] for name, node in graph["nodes"].items() if node["type"] in ours}
    edges = []
    for edge in graph["edges"]:
        (src, out), (dst, inp) = edge["source"].split(".", 1), edge["target"].split(".", 1)
        if src in nodes and dst in nodes:
            edges.append((src, out, dst, inp))
    return nodes, edges


NODES, EDGES = chain_of(template("world"))


class Chain(NamedTuple):
    world: WorldNode
    delivery: DeliveryNode
    systems: tuple
    graph: BaseNodeGraph

    def close(self):
        self.world._do_finalize()


def make_chain() -> Chain:
    graph = BaseNodeGraph("g", {})
    made = {name: FACTORIES[type_name](name) for name, type_name in NODES.items()}
    for node in made.values():
        graph.add_node(node)
    for edge in EDGES:
        graph.connect_nodes(*edge)
    world = next(n for n in made.values() if isinstance(n, WorldNode))
    delivery = next(n for n in made.values() if isinstance(n, DeliveryNode))
    systems = tuple(n for n in made.values() if n is not world and n is not delivery)
    world._do_activate()
    return Chain(world, delivery, systems, graph)


def _plain(v):
    if isinstance(v, (np.ndarray, np.generic)):
        return v.tolist()
    raise TypeError(f"not JSON: {v!r}")


def edit(world: WorldNode, *ops: dict, seq=None):
    """Send one bundle ``{"seq", "ops"}`` on the World's ``edit``; it is applied at the head of the next tick. IDs and
    values may be numpy arrays or numbers (they go as JSON numbers)."""
    text = json.dumps({"seq": seq, "ops": list(ops)}, default=_plain)
    world.inputs["edit"].dispatch([np.array([text], dtype=np.dtypes.StringDType())])


class Folder:
    """A persist that holds only the data folder; the rest does nothing."""

    def __init__(self, path):
        self.data_dir_path = pathlib.Path(path)

    def __getattr__(self, name):
        return lambda *a, **k: None


def prefab_doc(part: dict) -> dict:
    """A prefab given in a short form (``kind``, ``pos``, ``rot``, ``scale``, ``flags``, ``duration``, one level of
    ``children`` with ``params``) as a prefab doc: each entity with the types the first spawner gave it, in its
    order (LocalTransform, Renderable, Params, Start{the prefab's duration, 0: no end}; LocalToWorld comes by
    ``requires``). ``kind`` is written as it is given, a name or a number (the World reads a name by the resource
    table's ``kinds``: ``requests._values``)."""
    duration = float(part.get("duration", 0.0))

    def entity(p: dict) -> dict:
        kind = p.get("kind", 0)
        return {
            "LocalTransform": {"pos": p.get("pos", [0, 0, 0]), "rot": p.get("rot", [0, 0, 0, 1]),
                               "scale": p.get("scale", [1, 1, 1])},
            "Renderable": {"kind": kind, "flags": int(p.get("flags", 0))},
            "Params": {"values": p.get("params", [0, 0, 0, 0])},  # the root's: the request's, written over
            "Start": {"duration": duration},
        }
    entities = [{"id": 1, "components": entity(part)}]
    entities += [{"id": 2 + i, "parent": 1, "components": entity(c)} for i, c in enumerate(part.get("children", []))]
    return {"format": 1, "entities": entities}


def prefab_name(i: int) -> str:
    return f"p{i}"


def put_prefabs(chain, folder, catalog: dict) -> list[str]:
    """Write the prefabs of ``catalog`` in the data folder ``folder`` and give it to the chain's World; their names."""
    names = []
    for i, part in enumerate(catalog.get("prefabs", [])):
        names.append(prefab_name(i))
        target = pathlib.Path(folder) / requests.PREFAB_FOLDER / f"{names[-1]}.prefab.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        datafiles.write_json(target, prefab_doc(part))
    chain.graph.set_persist(Folder(folder))
    chain.world.activate()  # the World reads the data folder again
    return names


def resource_table(catalog: dict) -> dict:
    """The resource table of an old-form catalog: its keys but ``prefabs`` (the prefabs are files of the data folder)."""
    return {"format": 1, **{k: v for k, v in catalog.items() if k != "prefabs"}}


def put_resources(folder, table: dict, path: str = "resources.json") -> None:
    """Write the resource table ``table`` in the data folder ``folder`` (read at activate, or on the op reload)."""
    datafiles.write_json(pathlib.Path(folder) / path, table)


def fill_table(ctx: Context, catalog: dict) -> Context:
    """Put the catalog's prefabs in the prefab table of ``ctx`` as p0, p1, …: numbers 0, 1, … (no data folder read),
    and the catalog's ``kinds`` (if any) in ``ctx.resources``, which the names of the prefabs' ``kind`` are read by."""
    if "kinds" in catalog:
        ctx.resources = {**ctx.resources, "kinds": list(catalog["kinds"])}
    table = requests.prefab_table(ctx)
    for i, part in enumerate(catalog.get("prefabs", [])):
        table.put(prefab_name(i), prefab_doc(part))
    return ctx


def prefab_context(catalog: dict, **more) -> Context:
    """A Context (the catalog's resource table) whose prefab table holds the catalog's prefabs (``fill_table``)."""
    return fill_table(Context(resources=resource_table(catalog), **more), catalog)


def names(prefabs) -> np.ndarray:
    """A batch of prefab names for the World's ``spawn`` (str): from names or from numbers (p<i>)."""
    return np.array([p if isinstance(p, str) else prefab_name(int(p)) for p in prefabs], dtype=np.dtypes.StringDType())

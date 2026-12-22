"""SpawnList: ask for a fixed list of things, once each time ``trigger`` turns true."""

from __future__ import annotations

import json

import numpy as np

from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import BaseNode, NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort, StaticTypeOutputPort

from .world_node import SPAWN_TYPES  # prefab name, position, params: what World.spawn takes


def read_items(text: str) -> list[np.ndarray]:
    """``[{"prefab": "name", "pos": [x, y, z], "params": [a, b, c, d]}, ...]`` -> the three arrays of one spawn batch."""
    items = json.loads(text)
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError("items_json must be a JSON list of objects")
    if not all(isinstance(i.get("prefab"), str) and i["prefab"] for i in items):
        raise ValueError("each item of items_json names its prefab (\"prefab\": a name)")
    prefab = np.array([i["prefab"] for i in items], dtype=np.dtypes.StringDType())
    pos = np.array([i.get("pos", [0, 0, 0]) for i in items], dtype=np.float32).reshape(len(items), 3)
    params = np.array([i.get("params", [0, 0, 0, 0]) for i in items], dtype=np.float32).reshape(len(items), 4)
    return [prefab, pos, params]


class SpawnListNode(BaseNode):
    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description="Ask for a fixed list of things (prefab, position, params) each time trigger turns true",
            category="Game Engine",
            inputs={"trigger": "Turning true sends the list (bool)"},
            outputs={"spawn": "prefab name (str), position (f32[3]), params (f32[4]); a batch, for World.spawn"},
        )

    PROPERTIES = {
        "items_json": {"description": "The list: [{prefab (a name), pos [x,y,z], params [4]}] (JSON)", "data_type": "str", "default_value": "[]"},
    }

    def __init__(self, name: str):
        super().__init__(name, "SpawnList")
        port = StaticTypeInputPort("trigger", [name_to_port_value_type("bool")])
        port.subscribe(id(self), self._on_trigger)
        self.inputs["trigger"] = port
        self._spawn = self.outputs["spawn"] = StaticTypeOutputPort("spawn", [name_to_port_value_type(t) for t in SPAWN_TYPES])
        self._items = read_items(str(self.properties["items_json"]))
        self._on = False

    def set_properties(self, properties: dict[str, PropertyDataType]):
        if "items_json" in properties:
            items = read_items(str(properties["items_json"]))  # raises before anything is changed
            self.properties["items_json"] = str(properties["items_json"])
            self._items = items
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def _on_trigger(self, values: list[PortValue]):
        for on in np.asarray(values[0]).ravel():
            if bool(on) and not self._on and len(self._items[0]):
                self._spawn.dispatch([a.copy() for a in self._items])
            self._on = bool(on)

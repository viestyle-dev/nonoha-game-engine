"""WorldNode: one ECS world stepped by ``tick``, in the table of worlds while the node is active. At each tick it
applies the queued requests (requests.py; the replies to ``edit`` go out on ``edited``) and sends the step on ``update``,
``late`` and ``publish``; the systems and the delivery are the nodes chained to those outputs (system_nodes.py,
delivery.py). SignalsHeartbeat: keeps ``signals`` coming.

The world is built again in one way: a new world and ``ctx`` (``_new_entry``), a doc spread in it (``scene.instantiate``),
then the requests left queued in it. A request that builds the world again (``requests.Rebuild``) is done at the head
of a tick, and that tick sends no step. ``capacity`` builds it again empty and queues the ``scene`` in it.

Editing and running (``ctx.running``; the property ``mode`` when a world is made, the op ``mode`` after): while editing
the World does not send ``update`` (the systems that change the world do not run; ``late`` and ``publish`` go out).
Going back to editing builds the world again from the copy taken when the run began (a ``Rebuild``).

The resource table (``resources``, a file of the data folder) is read by ``requests.load_resources`` when a world is
made, at ``activate`` (the data folder is known then), when the property changes, and on the op ``reload``."""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np

from nonoha_core.data_type import PropertyDataType, name_to_port_value_type
from nonoha_core.node import BaseNode, NodeDoc
from nonoha_core.port import PortValue, StaticTypeInputPort, StaticTypeOutputPort

from . import host, requests, snapshot, worlds
from .ecs import World
from .schema import SCHEMA
from .step import PHASE_LATE, PHASE_PUBLISH, PHASE_UPDATE, STEP_TYPES, make_step
from .systems import Context

logger = logging.getLogger(__name__)

SPAWN_TYPES = ("str", "f32[3]", "f32[4]")  # prefab name, position, params (SpawnList gives the same)
STEP_OUTPUTS = {  # port name: the phase its step carries (the order the ports are made in, and sent in)
    "update": PHASE_UPDATE,
    "late": PHASE_LATE,
    "publish": PHASE_PUBLISH,
}


def _types(names):
    return [name_to_port_value_type(n) for n in names]


class WorldNode(BaseNode):
    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description="An ECS world. Each tick: apply the queued requests, send the step on update, drop the commands, "
                        "send it on late, then on publish (the systems and the delivery are chained to these)",
            category="Game Engine",
            inputs={
                "tick": "Advance the world one step (bool)",
                "spawn": "Requests to create: prefab name (str), position (f32[3]), params (f32[4]); a batch",
                "edit": "Bundles of edits (str; a batch, one JSON bundle {seq, ops} each): register, create, destroy, "
                        "add, set, remove, parent, name, load, save, reload, mode",
                "globals": "Values for everything (f32[16]); the last row is kept",
            },
            outputs={
                "update": "The step of this tick, phase update: number, epoch, tick, phase (u32[4]); now, dt (f64[2]). "
                          "For the chain of systems that change the world; not sent while editing (mode edit)",
                "late": "The same step, phase late: after the commands of the tick are dropped (transforms)",
                "publish": "The same step, phase publish: for the nodes that read the world and send (Delivery)",
                "edited": "The replies to the bundles of edit applied at this tick (str; one JSON {seq, ok, ids, errors} "
                          "each), sent before update",
            },
        )

    PROPERTIES = {
        "capacity": {"description": "Rows of the world (1..65535)", "data_type": "i32", "default_value": 4096},
        "scene": {"description": "The scene read when the world starts (a path in the data folder; empty: none)",
                  "data_type": "str", "default_value": ""},
        "resources": {"description": "The resource table: kinds and other values for the catalog (a path in the data "
                                     "folder; missing: the empty table)", "data_type": "str", "default_value": "resources.json"},
        "mode": {"description": "How the world starts: run (update is sent) or edit (it is not; the op mode of edit "
                                "switches)", "data_type": "str", "default_value": "run"},
    }

    def __init__(self, name: str):
        super().__init__(name, "World")
        for port_name, types, callback in (
            ("tick", ("bool",), self._on_tick),
            ("spawn", SPAWN_TYPES, None),  # None: a request port, named as its row of requests.OPS
            ("edit", ("str",), None),
            ("globals", ("f32[16]",), self._on_globals),
        ):
            callback = callback or (lambda values, name=port_name: self._on_request(name, values))
            port = StaticTypeInputPort(port_name, _types(types))
            port.subscribe(id(self), callback)
            self.inputs[port_name] = port
        for port_name in STEP_OUTPUTS:
            self.outputs[port_name] = StaticTypeOutputPort(port_name, _types(STEP_TYPES))
        self.outputs["edited"] = StaticTypeOutputPort("edited", _types(("str",)))
        self._clock = time.monotonic
        self._perf = time.perf_counter
        self._world_id = 0  # the number the table of worlds gave; 0 while the world is not in it
        self._warned_not_active = False
        self._warned: set[str] = set()  # the texts warned once (resources, a property not known)
        self._reset()

    # -- state --
    def _new_entry(self) -> worlds.WorldEntry:
        """A new world and its ``ctx`` (a new run), not yet the node's."""
        p = self.properties
        world = World(int(p["capacity"]), SCHEMA)
        epoch = int.from_bytes(os.urandom(4), "big") or 1  # names this run of the world (its clock, IDs and revs)
        # the tick, the time, the globals and the resources of this run are in ctx (a new run starts them again)
        ctx = Context(epoch=epoch, world_id=self._world_id, data_dir=host.data_dir(self), resources_path=str(p["resources"]),
                      running=p["mode"] == "run")
        self._load_resources(ctx)
        return worlds.WorldEntry(world, ctx, epoch)

    def _load_resources(self, ctx: Context):
        self._warn_once(requests.load_resources(ctx))

    def _warn_once(self, text: str | None):
        if text and text not in self._warned:
            self._warned.add(text)
            logger.warning("%s: %s", self.name, text)

    def _install(self, entry: worlds.WorldEntry):
        self._t_start: float | None = None  # the clock's value at the first tick (now is counted from it)
        if self._world_id:
            worlds.put(entry, self._world_id)  # a world built again while active: the same number, the new run
        self._entry = entry  # the node holds its entry; the table only points at it

    def _reset(self):
        self._install(self._new_entry())

    def _queue_scene(self):
        """Queue the ``load`` of the property ``scene`` (adding its entities); its reply goes on ``edited``."""
        path = str(self.properties.get("scene") or "")
        if path:
            text = json.dumps({"seq": None, "ops": [{"op": "load", "path": path}]})
            self.world.request("edit", requests._read_bundle(text))

    # -- the world of this run (read; other nodes look it up in the table by world_id and epoch) --
    @property
    def world(self) -> World:
        return self._entry.world

    @property
    def ctx(self) -> Context:
        return self._entry.ctx

    @property
    def epoch(self) -> int:
        return self._entry.epoch

    @property
    def world_id(self) -> int:
        """The world's number in the table of worlds; 0 before ``activate`` and after ``finalize``."""
        return self._world_id

    # -- in the table from activate to finalize; __init__ and set_properties of a node that is not active leave it alone --
    def activate(self):
        self.ctx.data_dir = host.data_dir(self)  # the graph (and its persist) is known now
        self._load_resources(self.ctx)
        if not self._world_id:
            self._world_id = self.ctx.world_id = worlds.put(self._entry)
            self._queue_scene()

    def finalize(self):
        # also called for a node that was never activated: only a world this node put is taken out
        if self._world_id:
            worlds.drop(self._world_id, self._entry)
            self._world_id = self.ctx.world_id = 0

    def set_properties(self, properties: dict[str, PropertyDataType]):
        new = dict(self.properties)
        for key, value in properties.items():
            if key in self.PROPERTIES:
                new[key] = type(self.PROPERTIES[key]["default_value"])(value)
            else:
                self._warn_once(f"the property {key!r} is not one of the World's; it is not read")
        if not 1 <= new["capacity"] <= 65535:
            raise ValueError("capacity must be 1..65535")
        if new["mode"] not in requests.MODES:
            raise ValueError(f"mode must be one of {list(requests.MODES)}")
        rebuild = new["capacity"] != self.properties["capacity"]
        resources_changed = new["resources"] != self.properties["resources"]
        mode_changed = new["mode"] != self.properties["mode"]
        self.properties.update(new)
        if rebuild:
            self._reset()
            if self._world_id:  # a world that is not active yet gets its scene at activate
                self._queue_scene()
        elif resources_changed:
            self.ctx.resources_path = new["resources"]
            self._load_resources(self.ctx)
        if mode_changed and not rebuild:
            if self._world_id and self.ctx.tick:  # a world that has run switches as the op does (a copy, or back)
                text = json.dumps({"seq": None, "ops": [{"op": "mode", "mode": new["mode"]}]})
                self.world.request("edit", requests._read_bundle(text))
            else:  # no tick yet: the world starts so
                self.ctx.running = new["mode"] == "run"
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    # -- requests: read by their row of requests.OPS and queued (applied at the head of the next tick) --
    def _on_request(self, name: str, values: list[PortValue]):
        self.world.request(name, *requests.OPS[name].read(values))

    def _on_globals(self, values: list[PortValue]):
        self.ctx.globals = np.asarray(values[0], dtype=np.float32)[-1].reshape(snapshot.GLOBALS).copy()

    # -- one step --
    def _on_tick(self, values: list[PortValue]):
        if not self._world_id:
            # not in the table (a tick before activate): nobody could look the world up, so it is not stepped
            if not self._warned_not_active:
                self._warned_not_active = True
                logger.warning("%s: a tick came before activate; the world is not stepped", self.name)
            return
        started = self._perf()
        raw = self._clock()
        if self._t_start is None:
            self._t_start = raw
        now = raw - self._t_start
        entry = self._entry  # the run this tick steps (a world built again in the middle ends the tick's chains)
        world, ctx = entry.world, entry.ctx
        ctx.dt = now - ctx.now if ctx.tick else 0.0
        ctx.now = now
        ctx.tick += 1
        ctx.tick_started = started

        replies = []
        while True:
            done, rebuild, rest = requests.apply_all(world, ctx)
            replies += done
            if rebuild is None:
                break
            new, reply = self._rebuild(rebuild)
            replies.append(reply)
            for name, payload in rest:  # the requests left: in the new world (next tick), or the old one (now)
                (new or entry).world.request(name, *payload)
            if new is not None:
                # (1)-(5) done: the reply goes out, and this tick sends no step; the next is the new world's tick 1
                self.outputs["edited"].dispatch(requests.edited_values(replies))
                return
        if replies:
            self.outputs["edited"].dispatch(requests.edited_values(replies))
        for port_name, phase in STEP_OUTPUTS.items():
            if phase == PHASE_UPDATE and not ctx.running:
                continue  # editing: the systems that change the world do not run
            if phase == PHASE_LATE:
                world.clear_commands()  # the commands last one update
            ctx.phase = phase
            # the step carries the values of ctx (tick, now, dt), so a system may read either
            self.outputs[port_name].dispatch(make_step(self._world_id, entry.epoch, ctx.tick, phase, ctx.now, ctx.dt))
        ctx.phase = 0

    def _rebuild(self, rebuild: requests.Rebuild) -> tuple[worlds.WorldEntry | None, str]:
        """Build a new world, spread ``rebuild.doc`` in it, and make it the node's. Returns the new entry (None when
        the doc could not be spread: the world is left as it was) and the reply of the bundle that asked."""
        errors, refs = list(rebuild.errors), {}
        new = self._new_entry()
        new.ctx.running = rebuild.running  # not the property: the state the request asked for
        new.ctx.snapshot = self.ctx.snapshot if rebuild.running else None  # a run going on still goes back to its copy
        try:
            requests.spread(new.world, new.ctx, rebuild.doc, rebuild.ref, refs, origin=rebuild.origin)
        except requests.Refused as e:
            errors.append({"op": None, "error": str(e)})
            self.ctx.rejected_edits += 1
            return None, requests.reply_text(rebuild.seq, {}, errors)
        self._install(new)
        return new, requests.reply_text(rebuild.seq, refs, errors, epoch=new.epoch)


class SignalsHeartbeatNode(BaseNode):
    """Passes ``signals`` on. When none came for ``timeout_s``, each tick sends the last one again
    with its time moved on by the time that has passed, so a receiver always hears something."""

    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description="Pass signals on; when they stop, repeat the last one on each tick with the time moved on",
            category="Game Engine",
            inputs={"signals": "rev/tick (u32[2]), time (f64), globals (f32, a batch)", "tick": "The node's own clock (bool)"},
            outputs={"signals": "The same form"},
        )

    PROPERTIES = {
        "timeout_s": {"description": "Silence after which the last signals are repeated", "data_type": "f64", "default_value": 1.0},
    }

    def __init__(self, name: str):
        super().__init__(name, "SignalsHeartbeat")
        types = _types(snapshot.SIGNALS_TYPES)
        port = StaticTypeInputPort("signals", types)
        port.subscribe(id(self), self._on_signals)
        self.inputs["signals"] = port
        tick = StaticTypeInputPort("tick", _types(("bool",)))
        tick.subscribe(id(self), self._on_tick)
        self.inputs["tick"] = tick
        self._output = self.outputs["signals"] = StaticTypeOutputPort("signals", types)
        self._clock = time.monotonic
        self._last: list[np.ndarray] | None = None
        self._last_at = 0.0
        self.repeated = 0

    def set_properties(self, properties: dict[str, PropertyDataType]):
        if "timeout_s" in properties:
            timeout = float(properties["timeout_s"])
            if timeout <= 0:
                raise ValueError("timeout_s must be greater than 0")
            self.properties["timeout_s"] = timeout
        if self.parent_graph is not None:
            self.parent_graph.notify_properties_changed(self)

    def _on_signals(self, values: list[PortValue]):
        self._last = [np.array(v) for v in values[:3]]
        self._last_at = self._clock()
        self._output.dispatch(values)

    def _on_tick(self, values: list[PortValue]):
        if self._last is None:
            # nothing to repeat yet: time 0 of a world that has not started
            self._last = snapshot.signals_values(0, 0, 0.0, np.zeros(0, dtype=np.float32))
            self._last_at = self._clock()
        silent = self._clock() - self._last_at
        if silent < float(self.properties["timeout_s"]):
            return
        head, t, g = self._last
        self.repeated += 1
        self._output.dispatch([head, t + silent, g])

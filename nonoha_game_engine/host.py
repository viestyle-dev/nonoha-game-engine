"""What a node of this plugin reads of the graph it is in, in one place.

The engine gives a node its graph (``parent_graph``) and the graph its ``persist``. Of what ``persist`` holds, only
``data_dir_path`` is a promise of the engine to a plugin; the mark ``hidden`` is read here the way the engine itself
reads it until the engine gives a node its own way to read it (``graph.hidden``). No other module of this plugin
reads ``persist``: when the engine's ways change, only this module changes.

- ``data_dir(node)``: the data folder of the node's graph (a ``Path``), or None when it cannot be read (no graph, no
  ``persist``, or ``data_dir_path`` fails).
- ``in_hidden_graph(node)``: True when the graph is marked hidden (or the node is in no graph: made by itself, as in a
  test, there is nothing to hide it from), False when it is not, None when the mark cannot be read (no ``persist``, or
  a ``persist`` without ``model``).
- ``has_receivers(node, port)``: whether a value dispatched on ``port`` (an output of ``node``) reaches anyone now:
  True, False, or None when it cannot be told. Read from the engine's own state, not a promise of the engine to a
  plugin (until the engine tells a node whether its output is listened to, only this function changes). A reader of
  the graph's output by REST (``GET …/outputs/<name>/values``) is not seen: it reads the value held last.
"""

from __future__ import annotations

from pathlib import Path

from nonoha_core.port import StaticTypePort


def _persist(node):
    graph = getattr(node, "parent_graph", None)
    return None if graph is None else getattr(graph, "persist", None)


def data_dir(node) -> Path | None:
    """The data folder of the graph ``node`` is in (``parent_graph.persist.data_dir_path``), or None."""
    persist = _persist(node)
    if persist is None:
        return None
    try:
        path = persist.data_dir_path
    except Exception:  # a persist that cannot tell its folder is the same as none
        return None
    return None if path is None else Path(path)


def in_hidden_graph(node) -> bool | None:
    """Whether the graph ``node`` is in is marked hidden: True (or no graph), False, or None when it cannot be read.

    Not a promise of the engine to a plugin: it reads ``parent_graph.persist.model.hidden``, the value the engine
    itself decides visibility by. When the engine gives ``graph.hidden``, only this function changes."""
    if getattr(node, "parent_graph", None) is None:
        return True
    model = getattr(_persist(node), "model", None)  # graph.persist.model.hidden
    hidden = getattr(model, "hidden", None)
    return None if hidden is None else bool(hidden)


def has_receivers(node, port) -> bool | None:
    """Whether a value dispatched on ``port`` reaches anyone: True, False, or None when it cannot be told.

    Who is counted: a subscriber of ``port`` that is not an output of the node's graph (an edge to another node, a
    probe, a test); for an output of the graph that ``port`` feeds, a subscriber other than the graph itself (a
    probe), a ``GraphProxy`` of another graph whose port of that name has a subscriber (an edge in that graph, a
    probe; a proxy whose port goes nowhere is not counted: a proxy subscribes to every output of the graph it
    shows), or the graph's open endpoint connections (``_active_web_sockets``, the engine's own: it skips the
    serialization when there are none). A node in no graph counts its subscribers. Reads the ports'
    ``_callback_keys`` and ``_callback_funcs`` (nonoha-core); when they cannot be read, None (the caller does as if
    someone listens)."""
    keys = getattr(port, "_callback_keys", None)
    if keys is None:
        return None
    graph = getattr(node, "parent_graph", None)
    if graph is None:
        return bool(keys)
    outputs = {id(p): p for p in (getattr(graph, "outputs", None) or {}).values()}
    unknown = False
    for key in keys:
        out = outputs.get(key)
        if out is None:
            return True  # an edge to another node, or a probe
        out_keys = getattr(out, "_callback_keys", None)
        if out_keys is None:
            return None
        funcs = getattr(out, "_callback_funcs", None)
        if funcs is None:
            return None
        for k, func in zip(out_keys, funcs):
            if k == id(graph):
                continue
            passed_on = getattr(func, "__self__", None)  # a GraphProxy in another graph: the bound dispatch of its port
            passed_keys = getattr(passed_on, "_callback_keys", None)
            if isinstance(passed_on, StaticTypePort) and passed_keys is not None:
                if passed_keys:
                    return True  # the proxy's port goes on (an edge in its graph, a probe): counted as one
                continue  # a proxy that passes it on to nobody
            return True  # a probe on the graph's output, or another subscriber
        if id(graph) in out_keys:  # the graph sends its outputs to its endpoint connections
            sockets = getattr(graph, "_active_web_sockets", None)
            if sockets is None:
                unknown = True  # a graph that is not the engine's (a test's): it cannot be told
            elif len(sockets):
                return True
    return None if unknown else False

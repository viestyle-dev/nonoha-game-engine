"""``host.data_dir`` (the data folder of a node's graph, read from ``persist``) and ``datafiles`` (which paths are
taken, and strict JSON read and written through a temporary file).

The graph of ``make_chain`` has no ``persist``; the tests give it a made-up one that holds only ``data_dir_path``
(``Folder``), the way ``tests/test_inspect.py`` gives one that holds only ``model.hidden``.
"""

from pathlib import Path

import pytest

from chain import Folder, make_chain  # noqa: F401 (Folder: the tests import it from here too)
from nonoha_game_engine import datafiles, host
from nonoha_game_engine.spawn_list import SpawnListNode

SUFFIXES = (".a.json", ".b.json")


@pytest.fixture
def chain(request):
    chain = make_chain()
    request.addfinalizer(chain.close)
    return chain


def test_data_dir_reads_the_folder_from_the_persist_of_the_graph(chain, tmp_path):
    chain.graph.set_persist(Folder(tmp_path))
    assert host.data_dir(chain.world) == tmp_path
    # another node of the same graph reads the same folder
    assert host.data_dir(chain.delivery) == tmp_path
    assert isinstance(host.data_dir(chain.world), Path)


def test_without_a_persist_data_dir_is_none(chain):
    assert getattr(chain.graph, "persist", None) is None
    assert host.data_dir(chain.world) is None
    # a node in no graph, and a persist that cannot tell its folder
    assert host.data_dir(SpawnListNode("alone")) is None

    class Broken:
        @property
        def data_dir_path(self):
            raise RuntimeError("no folder")

        def __getattr__(self, name):
            return lambda *a, **k: None

    chain.graph.set_persist(Broken())
    assert host.data_dir(chain.world) is None


def test_resolve_refuses_going_up_absolute_paths_and_other_endings(tmp_path):
    assert datafiles.resolve(tmp_path, "a.a.json", SUFFIXES) == tmp_path / "a.a.json"
    assert datafiles.resolve(tmp_path, "Tag/b.b.json", SUFFIXES) == tmp_path / "Tag" / "b.b.json"
    for bad in ("../a.a.json", "Tag/../../a.a.json", "Tag/../a.a.json",  # going up
                "/a.a.json", str(tmp_path / "a.a.json"), "~/a.a.json", "C:/a.a.json", "Tag\\a.a.json",  # absolute
                "a.json", "a.a.json.txt", "a.c.json", ".a.json", "Tag/", "", "  "):  # other endings, no name
        with pytest.raises(ValueError):
            datafiles.resolve(tmp_path, bad, SUFFIXES)
    # a link that leads outside the folder
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / "out").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        datafiles.resolve(tmp_path, "out/a.a.json", SUFFIXES)


def test_a_document_written_reads_back_the_same(tmp_path):
    doc = {"format": 1, "a": [1, 2.5, -3], "b": {"Tag": "名", "c": None, "d": True}}
    path = datafiles.resolve(tmp_path, "Tag/a.a.json", SUFFIXES)
    datafiles.write_json(path, doc)
    assert datafiles.read_json(path) == doc
    # written again: replaced whole, and no temporary file is left
    datafiles.write_json(path, {"a": 2})
    assert datafiles.read_json(path) == {"a": 2}
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.a.json"]
    # not strict JSON is refused both ways; a refused write leaves the old file
    with pytest.raises(ValueError):
        datafiles.write_json(path, {"a": float("nan")})
    assert datafiles.read_json(path) == {"a": 2}
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.a.json"]
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        datafiles.read_json(path)

"""Files in a data folder: which paths are taken, and reading and writing JSON.

- ``resolve(root, path, suffixes)``: the file ``path`` names in the folder ``root``. ``path`` is relative and uses
  ``/``; its name ends with one of ``suffixes`` (``(".a.json", ".b.json")``). ValueError when it is empty, absolute,
  starts with ``~``, holds a ``..`` (or a ``\\``), ends otherwise, or would lead outside ``root`` (through a link).
- ``read_json(path)``: the document in the file. Strict JSON: ``NaN`` and ``Infinity`` are a ValueError.
- ``listed(folder, suffix)``: the names of the files in ``folder`` that end with ``suffix`` (without it), sorted; empty
  when there is no such folder.
- ``write_json(path, doc)``: writes the document as strict JSON (``NaN`` and infinities are a ValueError, and nothing is
  written) to a temporary file next to ``path``, then puts it in place with ``os.replace``: a reader sees the old file
  or the new one, never a part. The folders above ``path`` are made when missing.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path, PurePosixPath


def resolve(root, path: str, suffixes) -> Path:
    """The file ``path`` (relative, with ``/``, ending with one of ``suffixes``) in ``root``; ValueError otherwise."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("the path is an empty name")
    if "\\" in path or path.startswith("~"):
        raise ValueError(f"the path is relative to the data folder and uses '/': {path!r}")
    rel = PurePosixPath(path)
    if rel.is_absolute() or ":" in rel.parts[0]:
        raise ValueError(f"the path is relative to the data folder: {path!r}")
    if ".." in rel.parts:
        raise ValueError(f"the path does not go up ('..'): {path!r}")
    suffixes = tuple(suffixes)
    if not rel.name.endswith(suffixes) or rel.name in suffixes:
        raise ValueError(f"the name ends with one of {', '.join(suffixes)}: {path!r}")
    root = Path(root)
    target = root.joinpath(*rel.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"the path leads outside the data folder: {path!r}")
    return target


def _no_constant(name: str):
    raise ValueError(f"not strict JSON: {name}")


def read_json(path):
    """The document in the file ``path`` (strict JSON)."""
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_no_constant)


def listed(folder, suffix: str) -> list[str]:
    """The names (``suffix`` cut off) of the files in ``folder`` ending with ``suffix``, sorted; [] without the folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(f.name[:-len(suffix)] for f in folder.iterdir()
                  if f.is_file() and f.name.endswith(suffix) and f.name != suffix)


def write_json(path, doc) -> None:
    """Write ``doc`` as strict JSON to a temporary file next to ``path``, then ``os.replace`` it onto ``path``."""
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

"""Small C loops for the code above the simulator (observations, masks, scripts), built on first use.

`target_rows` and `get_cells` call the world kernel's own C function once per arena instead of once per Python
call, so the answers are the world kernel's own. `world_cells` walks the seen block crops of `uhc_obs.world_features`
with the same tables and arithmetic as its NumPy code (see loops.c, checked by bench/fuzz_world_cells.py). It is a separate library from the world kernel and from `fighter.fast`.
Built with the C compiler the world kernel uses, cached by a hash of the source in `_build` next to this file (or
the user cache folder, or the temp folder). FIGHTER_LOOPS=0 turns every caller back to its Python loop.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "loops.c"
ENABLED = os.environ.get("FIGHTER_LOOPS", "1") != "0"

_I64 = ct.POINTER(ct.c_int64)
_I32 = ct.POINTER(ct.c_int32)
_DP = ct.POINTER(ct.c_double)
_PP = ct.POINTER(ct.c_void_p)
_U8 = ct.POINTER(ct.c_uint8)
_SIGNATURES = {
    "world_cells": (None, [_U8, ct.c_int, _I64, _I64, _U8, _DP, ct.c_double, _I64, _I64, _I32,
                           _DP, _U8, _U8, _DP, _U8, _DP]),
    "target_rows": (None, [ct.c_void_p, _PP, _I64, ct.c_int, ct.c_int, _DP, _DP, _I32]),
    "get_cells": (None, [ct.c_void_p, _PP, _I64, _I64, _I64, _I64, ct.c_int, _I32]),
}


def _build_dirs() -> list[Path]:
    dirs = [HERE / "_build"]
    cache = os.environ.get("XDG_CACHE_HOME")
    dirs.append((Path(cache) if cache else Path.home() / ".cache") / "fighter-loops")
    dirs.append(Path(tempfile.gettempdir()) / "fighter-loops")
    return dirs


def build_library() -> Path:
    """Compile the loops if needed and return the path of the shared library."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    name = f"libloops-{platform.machine()}-{digest}.so"
    for folder in _build_dirs():
        if (folder / name).exists():
            return folder / name
    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError("fighter.loops needs a C compiler (cc, gcc or clang)")
    last_error: Exception | None = None
    for folder in _build_dirs():
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as work:
                out = Path(work) / name
                cmd = [compiler, "-O2", "-std=c11", "-shared", "-fPIC", "-o", str(out), str(SOURCE)]
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                os.replace(out, folder / name)
            return folder / name
        except OSError as error:
            last_error = error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"building fighter.loops failed:\n{error.stderr}") from error
    raise RuntimeError(f"no writable folder for fighter.loops: {last_error}")


_lib: ct.CDLL | None = None
_fns: dict[str, int] = {}


def lib() -> ct.CDLL:
    global _lib
    if _lib is None:
        loaded = ct.CDLL(str(build_library()))
        for name, (restype, argtypes) in _SIGNATURES.items():
            fn = getattr(loaded, name)
            fn.restype = restype
            fn.argtypes = argtypes
        _lib = loaded
    return _lib


def _world_fn(name: str) -> int:
    """The address of one world kernel function, from the library world/kernel.py loaded."""
    if name not in _fns:
        from ..world.kernel import lib as world_lib

        _fns[name] = ct.cast(getattr(world_lib(), name), ct.c_void_p).value
    return _fns[name]


def _p(array: np.ndarray, ctype):
    return array.ctypes.data_as(ctype)


def target_rows(arenas, rows: np.ndarray, seat: int, eyes: np.ndarray, looks: np.ndarray) -> np.ndarray:
    """`view_target` of each row's arena for this seat, from that row's eye along its look, as int32."""
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    eyes = np.ascontiguousarray(eyes, dtype=np.float64)
    looks = np.ascontiguousarray(looks, dtype=np.float64)
    out = np.zeros(len(rows), dtype=np.int32)
    if len(rows):
        lib().target_rows(_world_fn("view_target"), arenas.handles, _p(rows, _I64), len(rows), seat,
                          _p(eyes, _DP), _p(looks, _DP), _p(out, _I32))
    return out


def get_cells(arenas, arena: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`w_get` of each cell (the raw 16 bit cell, as `Arenas.get` returns it), as int32."""
    arena = np.ascontiguousarray(arena, dtype=np.int64)
    x = np.ascontiguousarray(x, dtype=np.int64)
    y = np.ascontiguousarray(y, dtype=np.int64)
    z = np.ascontiguousarray(z, dtype=np.int64)
    out = np.zeros(len(arena), dtype=np.int32)
    if len(arena):
        lib().get_cells(_world_fn("w_get"), arenas.handles, _p(arena, _I64), _p(x, _I64), _p(y, _I64), _p(z, _I64),
                        len(arena), _p(out, _I32))
    return out


def world_cells(crop: np.ndarray, shift: np.ndarray, feet: np.ndarray, solid: np.ndarray, grid: np.ndarray,
                limit: float, dir_x: np.ndarray, dir_z: np.ndarray, kinds) -> tuple:
    """The crop part of `uhc_obs.world_features` for every row (see loops.c). `crop` is (rows, 7, 7, 7).

    Returns fan free (rows, 2, 8) for the feet then the eye layer, fan unknown (rows, 2, 8), the feet layer's first
    cells (rows, 8), column free (rows, 2) for down then up, column unknown (rows, 2), nearest (rows, 3)."""
    n = len(crop)
    crop = np.ascontiguousarray(crop, dtype=np.uint8)
    shift = np.ascontiguousarray(shift, dtype=np.int64)
    feet = np.ascontiguousarray(feet, dtype=np.int64)
    solid = np.ascontiguousarray(solid, dtype=np.uint8)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    dir_x = np.ascontiguousarray(dir_x, dtype=np.int64)
    dir_z = np.ascontiguousarray(dir_z, dtype=np.int64)
    kinds = np.ascontiguousarray(kinds, dtype=np.int32)
    fan_free = np.zeros((n, 2, 8))
    fan_unknown = np.zeros((n, 2, 8), dtype=np.uint8)
    first_cell = np.zeros((n, 8), dtype=np.uint8)
    col_free = np.zeros((n, 2))
    col_unknown = np.zeros((n, 2), dtype=np.uint8)
    nearest = np.zeros((n, 3))
    if n:
        lib().world_cells(_p(crop, _U8), n, _p(shift, _I64), _p(feet, _I64), _p(solid, _U8), _p(grid, _DP),
                          float(limit), _p(dir_x, _I64), _p(dir_z, _I64), _p(kinds, _I32), _p(fan_free, _DP),
                          _p(fan_unknown, _U8), _p(first_cell, _U8), _p(col_free, _DP), _p(col_unknown, _U8),
                          _p(nearest, _DP))
    return fan_free, fan_unknown.astype(bool), first_cell, col_free, col_unknown.astype(bool), nearest


_PLAIN: dict[str, object] = {}


def _originals() -> dict[str, object]:
    """The world read calls as the world modules define them, taken the first time they are needed."""
    if not _PLAIN:
        from ..world.kernel import Arenas
        from ..world.view import WorldView

        _PLAIN.update(arenas=Arenas, view=WorldView, get=Arenas.get, block=Arenas.block, target=WorldView.target)
    return _PLAIN


def world_reads_plain(world) -> bool:
    """Whether `world.get` and `world.block` are the world kernel's own, with no spy or wrapper in the way."""
    if not ENABLED or world is None:
        return False
    plain = _originals()
    cls = type(world)
    return (
        cls is plain["arenas"]
        and cls.get is plain["get"]
        and cls.block is plain["block"]
        and "get" not in world.__dict__
        and "block" not in world.__dict__
    )


def view_plain(view) -> bool:
    """Whether a world view's `target` is the world module's own."""
    if not ENABLED:
        return False
    plain = _originals()
    return type(view) is plain["view"] and plain["view"].target is plain["target"]

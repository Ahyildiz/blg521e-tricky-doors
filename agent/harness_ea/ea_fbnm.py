"""Authored scene transforms from the engine's .fbnm render files (data/models/<view>.fbnm in the episode pak).

Record layout (reverse-engineered, little endian), repeated per model:
    char name[50]  |  int32 x7 (mesh/material offsets and counts)  |  float m[4][4] row-major, row 3 = translation
followed by mesh data. The editor transform is the layout the level designer built, i.e. for most native boards the
SOLVED layout before the minigame class shuffles/rotates the pieces at init ("authored final state").
"""
import math
import re
import struct
import zipfile
from functools import lru_cache

from . import ea_pak

NAME_RE = re.compile(rb"(?<![\x21-\x7e])((?:[stfpa]|po|tpo|tm|o)_[\x21-\x7e]{1,47})\x00")


@lru_cache(maxsize=64)
def transforms(ep, view):
    """{model name: {"pos": (x, y, z), "rot_deg": float, "scale": (sx, sy)}} from the view's .fbnm."""
    stem = view[:-4] if view.endswith(".xml") else view
    try:
        with zipfile.ZipFile(ea_pak._game_dir() / f"dataepisode_{ep:02d}.pak") as z:
            n = [x for x in z.namelist() if x.lower().endswith("/models/" + stem.lower() + ".fbnm")]
            if not n:
                return {}
            b = z.read(n[0])
    except (OSError, KeyError):
        return {}
    out = {}
    for m in NAME_RE.finditer(b):
        start = m.start(1)
        name = m.group(1).decode("latin-1")
        mat_at = start + 50 + 28
        if mat_at + 64 > len(b):
            continue
        f = struct.unpack_from("<16f", b, mat_at)
        if not (abs(f[15] - 1.0) < 1e-3 and abs(f[3]) < 1e-3 and abs(f[7]) < 1e-3 and abs(f[11]) < 1e-3):
            continue  # not a transform record (texture names etc.)
        sx, sy = math.hypot(f[0], f[1]), math.hypot(f[4], f[5])
        if sx < 1e-6:
            continue
        rot = math.degrees(math.atan2(f[1], f[0]))
        out.setdefault(name, {"pos": (round(f[12], 2), round(f[13], 2), round(f[14], 2)), "rot_deg": round(rot, 2),
                              "scale": (round(sx, 3), round(sy, 3)), "m": [round(x, 4) for x in f[:12]]})
    return out

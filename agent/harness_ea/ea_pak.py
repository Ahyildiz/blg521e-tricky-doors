"""Read the game's own data files (the .pak files are plain ZIPs of XML; allowed by the EA rules).

Used for: the help text ("?" panel) of a minigame view, which drives the puzzle-type classifier, and the minigame
registration of a view. Nothing here is episode-specific: every lookup goes by the view name the engine reports.
"""
import re
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from .ea_lab import LAB_ROOT


def _game_dir():
    for d in (LAB_ROOT / "runtime" / "game_orig", LAB_ROOT / "runtime" / "game"):
        if (d / "data.pak").exists():
            return d
    raise FileNotFoundError("no data.pak under the lab runtime")


def _parse(raw):
    txt = raw.decode("utf-8", "replace")
    txt = re.sub(r"<!--.*?-->", "", txt, flags=re.S)
    try:
        return ET.fromstring(txt)
    except ET.ParseError:
        # a few files have stray '&' or duplicate attributes; keep what a lenient regex pass can read
        return None


@lru_cache(maxsize=None)
def strings():
    """phrase name -> English text, from data.pak plus every episode pak that ships its own strings."""
    out = {}
    g = _game_dir()
    for pak in [g / "data.pak"] + sorted(g.glob("dataepisode_*.pak")):
        with zipfile.ZipFile(pak) as z:
            for n in z.namelist():
                if n.lower().endswith("localisation/en/texts/strings.xml"):
                    raw = z.read(n).decode("utf-8", "replace")
                    for m in re.finditer(r'<phrase\b[^>]*\bname="([^"]+)"[^>]*\btext="([^"]*)"', raw):
                        out.setdefault(m.group(1), m.group(2))
    return out


@lru_cache(maxsize=None)
def episode_scripts(ep):
    """view name ('e1back_1_mg1.xml') -> raw XML text of its <Back> block in the episode scripts."""
    out = {}
    g = _game_dir()
    with zipfile.ZipFile(g / f"dataepisode_{ep:02d}.pak") as z:
        for n in z.namelist():
            if "/episodes/" not in n or not n.lower().endswith(".xml"):
                continue
            raw = z.read(n).decode("utf-8", "replace")
            raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
            for m in re.finditer(r'<Back\s+Name="([^"]+)"(.*?)</Back>', raw, flags=re.S):
                out[m.group(1).lower()] = out.get(m.group(1).lower(), "") + m.group(2)
    return out


def help_ids(ep, view):
    """Help-panel phrase ids registered by a view (GamePanel minigame/help), e.g. ['t_minigame_e1b1mg1']."""
    s = episode_scripts(ep).get(view.lower(), "")
    ids = re.findall(r'<Visible\s+Type="GamePanel"\s+par1="minigame"\s+par2="([^"]+)"', s)
    ids += [x for x in re.findall(r'"(t_minigame_[A-Za-z0-9_]+)"', s) if x not in ids]
    return ids


def help_text(ep, view):
    """English help text of a minigame view, or '' (some boards have no '?' text)."""
    st = strings()
    for i in help_ids(ep, view):
        if i in st and st[i].strip():
            return st[i].strip()
    return ""


def minigame_ids(ep, view):
    """Native minigame registrations of a view (ep 21-25 style `<Add Type="Minigame" par1="e21b1_mg"/>`)."""
    s = episode_scripts(ep).get(view.lower(), "")
    return re.findall(r'<Add\s+Type="Minigame"\s+par1="([^"]+)"', s)


def episode_of(state):
    m = re.match(r"s\d+ep(\d+)", (state.get("episode") or {}).get("id", ""))
    return int(m.group(1)) if m else None

"""
patch_notes.py — turn a Deadlock balance patch into buff / nerf / rework cards.

Two steps, so you can fix what the parser gets wrong before anything is drawn:

  1. parse   reads the patch notes and writes patches/<date>_<name>/changes.csv, one row per
             change line, with the parser's call (auto) and why it made it.
  2. cards   draws the cards from changes.csv, using your corrections where you made them.

Usage
    python patch_notes.py parse --latest                     # newest post in the API's patch feed
    python patch_notes.py parse --link https://store.steampowered.com/news/app/1422450/view/...
    python patch_notes.py parse --file notes.txt --name 10-30-2026   # notes pasted into a text file
    python patch_notes.py review patches/2026-10-30_10-30-2026       # list lines that need a look
    python patch_notes.py cards  patches/2026-10-30_10-30-2026
    python animate.py patches/2026-10-30_10-30-2026 --all            # animated versions

Cards (in this order for a video):
    patch_opener              thumbnail / opener: big hero icons under BUFFED / NERFED / REWORKED
    patch_heroes              per hero, number of buffs vs nerfs
    patch_heroes_size         per hero, how big the changes were (% changes added up)
    patch_hero_<hero>         every change for one hero, grouped "1: Ability" ... "4: Ultimate"
    patch_items / patch_items_size  items overview (count / size)
    patch_items_<weapon|vitality|spirit>[_N]   every item change of that type, two columns per card
    patch_general_<topic>[_N] map, economy and system changes, one set of cards per topic (economy, haunts,
                              mid_boss ...); topics with fewer than GENERAL_OWN_CARD_MIN lines share
                              patch_general_more_changes, each under its own heading

Names, ability slot numbers and icons come from assets/game_names.json, written by
scripts/ingest_scripts/ingest_game_assets.py (run it once, and after patches that add heroes or items).
To fix or add an ability number by hand, put hero,slot,ability rows in assets/ability_slots.csv (an optional
icon column too). Another form's abilities: slot 1L-4L for the ability that replaces 1-4 (any letter, one per form),
gunL for its weapon, e.g. "Silver,1L,Go For The Throat" and "Silver,gunL,Lycan Claws". Icon files named the same way
(assets/ability_icons/Silver/1L_go_for_the_throat.png) number the ability with no csv row needed.

Corrections (changes.csv, edit in any spreadsheet app; re-parsing keeps them, matched by the id column):
    auto      the call: buff / nerf / rework / change / fix. Overwrite it where the parser is wrong
              (the parser column keeps what the script said, so the two can be compared).
    topic     general lines only: which topic's cards the line goes on (see GENERAL_TOPICS). Set by
              keywords; overwrite it where it's wrong, or type a new topic to give lines their own cards
              (topic_parser keeps what the script said).
    change, subject, ability   fix typos or wrong matches; your text is kept on re-parse.
    weight    how big the change is (default 1). e.g. 3 for an ultimate cooldown change,
              0.5 for a tiny number tweak. The overview bars add these up.
    include   "no" drops the line from every card (mode-only changes start as "no").
    note      anything; shown nowhere, just for you.

How the parser decides (column `why`):
    numbers   "X from A to B" / "X increased by N%": the direction of the change, then whether more
              of that stat is good for the hero or item (cooldowns, costs, cast times and penalties are
              better lower; damage, health, duration, range, slows and resist shred are better higher;
              more gravity is a nerf unless it's put on enemies, e.g. Knockdown).
    wording   lines without numbers: "no longer grants" -> nerf, "now also applies" -> buff,
              "fixed" -> fix, "instead of" / "reworked" -> rework.
    unclear   nothing matched; it must be set by hand (cards show it as a gray "change").
    scaling   "from 23 + 1.8/minute to 18 + 2.0/minute": base and rate judged on their own (base nerf, rate buff
              -> "change"), plus the break-even point where the new value catches up ("break-even: 25 min";
              past MAX_GAME_MIN minutes "n/a (194 min)").
    tiers     "from 0.5/0.75/1% to 0.5/1/1.5%": each tier against the same tier before ("0%/+33%/+50%"),
              never added up. Column `parts` lists each part's change; cards colour every number.
    learned   you corrected the same (or a 90%+ similar) line in an earlier patch: your call is reused.

Learning: every correction (auto differs from parser) goes into patches/_learned.csv when you parse or
make cards, and every topic correction into patches/_learned_topics.csv. `python patch_notes.py lessons`
lists the rules you override most, with examples: the to-do list for improving the rules themselves.
    Lines with negative numbers or wording-only calls are marked confidence=low. Check those first.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import textwrap
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theme as T  # noqa: E402
from chart_stats import Insight  # noqa: E402

FEED_URL = "https://api.deadlock-api.com/v2/patches"
# the old assets host (assets.deadlock-api.com/v2) was retired; same data now lives under /v1/assets
HEROES_URL = "https://api.deadlock-api.com/v1/assets/heroes?only_active=true"
ITEMS_URL = "https://api.deadlock-api.com/v1/assets/items?language=english"
PATCH_ROOT = T.PROJECT_ROOT / "patches"
MODE_SUBJECTS = {"street brawl", "hero labs", "sandbox", "coop", "bot match", "brawl"}
# columns you may edit in changes.csv; re-parsing keeps your edits ("verdict" is the older override column)
# "clip": the gameplay clip(s) the patch video shows for this line (part of a clip's name, ";" for several)
EDITABLE = ["auto", "topic", "change", "subject", "ability", "weight", "include", "note", "verdict", "clip"]
CSV_FIRST = ["subject", "ability", "topic", "auto", "change", "from", "to", "parts", "why"]   # column order in changes.csv
# order used to read a changes.csv that lost its header row (e.g. saved without it from a spreadsheet)
CSV_ORDER = CSV_FIRST + ["id", "order", "section", "kind", "slot", "tier", "confidence", "verdict", "weight",
                         "include", "note", "parser", "topic_parser", "clip", "patch"]
LEARNED = "_learned.csv"     # every correction you've made, across patches (in the patches folder)
LEARNED_TOPICS = "_learned_topics.csv"     # every topic you corrected, across patches
VERDICTS = ["buff", "nerf", "rework", "change", "fix", "unclear"]

# =============================================================================
# GENERAL-CHANGE TOPICS
# =============================================================================
# Every general line gets a topic, so each topic gets its own cards (and its own footage in the video).
# The FIRST rule whose pattern is in the line wins, so specific systems come before broad ones: a Haunts
# bounty is "haunts", not "economy"; a Rejuvenator icon is "rejuvenator", not "ui & fixes".
# (topic as written in changes.csv, card title, card name part: patch_general_<name>, pattern)
_UI = (r"\b(ui|hud|tooltips?|panel|indicators?|minimap|top bar|graphs?|hover\w*|icons?|countdown|custom match|"
       r"saved build|camera)\b|\bnow (shows?|lists?)\b")
GENERAL_TOPICS = [
    ("rejuvenator", "REJUVENATOR", "rejuvenator", r"\brejuv"),
    ("midboss", "MID-BOSS", "mid_boss", r"\bmid-? ?boss"),
    ("haunts", "HAUNTS", "haunts", r"\bhaunt"),
    ("permanent buffs", "PERMANENT BUFFS", "permanent_buffs", r"\bpermanent (stat )?buffs?\b|golden statues?"),
    ("unstable rift", "UNSTABLE RIFT", "unstable_rift", r"\bunstable rift\b"),
    ("sinner's sacrifice", "SINNER'S SACRIFICE", "sinners_sacrifice", r"\bsinner'?s sacrifice\b"),
    ("economy", "ECONOMY & SOULS", "economy",
     r"\bsouls?\b|\bbounty\b|net worth|\bcrates?\b|first kill|comeback|\bgold\b"),
    ("troopers", "TROOPERS", "troopers", r"\btroopers?\b"),
    ("health snacks", "HEALTH SNACKS", "health_snacks", r"health snacks?|healing orbs?|\bbreakables?\b|\burns?\b|"
                                                        r"power[- ]?ups?|bridge buffs?"),
    ("ui & fixes", "UI & FIXES", "fixes_and_interface", _UI),
    ("hero base stats", "HERO BASE STATS", "hero_base_stats", r"\bbase (health|stats?)\b|\bper boon\b|\bboons?\b"),
    ("damage rules", "DAMAGE RULES", "damage_rules", r"damage amps?|damage penalt\w*|damage reductions?|\bdiminishing"),
    ("movement", "MOVEMENT & MELEE", "movement",
     r"\bair (jumps?|dash\w*)|bunny ?hops?|\bb[- ]?hops?\b|\bheavy melee\b|\bledge\b|\bzipline|\bropes?\b|\bstamina\b|\bdash\w*|"
     r"\bslide\b|knockbacks?|\bteleport\w*|\blaunch\w*"),
]
# Lines no rule matches: fixes -> "ui & fixes"; lines in a named section (e.g. under [Items]) -> that section;
# the rest -> "other". Cards appear in this order (topics not listed go before "ui & fixes"):
TOPIC_ORDER = ["hero base stats", "economy", "troopers", "haunts", "midboss", "rejuvenator", "unstable rift",
               "sinner's sacrifice", "permanent buffs", "health snacks", "damage rules", "movement", "ui & fixes",
               "other"]
TOPIC_ALIASES = {"map pickups": "health snacks"}   # old topic names (in older changes.csv files) -> current
GENERAL_OWN_CARD_MIN = 3     # topics with fewer lines share one "MORE SYSTEM CHANGES" card, each under a heading
TOPIC_MAX_FONT = 40          # topic cards hold fewer lines than the old all-in-one card: allow bigger text

VERDICT_STYLE = {   # glyph, color, label
    "buff":    ("▲", T.GREEN, "BUFF"),
    "nerf":    ("▼", T.RED, "NERF"),
    "rework":  ("◆", T.GOLD, "REWORK"),
    "change":  ("●", "#9aa5b1", "CHANGE"),
    "unclear": ("●", "#9aa5b1", "CHANGE"),
    "fix":     ("✓", "#6b7480", "FIX"),
    "system":  ("●", "#9aa5b1", "SYSTEM"),
}
SLOT_COLORS = {"weapon": "#f0a43b", "vitality": "#5fcf6b", "spirit": "#b46cf0"}
# item cards: title and item names in the slot's color (same as the matching hero class colors)
SLOT_ACCENT = {"weapon": T.ARCHETYPE_COLORS["marksman"], "vitality": T.ARCHETYPE_COLORS["brawler"],
               "spirit": T.ARCHETYPE_COLORS["mystic"]}

# =============================================================================
# CARD TEXT SIZES  (edit freely; all in card px on the 1080 grid, shown 4/3 larger at 1440)
# =============================================================================
# Change lines: each card uses the biggest line font that fits, between MIN and MAX. Below MIN the hero /
# item list splits into more cards instead of shrinking.
MIN_FONT_SCALE = 1.5        # every minimum font size below is its original value x this (raised Nov 2026)
HERO_MIN_FONT = 25 * MIN_FONT_SCALE      # hero cards
HERO_MAX_FONT = 44
ITEM_MIN_FONT = 21 * MIN_FONT_SCALE      # item cards
ITEM_MAX_FONT = 50
MIN_LIST_FONT = 18 * MIN_FONT_SCALE      # general-changes cards (minimum)
GENERAL_MAX_FONT = 36       # general-changes cards (maximum; was 24, now above the raised minimum)
# Everything below scales with the line font f of the card:
HEAD_FONT_SCALE = 2.0       # ability / item name headings = f x this (display font)
BIG_SCALE = 1.8             # the big "1.25s -> 0.75s" number line = f x this (keep a bit under HEAD_FONT_SCALE)
PCT_TAG_SCALE = 0.72        # the "-40%" after the numbers, vs. the number size
ICON_SCALE = 1.3            # ability / item icon height vs. its heading size
ITEM_HEAD_SCALE = 1.0       # item headings vs. ability headings (1.0 = same)
LABEL_GAP = 1.32            # line spacing of wrapped text (x f)
ROW_GAP = 0.5               # space after each change (x f)
PART_DETAIL_SCALE = 0.9     # scaling / tier lines: the "base -22%  ·  per min +11%" line under the numbers ...
PART_DETAIL_TOP = 1.32      # ... starting this far below the number line's top (x its size), clear of its descent
# Hero card header (fixed sizes):
HERO_ICON_PX = 165          # hero portrait, top right
HERO_NAME_PX = 129          # height of the hero name logo, left of the portrait (display-font name if no logo)
STAMP_PX = 51               # BUFFED / NERFED stamp, top left
SUMMARY_MAX_PX = 30         # "2 buffs (avg 14%) · 0 nerfs  ·  card 1/2" under the stamp (shrinks to fit) ...
PAGE_TAG_PX = 22            # "1/2" in the bottom right corner of a hero card that runs over several cards
SUMMARY_MIN_GOOD_PX = 22    # ... and the name logo is narrowed so the summary fits at least this big
NAME_MIN_W_PX = 300         # but the name always gets at least this much width
# Item / general card header:
TITLE_MAX_PX = 62           # "VITALITY ITEMS"
SUBTITLE_MAX_PX = 26
ITEMS_PER_CARD_MAX = 8
OPENER_BUILD_S = 3.0        # patch_opener builds in this long (other cards: animate's 6 s or their own)

# stats where LESS is better for whoever owns them (compared on the raw, signed value)
LOWER_BETTER = [r"cool ?downs?", r"\bcd\b", r"cast (time|delay)", r"\bdelay\b", r"\bcosts?\b", r"\bprice\b",
                r"spin[- ]?up", r"reload time", r"wind[- ]?up", r"charge time", r"lockout",
                r"time to (charge|cast|activate|spawn)", r"(channel|recovery|initial|deploy|post ?cast|buildup|"
                r"brew|cycle|fuse|travel) times?", r"fuse timers?"]
# stats where a BIGGER magnitude is worse (compared on the absolute value)
MAG_WORSE = [r"penalty", r"self[- ]?damage", r"drawback", r"damage taken", r"health cost"]

UP_WORDS = r"increased|increase|raised|more|faster|higher|longer|extended|boosted|improved"
DOWN_WORDS = r"reduced|reduce|decreased|decrease|lowered|less|slower|lower|shorter|weaker"
NUM = r"(?<![\w.])[+-]?\d+(?:\.\d+)?"

# --- values with several parts ----------------------------------------------------
# Two shapes of value are compared part by part instead of being added up:
#   scaling  "23 + 1.8/minute" -> base 23, +1.8 per minute (also per boon / level): the base and the rate are
#            judged on their own, and where the old and new lines cross is worked out ("lower until 25 min")
#   tiers    "0.5/0.75/1%"     -> one value per tier, each compared with the same tier before
# Each part gets its own buff / nerf colour on the cards; a line whose parts go both ways is called "change".
_N = r"[+-]?\d+(?:\.\d+)?"
SCALE_VAL = re.compile(rf"(?P<a>{_N})\s*(?P<au>%|s|m)?\s*\+\s*(?P<b>{_N})\s*(?P<bu>%|s|m)?\s*(?:/|per\s+)\s*"
                       r"(?P<unit>minutes?|mins?|boons?|levels?|lvls?)", re.I)
TIER_VAL = re.compile(rf"(?P<v>{_N}(?:\s*/\s*{_N})+)\s*(?P<u>%|s|m)?", re.I)
FROM_TO_ANY = re.compile(r"\bfrom\s+(?P<old>.+?)\s+to\s+(?P<new>.+?)\s*(?:[(,;].*)?\.?$", re.I)
MAX_GAME_MIN = 90           # break-even later than this: "n/a (194 min)"
PART_UNITS = {"minute": "min", "min": "min", "boon": "boon", "level": "level", "lvl": "level"}


def _better(main: str) -> str:
    """Which way is good for this stat: "lower" (cooldowns, costs ...), "mag" (penalties: smaller size is
    better) or "higher" (everything else)."""
    if any(re.search(p, main) for p in LOWER_BETTER):
        return "lower"
    if any(re.search(p, main) for p in MAG_WORSE):
        return "mag"
    return "higher"


def _part_state(a: float, b: float, better: str) -> str:
    if a == b:
        return "same"
    if better == "lower":
        good = b < a
    elif better == "mag":
        good = abs(b) < abs(a)
    else:
        good = b > a
    return "buff" if good else "nerf"


def _pct(a: float, b: float) -> float | None:
    return None if a == 0 else (b - a) / abs(a) * 100


def _pct_s(p: float | None) -> str:
    if p is None:
        return "new"
    if abs(p) < 0.05:
        return "0%"
    return (f"{p:+.0f}" if abs(p) >= 10 else f"{p:+.1f}".rstrip("0").rstrip(".")) + "%"   # +33%, +6.8%


def value_parts(text: str) -> dict | None:
    """A "from X to Y" line whose values are base + scaling or per-tier lists, split into parts:
    {kind, parts: [(name, old, new, state, pct)], call, why, conf, summary, label, old_text, new_segs,
    detail_segs, cross}. None for plain "from A to B" lines (they keep the usual handling)."""
    m = FROM_TO_ANY.search(str(text).strip())
    if not m:
        return None
    old, new = m["old"].strip(), m["new"].strip().rstrip(".")
    main = re.sub(r"\([^)]*\)", "", str(text).lower())
    better = _better(main)
    so, sn = SCALE_VAL.fullmatch(old), SCALE_VAL.fullmatch(new)
    to, tn = TIER_VAL.fullmatch(old), TIER_VAL.fullmatch(new)
    parts, cross = [], ""
    if so and sn:
        unit = PART_UNITS.get(re.sub(r"s$", "", so["unit"].lower()), so["unit"].lower())
        a1, b1, a2, b2 = float(so["a"]), float(so["b"]), float(sn["a"]), float(sn["b"])
        for name, x, y in (("base", a1, a2), (f"per {unit}", b1, b2)):
            parts.append((name, x, y, _part_state(x, y, better), _pct(x, y)))
        if b1 != b2:
            t = (a2 - a1) / (b1 - b2)                  # old(t) = a1 + b1 t equals new(t) = a2 + b2 t
            if t > MAX_GAME_MIN and unit == "min":
                cross = f"break-even: n/a ({t:.0f} min)"
            elif t > 0:
                cross = f"break-even: {t:.3g} {unit}"
            else:
                cross = "break-even: never"
        kind = "scaling"
        sep = lambda g: g or ""  # noqa: E731
        new_segs = [(sn["a"] + sep(sn["au"]), parts[0][3]), (" + ", "sep"), (sn["b"] + sep(sn["bu"]), parts[1][3]),
                    (f"/{unit}", "sep")]
        old = f"{so['a']}{sep(so['au'])} + {so['b']}{sep(so['bu'])}/{unit}"      # "23 + 1.8/min", like the new value
    elif to and tn:
        ov = [float(x) for x in re.split(r"\s*/\s*", to["v"])]
        nv_s = re.split(r"\s*/\s*", tn["v"])
        nv = [float(x) for x in nv_s]
        if len(ov) != len(nv):
            return None
        for k, (x, y) in enumerate(zip(ov, nv), 1):
            parts.append((f"tier {k}", x, y, _part_state(x, y, better), _pct(x, y)))
        kind = "tiers"
        unit = tn["u"] or to["u"] or ""
        new_segs = []
        for k, (txt, p) in enumerate(zip(nv_s, parts)):
            new_segs += ([("/", "sep")] if k else []) + [(txt, p[3])]
        new_segs.append((unit, "sep")) if unit else None
    else:
        return None
    states = {p[3] for p in parts} - {"same"}
    call = "change" if len(states) != 1 else states.pop()
    word = {"buff": "buff", "nerf": "nerf", "same": "same"}
    why = f"{kind}: " + ", ".join(f"{n} {word[st]}" for n, _, _, st, _ in parts)
    detail = []
    if kind == "tiers":               # "0.5/0.75/1% → 0.5/1/1.5%: 0%/+33%/+50%"
        summary = f"{old} → {new}: " + "/".join(_pct_s(p[4]) for p in parts)
        for k, p in enumerate(parts):
            detail += ([("/", "text")] if k else []) + [(_pct_s(p[4]), p[3])]
    else:                             # "base 23→18 (-22%) · per min 1.8→2 (+11%) · break-even: 25 min"
        summary = " · ".join(f"{n} {x:g}→{y:g} ({_pct_s(p)})" for n, x, y, _, p in parts) + (f" · {cross}" if cross else "")
        # card: "base: -22%  ·  +11%/min  ·  break-even: 25 min"
        detail = [("base: ", "text"), (_pct_s(parts[0][4]), parts[0][3]), ("  ·  ", "text"),
                  (_pct_s(parts[1][4]), parts[1][3]), (f"/{unit}", "text")]
    if cross:
        detail.append(("  ·  " + cross, "text"))
    lab = re.split(r"\bfrom\b", str(text), maxsplit=1, flags=re.I)[0].strip()
    lab = re.sub(rf"\s*\b({UP_WORDS}|{DOWN_WORDS}|rescaled|changed|adjusted)\s*$", "", lab, flags=re.I).strip(" :")
    return {"kind": kind, "parts": parts, "call": call, "conf": "high" if call != "change" else "low",
            "why": why + (" (mixed)" if call == "change" and states else ""), "summary": summary,
            "label": (lab[:1].upper() + lab[1:]) if lab else "Value", "old_text": old, "new_segs": new_segs,
            "detail_segs": detail, "cross": cross}


# --- SOURCES -------------------------------------------------------------------------
def _get_json(url: str):
    import requests
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_patch(link: str | None) -> dict:
    """{title, link, published_at, content} from the API's patch feed: the newest post, or the one at link."""
    raw = _get_json(FEED_URL)
    items = raw if isinstance(raw, list) else next((raw[k] for k in ("patches", "items", "data") if k in raw), [])
    pick = lambda d, *ks: next((d[k] for k in ks if d.get(k)), None)  # noqa: E731
    posts = [{"title": pick(it, "title", "name"), "link": pick(it, "link", "url", "guid"),
              "published_at": pick(it, "pub_date", "pubDate", "published_at", "date"),
              "content": pick(it, "content", "content_encoded", "description", "body")} for it in items]
    if link:
        posts = [p for p in posts if p["link"] == link]
        if not posts:
            raise SystemExit(f"{link} isn't in the patch feed (yet). Paste the notes into a file and use --file.")
    else:
        posts = [p for p in posts if p["content"] and re.search(r"(^|\n|>)\s*-\s*\w[^:\n]{0,40}:", p["content"])]
        if not posts:
            raise SystemExit("No patch with change lines in the feed. Paste the notes into a file and use --file.")
        posts.sort(key=lambda p: str(p["published_at"]), reverse=True)
    if not posts[0]["content"]:
        raise SystemExit(f"The feed has no text for {posts[0]['link']}. Paste the notes into a file and use --file.")
    return posts[0]


def html_to_lines(text: str) -> list[str]:
    """Patch post (Steam/forum HTML or plain text) -> list of text lines."""
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</div>|</h\d>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "\n- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\\[", "[").replace("\\]", "]").replace("\r", "")
    return [ln.strip() for ln in text.split("\n")]


GAME_NAMES = T.ASSETS_BASE / "game_names.json"      # written by ingest_game_assets.py


# Ability slots: "1".."4" for the base form; a digit + a letter for the ability that replaces it in another form
# ("1L" = Silver's Go For The Throat, which replaces ability 1 while she's in Lycan form); "gun" + a letter for a
# form's weapon ("gunL" = Lycan Claws). The same prefixes name clips (1L_go_for_the_throat_no_hud.mp4) and icons
# (assets/ability_icons/Silver/1L_go_for_the_throat.png).
SLOT_RE = re.compile(r"^(?:(?P<n>[1-4])|(?P<gun>gun))(?P<form>[a-z]?)$", re.I)
SLOT_PREFIX = re.compile(r"^(?P<slot>[1-4][a-z]?|gun[a-z]?)(?:_|$)", re.I)


def slot_norm(v) -> str | None:
    """"1", "1L", "gun", "gunL" (or None) from an int, "4.0", "1l", "GunL"..."""
    t = str(v).strip()
    t = re.sub(r"\.0$", "", t)
    m = SLOT_RE.match(t)
    if not m:
        return None
    return (m.group("n") or "gun") + m.group("form").upper()


def slot_sort(slot) -> tuple:
    """Base form first (gun, 1, 2, 3, 4), then each other form in letter order (gunL, 1L, 2L, 3L, 4L)."""
    s = slot_norm(slot) if slot is not None else None
    if s is None:
        return ("~", 9)
    m = SLOT_RE.match(s)
    return (m.group("form"), 0 if m.group("gun") else int(m.group("n")))


def slot_label(slot, ability: str) -> str:
    """Card heading: "4: Feed The Birds", "1L: Go For The Throat"; a weapon keeps just its name (Lycan Claws)."""
    s = slot_norm(slot) if slot is not None else None
    return ability if s is None or s.lower().startswith("gun") else f"{s}: {ability}"


def group_sort(g: str, slots: dict) -> tuple:
    """Order of a hero's groups: Base stats, Gun, abilities 1-4, then other forms (gunL, 1L...), unknown last."""
    if g == "Base stats":
        return (0, "", 0)
    if g == "Gun":
        return (1, "", 0)
    form, n = slot_sort(slots.get(g.lower()))
    return (2, form, n)


def _normalize_names(raw: dict) -> dict:
    """Accepts game_names.json (abilities with slots/icons) or the older plain cache; returns
    {heroes, abilities: hero -> [names], slots: hero -> {name.lower(): slot},
     ability_icons: hero -> {name.lower(): path}, items: name -> slot, item_icons: name -> path}."""
    out = {"heroes": raw.get("heroes", []), "abilities": {}, "slots": {}, "ability_icons": {}, "items": {},
           "item_icons": {}, "hero_colors": dict(raw.get("hero_colors") or {})}
    for hero, lst in (raw.get("abilities") or {}).items():
        for a in lst:
            if isinstance(a, str):
                out["abilities"].setdefault(hero, []).append(a)
                continue
            out["abilities"].setdefault(hero, []).append(a["name"])
            if a.get("slot") and slot_norm(a["slot"]):
                out["slots"].setdefault(hero, {})[a["name"].lower()] = slot_norm(a["slot"])
            if a.get("icon"):
                out["ability_icons"].setdefault(hero, {})[a["name"].lower()] = str(T.PROJECT_ROOT / a["icon"])
    for name, it in (raw.get("items") or {}).items():
        if isinstance(it, dict):
            out["items"][name] = str(it.get("slot") or "").lower()
            if it.get("icon"):
                out["item_icons"][name] = str(T.PROJECT_ROOT / it["icon"])
        else:
            out["items"][name] = str(it or "").lower()
    override = next((p for p in (T.ASSETS_BASE / "ability_slots.csv", PATCH_ROOT / "ability_slots.csv") if p.exists()),
                    None)
    # icon files named by slot (ability_icons/<hero>/1L_go_for_the_throat.png): number abilities the game data
    # doesn't have, e.g. a transformation's abilities
    icon_root = T.ASSETS_BASE / "ability_icons"
    if icon_root.is_dir():
        for hdir in icon_root.iterdir():
            hero = next((h for h in out["heroes"] if re.sub(r"\W", "", h.lower()) == re.sub(r"\W", "", hdir.name.lower())),
                        hdir.name)
            for f in sorted(hdir.glob("*.png")) if hdir.is_dir() else []:
                m = SLOT_PREFIX.match(f.stem)
                if not m or not f.stem[m.end():]:
                    continue
                slot = slot_norm(m.group("slot"))
                words = f.stem[m.end():].replace("_", " ").strip()
                known = out["abilities"].setdefault(hero, [])
                name = _match_name(words, known) or _close_name(words, known) or words.title()
                if name not in known:
                    known.append(name)
                out["slots"].setdefault(hero, {}).setdefault(name.lower(), slot)
                out["ability_icons"].setdefault(hero, {}).setdefault(name.lower(), str(f))
    if override is not None:                     # hero,slot,ability[,icon] rows you maintain by hand win
        for row in pd.read_csv(override, dtype=str).fillna("").to_dict("records"):
            slot = slot_norm(row.get("slot", ""))
            if row.get("hero") and row.get("ability") and slot:
                hero, ab = row["hero"], row["ability"]
                out["abilities"].setdefault(hero, [])
                if ab not in out["abilities"][hero]:
                    out["abilities"][hero].append(ab)
                out["slots"].setdefault(hero, {})[ab.lower()] = slot
                if row.get("icon"):
                    out["ability_icons"].setdefault(hero, {})[ab.lower()] = str(T.PROJECT_ROOT / row["icon"])
    return out


def load_names(online: bool = True) -> dict:
    """Hero, ability (with slot number) and item names. Order of preference: assets/game_names.json
    (from ingest_game_assets.py), the assets API, the last cached copy, hero names from a week folder."""
    if GAME_NAMES.exists():
        return _normalize_names(json.loads(GAME_NAMES.read_text()))
    cache = PATCH_ROOT / "_names_cache.json"
    if online:
        try:
            heroes, items = _get_json(HEROES_URL), _get_json(ITEMS_URL)
            by_class = {it.get("class_name"): it for it in items}
            raw = {"heroes": sorted(h["name"] for h in heroes if h.get("name") and h.get("player_selectable", True)),
                   "abilities": {}, "items": {},
                   "hero_colors": {h["name"]: (h.get("colors") or {}).get("style_hex", "").lower()
                                   for h in heroes if h.get("name") and (h.get("colors") or {}).get("style_hex")}}
            for h in heroes:
                for k in range(1, 5):
                    it = by_class.get((h.get("items") or {}).get(f"signature{k}"))
                    if it and it.get("name") and h.get("name"):
                        raw["abilities"].setdefault(h["name"], []).append({"slot": k, "name": it["name"]})
            for it in items:
                if it.get("type") == "upgrade" and it.get("shopable") and it.get("name"):
                    raw["items"][it["name"]] = {"slot": it.get("item_slot_type")}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(raw, indent=1))
            return _normalize_names(raw)
        except Exception as e:
            print(f"  (couldn't load names from the assets API: {e})")
    if cache.exists():
        return _normalize_names(json.loads(cache.read_text()))
    print("  (no item/ability names: run ingest_game_assets.py; hero detection only)")
    weeks = T.week_dirs()
    heroes = sorted(pd.read_csv(weeks[-1] / "hero_winrates.csv")["hero_name"].unique()) if weeks else []
    return _normalize_names({"heroes": heroes})


# --- PARSING -------------------------------------------------------------------------
def _match_name(text: str, names, prefix_ok: bool = False) -> str | None:
    t = text.strip().lower()
    for n in names:
        nl = n.lower()
        if t == nl or t == nl.removeprefix("the ") or "the " + t == nl:
            return n
    if prefix_ok and t:                       # "Nurse" -> "Nurse Harrow" when only one name starts that way
        hits = [n for n in names if n.lower().removeprefix("the ").startswith(t + " ")]
        if len(hits) == 1:
            return hits[0]
    return None


def _close_name(text: str, names, cutoff: float = 0.85) -> str | None:
    """The known name a misspelling means ("Shadow Tranformation" -> "Shadow Transformation"), if one is close."""
    import difflib
    names = list(names)
    hit = difflib.get_close_matches(str(text).strip().lower(), [n.lower() for n in names], n=1, cutoff=cutoff)
    return next((n for n in names if n.lower() == hit[0]), None) if hit else None


def canon_abilities(df: pd.DataFrame, names: dict | None = None) -> pd.DataFrame:
    """One spelling per hero ability, so all its lines land in one group: typos (Valve's or yours) and case
    differences become the game's name when one is close, else the spelling most of that hero's lines use."""
    known = (names or {}).get("abilities", {})
    for hero, d in df[df["kind"] == "hero"].groupby("subject"):
        spellings = [a for a in d["ability"].value_counts().index if a]
        fixed = {}
        for a in spellings:
            game = _match_name(a, known.get(hero, [])) or _close_name(a, known.get(hero, []))
            if game is None:                    # not a game name: join a more common close spelling of this hero's
                more = spellings[:spellings.index(a)]           # only the spellings used on more lines
                game = next((b for b in more if b not in fixed and _close_name(a, [b])), None)
            if game and game != a:
                fixed[a] = game
        if fixed:
            idx = d.index[d["ability"].isin(fixed)]
            df.loc[idx, "ability"] = df.loc[idx, "ability"].map(fixed)
    return df


def _nums(s: str) -> list[float]:
    return [float(x) for x in re.findall(NUM, s)]


def judge(text: str) -> tuple[str, str, str, float | None, float | None]:
    """(verdict, why, confidence, from, to) for one change line (subject and ability already removed)."""
    t = text.strip()
    tl = t.lower()
    main = re.sub(r"\([^)]*\)", "", tl)          # parentheticals are explanations, not the change
    if re.search(r"^fixed\b|\bbugs?\b", main):
        return "fix", "wording: fixed", "high", None, None
    if re.search(r"\b(performance|warning effects?|to make it clear|fall through geometry|under the map)\b", main):
        return "fix", "wording: performance / clarity fix", "low", None, None
    if re.search(r"\b(ui|visual|indicator|sounds?|audio|animations?|tooltip|minimaps?|reticle|aim poses|vfx)\b",
                 main):
        return "change", "wording: visual / quality of life", "low", None, None
    if re.search(r"\brework|redesign|\breplaced\b|completely", main):
        return "rework", "wording: rework", "high", None, None
    if re.search(r"\b(gain\w*|bonus\w*|buffs?|stacks?|stolen|steal\w*)\b.*\b(is|are|gets?)? ?(also |now )?removed\b",
                 main):
        return "nerf", "wording: gains / bonus removed", "low", None, None
    if re.search(r"\brefund", main):
        return "buff", "wording: refund", "low", None, None
    if re.search(r"\b(now )?random\b", main):
        return "change", "wording: random", "low", None, None
    if re.search(r"instead of|\bchanged? (from|to)\b", main) and not re.search(rf"from\s*{NUM}", main):
        return "change", "wording: changed / instead of", "low", None, None
    lower_better = any(re.search(p, main) for p in LOWER_BETTER)
    mag_worse = any(re.search(p, main) for p in MAG_WORSE)
    if "gravity" in main:          # more gravity hurts whoever has it, unless it's put on enemies (e.g. Knockdown)
        up = bool(re.search(r"increase|more|higher|adds|heavier|now (also )?increases", main))
        on_enemy = bool(re.search(r"enem|target|debuff|victim", main))
        good = up if on_enemy else not up
        return ("buff" if good else "nerf"), "gravity: more is worse unless on enemies", "low", None, None

    vp = value_parts(t)              # base + scaling, or per-tier values: judged part by part
    if vp:
        return vp["call"], vp["why"], vp["conf"], None, None

    # "X from A to B" (A and B may be ranges like 25-61 or 18m->54m, or quoted bundles: sum them)
    m = re.search(r"\bfrom\b(.+?)\bto\b(.+)$", main) or re.search(rf"({NUM}[^\d]*?)\bto\b(\s*{NUM}.*)$", main)
    if m:
        a_side, b_side = m.group(1), m.group(2)
        # stop B at the next clause ("... to 15 and charged shots from 44 to 48" -> both pairs)
        pairs = re.findall(r"\bfrom\b\s*(.+?)\s*\bto\b\s*(\"[^\"]*\"|\S+)", main)
        if len(pairs) > 1:
            a = sum(sum(_nums(p[0])) for p in pairs)
            b = sum(sum(_nums(p[1])) for p in pairs)
        else:
            a_n, b_n = _nums(a_side), _nums(b_side)
            n = min(len(a_n), len(b_n)) or 1
            a, b = (sum(a_n[:n]), sum(b_n[:n])) if a_n and b_n else (None, None)
        if a is not None and b is not None and a != b:
            raw_up = b > a
            mag_up = abs(b) > abs(a)
            negatives = a < 0 or b < 0
            if lower_better:
                good, why = not raw_up, "numbers: lower is better"
            elif mag_worse:
                good, why = not mag_up, "numbers: bigger is worse"
            else:
                good, why = mag_up, "numbers: higher is better"
            conf = "low" if negatives and not lower_better else "high"
            return ("buff" if good else "nerf"), why, conf, a, b

    lb_word = lower_better or re.search(r"\b(delay|time)\b", main)
    # strong wording first: these phrases decide the line even if it also says "increased" etc.
    if re.search(r"no longer builds from", main):            # loses the component's stats
        return "nerf", "wording: loses a component", "low", None, None
    if re.search(r"now builds from", main):
        return "change", "wording: recipe change", "low", None, None
    nl = re.search(rf"no longer (has|gives|grants|provides)\s*\"?({NUM})?", main)
    if nl:
        if lb_word:                                 # losing a delay is good, losing a reduction of it is bad
            neg = nl.group(2) is not None and float(nl.group(2)) < 0
            return ("nerf" if neg else "buff"), "wording: no longer has (time/delay)", "low", None, None
        return "nerf", "wording: no longer + benefit", "low", None, None
    if re.search(r"no longer (pauses?|interrupt\w*|cancels?|resets?|stops?|slows?|loses?|costs?|penali\w*|"
                 r"destroy\w*|consum\w*)", main):
        return "buff", "wording: no longer + drawback", "low", None, None
    if re.search(r"no longer (scales?|gets?|increases?|appl(y|ies)|deals?|benefits?|affects?|counts?|builds?|"
                 r"works?|stacks?|lifts?|gains?|triggers?|refresh(es)?)", main):
        return "nerf", "wording: no longer + benefit", "low", None, None
    if re.search(r"now stacks?\b", main):
        return "buff", "wording: now stacks", "low", None, None
    if re.search(r"now only|is now required|now requires|now ends|now gets interrupted|gets interrupted|"
                 r"now goes on cooldown|can only|half damage|diminishing|can no longer|no longer be", main):
        return "nerf", "wording: restriction", "low", None, None
    nh = re.search(rf"now (?:also )?(?:has|gives?|grants?|deals?|provides?)\s*({NUM})", main)
    if nh:
        positive = float(nh.group(1)) > 0
        good = (not positive) if lb_word else positive          # "-2s Charge Delay" is good
        return ("buff" if good else "nerf"), "wording: now has +/-", "low", None, None

    # "X increased by 20%" / "Buildup is 35% slower" / "reduced by ~20%"
    up = re.search(rf"\b({UP_WORDS})\b", main)
    down = re.search(rf"\b({DOWN_WORDS})\b", main)
    if (up or down) and not (up and down):
        went_up = bool(up)
        if lower_better:
            good, why = not went_up, "wording: lower is better"
        elif mag_worse:
            good, why = not went_up, "wording: bigger is worse"
        else:
            good, why = went_up, "wording: more is better"
        return ("buff" if good else "nerf"), why, "low", None, None

    if re.search(r"no longer", main):
        return "nerf", "wording: no longer", "low", None, None
    if re.search(r"(now (also )?(grants|gives|applies|scales|increases|works with|deals|counts|heals|pierces|"
                 r"bounces|can|has|returns|benefits?|stacks?|refunds|lets)|can now|now also)", main):
        return "buff", "wording: now also / can now", "low", None, None
    return "unclear", "nothing matched", "low", None, None


def topic_of(change: str, section: str = "", call: str = "") -> str:
    """The topic of a general change line: the first GENERAL_TOPICS pattern found in it; otherwise fixes ->
    "ui & fixes", a line under a named section (e.g. [Items]) -> that section, anything else -> "other"."""
    t = str(change).lower().replace("’", "'")
    for topic, _, _, pattern in GENERAL_TOPICS:
        if re.search(pattern, t):
            return topic
    if str(call).lower() == "fix":
        return "ui & fixes"
    section = str(section or "").strip().lower()
    return section if section and section != "general" else "other"


def fill_topics(df: pd.DataFrame) -> pd.DataFrame:
    """Gives general lines without a topic one (files parsed before topics existed); topics stay lower case."""
    if "topic" not in df.columns:
        df["topic"] = ""
    df["topic"] = df["topic"].fillna("").astype(str).str.strip().str.lower().replace(TOPIC_ALIASES)
    todo = (df["kind"] == "general") & (df["topic"] == "")
    if todo.any():
        df.loc[todo, "topic"] = [topic_of(r["change"], r.get("section", ""), r.get("auto", ""))
                                 for _, r in df[todo].iterrows()]
    return df


def parse_notes(lines: list[str], names: dict) -> pd.DataFrame:
    heroes = names["heroes"]
    items = names["items"]
    rows, section = [], ""
    entries: list[tuple[str, str]] = []
    for ln in lines:
        if not ln:
            continue
        if not re.search(r"[A-Za-z]", ln):
            continue
        sec = re.match(r"^\[\s*(.+?)\s*\]$", ln) or re.match(r"^([A-Za-z][\w &'/-]{1,30}):$", ln)
        if sec:
            section = sec.group(1).lower()
            continue
        if re.match(r"^[-*•]\s+", ln):
            entries.append((section, re.sub(r"^[-*•]\s+", "", ln)))
        elif entries:                                   # wrapped continuation of the previous line
            entries[-1] = (entries[-1][0], entries[-1][1] + " " + ln)
    for i, (section, line) in enumerate(entries):
        subject, rest, kind = "", line, "general"
        m = re.match(r"^([^:]{1,40}):\s*(.+)$", line)
        if m:
            cand = m.group(1).strip()
            hero = _match_name(cand, heroes, prefix_ok=True)
            if section in MODE_SUBJECTS:               # whole section is for another mode (e.g. Street Brawl)
                subject, rest, kind = (hero or cand), m.group(2), "mode"
            elif hero:
                subject, rest, kind = hero, m.group(2), "hero"
            elif cand.lower() in MODE_SUBJECTS:
                subject, rest, kind = cand, m.group(2), "mode"
            elif _match_name(cand, items) or "item" in section or (not items and "general" not in section):
                subject, rest, kind = (_match_name(cand, items) or cand), m.group(2), "item"
        if section in MODE_SUBJECTS:
            kind = "mode"
        ability, change = "", rest
        if kind == "hero":
            parts = re.split(r"\s+-\s+", rest, maxsplit=1)
            known = sorted(names["abilities"].get(subject, []), key=len, reverse=True)
            if len(parts) == 2 and len(parts[0]) <= 40 and not re.search(r"\bfrom\b|\bto\b|%", parts[0]):
                ability, change = parts
            else:
                hit = next((a for a in known if rest.lower().startswith(a.lower() + " ")), None)
                if hit:
                    ability, change = hit, rest[len(hit):].strip()
            known_hit = (_match_name(ability, known) or _close_name(ability, known)) if ability else None
            ability = known_hit or ability
            if re.fullmatch(r"(?i)gun|weapon", ability or ""):
                ability = "Gun"
        tier = re.search(r"\bT([123])\b", change)
        verdict, why, conf, a, b = judge(change)
        if subject.lower() == "knockdown" and "gravity" in change.lower() and verdict in ("buff", "nerf"):
            verdict = "buff" if verdict == "nerf" else "nerf"      # Knockdown's gravity is its whole point
            why += " (flipped: Knockdown)"
        if kind == "hero" and verdict in ("buff", "nerf") and re.search(
                rf"\bagainst (the )?({'|'.join(re.escape(w) for w in subject.split() if len(w) > 2)}|him|her|them)\b",
                change, re.I):
            verdict, why, conf = ("nerf" if verdict == "buff" else "buff"), why + " (flipped: works against the hero)", "low"
        if kind in ("general", "mode") and verdict not in ("fix",):
            verdict, why = ("system", "general change") if kind == "general" else (verdict, why + " (mode only)")
        # the whole line for the topic: "Unstable Rift: ..." / "Permanent Buffs: ..." name it before the colon
        topic = topic_of(line, section, verdict) if kind == "general" else \
            (subject.lower() if kind == "mode" else "")
        rows.append({"id": hashlib.sha1(line.encode()).hexdigest()[:10], "order": i, "section": section,
                     "kind": kind, "subject": subject, "slot": items.get(subject, "") if kind == "item" else "",
                     "ability": ability, "tier": f"T{tier.group(1)}" if tier else "", "change": change.strip(),
                     "from": a, "to": b, "auto": verdict, "why": why, "confidence": conf,
                     "weight": "", "include": "no" if kind == "mode" else "", "note": "", "parser": verdict,
                     "topic": topic, "topic_parser": topic,
                     "parts": (value_parts(change) or {}).get("summary", "")})
    df = pd.DataFrame(rows)
    if len(df):
        tier_moves(df)
        apply_learned(df)
        apply_learned_topics(df)
    if len(df):                     # "Close the Deal" / "Close The Deal": one spelling per hero ability
        first = {}
        for i, r in df.iterrows():
            k = (r["subject"], r["ability"].lower())
            df.at[i, "ability"] = first.setdefault(k, r["ability"])
    return df


TIER_LOST = re.compile(r"^(T[123]) no longer (?:has|gives|grants|provides) (.+)$", re.I)
TIER_GAINED = re.compile(r"^(T[123]) now (?:also )?(?:has|gives|grants|provides) (.+)$", re.I)


def _stat(text: str) -> str:
    """The effect a tier line talks about, numbers and signs removed ("-0.3s Time To Spawn" -> "time to spawn")."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]+", " ", re.sub(NUM + r"[a-z%]*", " ", text.lower()))).strip()


def tier_moves(df: pd.DataFrame) -> None:
    """An effect moving between tiers is ONE change: the lower tier's line gets the call and the other becomes
    "change" (not counted twice). Moving to a higher tier costs more points: nerf. Moving to a lower tier:
    buff (low confidence if the value also changed size)."""
    for (subj, ab), g in df[df["kind"] == "hero"].groupby(["subject", "ability"]):
        lost = [(i, TIER_LOST.match(c)) for i, c in g["change"].items() if TIER_LOST.match(c)]
        gained = [(i, TIER_GAINED.match(c)) for i, c in g["change"].items() if TIER_GAINED.match(c)]
        for i, ml in lost:
            for j, mg in gained:
                if _stat(ml.group(2)) != _stat(mg.group(2)):
                    continue
                t_from, t_to = int(ml.group(1)[1]), int(mg.group(1)[1])
                if t_from == t_to:
                    continue
                a = [abs(float(x)) for x in re.findall(NUM, ml.group(2))]
                b = [abs(float(x)) for x in re.findall(NUM, mg.group(2))]
                shrank = bool(a and b and b[0] < a[0])
                grew = bool(a and b and b[0] > a[0])
                call = "nerf" if t_to > t_from else "buff"
                why = f"tier move T{t_from} -> T{t_to}" + (" (value also shrank: check)" if shrank else
                                                          " (value also grew: check)" if grew else "")
                # the call goes on the lower tier's line (the one players feel first), the other is "change"
                main_i, other_i = (i, j) if t_from < t_to else (j, i)
                df.at[main_i, "auto"] = df.at[main_i, "parser"] = call
                df.at[main_i, "why"] = why
                df.at[main_i, "confidence"] = "low" if (shrank or grew) else "high"
                df.at[other_i, "auto"] = df.at[other_i, "parser"] = "change"
                df.at[other_i, "why"] = f"tier move T{t_from} -> T{t_to} (counted on the other line)"


def patch_dir_for(title: str, published) -> Path:
    when = pd.to_datetime(published, utc=True, errors="coerce")
    day = (when if pd.notna(when) else pd.Timestamp.now(tz="UTC")).strftime("%Y-%m-%d")
    name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "patch"
    return PATCH_ROOT / f"{day}_{name}"


def read_changes_csv(path: Path) -> pd.DataFrame:
    """changes.csv as strings. Copes with a file saved without its header row or without trailing
    empty columns (some spreadsheet apps do that), using the column order recorded at parse time."""
    path = Path(path)
    first = path.read_text().split("\n", 1)[0]
    if "id" in [c.strip() for c in first.split(",")]:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        meta = path.with_name("patch_meta.json")
        order = json.loads(meta.read_text()).get("columns", CSV_ORDER) if meta.exists() else CSV_ORDER
        df = pd.read_csv(path, dtype=str, keep_default_na=False, header=None)
        df.columns = list(order[:df.shape[1]]) + [f"extra_{i}" for i in range(df.shape[1] - len(order))]
    for c in CSV_ORDER:
        if c not in df.columns:
            df[c] = ""
    return df


def text_key(text: str) -> str:
    """A change line with numbers and punctuation removed, so the same wording matches across patches."""
    t = re.sub(NUM, "#", str(text).lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z# ]+", " ", t)).strip()


def apply_learned(df: pd.DataFrame) -> None:
    """Calls you made in earlier reviews, reused for lines worded the same (or almost the same) way."""
    path = PATCH_ROOT / LEARNED
    if not path.exists():
        return
    import difflib
    learned = pd.read_csv(path, dtype=str, keep_default_na=False)
    if learned.empty:
        return
    by_key = {(r.kind, r.key): r for r in learned.itertuples()}
    for i, r in df.iterrows():
        if r["kind"] not in ("hero", "item"):
            continue
        k = text_key(r["change"])
        hit = by_key.get((r["kind"], k))
        how = "same wording"
        if hit is None:
            cands = learned[learned["kind"] == r["kind"]]
            best, score = None, 0.0
            for c in cands.itertuples():
                sc = difflib.SequenceMatcher(None, k, c.key).ratio()
                if sc > score:
                    best, score = c, sc
            if best is not None and score >= 0.9:
                hit, how = best, f"{score:.0%} similar"
        if hit is not None and hit.call != r["auto"]:
            df.at[i, "auto"] = hit.call
            df.at[i, "parser"] = hit.call
            df.at[i, "why"] = f"learned ({how}): {hit.change[:60]}"
            df.at[i, "confidence"] = "low"


def apply_learned_topics(df: pd.DataFrame) -> None:
    """Topics you set in earlier patches, reused for general lines worded the same (or 90%+ similar) way."""
    path = PATCH_ROOT / LEARNED_TOPICS
    if not path.exists():
        return
    import difflib
    learned = pd.read_csv(path, dtype=str, keep_default_na=False)
    if learned.empty:
        return
    by_key = {r.key: r.topic for r in learned.itertuples()}
    for i, r in df[df["kind"] == "general"].iterrows():
        k = text_key(r["change"])
        topic = by_key.get(k)
        if topic is None:
            best, score = None, 0.0
            for c in learned.itertuples():
                sc = difflib.SequenceMatcher(None, k, c.key).ratio()
                if sc > score:
                    best, score = c, sc
            if best is not None and score >= 0.9:
                topic = best.topic
        if topic:
            df.at[i, "topic"] = df.at[i, "topic_parser"] = topic


def learn_topics(patch_dir: Path) -> int:
    """Add this patch's topic corrections (topic differs from topic_parser) to the learned topics."""
    path = Path(patch_dir) / "changes.csv"
    if not path.exists():
        return 0
    df = read_changes_csv(path)
    df["topic"] = df["topic"].str.strip().str.lower()
    fixed = df[(df["kind"] == "general") & (df["topic_parser"] != "") & (df["topic"] != "")
               & (df["topic"] != df["topic_parser"].str.strip().str.lower())]
    rows = pd.DataFrame({"key": fixed["change"].map(text_key), "topic": fixed["topic"],
                         "parser": fixed["topic_parser"], "change": fixed["change"],
                         "patch": Path(patch_dir).name, "id": fixed["id"]})
    lp = PATCH_ROOT / LEARNED_TOPICS
    old = pd.read_csv(lp, dtype=str, keep_default_na=False) if lp.exists() else pd.DataFrame(columns=rows.columns)
    old = old[~((old["patch"] == Path(patch_dir).name) & ~old["id"].isin(rows["id"]))]   # un-corrected since
    allr = pd.concat([old[~old["id"].isin(rows["id"])], rows], ignore_index=True)
    if len(allr) or lp.exists():
        lp.parent.mkdir(parents=True, exist_ok=True)
        allr.to_csv(lp, index=False)
    return len(rows)


def learn_from(patch_dir: Path) -> int:
    """Add this patch's corrections (rows where your call differs from the parser's) to the learned list
    (and its topic corrections to the learned topics)."""
    path = Path(patch_dir) / "changes.csv"
    if not path.exists():
        return 0
    df = read_changes_csv(path)
    df["call"] = np.where(df["verdict"].str.strip() != "", df["verdict"].str.strip().str.lower(), df["auto"].str.lower())
    fixed = df[df["kind"].isin(["hero", "item"]) & (df["parser"] != "") & (df["call"] != df["parser"].str.lower())]
    rows = pd.DataFrame({"key": fixed["change"].map(text_key), "kind": fixed["kind"], "call": fixed["call"],
                         "parser": fixed["parser"], "rule": fixed["why"], "subject": fixed["subject"],
                         "change": fixed["change"], "patch": Path(patch_dir).name, "id": fixed["id"]})
    lp = PATCH_ROOT / LEARNED
    old = pd.read_csv(lp, dtype=str, keep_default_na=False) if lp.exists() else pd.DataFrame(columns=rows.columns)
    old = old[~((old["patch"] == Path(patch_dir).name) & ~old["id"].isin(rows["id"]))]   # un-corrected since
    allr = pd.concat([old[~old["id"].isin(rows["id"])], rows], ignore_index=True)
    lp.parent.mkdir(parents=True, exist_ok=True)
    allr.to_csv(lp, index=False)
    learn_topics(patch_dir)
    return len(rows)


def backup(path: Path, keep: int = 10) -> None:
    """Copy changes.csv to backups/changes_<time>.csv before it's rewritten; keeps the last `keep` copies."""
    import shutil
    bdir = path.parent / "backups"
    bdir.mkdir(exist_ok=True)
    shutil.copy2(path, bdir / f"changes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    for oldb in sorted(bdir.glob("changes_*.csv"))[:-keep]:
        oldb.unlink()


def write_changes(df: pd.DataFrame, out: Path, meta: dict) -> pd.DataFrame:
    """Write changes.csv, keeping your edits from an earlier parse of the same lines (matched by id)."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "changes.csv"
    if path.exists():
        learn_from(out)
        backup(path)
        old = read_changes_csv(path).drop_duplicates("id").set_index("id")
        new_ids = df["id"]
        for col in EDITABLE:
            if col not in old.columns or col not in df.columns:
                continue
            prev = new_ids.map(old[col])
            if col in ("auto", "topic"):
                # your value wins if you changed it from what the parser said back then (older files have no
                # parser column: then any difference from today's parse counts as your edit)
                pcol = "parser" if col == "auto" else "topic_parser"
                prev_parser = new_ids.map(old[pcol]) if pcol in old.columns else pd.Series("", index=df.index)
                legacy = prev_parser.fillna("") == ""
                edited = prev.notna() & (prev != "") & np.where(legacy, prev != df[col], prev != prev_parser)
                df[col] = np.where(edited, prev, df[col])
            else:
                df[col] = np.where(prev.notna() & (prev != "") & (prev != df[col].astype(str)), prev, df[col])
        if "verdict" in df.columns:                  # fold the old override column into auto
            v = df["verdict"].fillna("").str.strip()
            df["auto"] = np.where(v != "", v.str.lower(), df["auto"])
            df = df.drop(columns="verdict")
    first = [c for c in CSV_FIRST if c in df.columns]
    cols = first + [c for c in df.columns if c not in first]
    df[cols].to_csv(path, index=False)
    (out / "patch_meta.json").write_text(json.dumps({**meta, "columns": cols}, indent=2, default=str))
    learn_from(out)
    return df


# --- LOADING FOR CARDS --------------------------------------------------------------
def load_changes(patch_dir: Path) -> tuple[pd.DataFrame, dict]:
    path = Path(patch_dir) / "changes.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = fill_topics(read_changes_csv(path))
    try:
        df = canon_abilities(df, load_names(online=False))
    except Exception:
        df = canon_abilities(df)
    meta = json.loads((Path(patch_dir) / "patch_meta.json").read_text()) if (Path(patch_dir) / "patch_meta.json").exists() else {}
    df = df[df["include"].str.lower() != "no"].copy()
    df["final"] = np.where(df["verdict"].str.strip() != "", df["verdict"].str.strip().str.lower(),
                           df["auto"].str.strip().str.lower())
    df["w"] = pd.to_numeric(df["weight"], errors="coerce").fillna(1.0)
    df["order"] = pd.to_numeric(df["order"], errors="coerce")
    df["pct"] = [change_pct(r) for _, r in df.iterrows()]
    return df.sort_values("order"), meta


PCT_CAP = 100.0         # one change counts at most this much (keeps e.g. 1 -> 5 = "400%" from swamping averages)


def change_pct(r) -> float:
    """Size of one change in %: |to - from| / |from|, or the "by N%" in the text. NaN when the line has no numbers.
    Scaling and tier lines: the average size of the parts that changed (each tier against the same tier before)."""
    vp = value_parts(r.get("change", ""))
    if vp:
        sizes = [abs(p[4]) if p[4] is not None else PCT_CAP for p in vp["parts"] if p[3] != "same"]
        return min(float(np.mean(sizes)), PCT_CAP) if sizes else float("nan")
    a, b = pd.to_numeric(r.get("from"), errors="coerce"), pd.to_numeric(r.get("to"), errors="coerce")
    if pd.notna(a) and pd.notna(b) and a != b:
        pct = abs(b - a) / abs(a) * 100 if a != 0 else PCT_CAP
    else:
        m = re.search(r"\bby\s*~?(\d+(?:\.\d+)?)\s*%", str(r.get("change", "")), re.I)
        if not m:
            return float("nan")
        pct = float(m.group(1))
    return min(pct, PCT_CAP)


def subject_summary(df: pd.DataFrame, kind: str, overall: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per hero (or item): weighted buff and nerf totals, rework flag, net, and the overall call.
    `dir` is the overall direction (+1 buffed, -1 nerfed, 0 mixed / reworked): the sign of net, unless
    overall.csv says otherwise. `closer` is the pinned spot on the closing card (0 = not pinned, -1 = never)."""
    d = df[df["kind"] == kind]
    if d.empty:
        return pd.DataFrame(columns=["subject", "buff", "nerf", "other", "rework", "net", "call", "slot", "dir",
                                     "closer", "net_size", "buff_size", "nerf_size", "buff_avg", "nerf_avg",
                                     "overridden"])
    g = d.groupby("subject", sort=False)
    s = pd.DataFrame({
        "buff": g.apply(lambda x: x.loc[x["final"] == "buff", "w"].sum()),
        "nerf": g.apply(lambda x: x.loc[x["final"] == "nerf", "w"].sum()),
        "other": g.apply(lambda x: x.loc[x["final"].isin(["change", "unclear", "fix"]), "w"].sum()),
        "rework": g.apply(lambda x: (x["final"] == "rework").any()),
        "slot": g["slot"].first(),
        # size = sum of each change's % (times its weight); n_sized = how many changes had numbers
        "buff_size": g.apply(lambda x: (x.loc[x["final"] == "buff", "pct"] * x.loc[x["final"] == "buff", "w"]).sum()),
        "nerf_size": g.apply(lambda x: (x.loc[x["final"] == "nerf", "pct"] * x.loc[x["final"] == "nerf", "w"]).sum()),
        "buff_sized": g.apply(lambda x: x.loc[x["final"] == "buff", "pct"].notna().sum()),
        "nerf_sized": g.apply(lambda x: x.loc[x["final"] == "nerf", "pct"].notna().sum()),
    }).reset_index()
    s["net"] = s["buff"] - s["nerf"]
    s["net_size"] = s["buff_size"] - s["nerf_size"]
    s["buff_avg"] = s["buff_size"] / s["buff_sized"].replace(0, np.nan)
    s["nerf_avg"] = s["nerf_size"] / s["nerf_sized"].replace(0, np.nan)
    s["call"] = np.select(
        [s["rework"], (s["buff"] > 0) & (s["nerf"] == 0), (s["nerf"] > 0) & (s["buff"] == 0),
         (s["buff"] > 0) & (s["nerf"] > 0)],
        ["REWORKED", "BUFFED", "NERFED", np.where(s["net"] > 0, "MIXED, MOSTLY BUFFED",
                                                  np.where(s["net"] < 0, "MIXED, MOSTLY NERFED", "MIXED"))],
        "CHANGED")
    s["dir"] = np.sign(s["net"]).astype(int)
    s["closer"] = 0
    s["overridden"] = False
    if overall is not None and len(overall):
        o = overall[overall["kind"] == kind].set_index("subject")
        for i, r in s.iterrows():
            if r["subject"] not in o.index:
                continue
            row = o.loc[r["subject"]]
            call = str(row.get("overall", "")).strip().lower()
            if call in OVERALL_CALLS:
                s.at[i, "dir"] = OVERALL_CALLS[call][0]
                s.at[i, "call"] = OVERALL_CALLS[call][1]
                s.at[i, "rework"] = call == "rework" or (r["rework"] and call not in ("buff", "nerf"))
                s.at[i, "overridden"] = True
            pin = str(row.get("closer", "")).strip().lower()
            if pin in ("no", "x", "n", "0", "-"):
                s.at[i, "closer"] = -1
            elif pin.isdigit():
                s.at[i, "closer"] = int(pin)
    return s.sort_values(["net", "buff"], ascending=[False, False]).reset_index(drop=True)


# overall.csv: one row per hero / item. "overall" overrides the direction the line counts give (e.g. Apollo:
# more buff lines, but stun -> immobilize makes him nerfed overall; Healbane now stacks: a buff with no numbers).
# "closer": 1-3 pins it to that spot on its side of the closing card, "no" keeps it off.
OVERALL_CALLS = {"buff": (1, "BUFFED"), "nerf": (-1, "NERFED"), "mixed": (0, "MIXED"), "rework": (0, "REWORKED")}
OVERALL_COLS = ["kind", "subject", "auto", "overall", "closer", "buffs", "nerfs", "net_size", "note"]


def read_overall(patch_dir: Path) -> pd.DataFrame | None:
    path = Path(patch_dir) / "overall.csv"
    if not path.exists():
        return None
    o = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "subject" not in o.columns or "kind" not in o.columns:
        print(f"  [!] {path} has no header row (opened from row 2?); ignoring it. Restore it from backups/.")
        return None
    return o


def sync_overall(patch_dir: Path, df: pd.DataFrame) -> Path:
    """(Re)write overall.csv from the current line calls, keeping your overall / closer / note edits."""
    path = Path(patch_dir) / "overall.csv"
    old = read_overall(patch_dir)
    keep = {}
    if old is not None:
        backup(path)
        keep = {(r["kind"], r["subject"]): r for _, r in old.iterrows()}
    rows = []
    for kind in ("hero", "item"):
        summ = subject_summary(df, kind)
        summ = summ[(summ["buff"] + summ["nerf"] + summ["other"] > 0) | summ["rework"]]
        auto = {1: "buff", -1: "nerf"}
        for _, r in summ.sort_values("subject").iterrows():
            prev = keep.get((kind, r["subject"]), {})
            rows.append({"kind": kind, "subject": r["subject"],
                         "auto": "rework" if r["rework"] else auto.get(int(r["dir"]), "mixed" if r["buff"] else "change"),
                         "overall": prev.get("overall", ""), "closer": prev.get("closer", ""),
                         "buffs": f"{r['buff']:g}", "nerfs": f"{r['nerf']:g}",
                         "net_size": f"{r['net_size']:+.0f}%" if r["net_size"] else "",
                         "note": prev.get("note", "")})
    pd.DataFrame(rows, columns=OVERALL_COLS).to_csv(path, index=False)
    return path


# --- CARDS -------------------------------------------------------------------------
# Hero icons show the hero's mood: gloat icon when buffed overall, critical icon when nerfed, base otherwise.
# icon_any picks the variant from a win rate, so these stand-in values select it.
MOOD_WR = {1: 100.0, -1: 0.0}


def _mood(direction) -> float | None:
    """Win-rate stand-in for T.icon_any: +1 (buffed) -> gloat icon, -1 (nerfed) -> critical, else base."""
    try:
        return MOOD_WR.get(int(direction))
    except (TypeError, ValueError):
        return None


def _call_dir(call: str) -> int:
    """BUFFED / MIXED, MOSTLY BUFFED -> 1; NERFED / MIXED, MOSTLY NERFED -> -1; anything else 0."""
    c = str(call).upper()
    return 1 if c.endswith("BUFFED") else -1 if c.endswith("NERFED") else 0


def dates_label(meta: dict) -> str:
    """The patch date(s) for a card: "Nov 26", or for merged patches "Nov 26 & 29" / "Nov 26, 29 & 30" /
    "Nov 30 & Dec 2" (the month written once per run of same-month dates)."""
    days = list(meta.get("patches") or [patch_label(meta, Path(""))])
    days = [d for d in days if d] or [str(meta.get("title") or "")]
    out, month = [], None
    for d in days:
        m = re.match(r"([A-Z][a-z]{2}) (\d{1,2})$", d)
        out.append(m.group(2) if m and m.group(1) == month else d)
        month = m.group(1) if m else None
    return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " & " + out[-1]


def _meta(meta: dict) -> T.ChartMeta:
    label = re.sub(r"\s+", " ", str(meta.get("title") or "Patch")).strip()
    return T.ChartMeta(f"Patch {label}", None, source="Deadlock patch notes")


def _blank_card():
    fig = T.plt.figure(figsize=(T.CARD_IN, T.CARD_IN), dpi=T.DPI, facecolor=T.BG)
    return fig


def _img(path: str | None, size: int, alpha: float = 1.0) -> np.ndarray | None:
    """An icon file as an RGBA array, size x size card px (made at RENDER_SCALE, so it is drawn at real
    pixels by add_icon / _place), aspect kept, centered, faded by alpha."""
    if not path or not Path(path).exists():
        return None
    size = max(int(round(size * T.RENDER_SCALE)), 4)
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2), im)
    arr = np.asarray(canvas).astype(np.float32) / 255
    arr[..., 3] *= alpha
    return arr


def _place(fig, arr: np.ndarray, x_px: float, y_top_px: float, zorder: float = 3) -> None:
    """Draw an image array (already at real pixels) with its top-left corner at card px (x_px, y_top_px)."""
    fig.figimage(arr, xo=int(round(T.dev_px(x_px))), yo=int(round(T.OUT_PX - T.dev_px(y_top_px) - arr.shape[0])),
                 origin="upper", zorder=zorder)


def render_overview(summary: pd.DataFrame, kind: str, meta: dict, progress: float = 1.0,
                    highlight: set[str] | None = None, measure: str = "count",
                    icons: dict | None = None) -> "T.Figure":
    """Every hero (or item) touched by the patch: nerfs as a red bar to the left, buffs green to the right.
    measure="count": bar = number of changes (or their weights). measure="size": bar = total % change."""
    highlight = {h.lower() for h in highlight} if highlight else None
    p_frame = T.ease_out_cubic(T.phase(progress, 0, 0.15))
    p_bars = T.ease_out_cubic(T.phase(progress, 0.15, 0.85))
    size = measure == "size"
    bcol, ncol = ("buff_avg", "nerf_avg") if size else ("buff", "nerf")
    s = summary.copy()
    if size:
        s[[bcol, ncol]] = s[[bcol, ncol]].fillna(0)
        s["net_avg"] = s[bcol] - s[ncol]
        s = s.sort_values(["net_avg", bcol], ascending=[False, False]).reset_index(drop=True)
    nb, nn = int((s["dir"] > 0).sum()), int((s["dir"] < 0).sum())
    what = "HEROES" if kind == "hero" else "ITEMS"
    sub = (f"{len(s)} {what.lower()} changed · {nb} buffed · {nn} nerfed · "
           f"{len(s) - nb - nn} mixed or reworked")
    fig, ax = T.new_table_card()
    T.draw_header(fig, f"{what}: CHANGE SIZE" if size else f"{what}: BUFFS & NERFS", sub, alpha=p_frame)
    T.draw_footer(fig, _meta(meta), alpha=p_frame)
    ncols = 1 if len(s) <= 15 else 2
    per_col = int(np.ceil(len(s) / ncols)) or 1
    row_px = T.table_rows(fig, ax, per_col, header_rows=0.9, footer_rows=0.55)
    vmax = max(float(s[[bcol, ncol]].to_numpy().max()) if len(s) else 1, 1)
    col_w = 1 / ncols
    icon_px = int(np.clip(row_px * 0.78, 22, 54))
    font = T.fit_font_px(s["subject"], col_w * 1000 * (0.30 if ncols == 2 else 0.24), row_px * 0.5,
                         max_px=22, min_px=11 * MIN_FONT_SCALE)
    lab_txt = (lambda v: f"{v:.0f}%") if size else (lambda v: f"{v:g}")  # noqa: E731
    lab_w = max([T.text_px(lab_txt(v), font * 0.85) for v in s[[bcol, ncol]].to_numpy().ravel() if v > 0] or [0]) / 1000
    name_end = (icon_px + 12) / 1000 + max([T.text_px(n, font) for n in s["subject"]] or [0]) / 1000

    def bar_geo(c):
        """(bar centre, half bar length) for column c: the default spot, moved right and shortened when the
        longest name plus a nerf label would otherwise reach the bars."""
        x0 = c * col_w + (0.012 if c else 0)
        bar_c = x0 + col_w * (0.66 if ncols == 2 else 0.62)
        half = col_w * (0.26 if ncols == 2 else 0.30)
        left = x0 + name_end + lab_w + 0.012                 # where the longest nerf bar's label may start
        right = x0 + col_w - (0.012 if ncols == 2 else 0) - lab_w - 0.008
        if bar_c - half < left or bar_c + half > right:
            half = max(min(half, (right - left) / 2), 0.04)
            bar_c = left + half
        return bar_c, half

    for c in range(ncols):
        x0 = c * col_w + (0.012 if c else 0)
        name_x = x0 + (icon_px + 14) / 1000 if kind == "hero" else x0 + 0.02
        bar_c, half = bar_geo(c)
        ax.text(bar_c - half, -0.75, "◀ NERFS", ha="left", va="center", color=T.RED, fontsize=T.px_to_pt(13),
                fontweight="bold", alpha=p_frame)
        ax.text(bar_c + half, -0.75, "BUFFS ▶", ha="right", va="center", color=T.GREEN, fontsize=T.px_to_pt(13),
                fontweight="bold", alpha=p_frame)
        ax.plot([bar_c, bar_c], [-0.45, per_col - 0.5], color=T.DIVIDER, lw=1.2, alpha=p_frame)
    for i, r in s.iterrows():
        c, row = divmod(i, per_col)
        x0 = c * col_w + (0.012 if c else 0)
        bar_c, half = bar_geo(c)
        hl = highlight is None or r["subject"].lower() in highlight
        a = 1.0 if hl else 0.25
        t = T.ease_out_cubic(T.phase(p_bars, i / (len(s) + 2), i / (len(s) + 2) + 0.35))
        if kind == "hero":
            T.add_icon(ax, T.icon_any(r["subject"], icon_px, None, a * p_frame, wr=_mood(r["dir"])), (x0 + icon_px / 2 / 1000 + 0.004, row))
            name_x = x0 + (icon_px + 12) / 1000
        else:
            ic = _img((icons or {}).get(r["subject"]), icon_px, a * p_frame)
            if ic is not None:
                T.add_icon(ax, ic, (x0 + icon_px / 2 / 1000 + 0.004, row))
                name_x = x0 + (icon_px + 12) / 1000
            else:
                ax.scatter([x0 + 0.008], [row], s=60, color=SLOT_COLORS.get(r["slot"], T.NEUTRAL), alpha=a * p_frame)
                name_x = x0 + 0.022
        ax.text(name_x, row, r["subject"], ha="left", va="center", color=T.TEXT, alpha=a * p_frame,
                fontsize=T.px_to_pt(font), fontweight="bold")
        bh = 0.56
        lab = (lambda v: f"{v:.0f}%") if size else (lambda v: f"{v:g}")  # noqa: E731
        if r[ncol] > 0:
            w = half * r[ncol] / vmax * t
            ax.add_patch(T.plt.Rectangle((bar_c - w, row - bh / 2), w, bh, color=T.RED, alpha=0.9 * a, lw=0))
            ax.text(bar_c - w - 0.006, row, lab(r[ncol]), ha="right", va="center", color=T.RED,
                    fontsize=T.px_to_pt(font * 0.85), fontweight="bold", alpha=a * t)
        if r[bcol] > 0:
            w = half * r[bcol] / vmax * t
            ax.add_patch(T.plt.Rectangle((bar_c, row - bh / 2), w, bh, color=T.GREEN, alpha=0.9 * a, lw=0))
            ax.text(bar_c + w + 0.006, row, lab(r[bcol]), ha="left", va="center", color=T.GREEN,
                    fontsize=T.px_to_pt(font * 0.85), fontweight="bold", alpha=a * t)
        if r["rework"]:
            ax.text(bar_c, row, "◆", ha="center", va="center", color=T.GOLD, fontsize=T.px_to_pt(font * 1.1),
                    alpha=a * t, zorder=6)
    note = "avg % change" if size else "number of changes"
    ax.text(0, per_col - 0.5 + 0.45, note + "  ·  ◆ rework" +
            ("  ·  dot = item slot (weapon / vitality / spirit)" if kind == "item" and not icons else ""),
            ha="left", va="center", color=T.TEXT_MUTED, fontsize=T.px_to_pt(13), alpha=p_frame)
    return fig


def opener_groups(summary: pd.DataFrame) -> list[tuple[str, str, list[str]]]:
    """(label, color, heroes) for the opener: buffed (net > 0), nerfed (net < 0), reworked (+ even mixes).
    Heroes that only got bug fixes are left out. Biggest changes first."""
    s = summary[(summary["buff"] + summary["nerf"] > 0) | summary["rework"] | summary["overridden"]].copy()
    s["mag"] = s["net"].abs()
    rew = s[s["rework"] & (s["dir"] == 0)]
    rest = s[~s.index.isin(rew.index)]
    even = rest[rest["dir"] == 0]
    out = [("BUFFED", T.GREEN, list(rest[rest["dir"] > 0].sort_values("mag", ascending=False)["subject"])),
           ("NERFED", T.RED, list(rest[rest["dir"] < 0].sort_values("mag", ascending=False)["subject"]))]
    third = list(rew["subject"]) + list(even["subject"])
    if third:
        out.append(("REWORKED" if even.empty else ("MIXED" if rew.empty else "REWORKED & MIXED"), T.GOLD, third))
    return [g for g in out if g[2]]


CLOSER_TOP = 3              # closer card: this many heroes and items on each side


def closer_picks(summary: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Biggest winners and losers: ranked by the net size of their changes (buff % minus nerf %, the
    patch_*_size cards), with the net number of changes as the tie-breaker."""
    s = summary[summary["closer"] >= 0].copy()
    s["score"] = s["net_size"].fillna(0) + s["net"] * 1e-3

    def side(d: pd.DataFrame, best_first: bool) -> pd.DataFrame:
        pinned = d[d["closer"] > 0].sort_values("closer")
        rest = d[d["closer"] == 0].sort_values("score", ascending=not best_first)
        slots = [None] * n
        for _, r in pinned.iterrows():                 # pins take their spot (or the next free one)
            k = min(int(r["closer"]), n) - 1
            while k < n and slots[k] is not None:
                k += 1
            if k < n:
                slots[k] = r
        fill = iter(r for _, r in rest.iterrows())
        slots = [x if x is not None else next(fill, None) for x in slots]
        return pd.DataFrame([x for x in slots if x is not None])

    return side(s[s["dir"] > 0], True), side(s[s["dir"] < 0], False)


def render_closer(heroes: pd.DataFrame, items: pd.DataFrame, meta: dict, item_icons: dict, progress: float = 1.0,
                  highlight: set[str] | None = None) -> "T.Figure":
    """Closing card: the patch's biggest winners and losers, heroes on top, items below."""
    highlight = {h.lower() for h in highlight} if highlight else None
    p_frame = T.ease_out_cubic(T.phase(progress, 0, 0.12))
    fig = _blank_card()
    T.draw_header(fig, "WINNERS & LOSERS", dates_label(meta),
                  alpha=p_frame)
    T.draw_footer(fig, _meta(meta), alpha=p_frame)
    top = (1 - fig._content_top) * T.CARD_PX + 20
    bottom = (1 - T.FOOTER_LINE_Y) * T.CARD_PX - 14
    x0 = T.MARGIN_X * T.CARD_PX
    col_w = (T.CARD_PX - 2 * x0 - 30) / 2
    sections = [("HEROES", heroes, True)] + ([("ITEMS", items, False)] if len(items) else [])
    sec_h = (bottom - top) / len(sections)
    k, n_all = 0, sum(min(len(d), 2 * CLOSER_TOP) for _, d, _ in sections) or 1
    for si, (label, summ, is_hero) in enumerate(sections):
        if summ is None or summ.empty:
            continue
        wins, losses = closer_picks(summ, CLOSER_TOP)
        y0 = top + si * sec_h
        fig.text(x0 / T.CARD_PX, 1 - y0 / T.CARD_PX, label, color=T.GOLD, fontsize=T.px_to_pt(24),
                 fontweight="bold", va="top", ha="left", alpha=p_frame)
        row_h = (sec_h - 82) / CLOSER_TOP
        icon = int(min(row_h * 0.82, 104))
        for c, (head, rows, color, glyph) in enumerate((("BIGGEST BUFFS", wins, T.GREEN, "▲"),
                                                         ("BIGGEST NERFS", losses, T.RED, "▼"))):
            cx = x0 + c * (col_w + 30)
            fig.text(cx / T.CARD_PX, 1 - (y0 + 40) / T.CARD_PX, f"{glyph} {head}", color=color,
                     fontsize=T.px_to_pt(19), fontweight="bold", va="top", ha="left", alpha=p_frame)
            for j, (_, r) in enumerate(rows.iterrows()):
                t = T.ease_out_cubic(T.phase(progress, 0.12 + 0.8 * k / n_all, 0.12 + 0.8 * k / n_all + 0.15))
                k += 1
                hl = highlight is None or r["subject"].lower() in highlight
                a = t * (1.0 if hl else 0.3)
                yy = y0 + 76 + j * row_h
                arr = T.icon_any(r["subject"], icon, color, a, wr=_mood(1 if c == 0 else -1)) if is_hero else _img(item_icons.get(r["subject"]), icon, a)
                if arr is not None:
                    _place(fig, arr, cx, yy)
                tx = cx + icon + 14
                name_px = T.fit_font_px([r["subject"]], col_w - icon - 18, max_px=26, min_px=14 * MIN_FONT_SCALE)
                fig.text(tx / T.CARD_PX, 1 - (yy + icon * 0.32) / T.CARD_PX, r["subject"], color=T.TEXT,
                         fontsize=T.px_to_pt(name_px), fontweight="bold", va="center", ha="left", alpha=a)
                bits = []
                for col, word in (("buff", "buff"), ("nerf", "nerf")):
                    if r[col]:
                        avg = r[f"{col}_avg"]
                        bits.append(f"{r[col]:g} {word}" + ("s" if r[col] != 1 else "")
                                    + (f" (avg {avg:.0f}%)" if pd.notna(avg) else ""))
                sub = " · ".join(bits)
                if r.get("overridden") or not sub:
                    sub = ("buffed overall" if r["dir"] > 0 else "nerfed overall") + (f" · {sub}" if sub else "")
                fig.text(tx / T.CARD_PX, 1 - (yy + icon * 0.72) / T.CARD_PX, sub, color=color,
                         fontsize=T.px_to_pt(16), va="center", ha="left", alpha=a)
    return fig


def render_opener(summary: pd.DataFrame, meta: dict, types: dict, progress: float = 1.0,
                  highlight: set[str] | None = None) -> "T.Figure":
    """Thumbnail / opener: just the hero icons, big, sorted into BUFFED / NERFED / REWORKED."""
    highlight = {h.lower() for h in highlight} if highlight else None
    p_frame = T.ease_out_cubic(T.phase(progress, 0, 0.15))
    p_icons = T.ease_out_cubic(T.phase(progress, 0.1, 0.9))
    groups = opener_groups(summary)
    fig = _blank_card()
    title = re.sub(r"\s+", " ", f"PATCH {meta.get('title', '')}".upper().replace(" GAMEPLAY UPDATE", "")).strip()
    tpx = T.fit_font_px([title], T.CARD_PX * (1 - 2 * T.MARGIN_X), max_px=62, min_px=34 * MIN_FONT_SCALE)
    t = fig.text(T.MARGIN_X, 0.945, title, color=T.GOLD, fontsize=T.px_to_pt(tpx), fontweight="bold",
                 va="center", ha="left", alpha=p_frame)
    T._mark_header_bottom(fig, t)
    T.draw_footer(fig, _meta(meta), alpha=p_frame)
    top = (1 - fig._content_top) * T.CARD_PX + 26
    bottom = (1 - T.FOOTER_LINE_Y) * T.CARD_PX - 16
    width = T.CARD_PX * (1 - 2 * T.MARGIN_X)
    head_h, gap = 52, 12
    for size in range(170, 39, -2):                    # biggest icons that fit every section
        per_row = max(1, int((width + gap) // (size + gap)))
        need = sum(head_h + int(np.ceil(len(g[2]) / per_row)) * (size + gap) + 18 for g in groups)
        if need <= bottom - top:
            break
    y = top
    k, n_all = 0, sum(len(g[2]) for g in groups)
    for label, color, heroes in groups:
        fig.text(T.MARGIN_X, 1 - y / T.CARD_PX, f"{label}  {len(heroes)}", color=color, fontsize=T.px_to_pt(34),
                 fontweight="bold", va="top", ha="left", alpha=p_frame)
        y += head_h
        for i, h in enumerate(heroes):
            r, c = divmod(i, per_row)
            x = T.MARGIN_X * T.CARD_PX + c * (size + gap)
            yy = y + r * (size + gap)
            tt = T.ease_out_cubic(T.phase(p_icons, k / (n_all + 3), k / (n_all + 3) + 0.25))
            k += 1
            hl = highlight is None or h.lower() in highlight
            a = tt * (1.0 if hl else 0.25)
            if a <= 0:
                continue
            ax = fig.add_axes([x / T.CARD_PX, 1 - (yy + size) / T.CARD_PX, size / T.CARD_PX, size / T.CARD_PX])
            ax._no_fit = True
            ax.imshow(T.icon_any(h, size, color, a, wr=_mood({"BUFFED": 1, "NERFED": -1}.get(label, 0))))
            ax.axis("off")
        y += int(np.ceil(len(heroes) / per_row)) * (size + gap) + 18
    return fig


def _wrap(text: str, size_px: float, width_px: float) -> list[str]:
    """Word-wrap to width_px. Widths are measured once per word (cached) and added up, so laying out
    and paginating a long patch stays fast."""
    space = T._text_w_per_px("a a", False) - T._text_w_per_px("aa", False)
    lines, cur, cur_w = [], [], 0.0
    for w in text.split():
        ww = T._text_w_per_px(w, False)
        add = ww + (space if cur else 0.0)
        if cur and (cur_w + add) * size_px > width_px:
            lines.append(" ".join(cur))
            cur, cur_w = [w], ww
        else:
            cur.append(w)
            cur_w += add
    return lines + ([" ".join(cur)] if cur else [])


# --- change-list cards: layout -----------------------------------------------------
def _head_px(f: float, head_scale: float) -> float:
    return f * HEAD_FONT_SCALE * head_scale


def _icon_px(f: float, head_scale: float) -> int:
    return int(round(_head_px(f, head_scale) * ICON_SCALE))


def _group_h(f: float, head_scale: float) -> float:
    return max(_icon_px(f, head_scale) + 10, _head_px(f, head_scale) * 1.3)


def _row_lines(r: dict, f: float, width_px: float) -> list[str]:
    """Wrapped text of one change: the short label for number lines, the whole sentence otherwise."""
    text = r["label"] if r.get("big") else r["text"]
    return _wrap(text, f, width_px - f * 1.6) if text else []


def _row_h(r: dict, n_lines: int, f: float) -> float:
    h = f * LABEL_GAP * n_lines + f * (ROW_GAP if not r.get("big") else ROW_GAP + 0.35)
    if r.get("big"):
        h += f * BIG_SCALE * 1.08
    if r.get("parts"):                       # the parts' % (and the break-even) under the numbers
        h += f * BIG_SCALE * (PART_DETAIL_TOP - 1.08) + f * PART_DETAIL_SCALE * LABEL_GAP
    return h


def _plan_h(plan, head_scale: float) -> float:
    return sum(_group_h(f, head_scale) if k == "group" else _row_h(r, len(b), f) for k, b, r, f in plan)


def _layout_list(groups: list[tuple[str, list[dict]]], width_px: float, height_px: float, min_font: float = 13,
                 max_font: float = 24, head_scale: float = 1.0):
    """Pick the largest font at which all groups fit; returns (font_px, line plan, fits)."""
    for font in np.arange(max_font, min_font - 0.01, -0.5):
        plan = []
        for gname, rows in groups:
            if gname:
                plan.append(("group", gname, None, font))
            for r in rows:
                plan.append(("row", _row_lines(r, font, width_px), r, font))
        if _plan_h(plan, head_scale) <= height_px:
            return font, plan, True
    return min_font, plan, False


ROW_SECONDS = 0.7           # text cards: each line gets this long on screen before the next one starts ...
ROW_FADE_S = 0.35           # ... of which this much is its fade-in (the rest is the pause before the next line)
INTRO_S = 0.6               # title, icon and footer fade in first


def list_build_s(groups) -> float:
    """Suggested build-in time for a text card: an intro, then ~1s per line."""
    return INTRO_S + ROW_SECONDS * sum(len(rows) for _, rows in groups)


COL_GAP_PX = 36
TWO_COL_MIN_GAIN = 2.0      # two columns only when they allow a font at least this much (px) bigger ...
TWO_COL_MAX_WRAP = 0.25     # ... and wrap at most this share of lines more than one column would
LIST_TOP_PX = {"hero": 12 + HERO_ICON_PX + 18, "other": 136}
LIST_BOTTOM_PX = (1 - T.FOOTER_LINE_Y) * T.CARD_PX - 20
LIST_H_PX = {k: LIST_BOTTOM_PX - v for k, v in LIST_TOP_PX.items()}


def _layout_columns(groups, col_w: float, height_px: float, ncols: int, min_font: float = 13,
                    head_scale: float = 1.0, max_font: float = 24):
    """Like _layout_list, but whole groups (never split) are spread over ncols columns of about equal
    height. Returns (font, [plan per column], fits)."""
    for font in np.arange(max_font, min_font - 0.01, -0.5):
        blocks = []
        for g in groups:
            _, plan, _ = _layout_list([g], col_w, 1e9, font, max_font=font, head_scale=head_scale)
            blocks.append((_plan_h(plan, head_scale), plan))
        target = sum(h for h, _ in blocks) / ncols
        cols, heights = [[]], [0.0]
        for gh, plan in blocks:
            # next column once this one is about its share of the total
            if heights[-1] > 0 and len(cols) < ncols and heights[-1] + gh / 2 > target:
                cols.append([])
                heights.append(0.0)
            cols[-1].extend(plan)
            heights[-1] += gh
        if max(heights) <= height_px:
            return font, cols, True
    return min_font, cols, False


def _extra_lines(plans) -> int:
    """Wrapped lines beyond the first, summed over every change in the plans."""
    return sum(max(len(b) - 1, 0) for plan in plans for k, b, _, _ in plan if k == "row")


def _best_layout(groups, width_px: float, height_px: float, min_font: float, max_font: float,
                 head_scale: float, ncols=1):
    """The layout to draw: ncols is a column count or a tuple of counts to choose from, e.g. (1, 2).
    Picks the one allowing the biggest font; two columns (whole groups per column, so only with 2+
    groups) need to beat one column by TWO_COL_MIN_GAIN px without much more wrapping.
    Returns (ncols, font, [plan per column], col_w, fits)."""
    options = ncols if isinstance(ncols, (tuple, list)) else (ncols,)
    found = []
    for n in options:
        if n > 1 and len(groups) < 2:
            continue
        col_w = (width_px - COL_GAP_PX * (n - 1)) / n
        if n == 1:
            font, plan, fits = _layout_list(groups, col_w, height_px, min_font, head_scale=head_scale,
                                            max_font=max_font)
            plans = [plan]
        else:
            font, plans, fits = _layout_columns(groups, col_w, height_px, n, min_font, head_scale, max_font)
        found.append((n, font, plans, col_w, fits))
    if not found:                               # e.g. only multi-column options for a single group
        return _best_layout(groups, width_px, height_px, min_font, max_font, head_scale, 1)
    best = found[0]
    for cand in found[1:]:
        rows = max(sum(1 for plan in cand[2] for k, *_ in plan if k == "row"), 1)
        # more columns only for short lines: long sentences squeezed into a column wrap into walls of text,
        # so then the card stays one column (and splits into more cards instead)
        if _extra_lines(cand[2]) - _extra_lines(found[0][2]) > TWO_COL_MAX_WRAP * rows:
            continue
        better_fit = cand[4] and not best[4]
        bigger = cand[1] >= best[1] + TWO_COL_MIN_GAIN
        if better_fit or (cand[4] == best[4] and bigger):
            best = cand
    return best


# --- change-list cards: drawing ----------------------------------------------------
FROM_COLOR = "#d9d3c0"      # old value on the big number line
ARROW_COLOR = "#a9a493"


def _readable(color: str, min_lum: float = 0.62) -> str:
    """A lighter version of color for text on the dark background."""
    c = color
    for _ in range(12):
        r, g, b = (np.array(T.rgba(c)[:3]) / 255)
        if 0.2126 * r + 0.7152 * g + 0.0722 * b >= min_lum:
            break
        c = T.blend(c, "#ffffff", 0.18)
    return c


def _call_color(final: str) -> str:
    return VERDICT_STYLE.get(final, VERDICT_STYLE["change"])[1] if final in ("buff", "nerf") else T.GOLD


def _draw_big_values(fig, x_px: float, y_px: float, r: dict, f: float, width_px: float, alpha: float) -> None:
    """'1.25s -> 0.75s  -40%' in the display font: old value cream, new value and % in the call's color."""
    a_s, b_s, tag = r["a"], r["b"], (r.get("tag") or "").strip("()")
    col = _call_color(r["final"])
    colour = {"old": FROM_COLOR, "arrow": ARROW_COLOR, "new": col, "tag": col}.get
    line = [(a_s + " ", "old"), ("→ ", "arrow"), (b_s, "new")]
    big = f * BIG_SCALE
    width = lambda s: _run_w(line, s, True) + (T.display_px(tag, s * PCT_TAG_SCALE) + s * 0.4 if tag else 0)  # noqa: E731
    if width(big) > width_px:
        big = max(f * 1.05, big * width_px / width(big))
    base = 1 - (y_px + big * 0.98) / T.CARD_PX       # baseline
    x = _draw_run(fig, x_px, base, line, big, colour, alpha, display=True)
    if tag:
        _draw_run(fig, x + big * 0.4, base, [(tag, "tag")], big * PCT_TAG_SCALE, colour, alpha * 0.95, display=True)


PART_COLORS = {"buff": T.GREEN, "nerf": T.RED, "same": "#9aa5b1"}
SPACE_EM = 0.3              # width of one space between pieces of a number line, x the font size
PIECE_GAP_EM = 0.09         # extra gap between pieces drawn separately (x the font size): each piece's outline
                            # would otherwise paint over the edge of the piece before it ("/" and "1" in 0.5/1/1.5)
PIECE_GAP_MIN_PX = 4        # ... but at least this (card px): the outline is the same width on small text


def _drawn_w(fig, art, text: str, size: float, display: bool) -> float:
    """Card px width of a text piece as actually rendered (falls back to the font-table estimate). Pieces are
    placed one after another by this, so the next one starts where the last one really ended."""
    try:
        w = T.text_width_frac(fig, art) * T.CARD_PX
        if w and w > 0:
            return w
    except Exception:
        pass
    return T.display_px(text, size) if display else T.text_px(text, size)


def _draw_run(fig, x: float, y_frac: float, pieces, size: float, color_of, alpha: float, display: bool,
              va: str = "baseline", bold_states=()) -> float:
    """Draws (text, state) pieces left to right from card px x. Spaces at either end of a piece become real
    gaps (drawn text loses them), each piece starts where the one before ended. Returns the end x."""
    gap = size * SPACE_EM
    drawn = False
    for txt, st in pieces:
        core = txt.strip()
        x += gap * (len(txt) - len(txt.lstrip()))
        if core and drawn and txt == txt.lstrip():       # touching the piece before: leave room for the outline
            x += max(size * PIECE_GAP_EM, PIECE_GAP_MIN_PX)
        if core:
            drawn = True
            art = T.outlined_text(fig, x / T.CARD_PX, y_frac, core, size, color_of(st), alpha, display=display,
                                  va=va, ha="left", **({"fontweight": "bold"} if st in bold_states else {}))
            x += _drawn_w(fig, art, core, size, display)
        x += gap * (len(txt) - len(txt.rstrip()))
    return x


def _run_w(pieces, size: float, display: bool) -> float:
    """Estimated width of _draw_run's pieces before drawing (for shrinking a line to fit)."""
    meas = T.display_px if display else T.text_px
    return sum(meas(t.strip(), size) + size * SPACE_EM * (len(t) - len(t.strip())) + max(size * PIECE_GAP_EM, PIECE_GAP_MIN_PX)
               for t, _ in pieces)


def _draw_parts(fig, x_px: float, y_px: float, r: dict, f: float, width_px: float, alpha: float) -> None:
    """'23 + 1.8/min -> 18 + 2.0/min' with every new number in its own colour (buff green, nerf red, unchanged
    gray), and under it each part's % change and, for scaling, the break-even point."""
    vp = r["parts"]
    col = lambda st: PART_COLORS.get(st, FROM_COLOR if st in ("sep", "old") else  # noqa: E731
                                     ARROW_COLOR if st == "arrow" else T.TEXT_MUTED)
    line = [(vp["old_text"] + " ", "old"), ("→ ", "arrow")] + list(vp["new_segs"])
    big = f * BIG_SCALE
    if _run_w(line, big, True) > width_px:
        big = max(f * 1.05, big * width_px / _run_w(line, big, True))
    base = 1 - (y_px + big * 0.98) / T.CARD_PX
    _draw_run(fig, x_px, base, line, big, col, alpha, display=True)
    dsize = f * PART_DETAIL_SCALE
    if _run_w(vp["detail_segs"], dsize, False) > width_px:
        dsize *= width_px / _run_w(vp["detail_segs"], dsize, False)
    dy = y_px + f * BIG_SCALE * PART_DETAIL_TOP
    _draw_run(fig, x_px, 1 - dy / T.CARD_PX, vp["detail_segs"], dsize, col, alpha, display=False, va="top",
              bold_states=tuple(PART_COLORS))


def _draw_hero_header(fig, name: str, page: str, sub: str, badge, color: str, ring: str | None, alpha: float) -> None:
    """Stamp (BUFFED / NERFED) top left with the buffs / nerfs summary under it; the hero's name logo right
    of them, right-aligned against the portrait in the top right corner."""
    size = HERO_ICON_PX
    iax = fig.add_axes([1 - T.MARGIN_X - size / T.CARD_PX, 1 - 12 / T.CARD_PX - size / T.CARD_PX,
                        size / T.CARD_PX, size / T.CARD_PX])
    iax._no_fit = True
    iax.imshow(T.icon_any(name, size, ring, alpha, wr=_mood(_call_dir(badge[0]) if badge else 0)))
    iax.axis("off")
    x0 = T.MARGIN_X * T.CARD_PX
    icon_left = T.CARD_PX - x0 - size
    mid_y = 12 + size / 2                              # name centered on the portrait
    # stamp, top left
    stamp_right = x0
    stamp_h = STAMP_PX * 1.8
    right = icon_left - 22
    if badge:
        label, bcol = badge
        # long calls ("MIXED, MOSTLY NERFED") shrink so the name keeps at least NAME_MIN_W_PX
        room_stamp = right - NAME_MIN_W_PX - 30 - x0
        spx_ = min(STAMP_PX, room_stamp / max(T.display_w_per_px(label) + 0.6, 1e-6))
        pad = spx_ * 0.3
        fig.text((x0 + pad) / T.CARD_PX, 1 - (14 + stamp_h / 2) / T.CARD_PX, label, color="#0b1011", alpha=alpha,
                 va="center", ha="left", fontproperties=_dprop(spx_), zorder=5,
                 bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.22", fc=bcol, ec="#05090a", lw=2.5,
                           alpha=alpha))
        stamp_right = x0 + T.display_px(label, spx_) + 2 * pad
    # name logo (or display-font name) between the stamp / summary and the portrait, right-aligned; it gets
    # whatever the summary (at SUMMARY_MIN_GOOD_PX) leaves, but at least NAME_MIN_W_PX
    if page:                                  # card number: small tag in the bottom right corner
        T.outlined_text(fig, 1 - T.MARGIN_X, T.FOOTER_LINE_Y + 14 / T.CARD_PX, page, PAGE_TAG_PX, T.TEXT_MUTED, alpha,
                        va="bottom", ha="right")
    left_block = max(stamp_right - x0, T.text_px(sub, SUMMARY_MIN_GOOD_PX))
    room = max(right - (x0 + left_block + 30), NAME_MIN_W_PX)
    art = T.name_art(name, HERO_NAME_PX, int(room))
    if art is not None:
        a = art.copy()
        a[..., 3] *= alpha
        w, h = a.shape[1] / T.RENDER_SCALE, a.shape[0] / T.RENDER_SCALE      # includes a 10px border
        _place(fig, a, right - w + 10, mid_y - h / 2, zorder=4)
        name_left = right - w + 20
    else:                                     # no logo (e.g. a brand-new hero): the name in the display font
        px = min(HERO_NAME_PX * 0.95, room / max(T.display_w_per_px(name.upper()), 1e-6))
        T.outlined_text(fig, right / T.CARD_PX, 1 - (mid_y + px * 0.36) / T.CARD_PX, name.upper(), px,
                        T.TEXT, alpha, display=True, va="baseline", ha="right", width=4)
        name_left = right - T.display_px(name.upper(), px)
    # summary under the stamp, kept clear of the name
    sy = 14 + stamp_h + 14
    sroom = max(name_left - 20 - x0, 200)
    spx = T.fit_font_px([sub], sroom, max_px=SUMMARY_MAX_PX, min_px=14 * MIN_FONT_SCALE, bold=False)
    T.outlined_text(fig, x0 / T.CARD_PX, 1 - sy / T.CARD_PX, sub, spx, T.TEXT, alpha, va="top", ha="left")


def _dprop(px: float):
    p = T.display_prop().copy()
    p.set_size(T.px_to_pt(px))
    return p


def _draw_plain_header(fig, title: str, sub: str, accent: str | None, alpha: float) -> None:
    x0 = T.MARGIN_X * T.CARD_PX
    tpx = min(TITLE_MAX_PX, (T.CARD_PX - 2 * x0) / max(T.display_w_per_px(title), 1e-6))
    T.outlined_text(fig, x0 / T.CARD_PX, 1 - 76 / T.CARD_PX, title, tpx, _readable(accent) if accent else T.GOLD,
                    alpha, display=True, va="baseline", ha="left", width=4)
    if not sub:                                # topic cards: the title says it all
        return
    spx = T.fit_font_px([sub], T.CARD_PX - 2 * x0, max_px=SUBTITLE_MAX_PX, min_px=14 * MIN_FONT_SCALE, bold=False)
    T.outlined_text(fig, x0 / T.CARD_PX, 1 - 108 / T.CARD_PX, sub, spx, T.TEXT_MUTED, alpha, va="center", ha="left")


def render_list(title: str, sub: str, groups: list[tuple[str, list[dict]]], meta: dict, progress: float = 1.0,
                highlight: set[str] | None = None, icon: str | None = None, ring: str | None = None,
                badge: tuple[str, str] | None = None, group_icons: dict | None = None,
                group_tags: dict | None = None,
                ncols: int = 1, head_scale: float = 1.0, accent: str | None = None,
                min_font: float | None = None, max_font: float = GENERAL_MAX_FONT, bg: str | None = None,
                page: str = "") -> "T.Figure":
    """A card listing changes over a textured background in bg's color. Group headings (abilities, items)
    in the display font with their icons; each change with numbers shows a short label and a big
    "old -> new  %" line, other changes as a sentence. icon= makes it a hero card (name logo, big icon,
    BUFFED/NERFED stamp); otherwise title is drawn in the display font. head_scale > 1: bigger headings
    (item cards); accent colors the title and headings; min_font is the smallest allowed line font."""
    total_s = list_build_s(groups)
    p_frame = T.ease_out_cubic(T.phase(progress, 0, INTRO_S / total_s))
    head, slot = INTRO_S / total_s, ROW_SECONDS / total_s       # progress units: intro, then one slot per line
    row_t = lambda k: T.ease_out_cubic(T.phase(progress, head + k * slot,  # noqa: E731
                                               head + k * slot + slot * ROW_FADE_S / ROW_SECONDS))
    fig = _blank_card()
    T.draw_textured_bg(fig, bg or "#6b5a32", seed=zlib.crc32((icon or title).encode()) % 10_000)
    T.draw_footer(fig, _meta(meta), alpha=p_frame)
    if icon:
        _draw_hero_header(fig, icon, page, sub, badge, bg or T.GOLD, ring, p_frame)
        top_px = LIST_TOP_PX["hero"]
        head_color = _readable(accent or bg or T.GOLD, 0.55)
    else:
        _draw_plain_header(fig, title + (f" {page}" if page else ""), sub, accent, p_frame)
        top_px = LIST_TOP_PX["other"]
        head_color = _readable(accent, 0.5) if accent else T.GOLD
    bottom_px = LIST_BOTTOM_PX
    x0_px = T.MARGIN_X * T.CARD_PX
    width_px = T.CARD_PX - 2 * x0_px
    if os.environ.get("PATCH_DEBUG"):
        print(f"  list area {title[:20]}: {bottom_px - top_px:.0f}px")
    n, font, col_plans, col_w, fits = _best_layout(groups, width_px, bottom_px - top_px,
                                                   (min_font or MIN_LIST_FONT) - 2, max_font, head_scale, ncols)
    if os.environ.get("PATCH_DEBUG"):
        print(f"  {title[:24]}: {n} col, font {font:.1f}px, fits={fits}")
    starts = [(x0_px + c * (col_w + COL_GAP_PX), cp) for c, cp in enumerate(col_plans)]
    width_px = col_w
    k = 0
    for x0_px, plan in starts:
        y = top_px
        for kind, body, r, f in plan:
            if kind == "group":
                gh = _group_h(f, head_scale)
                gx = x0_px
                isz = _icon_px(f, head_scale)
                gi = _img((group_icons or {}).get(body), isz, row_t(k))
                if gi is not None:
                    _place(fig, gi, gx, y + (gh - isz) / 2)
                    gx += isz + f * 0.45
                hpx = _head_px(f, head_scale)
                tags = (group_tags or {}).get(body) or []
                tag_w = 0.0
                if tags:                                       # e.g. "▲ 88%" right-aligned on the heading
                    tpx = f * 0.85
                    tx = x0_px + width_px - 2
                    for txt, tcol in reversed(tags):
                        T.outlined_text(fig, tx / T.CARD_PX, 1 - (y + gh / 2) / T.CARD_PX, txt, tpx, tcol, row_t(k),
                                        va="center", ha="right", fontweight="bold")
                        tx -= T.text_px(txt, tpx) + tpx * 0.6
                    tag_w = x0_px + width_px - tx
                label = body.upper()
                room = width_px - (gx - x0_px) - 6 - tag_w
                hpx = min(hpx, room / max(T.display_w_per_px(label), 1e-6))
                T.outlined_text(fig, gx / T.CARD_PX, 1 - (y + gh / 2 + hpx * 0.36) / T.CARD_PX, label, hpx,
                                head_color, row_t(k), display=True, va="baseline", ha="left")
                y += gh
                continue
            t = row_t(k)                 # one line at a time, each held before the next appears
            k += 1
            hl = highlight is None or (r.get("key") or "").lower() in highlight
            a = t * (1.0 if hl else 0.3)
            glyph, color, _ = VERDICT_STYLE.get(r["final"], VERDICT_STYLE["change"])
            T.outlined_text(fig, (x0_px + f * 0.15) / T.CARD_PX, 1 - (y + f * 0.05) / T.CARD_PX, glyph, f * 0.95,
                            color, a, va="top", ha="left", fontweight="bold")
            tx0 = x0_px + f * 1.6
            txt_color = T.TEXT if r["final"] != "fix" else T.TEXT_MUTED
            if r.get("big"):
                for j, line in enumerate(body):
                    T.outlined_text(fig, tx0 / T.CARD_PX, 1 - (y + j * f * LABEL_GAP) / T.CARD_PX, line, f,
                                    txt_color, a, va="top", ha="left")
                draw = _draw_parts if r.get("parts") else _draw_big_values
                draw(fig, tx0, y + f * LABEL_GAP * len(body) + f * 0.05, r, f, width_px - f * 1.6, a)
            else:
                tag = r.get("tag") or ""
                for j, line in enumerate(body):
                    ly = 1 - (y + j * f * LABEL_GAP) / T.CARD_PX
                    has_tag = bool(tag) and j == len(body) - 1 and line.endswith(tag)
                    main = line[: -len(tag)].rstrip() if has_tag else line
                    art = T.outlined_text(fig, tx0 / T.CARD_PX, ly, main, f, txt_color, a, va="top", ha="left")
                    if has_tag:              # right after the rendered text, colored like the line's call
                        tx = tx0 / T.CARD_PX + (T.text_width_frac(fig, art) if main else 0) + f * 0.3 / T.CARD_PX
                        T.outlined_text(fig, tx, ly, tag, f, _call_color(r["final"]), a, va="top", ha="left",
                                        fontweight="bold")
            y += _row_h(r, len(body), f)
    return fig


def value_change_tag(r) -> str:
    """"(-16.7%)" for a line with numbers (30% -> 25%): the change relative to the old value. "" without numbers,
    from 0, or when the line already says "by N%". Scaling / tier lines show their parts' % on their own line."""
    if value_parts(r.get("change", "")):
        return ""
    a, b = pd.to_numeric(r.get("from"), errors="coerce"), pd.to_numeric(r.get("to"), errors="coerce")
    if pd.isna(a) or pd.isna(b) or a == b or a == 0:
        return ""
    if a < 0 and b <= 0:          # "-32% slow -> -28%": the slow got 12.5% smaller, so -12.5%, not +12.5%
        a, b = -a, -b
    pct = (b - a) / abs(a) * 100
    txt = f"{pct:+.1f}".rstrip("0").rstrip(".")
    return f"({txt}%)"


VALUE_TOKEN = re.compile(r"^([+-]?\d+(?:\.\d+)?(?:%|s|m|x|°)?)(?:\s+(.*))?$")
FROM_TO = re.compile(r"^(?P<label>.*?)\s*\b(?:" + UP_WORDS + "|" + DOWN_WORDS + r"|changed|adjusted)\s+from\s+"
                     r"(?P<a>\S.*?)\s+to\s+(?P<b>[^(,;]+?)\s*(?P<rest>[(,;].*)?\.?$", re.I)


def split_values(text: str) -> tuple[str, str, str] | None:
    """"T3 silence duration increased from 1.25s to 1.75s" -> ("T3 silence duration", "1.25s", "1.75s").
    A unit word after the old value goes into the label ("10% Max HP to 14%" -> "... (Max HP)"); a trailing
    note in brackets too. None when the line doesn't have that shape (it is then shown as a sentence)."""
    m = FROM_TO.match(text.strip())
    if not m:
        return None
    ma, mb = VALUE_TOKEN.match(m["a"].strip()), VALUE_TOKEN.match(m["b"].strip())
    if not ma or not mb:
        return None
    a_s, a_extra = ma[1], (ma[2] or "").strip()
    b_s, b_extra = mb[1], (mb[2] or "").strip()
    if b_extra and b_extra != a_extra:          # "275 to 170 + 3/Boon": the new value has its own extra part
        return None
    if len(a_extra.split()) > 3 or a_extra.startswith("("):   # "3000 (+50/min) to 1500 (+25/min)": keep the sentence
        return None
    if a_s[-1] in "%smx°" and b_s[-1].isdigit():  # "10% to 14" style: carry the unit over
        b_s += a_s[-1]
    label = m["label"].strip().rstrip(":") or "Value"
    label = label[0].upper() + label[1:]
    if a_extra:
        label += f" ({a_extra})"
    rest = (m["rest"] or "").strip().rstrip(".")
    if re.search(r"\bfrom\b.*\bto\b", rest):      # a second change in the same line: keep the sentence
        return None
    if rest:
        label += (" " + rest) if rest.startswith("(") else (" — " + rest.lstrip(",; "))
    return label, a_s, b_s


def merged_chain(r) -> dict | None:
    """A merged line (a stat changed in several patches) as a step-by-step chain for the card:
    "Hero Lifesteal: 75% → 90% (Nov 26) → 70% (Nov 29) → 60% (Nov 30)", plus its net start and end values.
    None for every other line. The CSV keeps the longer wording, which the next merge reads."""
    sp = _stat_parts(r.get("change", ""))
    if not sp:
        return None
    steps, rest = _history(sp[4])
    if not steps:
        return None
    last = re.split(r"\s*\+\s*", str(r.get("patch") or ""))[-1].strip()
    chain = " → ".join([sp[2]] + [f"{v} ({p})" for v, p in steps] + [f"{sp[3]}" + (f" ({last})" if last else "")])
    head = sp[1][:1].upper() + sp[1][1:]
    return {"label": f"{head}: {chain}" + (f" {rest}" if rest else ""), "a": sp[2], "b": sp[3],
            "back": _num(sp[2]) == _num(sp[3])}


def _merged_row(r, row: dict) -> bool:
    """Turns row into the chain form if r is a merged line: net "75% → 60%" as the big numbers with the chain
    as their label; a stat that ended where it started ("back to") is just the chain. True if it was one."""
    mc = merged_chain(r) if BIG_NUMBERS else None
    if not mc:
        return False
    if mc["back"]:
        row.update(text=mc["label"], tag="")
    else:
        row.update(big=True, label=mc["label"], a=mc["a"], b=mc["b"])
    return True


def _row(r) -> dict:
    text = r["change"][0].upper() + r["change"][1:]
    tag = value_change_tag(r) if SHOW_PCT else ""
    row = {"text": f"{text} {tag}" if tag else text, "tag": tag, "final": r["final"], "key": r["ability"]}
    if _merged_row(r, row):
        return row
    vp = value_parts(r["change"]) if BIG_NUMBERS else None
    sv = None if vp else (split_values(r["change"]) if BIG_NUMBERS else None)
    if vp:
        row.update(big=True, label=vp["label"], parts=vp)
    elif sv:
        row.update(big=True, label=sv[0], a=sv[1], b=sv[2])
    return row


SHOW_PCT = True             # hero and item lines end with the % change of the value, colored like the line's call
BIG_NUMBERS = True          # lines with "from X to Y": short label + big "X -> Y" (False = the old one-sentence lines)


LIST_W_PX = T.CARD_PX * (1 - 2 * T.MARGIN_X)


def _paginate(groups: list[tuple[str, list[dict]]], height_px: float, ncols: int = 1,
              keep_groups: bool = False, min_font: float | None = None, head_scale: float = 1.0,
              max_groups: int | None = None) -> list[list[tuple[str, list[dict]]]]:
    """Split into as few cards as possible with every line at MIN_LIST_FONT or larger, then even out
    the cards so the last one isn't a near-empty page in a much bigger font. keep_groups: never split
    one group (e.g. one item) across two cards."""
    mf = min_font or MIN_LIST_FONT
    # a page fits if any allowed column count fits it at the minimum font
    fits0 = lambda page: _best_layout(page, LIST_W_PX, height_px, mf, mf, head_scale, ncols)[4]  # noqa: E731
    fits = lambda page: (max_groups is None or len(page) <= max_groups) and fits0(page)  # noqa: E731
    if keep_groups:
        def greedy(cap_lines: float):
            pages, cur, n = [], [], 0
            for g in groups:
                if cur and (n + len(g[1]) > cap_lines or not fits(cur + [g])):
                    pages.append(cur)
                    cur, n = [], 0
                cur.append(g)
                n += len(g[1])
            return pages + ([cur] if cur else [])
        total = sum(len(g[1]) for g in groups)
        pages = greedy(float("inf"))
        if len(pages) > 1:                    # even out: about the same number of lines on every card
            for slack in (0, 1, 2, 3, 4):
                even = greedy(np.ceil(total / len(pages)) + slack)
                if len(even) == len(pages):
                    return even
        return pages
    total = sum(len(rows) for _, rows in groups)

    def greedy(cap: int):
        pages, cur, n = [], [], 0
        for g, rows in groups:
            for r in rows:
                trial = [(gg, list(rr)) for gg, rr in cur]
                if trial and trial[-1][0] == g:
                    trial[-1][1].append(r)
                else:
                    trial.append((g, [r]))
                if cur and (n >= cap or not fits(trial)):
                    pages.append(cur)
                    cur, n = [(g, [r])], 1
                else:
                    cur, n = trial, n + 1
        return pages + ([cur] if cur else [])

    pages = greedy(total)
    if len(pages) > 1:
        even = greedy(int(np.ceil(total / len(pages))))
        if len(even) == len(pages):
            pages = even
    return pages


def hero_groups_of(df: pd.DataFrame, hero: str, names: dict | None = None) -> list[tuple[str, list[dict]]]:
    """Changes grouped under Base stats, Gun, then each ability in slot order, headed "4: Develop Queen"."""
    d = df[(df["kind"] == "hero") & (df["subject"] == hero)]
    slots = (names or {}).get("slots", {}).get(hero, {})
    order = []
    for _, r in d.iterrows():
        g = r["ability"] or "Base stats"
        if g not in order:
            order.append(g)
    order.sort(key=lambda g: group_sort(g, slots))
    label = lambda g: slot_label(slots.get(g.lower()), g)  # noqa: E731
    return [(label(g), [_row(r) for _, r in d[(d["ability"].replace("", "Base stats")) == g].iterrows()])
            for g in order]


def topic_info(topic: str) -> tuple[str, str, int]:
    """(card title, card name part, position) of a general topic; topics you typed yourself get a title from
    their own words and go after the listed ones, before "ui & fixes" and "other"."""
    topic = (topic or "other").strip().lower()
    topic = TOPIC_ALIASES.get(topic, topic)
    known = {t: (title, name) for t, title, name, _ in GENERAL_TOPICS}
    title, name = known.get(topic, (topic.upper(), re.sub(r"[^a-z0-9]+", "_", topic).strip("_") or "other"))
    if topic == "other":
        title, name = "OTHER CHANGES", "other"
    if topic in TOPIC_ORDER:
        rank = TOPIC_ORDER.index(topic)
    else:
        rank = TOPIC_ORDER.index("ui & fixes") - 0.5
    return title, name, rank


def general_groups(gen: pd.DataFrame) -> list[tuple[str, str, str, list[tuple[str, list[dict]]]]]:
    """General lines as card sets: (card name part, title, subtitle, groups), in TOPIC_ORDER. A topic with
    GENERAL_OWN_CARD_MIN+ lines gets its own cards; smaller ones share "MORE SYSTEM CHANGES", one heading each."""
    by_topic: dict[str, list[dict]] = {}
    for _, r in gen.iterrows():
        row = {"text": r["change"], "final": r["final"] if r["final"] in ("fix",) else "system",
               "key": r["topic"], "tag": value_change_tag(r) if SHOW_PCT else ""}
        merged = _merged_row(r, row)
        if merged and row.get("big") and r["final"] in ("buff", "nerf"):
            row["final"] = r["final"]
        vp = None if merged else (value_parts(r["change"]) if BIG_NUMBERS else None)
        sv = None if (vp or merged) else (split_values(r["change"]) if BIG_NUMBERS else None)
        if merged:
            pass
        elif vp:
            row.update(big=True, label=vp["label"], parts=vp)
        elif sv:
            row.update(big=True, label=sv[0], a=sv[1], b=sv[2],
                       final=r["final"] if r["final"] in ("buff", "nerf") else "change")
        by_topic.setdefault(r["topic"] or "other", []).append(row)
    topics = sorted(by_topic, key=lambda t: topic_info(t)[2])
    own = [t for t in topics if len(by_topic[t]) >= GENERAL_OWN_CARD_MIN]
    small = [t for t in topics if t not in own]
    sets = []
    tail_rank = TOPIC_ORDER.index("ui & fixes")
    for t in own:
        if topic_info(t)[2] >= tail_rank:
            continue
        title, name, _ = topic_info(t)
        sets.append((name, title, "", [("", by_topic[t])]))
    if small:
        heads = [(topic_info(t)[0].title().replace("'S", "'s"), by_topic[t]) for t in small]
        sets.append(("more_changes", "MORE SYSTEM CHANGES", "", heads))
    for t in own:
        if topic_info(t)[2] < tail_rank:
            continue
        title, name, _ = topic_info(t)
        sets.append((name, title, "", [("", by_topic[t])]))
    return sets


def cards(data_dir: Path, **_) -> dict:
    """{name: draw(progress, highlight)} for a patch folder (one with changes.csv)."""
    df, meta = load_changes(data_dir)
    names = load_names(online=False)
    out = {}
    overall = read_overall(data_dir)
    heroes = subject_summary(df, "hero", overall)
    items = subject_summary(df, "item", overall)
    item_icons = names.get("item_icons", {})
    from hero_spotlight import slug
    types = {}
    try:
        weeks = T.week_dirs()
        if weeks:
            hw = pd.read_csv(weeks[-1] / "hero_winrates.csv")
            types = dict(zip(hw["hero_name"], hw["hero_type"].str.lower()))
    except Exception:
        pass
    if len(heroes):
        out["patch_closer"] = (lambda progress=1.0, highlight=None:
                               render_closer(heroes, items, meta, item_icons, progress, highlight))
        out["patch_opener"] = (lambda progress=1.0, highlight=None:
                               render_opener(heroes, meta, types, progress, highlight))
        out["patch_opener"].build_s = OPENER_BUILD_S     # simple title card: don't make the intro wait
        out["patch_heroes"] = (lambda progress=1.0, highlight=None:
                               render_overview(heroes, "hero", meta, progress, highlight))
        out["patch_heroes_size"] = (lambda progress=1.0, highlight=None:
                                    render_overview(heroes, "hero", meta, progress, highlight, measure="size"))
    if len(items):
        out["patch_items"] = (lambda progress=1.0, highlight=None:
                              render_overview(items, "item", meta, progress, highlight, icons=item_icons))
        out["patch_items_size"] = (lambda progress=1.0, highlight=None:
                                   render_overview(items, "item", meta, progress, highlight, measure="size",
                                                   icons=item_icons))
    for _, h in heroes.iterrows():
        name = h["subject"]
        pages = _paginate(hero_groups_of(df, name, names), LIST_H_PX["hero"], ncols=(1, 2), min_font=HERO_MIN_FONT)
        ab_icons = {}
        for ab, path in names.get("ability_icons", {}).get(name, {}).items():
            slot = names["slots"].get(name, {}).get(ab)
            proper = next((a for a in names["abilities"].get(name, []) if a.lower() == ab), ab)
            ab_icons[slot_label(slot, proper)] = path
        color = {"BUFFED": T.GREEN, "NERFED": T.RED, "REWORKED": T.GOLD}.get(h["call"], "#c9b88a")
        plural = lambda n, w: f"{n:g} {w}" + ("" if n == 1 else "s")  # noqa: E731
        avg = lambda v: f" (avg {v:.0f}%)" if pd.notna(v) else ""  # noqa: E731
        sub = " · ".join([f"{plural(h['buff'], 'buff')}{avg(h['buff_avg'])}"] * bool(h["buff"])
                         + [f"{plural(h['nerf'], 'nerf')}{avg(h['nerf_avg'])}"] * bool(h["nerf"])
                         + ["reworked"] * bool(h["rework"]))
        for p, groups in enumerate(pages, 1):
            key = f"patch_hero_{slug(name)}" + (f"_{p}" if len(pages) > 1 else "")
            hcol = names.get("hero_colors", {}).get(name) or T.archetype_color(types.get(name, ""))
            out[key] = (lambda progress=1.0, highlight=None, g=groups, n=name, s=sub, c=color, call=h["call"], pg=p,
                        total=len(pages), gi=ab_icons, hc=hcol:
                        render_list(n.upper(), s, g, meta,
                                    progress, highlight, icon=n, ring=T.archetype_color(types.get(n, "")),
                                    badge=(call, c), group_icons=gi, bg=hc, max_font=HERO_MAX_FONT,
                                    min_font=HERO_MIN_FONT, ncols=(1, 2),
                                    page=f"{pg}/{total}" if total > 1 else ""))
    item_tags = {}
    for _, it in items.iterrows():
        tags = []
        if pd.notna(it["buff_avg"]):
            tags.append((f"▲ {it['buff_avg']:.0f}%", T.GREEN))
        if pd.notna(it["nerf_avg"]):
            tags.append((f"▼ {it['nerf_avg']:.0f}%", T.RED))
        if tags:
            item_tags[it["subject"]] = tags
    if len(items):
        slot_names = {"weapon": "WEAPON", "vitality": "VITALITY", "spirit": "SPIRIT"}
        slot_of = items["slot"].where(items["slot"].isin(list(slot_names)), "")
        for slot in ["weapon", "vitality", "spirit", ""]:
            sub_items = items[slot_of == slot]
            if sub_items.empty:
                continue
            groups = []
            for _, it in sub_items.iterrows():
                d = df[(df["kind"] == "item") & (df["subject"] == it["subject"])]
                groups.append((it["subject"], [{**_row(r), "key": it["subject"]} for _, r in d.iterrows()]))
            pages = _paginate(groups, LIST_H_PX["other"], ncols=(1, 2), keep_groups=True, min_font=ITEM_MIN_FONT,
                              head_scale=ITEM_HEAD_SCALE, max_groups=ITEMS_PER_CARD_MAX)
            nb, nn = int((sub_items["dir"] > 0).sum()), int((sub_items["dir"] < 0).sum())
            label = slot_names.get(slot, "OTHER")
            for p, g in enumerate(pages, 1):
                key = f"patch_items_{slot or 'other'}" + (f"_{p}" if len(pages) > 1 else "")
                out[key] = (lambda progress=1.0, highlight=None, g=g, p=p, total=len(pages), label=label,
                            sub=f"{len(sub_items)} items · {nb} mostly buffed · {nn} mostly nerfed":
                            render_list(f"{label} ITEMS", sub, g, meta,
                                        progress, highlight, group_icons=item_icons, ncols=(1, 2),
                                        bg=SLOT_COLORS.get(label.lower()), page=f"({p}/{total})" if total > 1 else "",
                                        head_scale=ITEM_HEAD_SCALE, accent=SLOT_ACCENT.get(label.lower()),
                                        group_tags=item_tags,
                                        min_font=ITEM_MIN_FONT, max_font=ITEM_MAX_FONT))
    gen = df[df["kind"] == "general"]
    if len(gen):
        for name, title, sub, groups in general_groups(gen):
            gpages = _paginate(groups, LIST_H_PX["other"])
            for p, g in enumerate(gpages, 1):
                key = f"patch_general_{name}" + (f"_{p}" if len(gpages) > 1 else "")
                out[key] = (lambda progress=1.0, highlight=None, g=g, p=p, total=len(gpages), title=title, sub=sub:
                            render_list(title, sub, g, meta, progress, highlight, max_font=TOPIC_MAX_FONT,
                                        page=f"({p}/{total})" if total > 1 else ""))
    for name, draw in out.items():          # text cards reveal line by line: give animate.py their pace
        groups = getattr(draw, "__defaults__", None) and next(
            (d for d in draw.__defaults__ if isinstance(d, list) and d and isinstance(d[0], tuple)), None)
        if groups:
            draw.build_s = list_build_s(groups)
    return out


OVERLAP_SHARE = 0.15        # two texts overlap when they share more than this much of the smaller one's box
TOUCH_PX = 3                # ... or, side by side on one line, are closer than this (output px): their outlines
                            # (not part of the text box) then paint over each other

def find_overlaps(fig, min_share: float = OVERLAP_SHARE) -> list[tuple[str, str, float]]:
    """Texts on a finished card whose boxes overlap: [(text a, text b, share of the smaller box)]. The same
    text drawn twice in the same place (an outline under its fill) doesn't count."""
    try:
        renderer = fig.canvas.get_renderer()
    except Exception:
        return []
    boxes = []
    for t in list(fig.texts) + [t for ax in fig.axes for t in ax.texts]:
        txt = t.get_text().strip()
        if not txt or not t.get_visible() or (t.get_alpha() is not None and t.get_alpha() < 0.05):
            continue
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width > 1 and bb.height > 1:
            boxes.append((txt, bb))
    out, seen = [], set()
    for i, (ta, a) in enumerate(boxes):
        for tb, b in boxes[i + 1:]:
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            same_line = h > 0.6 * min(a.height, b.height)
            if same_line and -TOUCH_PX < w <= 0 and (ta, tb) not in seen:     # side by side, a hair apart
                seen.add((ta, tb))
                out.append((ta, tb, 0.0))
                continue
            if w <= 0 or h <= 0:
                continue
            if ta == tb and abs(a.x0 - b.x0) < 2 and abs(a.y0 - b.y0) < 2:
                continue
            share = w * h / min(a.width * a.height, b.width * b.height)
            key = (ta, tb)
            if share > min_share and key not in seen:
                seen.add(key)
                out.append((ta, tb, share))
    return out


def with_overlap_check(cards_: dict) -> tuple[dict, list]:
    """Wraps every card's draw so the finished card (progress 1) is checked for overlapping text; the problems
    collect in the returned list as (card, text a, text b, share)."""
    problems = []

    def wrap(name, draw):
        def checked(progress=1.0, highlight=None):
            fig = draw(progress, highlight)
            if progress >= 1:
                problems.extend((name, a, b, sh) for a, b, sh in find_overlaps(fig))
            return fig
        if hasattr(draw, "build_s"):
            checked.build_s = draw.build_s
        return checked
    return {n: wrap(n, d) for n, d in cards_.items()}, problems


def insights(data_dir: Path, **_) -> list[Insight]:
    df, meta = load_changes(data_dir)
    out = []
    h = subject_summary(df, "hero", read_overall(data_dir))
    if len(h):
        for _, r in h.head(3).iterrows():
            if r["dir"] > 0:
                out.append(Insight("patch_heroes", "patch_buff", hero=r["subject"], highlight=(r["subject"],),
                                   headline=f"{r['subject']}: {r['call'].lower()} ({r['buff']:g} buffs, {r['nerf']:g} nerfs)",
                                   effect=float(r["net"]), confidence=1.0))
        for _, r in h.iloc[::-1].head(3).iterrows():
            if r["dir"] < 0:
                out.append(Insight("patch_heroes", "patch_nerf", hero=r["subject"], highlight=(r["subject"],),
                                   headline=f"{r['subject']}: {r['call'].lower()} ({r['nerf']:g} nerfs, {r['buff']:g} buffs)",
                                   effect=float(-r["net"]), confidence=1.0))
        for _, r in h[h["rework"]].iterrows():
            out.append(Insight("patch_heroes", "patch_rework", hero=r["subject"], highlight=(r["subject"],),
                               headline=f"{r['subject']} gets a rework", effect=5.0, confidence=1.0))
    return out


# --- CLI ---------------------------------------------------------------------------
def review(patch_dir: Path) -> None:
    shift_warning(patch_dir)
    df = read_changes_csv(Path(patch_dir) / "changes.csv")
    edited = df["parser"].ne("") & df["auto"].ne(df["parser"])
    todo = df[~edited & (df["include"].str.lower() != "no") & df["kind"].isin(["hero", "item"]) &
              ((df["confidence"] == "low") | (df["auto"] == "unclear"))]
    print(f"{len(df)} lines · {int(edited.sum())} corrected by you · {len(todo)} more worth a look "
          f"(low confidence or unclear):\n")
    for _, r in todo.iterrows():
        who = r["subject"] + (f" · {r['ability']}" if r["ability"] else "")
        print(f"  [{r['id']}] {r['auto'].upper():8s} {who}: {r['change']}\n             ({r['why']})")
    counts = df[df["include"].str.lower() != "no"].groupby(["kind", "auto"]).size().unstack(fill_value=0)
    print("\nCalls by kind:\n" + counts.to_string())
    gen = fill_topics(df)
    gen = gen[(gen["kind"] == "general") & (gen["include"].str.lower() != "no")]
    if len(gen):
        print("\nGeneral changes by topic (fix the topic column where it's wrong; "
              f"under {GENERAL_OWN_CARD_MIN} lines = a heading on the shared card):")
        for topic in sorted(gen["topic"].unique(), key=lambda t: topic_info(t)[2]):
            g = gen[gen["topic"] == topic]
            print(f"  {topic:20s} {len(g):3d}   e.g. {g['change'].iloc[0][:70]}")
        other = gen[gen["topic"] == "other"]
        if len(other):
            print("\n  Lines with no topic (\"other\"):")
            for _, r in other.iterrows():
                print(f"    [{r['id']}] {r['change'][:100]}")


def shift_warning(patch_dir: Path) -> None:
    """Spot an `auto` column that got shuffled in a spreadsheet (e.g. one column sorted on its own): your
    calls then disagree with lots of plain numbers-based calls ("Cooldown increased ..." marked buff)."""
    df = read_changes_csv(Path(patch_dir) / "changes.csv")
    sure = df[(df["parser"] != "") & (df["confidence"] == "high") & df["why"].str.startswith("numbers")]
    off = sure[sure["auto"].str.lower() != sure["parser"].str.lower()]
    if len(off) >= 4 and len(off) >= 0.1 * max(len(sure), 1):
        print(f"\n  WARNING: your call differs from a plain numbers-based call on {len(off)} of {len(sure)} lines.")
        print("  If you sorted or pasted the auto column on its own in a spreadsheet, it may be out of line")
        print("  with the change text. Examples:")
        for r in off.head(8).itertuples():
            print(f"    {r.auto:>7s} (parser: {r.parser})  {r.subject}: {r.change[:70]}")
        print()


def lessons() -> None:
    """Which parser rules you override most, with examples: the list to turn into rule fixes."""
    lp = PATCH_ROOT / LEARNED
    if not lp.exists():
        print("No corrections saved yet.")
    else:
        d = pd.read_csv(lp, dtype=str, keep_default_na=False)
        d["rule"] = d["rule"].str.replace(r"^learned.*", "learned from an earlier review", regex=True)
        print(f"{len(d)} corrections across {d['patch'].nunique()} patch(es)\n")
        for rule, g in sorted(d.groupby("rule"), key=lambda x: -len(x[1])):
            print(f"{len(g):3d} x  {rule}")
            for r in g.head(4).itertuples():
                print(f"        {r.parser:>7s} -> {r.call:<7s} {r.subject}: {r.change[:80]}")
    tp = PATCH_ROOT / LEARNED_TOPICS
    if tp.exists():
        d = pd.read_csv(tp, dtype=str, keep_default_na=False)
        if len(d):
            print(f"\n{len(d)} topic corrections (add a keyword to GENERAL_TOPICS for the common ones):\n")
            for (frm, to), g in sorted(d.groupby(["parser", "topic"]), key=lambda x: -len(x[1])):
                print(f"{len(g):3d} x  {frm} -> {to}")
                for r in g.head(3).itertuples():
                    print(f"        {r.change[:90]}")


# --- MERGE: two patches -> one video ------------------------------------------------------------------------
_STAT_FROM_TO = re.compile(rf"^(?P<head>.*?)\s*\b(?:{UP_WORDS}|{DOWN_WORDS}|changed)?\s*\bfrom\s+(?P<a>\S+)\s+to\s+"
                           rf"(?P<b>[^\s,;(]+?)\.?(?P<tail>(?:\s.*)?)$", re.I)
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def patch_label(meta: dict, folder: Path) -> str:
    """"Nov 29" for a patch: the date in its title ("Minor Update - 11-29-2026"), else its post date, else the
    folder's date (2026-11-29_...). A merged folder: all its patches ("Nov 26 + Nov 29")."""
    if meta.get("patches"):
        return " + ".join(str(p) for p in meta["patches"])
    title = str(meta.get("title", ""))
    m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b", title)
    if m:
        return f"{_MONTHS[int(m.group(1)) - 1]} {int(m.group(2))}"
    when = pd.to_datetime(meta.get("published_at"), utc=True, errors="coerce")
    if pd.isna(when):
        m = re.match(r"(\d{4}-\d{2}-\d{2})", Path(folder).name)
        when = pd.to_datetime(m.group(1)) if m else pd.NaT
    return f"{_MONTHS[when.month - 1]} {when.day}" if pd.notna(when) else Path(folder).name


_BACK_TO = re.compile(r"^(?P<head>.*?)\s+back to\s+(?P<b>[^\s,;(]+?)\.?(?P<tail>(?:\s.*)?)$", re.I)
# "(90% after Nov 26, 70% after Nov 29)" / older "(90% after the Nov 26 patch)" / "(was 70% after the Nov 26 patch)"
_HISTORY = re.compile(r"\((?:was )?[^()]*?\bafter (?:the )?[A-Z][a-z]{2} \d{1,2}(?: patch)?(?:, [^()]*?)?\)")
_HIST_ITEM = re.compile(r"(?:was )?(?P<v>[^\s,()]+) after (?:the )?(?P<p>[A-Z][a-z]{2} \d{1,2})(?: patch)?")


def _history(tail: str) -> tuple[list[tuple[str, str]], str]:
    """The (value, patch) steps a merged line already notes, and the rest of its tail without them."""
    steps = []
    for m in _HISTORY.finditer(tail or ""):
        steps += [(h["v"], h["p"]) for h in _HIST_ITEM.finditer(m.group(0))]
    return steps, re.sub(r"\s+", " ", _HISTORY.sub("", tail or "")).strip()


def _stat_parts(text: str):
    """("hero lifesteal", head, from, to, tail) for "Hero Lifesteal reduced from 90% to 70% (...)", else None.
    "Hero Lifesteal back to 90% (...)" (changed, then changed back) counts as from 90% to 90%."""
    m = _STAT_FROM_TO.match(str(text).strip())
    if not m or not m.group("head").strip():
        b = _BACK_TO.match(str(text).strip())
        if not b or not b.group("head").strip():
            return None
        head = b.group("head").strip()
        key = re.sub(r"\s+", " ", re.sub(rf"\b({UP_WORDS}|{DOWN_WORDS}|changed)\b", " ", head.lower())).strip()
        return key, head, b.group("b"), b.group("b"), (b.group("tail") or "").strip()
    head = m.group("head").strip()
    key = re.sub(rf"\b({UP_WORDS}|{DOWN_WORDS}|changed)\b", " ", head.lower())
    return re.sub(r"\s+", " ", key).strip(), head, m.group("a"), m.group("b"), (m.group("tail") or "").strip()


def _num(v: str):
    n = _nums(str(v))
    return n[0] if n else None


def merge_patches(old_dir: Path, new_dir: Path, out: Path | None = None, name: str | None = None) -> Path:
    """One changes.csv for two patches shown in one video: a stat changed in both becomes one line with the
    net change ("Hero Lifesteal increased from 75% to 70% (90% after Nov 26)"); the rest of the newer patch is
    added next to the same hero / item / topic, and its lines are tagged with its date ("patch" column).
    old_dir may itself be a merged folder: merging Nov 26 + Nov 29 with Nov 30 keeps every step
    ("from 75% to 60% (90% after Nov 26, 70% after Nov 29)") and lists all three in patch_meta.json."""
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    rd = lambda d: json.loads((d / "patch_meta.json").read_text()) if (d / "patch_meta.json").exists() else {}
    m_old, m_new = rd(old_dir), rd(new_dir)
    l_old, l_new = patch_label(m_old, old_dir), patch_label(m_new, new_dir)
    old = fill_topics(read_changes_csv(old_dir / "changes.csv"))
    new = fill_topics(read_changes_csv(new_dir / "changes.csv"))
    old["patch"] = old["patch"].where(old["patch"] != "", l_old)
    new["patch"] = new["patch"].where(new["patch"] != "", l_new)
    old["_o"] = pd.to_numeric(old["order"], errors="coerce").fillna(0).astype(float)
    old = old.sort_values("_o").reset_index(drop=True)
    old["_o"] = np.arange(len(old), dtype=float)
    key = lambda r: (r["kind"], r["subject"].strip().lower(), r["ability"].strip().lower())
    merged_log, added = [], []
    extra = []
    new["_n"] = pd.to_numeric(new["order"], errors="coerce")
    for _, nr in new.sort_values("_n").iterrows():
        sp = _stat_parts(nr["change"])
        hit = None
        if sp and nr["kind"] in ("hero", "item", "general"):
            for i, orow in old[old.apply(key, axis=1) == key(nr)].iterrows():
                op = _stat_parts(orow["change"])
                if op and op[0] == sp[0] and _num(op[3]) is not None and _num(op[3]) == _num(sp[2]):
                    hit = (i, op)
                    break
        if hit:
            i, op = hit
            a, mid, b = op[2], op[3], sp[3]
            # every value the stat passed through, each with the patch that set it: "(90% after Nov 26, 70% after
            # Nov 29)". The old line's own patch tag says which patch set its value (a merged line: the last one).
            steps, old_rest = _history(op[4])
            set_by = re.split(r"\s*\+\s*", old.at[i, "patch"] or l_old)[-1]
            steps.append((mid, set_by))
            hist = "(" + ", ".join(f"{v} after {p}" for v, p in steps) + ")"
            _, new_rest = _history(sp[4])
            tail = new_rest or old_rest
            if _num(a) == _num(b):
                text = f"{op[1]} back to {b} {hist}{(' ' + tail) if tail else ''}"
            else:
                na, nb = _num(a), _num(b)
                word = "increased" if nb > na else "reduced"
                text = f"{op[1]} {word} from {a} to {b} {hist}{(' ' + tail) if tail else ''}"
            verdict, why, _conf, fa, fb = judge(text)
            if _num(a) == _num(b):
                verdict, why = "change", "merged: back to where it was"
            elif old.at[i, "auto"] != old.at[i, "parser"] and old.at[i, "auto"] in ("buff", "nerf") \
                    and old.at[i, "parser"] in ("buff", "nerf") and verdict in ("buff", "nerf"):
                verdict = "nerf" if verdict == "buff" else "buff"        # you flipped the old line: keep that sense
                why += " (flipped like your call on the first line)"
            before = old.at[i, "change"]
            old.at[i, "id"] = hashlib.sha1((old.at[i, "id"] + nr["id"]).encode()).hexdigest()[:10]
            for col, val in {"change": text, "from": fa if fa is not None else "", "to": fb if fb is not None else "",
                             "auto": verdict, "parser": verdict, "why": "merged: " + why, "confidence": "low",
                             "parts": (value_parts(text) or {}).get("summary", ""),
                             "patch": " + ".join(dict.fromkeys(re.split(r"\s*\+\s*", old.at[i, "patch"] or l_old)
                                                               + [l_new])),
                             "note": (old.at[i, "note"] + " " if old.at[i, "note"] else "") +
                                     f"merged {old_dir.name} line + {l_new} line {nr['id']}"}.items():
                old.at[i, col] = "" if val is None else str(val)
            merged_log.append((nr, before, text, verdict))
            continue
        # where it goes: after the same hero's ability, the same hero / item, the same general topic
        same = old.apply(key, axis=1) == key(nr)
        if not same.any() and nr["kind"] in ("hero", "item", "mode"):
            same = (old["kind"] == nr["kind"]) & (old["subject"].str.lower() == nr["subject"].lower())
        if not same.any() and nr["kind"] == "general":
            same = (old["kind"] == "general") & (old["topic"] == nr["topic"])
        if not same.any():
            same = old["kind"] == nr["kind"]
        pos = old.loc[same, "_o"].max() if same.any() else len(old)
        r = nr.copy()
        r["_o"] = pos + 0.001 * (1 + sum(1 for e in extra if abs(e["_o"] - pos) < 0.5))
        extra.append(r)
        added.append(r)
    df = pd.concat([old, pd.DataFrame(extra)], ignore_index=True) if extra else old
    df = df.sort_values("_o", kind="stable").reset_index(drop=True)
    df["order"] = np.arange(len(df))
    df = df.drop(columns=[c for c in ("_o", "_n") if c in df.columns])
    for c in CSV_ORDER:
        if c not in df.columns:
            df[c] = ""
    out = Path(out) if out else old_dir.with_name(f"{old_dir.name}+{l_new.lower().replace(' ', '')}")
    meta = {"title": name or f"{str(m_old.get('title', old_dir.name)).strip()} + {l_new}",
            "link": m_new.get("link", ""), "published_at": m_new.get("published_at", m_old.get("published_at", "")),
            "patches": list(dict.fromkeys(list(m_old.get("patches") or [l_old]) + [l_new])), "latest": l_new,
            "sources": [str(old_dir), str(new_dir)]}
    if (old_dir / "overall.csv").exists() and not (out / "overall.csv").exists():   # your overall calls carry over
        out.mkdir(parents=True, exist_ok=True)
        (out / "overall.csv").write_text((old_dir / "overall.csv").read_text())
    df = write_changes(df, out, meta)
    sync_overall(out, load_changes(out)[0])

    print(f"{l_old} + {l_new} -> {out}")
    print(f"\nChanged in both patches ({len(merged_log)}), now one line with the net change:")
    for nr, before, after, verdict in merged_log:
        who = nr["subject"] + (f" · {nr['ability']}" if nr["ability"] else "")
        print(f"  {who}\n      {l_old}: {before}\n      {l_new}: {nr['change']}\n      now:    [{verdict}] {after}")
    print(f"\nOnly in {l_new} ({len(added)}), tagged \"{l_new}\" in the video:")
    for r in added:
        who = r["subject"] or r["topic"]
        print(f"  [{r['auto']:6s}] {who}{(' · ' + r['ability']) if r['ability'] else ''}: {r['change'][:80]}")
    touched = sorted({(r["kind"], r["subject"]) for r in added if r["kind"] in ("hero", "item")} |
                     {(nr["kind"], nr["subject"]) for nr, *_ in merged_log if nr["kind"] in ("hero", "item")})
    if touched:
        print(f"\nCheck overall.csv for these ({l_new} changed them; your {l_old} overall calls were kept):")
        print("  " + ", ".join(s for _, s in touched))
    print(f"\nReview like any patch: python patch_notes.py review {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch notes -> buff / nerf cards")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--latest", action="store_true")
    src.add_argument("--link")
    src.add_argument("--file", type=Path)
    p.add_argument("--name", help="patch name for the folder and card footers (default: post title or file name)")
    p.add_argument("--date", help="YYYY-MM-DD (default: post date, or today for --file)")
    p.add_argument("--out", type=Path, help="patch folder (default: patches/<date>_<name>)")
    r = sub.add_parser("review")
    r.add_argument("patch_dir", type=Path)
    sub.add_parser("lessons", help="rules you override most often, across all reviewed patches")
    mg = sub.add_parser("merge", help="combine two patch folders into one (one video for both)")
    mg.add_argument("old_dir", type=Path)
    mg.add_argument("new_dir", type=Path)
    mg.add_argument("--out", type=Path, help="merged folder (default: <old folder>+<new date>, e.g. ...+nov29)")
    mg.add_argument("--name", help="title for the merged patch (default: old title + new date)")
    c = sub.add_parser("cards")
    c.add_argument("patch_dir", type=Path)
    c.add_argument("--progress", type=float, default=1.0)
    args = ap.parse_args()

    if args.cmd == "parse":
        if args.file:
            post = {"title": args.name or args.file.stem, "link": str(args.file), "content": args.file.read_text(),
                    "published_at": args.date or datetime.now(timezone.utc).date().isoformat()}
        else:
            post = fetch_patch(args.link)
            post["title"] = args.name or post["title"]
            if args.date:
                post["published_at"] = args.date
        names = load_names()
        df = parse_notes(html_to_lines(post["content"]), names)
        if df.empty:
            raise SystemExit("No change lines found (expected lines starting with '- ').")
        out = args.out or patch_dir_for(post["title"], post["published_at"])
        meta = {k: post[k] for k in ("title", "link", "published_at")}
        df = write_changes(df, out, meta)
        print(f"{len(df)} change lines -> {out / 'changes.csv'}")
        review(out)
        sync_overall(out, load_changes(out)[0])
        print(f"\nCorrect the auto column in changes.csv where needed (and overall.csv for whole-hero / item calls"
              f" and closing-card picks), then: python patch_notes.py cards {out}")
    elif args.cmd == "review":
        review(args.patch_dir)
    elif args.cmd == "lessons":
        lessons()
    elif args.cmd == "merge":
        merge_patches(args.old_dir, args.new_dir, args.out, args.name)
    else:
        shift_warning(args.patch_dir)
        backup(args.patch_dir / "changes.csv")
        for old in (args.patch_dir / "graphs").glob("patch_*.png"):     # drop cards a previous run made
            old.unlink()
        learn_from(args.patch_dir)
        sync_overall(args.patch_dir, load_changes(args.patch_dir)[0])
        checked, problems = with_overlap_check(cards(args.patch_dir))
        saved = T.save_cards(checked, args.patch_dir / "graphs", args.progress)
        print(f"Saved {len(saved)} cards to {args.patch_dir / 'graphs'}")
        if problems:
            print(f"\n  [!] Overlapping text on {len({p[0] for p in problems})} card(s):")
            for card, a, b, sh in problems:
                how = f"{sh:.0%} of the smaller one" if sh else "touching: outlines overlap"
                print(f"      {card}: {a[:40]!r} and {b[:40]!r} ({how})")
        else:
            print("  No overlapping text found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
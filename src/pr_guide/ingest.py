"""Turn the raw Wikipedia HTML dumps (landmarks, municipalities) into clean places + chunks.

The raw .txt files hold the *repr* of a bytes object (b'<!DOCTYPE html>...'), so we
undo that first, then keep only the article body: lead paragraphs and sections,
minus references, navboxes and tables.

Outputs:
  data/processed/places.jsonl  one row per place: id, name, kind, lat, lon, summary, tags, url
  data/processed/chunks.jsonl  one row per chunk: chunk_id, place_id, name, kind, section, text
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup

from .config import CHUNK_CHARS, PROCESSED, RAW

SKIP_SECTIONS = {
    "references", "external links", "see also", "notes", "gallery", "further reading",
    "bibliography", "sources", "citations", "footnotes", "notable people",
}

TAG_RULES = {
    "beach": ["beach", "playa", "coast", "snorkel", "surf"],
    "nature": ["forest", "reserve", "refuge", "trail", "waterfall", "river", "bosque", "hiking", "wildlife"],
    "cave": ["cave", "cueva", "cavern", "caverna"],
    "history": ["fort", "castillo", "colonial", "spanish", "historic", "century", "battle", "national register"],
    "museum": ["museum", "museo", "art museum", "gallery", "exhibit"],
    "religion": ["church", "cathedral", "iglesia", "parish", "chapel"],
    "science": ["observatory", "telescope", "radio", "research"],
    "island": ["island", "isla", "cay", "cayo", "islet"],
    "school": ["school", "academy", "academia", "university", "college"],
    "festival": ["festival", "fiesta", "carnival", "parade"],
}


def _decode(raw_text: str) -> str:
    """Undo the bytes repr if present, else return as is."""
    s = raw_text.strip()
    if s.startswith(("b'", 'b"')):
        try:
            return ast.literal_eval(s).decode("utf-8", errors="replace")
        except (ValueError, SyntaxError):
            pass
    return raw_text


def _clean(text: str) -> str:
    text = re.sub(r"\[\d+\]|\[[a-z]\]|\[citation needed\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _coords(soup: BeautifulSoup):
    geo = soup.find(class_="geo")
    if geo:
        m = re.findall(r"-?\d+\.\d+", geo.get_text())
        if len(m) >= 2:
            return float(m[0]), float(m[1])
    return None, None


def _tags(text: str) -> list[str]:
    low = text.lower()
    return [tag for tag, words in TAG_RULES.items()
            if any(re.search(rf"\b{re.escape(w)}", low) for w in words)]


def parse_page(path: Path, kind: str) -> tuple[dict, list[dict]] | None:
    html = _decode(path.read_text(encoding="utf-8", errors="replace"))
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text() if soup.title else path.stem
    name = re.sub(r"\s*-\s*Wikipedia\s*$", "", title).strip()
    body = soup.select_one("#mw-content-text .mw-parser-output") or soup
    for bad in body.select("table, .navbox, .reflist, .references, sup.reference, .mw-editsection, style, .hatnote, .thumb, figure"):
        bad.decompose()

    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for el in body.find_all(["h2", "h3", "p", "ul"], recursive=True):
        if el.name in ("h2", "h3"):
            sections.append((_clean(el.get_text()), []))
        elif el.name == "p":
            t = _clean(el.get_text())
            if len(t) > 40:
                sections[-1][1].append(t)
        elif el.name == "ul" and el.find_parent(["ul", "nav"]) is None and el.find_parent(class_="mw-parser-output") is not None:
            items = [_clean(li.get_text()) for li in el.find_all("li", recursive=False)]
            items = [i for i in items if 15 < len(i) < 300]
            if items and sections[-1][0].lower() not in SKIP_SECTIONS:
                sections[-1][1].append("; ".join(items[:15]))

    sections = [(h, ps) for h, ps in sections if ps and h.lower() not in SKIP_SECTIONS]
    if not sections:
        return None

    lead = " ".join(sections[0][1])
    lat, lon = _coords(soup)
    canonical = soup.find("link", rel="canonical")
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    place_id = re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")
    place = {
        "id": place_id,
        "name": name,
        "kind": kind,
        "lat": lat,
        "lon": lon,
        "summary": lead[:700],
        "tags": _tags(name + " " + lead),
        "url": canonical["href"] if canonical else None,
    }

    chunks, n = [], 0
    for heading, paras in sections:
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) > CHUNK_CHARS:
                chunks.append((heading, buf))
                buf = ""
            buf = (buf + " " + p).strip()
        if buf:
            chunks.append((heading, buf))
    rows = []
    for heading, text in chunks:
        rows.append({
            "chunk_id": f"{place_id}#{n}",
            "place_id": place_id,
            "name": name,
            "kind": kind,
            "section": heading,
            # prefix the place name so a chunk is retrievable on its own
            "text": f"{name} ({heading}): {text}",
        })
        n += 1
    return place, rows


def main(raw_dir: Path = RAW) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    places, chunks = [], []
    for kind, sub in (("landmark", "landmarks"), ("municipality", "municipalities")):
        files = sorted((raw_dir / sub).glob("*.txt"))
        for f in files:
            parsed = parse_page(f, kind)
            if parsed:
                place, rows = parsed
                places.append(place)
                chunks.extend(rows)
        print(f"{sub}: {len(files)} files")
    # de-duplicate places that appear twice under different file names
    seen, uniq = set(), []
    for p in places:
        if p["id"] not in seen:
            seen.add(p["id"])
            uniq.append(p)
    chunks = [c for c in chunks if c["place_id"] in seen]
    with open(PROCESSED / "places.jsonl", "w", encoding="utf-8") as f:
        for p in uniq:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(PROCESSED / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with_coords = sum(p["lat"] is not None for p in uniq)
    print(f"places: {len(uniq)} ({with_coords} with coordinates), chunks: {len(chunks)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW, help="folder holding landmarks/ and municipalities/")
    main(ap.parse_args().raw)

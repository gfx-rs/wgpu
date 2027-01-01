"""The conversion of a PDF to text.

pdfplumber gives the text and the tables. Most of the code here repairs the text of TeX PDFs, such
as the Khronos specs: glyphs with no text, underscores that are lines, sideways tables, exponents,
subscripts, footnote marks and hyphens. A fraction loses its bar.
"""

import io
import re
from collections import Counter, defaultdict
from itertools import pairwise

from agent_docs import progress

# A gap wider than this part of the font size is a space. The Khronos PDFs have narrow spaces.
PDF_SPACE = 0.15
# The tolerances to try for the rules of a table. With 3, the default, the double rules of Metal
# give empty rows and columns. With 5, a few pages lose text. The first wins a tie.
SNAPS = (5, 3)
# A small character after one of these is a part of a fraction, not an exponent or a subscript.
OPENERS = set("|([{⌊⌈√∂×=+−·/")
# The text of glyphs that a font gives no text or a private character, by the first four letters of
# the name of the font.
GLYPHS = {
    "wasy": {"(cid:8)": "yes"},
    "CMMI": {"(cid:15)": "ε"},
    "CMSY": {
        **{"(cid:13)": "©", "(cid:28)": "≪", "(cid:29)": "≫", "(cid:48)": "′", "(cid:54)": "≠"},
        **{"(cid:98)": "⌊", "(cid:99)": "⌋", "(cid:100)": "⌈", "(cid:101)": "⌉", "(cid:107)": "‖"},
    },
    # The brackets of formulas: the sizes of one bracket follow each other. A tall bracket has
    # parts, of which only the first (0xF8F1 to 0xF8F4 for a brace) leaves a space.
    "CMEX": {
        **{f"(cid:{n})": c for n, c in enumerate("()[]⌊⌋⌈⌉{}")},
        **{f"(cid:{n})": c for n, c in enumerate("()()[]⌊⌋⌈⌉{}", 16)},
        **{f"(cid:{n})": c for n, c in enumerate("[]⌊⌋⌈⌉", 104)},
        **{f"(cid:{n})": "√" for n in range(112, 116)},
        **{"(cid:12)": "|", "(cid:13)": "‖", "(cid:14)": "/", "(cid:30)": "/", "(cid:40)": "{"},
        **{"(cid:80)": "∑", "(cid:88)": "∑"},
        **{chr(n): " " if 0xF8F1 <= n <= 0xF8F4 else "" for n in range(0xF8E5, 0xF8FF)},
    },
    # OpenSymbol, the font of the formulas of GLSL ES 3.00.
    "Open": {
        **{"\ue083": "+", "\ue085": ">", "\ue08d": "√", "\ue09e": "(", "\ue09f": ")"},
        **{"\ue0ba": "δ", "\ue0c6": "π"},
    },
}


def _font(c: dict) -> str:
    """The name of the font of a character, without the tag of a subset."""
    return c["fontname"].rpartition("+")[2]


def _views(page):
    """Yield a page, or if it has sideways text, the page and then the page turned by 90 degrees,
    each with only its upright text. A sideways table can have an upright caption."""
    from pdfplumber.page import Page

    if all(c["upright"] for c in page.chars):
        yield page
        return
    for rotate in (0, 90):
        page.page_obj.rotate = rotate
        view = Page(page.pdf, page.page_obj, page.page_number, page.initial_doctop)
        if any(c["upright"] for c in view.chars):
            yield view.filter(lambda o: o["object_type"] != "char" or o["upright"])


def _is_background(o: dict) -> bool:
    white = o.get("non_stroking_color") == (1, 1, 1)
    return o["object_type"] == "rect" and white and not o.get("stroke")


def _repair(page):
    """Return a page with the text of `GLYPHS`, the underscores that are lines, and `_scripts`."""
    # The white background of inline code is not a table. Some PDFs print bold text twice.
    page = page.filter(lambda o: not _is_background(o)).dedupe_chars()
    chars = page.chars
    for c in chars:
        font = _font(c)[:4]
        c["text"] = GLYPHS.get(font, {}).get(c["text"], c["text"])
        if font == "wasy":
            # The font gives a wrong height, which puts the mark in the next row.
            c["bottom"] = page.height - c["matrix"][5]
            c["top"] = c["bottom"] - c["size"]
    _scripts(chars)
    ends = defaultdict(list)
    for c in chars:
        ends[int(c["x1"])].append(c)
    for line in page.lines:
        if line["height"] < 0.1 and line["width"] < 6:
            x = line["x0"]
            for c in ends[int(x - 1)] + ends[int(x)] + ends[int(x + 0.5)]:
                if -0.5 < x - c["x1"] < 1 and 0 < c["bottom"] - line["top"] < 4:
                    chars.append(c | {"text": "_", "x0": x, "x1": line["x1"]})
                    break
    return page


def _scripts(chars: list[dict]) -> None:
    """Merge each run of small characters into its first one, on the line of the larger character
    before it: `^(...)` if raised, `_x` or `_(...)` if lowered, `[^...]` for a footnote mark."""
    base = last = kind = None
    tex = any(_font(c).startswith("CM") for c in chars)
    run, drop = [], set()

    def end() -> None:
        if not run:
            return
        first, text = run[0], run[0]["text"]
        for a, b in pairwise(run):
            text += " " * (b["x0"] - a["x1"] > PDF_SPACE * a["size"]) + b["text"]
        spaced = first["x0"] - base["x1"] > PDF_SPACE * base["size"]
        # A footnote mark is in the text font of TeX. In other PDFs, it comes after a space.
        if kind == "^" and (_font(first).startswith("Nimbus") or (spaced and not tex)):
            first["text"] = f"[^{text}]"
        else:
            first["text"] = f"_{text}" if kind == "_" and len(text) == 1 else f"{kind}({text})"
        first |= {k: base[k] for k in ("top", "bottom", "doctop")} | {"x1": run[-1]["x1"]}
        drop.update(id(c) for c in run[1:])

    for c in [*chars, None]:
        if c and c["text"].isspace():
            continue
        now = None
        if c and last and c["size"] < 0.85 * base["size"] and base["text"] not in OPENERS:
            # A subscript can stand below a superscript, so its place can follow the base.
            gap = max(3, 0.3 * base["size"])
            near = any(-1 < c["x0"] - x["x1"] < gap for x in (last, base))
            raised = base["bottom"] - c["bottom"]
            if near and 0.25 * c["size"] < raised < base["size"]:
                now = "^"
            elif near and 0.02 < -raised / c["size"] < 0.6 and _font(base).startswith("CM"):
                now = "_"
        if now is None or now != kind:
            end()
            run, kind = [], now
        if now:
            run.append(c)
        else:
            base = c
        last = c
    chars[:] = [c for c in chars if id(c) not in drop]


def _join(text: str) -> str:
    """Join words that a hyphen splits at the end of a line, also in a cell. The hyphen stays in a
    range such as `8.10- 8.11`, and if the joined word is new to the text and has no `_`."""
    words = set(re.findall(r"\w+", text))

    def join(match: re.Match) -> str:
        start, gap, end = match.groups()
        rest = end.rstrip(",.;:)")
        word = start + rest
        plain = min(len(start), len(rest)) > 1 and not (start[-1].isdigit() or end[0].isdigit())
        if start.endswith("_") or (plain and (word in words or ("_" in start and word.isupper()))):
            # The rest of the word goes to the first line.
            return start + end + gap
        return match[0]

    text = re.sub(r"(\w+)-(\n)(\w+[,.;:)]*) ?", join, text)
    return re.sub(r"(\w+)-( )(\w+)", lambda m: join(m).removesuffix(" "), text)


def _region(page, top: float, bottom: float) -> list[str]:
    """The lines of a page from `top` to `bottom`."""
    if bottom <= top:
        return []
    region = page.crop((0, top, page.width, bottom))
    return (region.extract_text(x_tolerance_ratio=PDF_SPACE) or "").splitlines()


def _lines(page, snap: float) -> list[str]:
    """The lines of a page, with one line for each table row. Rules of a table that are at most
    `snap` apart are one rule."""
    out, top = [], 0.0
    tables = page.find_tables({"snap_tolerance": snap})
    for table in sorted(tables, key=lambda t: t.bbox[1]):
        rows = table.extract(x_tolerance_ratio=PDF_SPACE)
        if not any(cell and cell.strip() for row in rows for cell in row):
            continue
        out += _region(page, top, max(table.bbox[1], top))
        out += [" | ".join(" ".join((c or "").split()) for c in row) for row in rows]
        top = max(top, min(table.bbox[3], page.height))
    return out + _region(page, top, page.height)


def _page(page) -> list[str]:
    """The lines of a page with the `SNAPS` value that loses the least text and splits the fewest
    words."""
    words = Counter(w["text"] for w in page.extract_words(x_tolerance_ratio=PDF_SPACE))
    chars = Counter("".join(words.elements()))

    def lost(lines: list[str]) -> tuple[int, int]:
        found = " ".join(lines).split()
        return (chars - Counter("".join(found))).total(), (words - Counter(found)).total()

    return min((_lines(page, snap) for snap in SNAPS), key=lost)


def text(data: bytes) -> str:
    """Return the text of a PDF, with a line `[page N]` before each page and each table row on one
    line."""
    import pdfplumber

    out = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for n, original in enumerate(pdf.pages, 1):
            out.append(f"[page {n}]")
            for view in _views(original):
                out += _page(_repair(view))
            # Without this, pdfplumber keeps the objects of each page: 2.7 GB for the GL spec.
            original.close()
            progress.count(n, len(pdf.pages), f"{n}/{len(pdf.pages)} pages")
    # TeX makes `≠` of a stroke and a `=`.
    return _join("\n".join(out).replace("≠=", "≠")) + "\n"

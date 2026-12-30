"""The conversion of a KaTeX formula, a tree of HTML `span`s, to one line of text.

KaTeX places the parts of a fraction, a script or a table with CSS, and their order in the HTML is
not the reading order. A `span` with the class `vlist` holds such parts, each with its height.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field

# The operators that can have a column of their own in a list of equations.
OPERATORS = set("=×+∗<≤")


@dataclass
class Span:
    classes: set[str]
    style: str = ""
    parts: list["Span | str"] = field(default_factory=list)

    def find(self, name: str) -> "Span | None":
        """Return the first span with the class `name`: this one, or one inside it."""
        if name in self.classes:
            return self
        inner = (part.find(name) for part in self.parts if isinstance(part, Span))
        return next(filter(None, inner), None)

    def rows(self) -> list["Span"]:
        """Return the parts of the first `vlist`, from top to bottom."""
        found = self.find("vlist")
        return sorted(found.parts, key=Span.top) if found else []

    def top(self) -> float:
        """Return the height of a part of a `vlist`: its `top` plus the height of its strut."""
        style = self.style + "".join(p.style for p in self.parts[:1] if isinstance(p, Span))
        return round(sum(map(float, re.findall(r"\b(?:top|height):(-?[\d.]+)em", style))), 2)


def line(formula: Span) -> str:
    text = re.sub(r"\s+", " ", _text(formula)).strip()
    # KaTeX draws `≠` as a stroke over a `=`.
    return text.replace("\ue020=", "≠")


def _text(span: Span | str) -> str:
    if isinstance(span, str):
        return span
    # LaTeX aligns columns with invisible text.
    if "transparent" in span.style:
        return ""
    if "mspace" in span.classes:
        return " "
    if "sqrt" in span.classes:
        return f"sqrt({''.join(map(_text, span.rows()))})"
    if "mfrac" in span.classes:
        parts = [text for row in span.rows() if (text := _text(row).strip())]
        # With no line it is two rows below a sum.
        return "/".join(map(_group, parts)) if span.find("frac-line") else ", ".join(parts)
    if "msupsub" in span.classes:
        parts = [text for row in span.rows() if (text := _text(row).strip())]
        # Only a list with a part below the line has `vlist-t2`.
        marks = "^_" if len(parts) == 2 else "_" if "vlist-t2" in span.parts[0].classes else "^"
        return "".join(map(_script, marks, parts))
    if "op-limits" in span.classes:
        rows = span.rows()
        n = [bool(row.find("mop")) for row in rows].index(True)
        below = "".join(_script("_", _text(row)) for row in rows[n + 1 :])
        return _text(rows[n]) + below + "".join(_script("^", _text(row)) for row in rows[:n]) + " "
    if "mtable" in span.classes:
        return _table(span)
    if "mult" in span.classes:
        # A delimiter that is drawn from more than one piece: only a brace has text.
        if span.find("delimsizinginner"):
            return "{"
        return "|" if any("width:0.333em" in row.parts[1].style for row in span.rows()) else "[]"
    text, script = "", False
    for part in span.parts:
        more = _text(part)
        # Without a space, a letter after `x_i` would look like a part of the subscript.
        text += " " + more if script and more[:1].isalnum() else more
        script = isinstance(part, Span) and part.find("msupsub") and re.search(r"[_^]\w$", more)
    if "minner" in span.classes:
        text = text.replace("[]", "[", 1).replace("[]", "]")
        # The brace of a list of cases has no closing brace.
        return text + "}" * (text.count("{") > text.count("}"))
    return text


def _table(span: Span) -> str:
    """The rows of a matrix, a list of cases or some aligned equations, with `;` between them."""
    # A column can lack its last cells. The cells of a row have the same height.
    rows, gap = defaultdict(str), " "
    for part in span.parts:
        if "arraycolsep" in part.classes:
            gap = ", "
            continue
        for cell in part.rows():
            if text := _text(cell).strip().removesuffix(","):
                row = rows[cell.top()]
                equation = text in OPERATORS or row[-1:] in OPERATORS
                rows[cell.top()] += (" " if equation else gap) * bool(row) + text
        # The two columns of a pair have no space between them: they are one equation.
        gap = " "
    return "; ".join(rows[top] for top in sorted(rows))


def _group(text: str) -> str:
    """Put parentheses around a part of a fraction, unless it is one number or name."""
    return text if re.fullmatch(r"[\d.]+|[^\W\d_]+(_\w)?", text) else f"({text})"


def _script(mark: str, text: str) -> str:
    text = text.strip()
    if text == "′":
        return text
    return mark + (text if len(text) == 1 else f"({text})")

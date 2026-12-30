import pytest

from agent_docs import markup


def span(classes, *parts, top=None, style=""):
    style += f"top:{top}em;" if top else ""
    return f'<span class="{classes}" style="{style}">{"".join(parts)}</span>'


def stack(*rows, below=True):
    """Build a `vlist` from `(height, text)` rows. One with a part below the line has a second,
    empty `vlist`."""
    parts = [span("", span("pstrut"), text, top=top) for top, text in rows]
    second = span("vlist-r", span("vlist", "<span></span>")) if below else ""
    one = span("vlist-r", span("vlist", *parts))
    return span("vlist-t vlist-t2" if below else "vlist-t", one, second)


def fraction(over, under, line="frac-line"):
    return span("mfrac", stack((-2.6, under), (-3.2, span(line)), (-3.4, over)))


def script(*rows, below=True):
    return span("msupsub", stack(*rows, below=below))


def delimiter(kind="", width=0.667):
    piece = span(kind, "⎩⎨⎧" if kind else "", style=f"width:{width}em;")
    return span("mopen", span("delimsizing mult", stack((-1.5, piece))))


def column(*rows, strut=3):
    """A column of a table, with its heights from the bottom of the strut."""
    parts = [
        span("", span("pstrut", style=f"height:{strut}em;"), t, top=h - strut) for h, t in rows
    ]
    return span("col-align-l", span("vlist-t", span("vlist-r", span("vlist", *parts))))


def table(*parts):
    return span("mtable", *parts)


SUM = stack((-1.9, "i=1"), (-3.05, span("mop op-symbol", "∑")), (-4.3, "n"))
GAP = span("arraycolsep")
CASES = table(column((-3, "1,"), (-2, "x"), (-1, "0,")), GAP, column((-3, "a"), (-1, "b")))


@pytest.mark.parametrize(
    ("formula", "text"),
    [
        (fraction("1", "w"), "1/w"),
        (fraction("a+b", "2" + script((-2.5, "s"))), "(a+b)/(2_s)"),
        (fraction("i", "j", line="none"), "i, j"),
        ("2" + script((-3.1, "−7"), below=False), "2^(−7)"),
        ("x" + script((-2.5, "i")), "x_i"),
        ("x" + script((-2.4, "i"), (-3.1, "2")), "x^2_i"),
        ("x" + script((-3.1, "′"), below=False), "x′"),
        (span("mord sqrt", stack((-3, "n+1"), (-2.9, span("hide-tail")))), "sqrt(n+1)"),
        (span("mop op-limits", SUM) + "a", "∑_(i=1)^n a"),
        (span("minner", delimiter("delimsizinginner"), CASES), "{1, a; x; 0, b}"),
        (span("minner", delimiter(), CASES, delimiter()), "[1, a; x; 0, b]"),
        (span("minner", delimiter(width=0.333), "x", delimiter(width=0.333)), "|x|"),
        # Pairs of columns are equations. The struts of two columns can differ.
        (
            table(column((-2, "x"), (-1, "y")), column((-2, "=1"), (-1, "=2"), strut=3.75))
            + table(column((-1, "a")), column((-1, "=b")), GAP, column((-1, "if c"))),
            "x =1; y =2a =b, if c",
        ),
        (table(column((-1, "a")), GAP, column((-1, "×")), GAP, column((-1, "b"))), "a × b"),
        (span("mord", "x" + script((-2.5, "i"))) + span("mord", "y"), "x_i y"),
        (span("mrel", "\ue020") + span("mrel", "="), "≠"),
        ("a" + span("mord", "b", style="color:transparent;") + "c", "ac"),
    ],
)
def test_formulas(formula, text):
    html = f"<p>So {span('katex', span('katex-html', span('strut'), formula))} is it."
    assert markup.from_html(html) == f"So {text} is it.\n"

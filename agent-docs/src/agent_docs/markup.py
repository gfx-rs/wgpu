"""The conversion of HTML, Markdown and Vulkan's valid usage rules to plain Markdown text.

It keeps the headings, the lists, the tables and the code, and drops what only a browser needs:
styles, link targets and metadata. A slug, the name of a place in the original page, stays as
`{#slug}` at the end of its line.
"""

import html
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import PurePosixPath

from agent_docs import katex

# The HTML tags that Markdown files use for layout. Other text in `<>`, such as `<d3d12.h>` or the
# type of a template, is content.
LAYOUT = (
    "a|b|big|blockquote|br|center|code|col|colgroup|dd|details|div|dl|dt|em|font|h[1-6]|hr|i|img"
    "|li|ol|p|pre|small|span|strong|sub|summary|sup|table|tbody|td|tfoot|th|thead|tr|u|ul"
)
TAG = re.compile(rf"</?(?:{LAYOUT})(?:\s[^<>]*)?/?>", re.I)
TABLE = re.compile(r"<(/?)table\b[^>]*>", re.I)
NOT_TAG = re.compile(rf"<(?!!--|/?(?:{LAYOUT})\b)", re.I)
LINK = re.compile(
    r"!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()\s]|\([^()\s]*\))*(?:\s\"[^\"]*\")?\)"
)
FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
FENCE = re.compile(r"(^[ \t]*```[^`\n]*\n.*?^[ \t]*```+[ \t]*$)", re.M | re.S)
# Inline code can hold text that looks like a tag, a link or an escape, so its special characters
# are private-use characters during the conversion.
INLINE = re.compile(r"``[^\n]+?``(?!`)|`[^`\n]+`")
HIDE = {ord(c): 0xE000 + ord(c) for c in "<>[]()&\\"}
SHOW = {hidden: c for c, hidden in HIDE.items()}
HEADING = re.compile(r"#{1,6}\s+\S")
FENCE_LINE = re.compile(r"\s*```+([^`]*)$")
# The line below a title.
UNDERLINE = re.compile(r"(=+|-+)\s*")
# `\|` stays, because it is inside a table row, and a `\#` that would become a heading.
ESCAPE = re.compile(r"\\([!\"$%&'()*+,\-./:;<=>?@\[\\\]^_`{}~]|(?<!^\\)#)", re.M)
# The end of a block, which can have text right after it.
BLOCK_END = re.compile(r"</(?:p|dt|dd|li|div)>(?=\S)", re.I)
# The spaces and dashes that align the columns of a table.
PADDING = re.compile(r"(?<= {3}) +|(?<=-{3})-+")
# A cell with more text than this does not repeat in each column that it covers.
SPAN_CHARS = 100
# A raised number after a space is a footnote mark, not an exponent.
FOOTNOTE = re.compile(r"(?<=\s)\^\((\d+(?:, ?\d+)*)\)")
# The start of a line that comes from a heading tag, until `from_html` returns.
HEAD = "\0"
ITEM = "- "
# A link of Apple's docs to another page: `doc://com.apple.metal/documentation/Metal/MTLHeap`.
APPLE_LINK = re.compile(r"(?:``|<)doc://[^/`>]+/documentation/(?:[^/`>]+/)?([^`>]+)(?:``|>)")
# The spaces that Apple's docs put around code and links in a note.
APPLE_GAP = re.compile(r"(?<=\S) {5}(?=`|\[(?!\[))|(?<=[`)]) {5}(?=\S)")
SLUG = re.compile(r"\{#[^{}\s]+\}")
SLUGS_AT_END = re.compile(rf"(?: {SLUG.pattern})+$")
# The headings of Apple's docs that have no slug on the site.
APPLE_NO_SLUG = ("Conforms To", "Conforming Types", "Inherited By", "Inherits From")
# The tags whose `id` or `name` is a slug to cite.
SLUGS = re.compile(r"h[1-6]|a|dfn|dt")
# A link back to a use of a term, and a Vulkan rule, whose id is already in the text.
NO_SLUG = ("ref-for-", "VUID-")
BLOCKS = {"p", "div", "table", "ul", "ol", "dl", "dt", "dd", "hr", "pre", "blockquote", "title"}


def clean(name: str, text: str) -> str:
    """Return the text of the file `name` as plain Markdown, or unchanged if it is not HTML or
    Markdown."""
    if name.endswith((".htm", ".html")):
        return from_html(text)
    if name.endswith(".md"):
        return from_markdown(text)
    return text


def from_markdown(text: str, add_slugs=None) -> str:
    """Drop the front matter, the link targets and the layout tags. The `title` of the front matter
    becomes the first heading if the text has none. `add_slugs` is `github_slugs` by default."""
    text = text.replace("\r\n", "\n").removeprefix("\ufeff")
    title = None
    if front := FRONT_MATTER.match(text):
        text = text[front.end() :].lstrip("\n")
        title = re.search(r"^title:[ \t]*(.+)$", front[1], re.M)
    # The odd parts are the code blocks, which do not change.
    parts = FENCE.split(text)
    parts[::2] = map(_plain, parts[::2])
    text = (add_slugs or github_slugs)("".join(parts))
    if title and not re.search(r"^# ", text, re.M):
        text = f"# {title[1].strip(' "\'')}\n\n{text.lstrip()}"
    return text


def from_apple(text: str, url: str) -> tuple[str, str]:
    """Return the name, such as `Metal/MTLDevice/name`, and the text of the Markdown page `url` of
    Apple's docs. The JSON at its top becomes a `Symbol` line and an `Availability` line."""
    head, _, body = text.partition("\n-->\n")
    meta = json.loads(head.removeprefix("<!--"))
    facts = [f"Source: {url}\n"]
    if symbol := meta.get("symbol", {}).get("preciseIdentifier"):
        facts.append(f"Symbol: `{symbol}`\n")
    # `macOS: 10.11.0 - 13.0.0` is deprecated in 13.0.0, and `macOS: -` gives no version.
    systems = [re.sub(r": (\S+) -", r" \1", s) for s in meta.get("availability", [])]
    systems = [re.sub(r" (\S+) (\S+)$", r" \1 (deprecated in \2)", s) for s in systems]
    if systems := [s for s in systems if not s.endswith("-")]:
        facts.append(f"Availability: {', '.join(systems)}\n")
    title, _, body = body.strip().partition("\n")
    body = body.rpartition("\n---\n\nCopyright")[0] or body
    body = APPLE_GAP.sub(" ", APPLE_LINK.sub(r"`\1`", body))
    text = from_markdown("\n".join([title, "", *facts, body.strip(), ""]), apple_slugs)
    return meta["identifier"].removeprefix("/documentation/"), text


def github_slugs(text: str) -> str:
    """Add to each heading the slug that GitHub and the sites of Microsoft give it."""

    def slug(heading: str) -> str:
        words = re.sub("<!--.*?-->", "", heading).strip("# ").lower()
        # The docs of the Windows SDK have headings such as `-remarks`, with other slugs.
        return "" if words[:1] == "-" else re.sub(r"[^\w\- ]", "", words).replace(" ", "-")

    return _add_slugs(text, slug)


def apple_slugs(text: str) -> str:
    """Add its slug to each heading below the main sections, which have other names on the site."""

    def slug(heading: str) -> str:
        words = heading.strip("# ")
        if not heading.startswith("###") or words in APPLE_NO_SLUG:
            return ""
        return re.sub(r"[^\w\- ]", "", words).replace(" ", "-")

    return _add_slugs(text, slug)


def _add_slugs(text: str, slug) -> str:
    """Add ` {#slug}` to each heading, except the title of the page and headings that have one."""
    lines, seen, fence = text.splitlines(), Counter(), False
    for n, line in enumerate(lines):
        mark = FENCE_LINE.match(line)
        # A fence with text after it only starts a block.
        if mark and not (fence and mark[1].strip()):
            fence = not fence
        title = n + 1 < len(lines) and line[:1].isalnum() and UNDERLINE.fullmatch(lines[n + 1])
        if fence or not (HEADING.match(line) or (title and not (n and lines[n - 1].strip()))):
            continue
        if n and not SLUG.search(line) and (name := slug(line)):
            lines[n] += f" {{#{name}{f'-{seen[name]}' if seen[name] else ''}}}"
            seen[name] += 1
    return "\n".join(lines) + "\n" * text.endswith("\n")


def _plain(text: str) -> str:
    text = INLINE.sub(lambda m: m[0].translate(HIDE), text)
    text = re.sub(r"<sup\b[^>]*>(.*?)</sup>", r"^(\1)", text, flags=re.I)
    text = re.sub(r"<sub\b[^>]*>(.*?)</sub>", r"_(\1)", text, flags=re.I)
    text = _tables(text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<li\b[^>]*>\s*", " - ", text, flags=re.I)
    text = BLOCK_END.sub(" ", text)
    text = re.sub(r"^\|.*", lambda m: PADDING.sub("", m[0]), text, flags=re.M)
    text = html.unescape(ESCAPE.sub(r"\1", TAG.sub("", LINK.sub(r"\1", text))))
    text = re.sub(r"\n{3,}", "\n\n", text.replace("\xa0", " "))
    return _scripts(text).translate(SHOW)


def _tables(text: str) -> str:
    """Convert the HTML tables in Markdown. A cell can hold another table."""
    out, depth, start, end = "", 0, 0, 0
    for tag in TABLE.finditer(text):
        if not tag[1]:
            start = start if depth else tag.start()
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                table = NOT_TAG.sub("&lt;", text[start : tag.end()])
                out += f"{text[end:start]}\n{from_html(table)}"
                end = tag.end()
    return out + text[end:]


def _scripts(text: str) -> str:
    """Write a footnote mark as `[^1]`, and a subscript of one character as `_x`."""
    return re.sub(r"_\((\w)\)", r"_\1", FOOTNOTE.sub(r"[^\1]", text))


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.cells = [], None
        # `spans` has the columns and rows that each cell of the open row covers. `above` has the
        # rows left and the text of each cell that reaches down from a row above, by column.
        self.spans, self.above = [], {}
        self.pre = self.skip = self.lists = 0
        # The slugs for the end of the line. The slugs of an empty line go to the next one.
        self.slugs = []
        # The open `span`s of a KaTeX formula.
        self.formula = []

    def _line(self):
        """End the line, if it has text. The text of a list item can be in a block of its own."""
        if self.out and not self.out[-1].endswith("\n") and self.out[-1].lstrip() != ITEM:
            # A heading with no text is only an anchor.
            self.out.append("\n" if self.out[-1].startswith(HEAD) else self._end())

    def _end(self) -> str:
        """The end of a line, with its slugs."""
        slugs, self.slugs = self.slugs, []
        return "".join(f" {{#{slug}}}" for slug in dict.fromkeys(slugs)) + "\n"

    def _end_row(self):
        """End the table row, if one is open. A page can leave out `</tr>`."""
        if self.cells:
            self.out.append(" | ".join(self._columns()) + self._end())
        self.cells = None

    def _columns(self) -> list[str]:
        """Return the text of each column of the open row. A cell that covers more than one column
        or row repeats in each, so that a value stays below its header, unless its text is long."""
        row = []

        def add_above():
            while self.above.get(len(row), (0, ""))[0]:
                left, text = self.above[len(row)]
                self.above[len(row)] = left - 1, text
                row.append(text)

        for n, (cell, (columns, rows)) in enumerate(zip(self.cells, self.spans, strict=True), 1):
            add_above()
            text = " ".join(cell.split())
            # A lone cell or the first of two is a title, unless it is as short as a color channel.
            limit = SPAN_CHARS if len(self.cells) > 2 or n == 2 else 2
            for _ in range(columns if len(text) <= limit else 1):
                self.above[len(row)] = rows - 1, text
                row.append(text)
        add_above()
        return row

    def handle_starttag(self, tag, attrs):
        if tag == "span":
            style = {key: value or "" for key, value in attrs}
            classes = set(style.get("class", "").split())
            if self.formula or "katex" in classes:
                span = katex.Span(classes, style.get("style", ""))
                if self.formula:
                    self.formula[-1].parts.append(span)
                self.formula.append(span)
        if SLUGS.fullmatch(tag):
            slugs = [value for key, value in attrs if key in ("id", "name") and value]
        else:
            slugs = []
        if tag in ("tr", "table", "hr") or re.fullmatch("h[1-6]", tag):
            self._end_row()
        if tag == "table":
            self.above = {}
        if tag in ("style", "script"):
            self.skip += 1
        elif tag == "sup":
            self.handle_data("^(")
        elif tag == "sub":
            self.handle_data("_(")
        elif tag == "tr":
            self._line()
            self.cells, self.spans = [], []
        elif tag in ("td", "th") and self.cells is not None:
            self.cells.append("")
            values = [dict(attrs).get(k) or "" for k in ("colspan", "rowspan")]
            self.spans.append([min(int(v[:3]), 100) or 1 if v.isdecimal() else 1 for v in values])
        elif tag == "img":
            image = dict(attrs)
            name = image.get("alt") or PurePosixPath(image.get("src") or "").name
            self.handle_data(f"[image: {name}]")
        elif self.cells is not None:
            if self.cells and (tag in ("br", "li") or tag in BLOCKS):
                self.cells[-1] += " - " if tag == "li" else " "
        elif re.fullmatch("h[1-6]", tag):
            self._line()
            self.out.append(HEAD + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self._line()
            self.out.append("  " * (self.lists - 1) + ITEM)
        elif tag == "br" or tag in BLOCKS:
            self._line()
        # The HTML spec gives each link to a term an id, such as `text-styles:inline-box-10`.
        link = tag == "a" and "href" in dict(attrs)
        slugs = [s for s in slugs if not (s.startswith(NO_SLUG) or (link and ":" in s))]
        self.slugs += [re.sub(r"\s", "%20", s) for s in slugs]
        self.pre += tag == "pre"
        self.lists += tag in ("ul", "ol")

    def handle_endtag(self, tag):
        if tag == "span" and self.formula:
            span = self.formula.pop()
            if not self.formula:
                self.handle_data(katex.line(span))
        if tag in ("style", "script"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("sup", "sub"):
            self.handle_data(")")
        elif tag in ("tr", "table"):
            self._end_row()
        elif self.cells is None and (tag in BLOCKS or re.fullmatch("h[1-6]", tag)):
            self._line()
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
        elif tag in ("ul", "ol"):
            self.lists = max(0, self.lists - 1)

    def handle_data(self, data):
        if self.skip:
            return
        if self.formula:
            self.formula[-1].parts.append(data)
            return
        if self.cells is not None:
            if self.cells:
                self.cells[-1] += data
        elif self.pre:
            if self.slugs:
                data = data.replace("\n", self._end(), 1) if "\n" in data else data
            self.out.append(data)
        else:
            text = re.sub(r"\s+", " ", data)
            if not self.out or self.out[-1].endswith("\n"):
                text = text.lstrip()
                # Text of a list item that is not on its first line.
                text = "  " * self.lists * bool(text) + text
            elif self.out[-1].lstrip() == ITEM:
                text = text.lstrip()
            if text:
                self.out.append(text)


def _name_the_columns(lines: list[str]) -> list[str]:
    """Convert the tables of the Vulkan spec whose header is a staircase of rows, each with an arrow
    to its column, from right to left. Each mark gets a line that names its row and column."""
    out, names, steps = [], [], []
    for line in lines:
        cells = [cell.strip() for cell in line.split(" |")]
        others = [cell for cell in cells if cell != "↓"]
        if len(others) == 1 and len(cells) == len(steps) + 2:
            steps.append(cells[0])
            out.append(line)
        elif len(steps) > 1 and len(cells) - len(others) == len(steps):
            # The last row of the header can also name columns, before the ones with an arrow.
            del out[-len(steps) :]
            names, steps = others[1:] + steps[::-1], []
        elif names and len(cells) == len(names) + 1:
            pairs = zip(names, cells[1:], strict=True)
            marks = [f"{cells[0]}: {name} {mark}" for name, mark in pairs if mark]
            out += marks or [f"{cells[0]}: none"]
        else:
            names, steps = [], []
            out.append(line)
    return out


def from_html(text: str) -> str:
    """Return the text of an HTML page, with Markdown headings and list items."""
    parser = _Text()
    parser.feed(text)
    parser.close()
    out = []
    for line in "".join(parser.out).splitlines():
        if line.startswith("#"):
            # Text, not a heading.
            line = f" {line}"
        # A heading with no text is only an anchor.
        if not re.fullmatch(rf"{HEAD}#+\s*", line):
            out.append(line.replace(HEAD, "").rstrip())
    text = "\n".join(_name_the_columns(out))
    # The two indexes of a W3C spec repeat its terms and its IDL.
    text = re.sub(r"\n## (IDL )?Index \{#(idl-)?index\}\n.*?(?=\n## |\Z)", "", text, flags=re.S)
    # The Vulkan spec has a line break between the VUID and its rule.
    text = re.sub(r"^( *- VUID-\S+)\n *(?! |- )", r"\1: ", text, flags=re.M)
    # A raised link to a section is not an exponent.
    text = re.sub(r"\^\(\((\d+(?:\.\d+)*)\)\)", r" (\1)", text)
    return _scripts(re.sub(r"\^\((\([^()]*\))\)", r"^\1", text)) + "\n"


def from_valid_usage(text: bytes) -> str:
    """Return the rules of Vulkan's `validusage.json`: a heading for each command, struct or SPIR-V
    environment, and below it a line `VUID: text` for each rule."""

    def one_line(text: str) -> str:
        """The lines of `text` as one, with a `;` between a list and the text after it."""
        out, in_list = "", False
        for line in from_html(text).splitlines():
            item = line.lstrip().startswith(ITEM)
            out += f"; {line}" if in_list and not item and line.strip() else f" {line}"
            in_list = item or (in_list and not line.strip())
        return " ".join(out.split())

    out = []
    for name, groups in json.loads(text)["validation"].items():
        out.append(f"\n# {name}\n")
        for rule in (r for rules in groups.values() for r in rules):
            out.append(f"{rule['vuid']}: {one_line(rule['text'])}")
    return "\n".join(out).lstrip() + "\n"

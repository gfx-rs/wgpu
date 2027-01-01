import _thread
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import date
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest

from agent_docs import config, fetch, katex, markup, pdf
from agent_docs.config import Doc


def tarball(members, commit="c" * 40):
    """A GitHub tarball with `(name, data)` files, `(name, None)` directories and
    `(name, "->target")` symlinks."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz", pax_headers={"comment": commit}) as tar:
        for name, data in members:
            info = tarfile.TarInfo(f"repo-main/{name}")
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif isinstance(data, str):
                info.type, info.linkname = tarfile.SYMTYPE, data[2:]
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def test_tarball_files(monkeypatch):
    monkeypatch.setattr(fetch, "FILE_LIMIT", 10)
    data = tarball(
        [
            ("dir", None),
            ("dir/a.md", "é\n".encode()),
            ("bin.png", b"\0x"),
            ("big.txt", b"x" * 11),
            ("link", "->/etc/passwd"),
            ("bad.txt", b"\xff\n"),
        ]
    )
    assert fetch.tarball_files(data, []) == ("c" * 40, {"dir/a.md": "é\n", "bad.txt": "�\n"})


def test_wrap(monkeypatch):
    monkeypatch.setattr(fetch, "WRAP", 10)
    assert fetch._wrap("short") == ["short"]
    assert fetch._wrap("one two three four") == ["one two", "three four"]
    assert fetch._wrap("  a" + "b" * 20 + " c") == [" ", "abbbbbbbbb", "bbbbbbbbbb", "b c"]
    # No part of a line comes before its slug.
    text = "one two three {#a} {#b}\nshort {#c}\n"
    assert fetch._lines(text) == "{#a} {#b}\none two\nthree\nshort {#c}\n"


class Response:
    def __init__(self, url, status=200, chunks=()):
        self.url = httpx.URL(url)
        self.request = httpx.Request("GET", url)
        self.status_code, self.chunks = status, chunks
        self.headers, self.num_bytes_downloaded = {}, 0

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=self.request, response=None)

    def iter_bytes(self):
        for chunk in self.chunks:
            self.num_bytes_downloaded += len(chunk)
            yield chunk


@pytest.mark.parametrize(
    "response,error",
    [
        (Response("https://a.example/x", chunks=[b"ab", b"c"]), None),
        (Response("https://a.example/x", status=404), httpx.HTTPStatusError),
        (Response("http://a.example/x"), ValueError),
        (Response("https://a.example/x", chunks=[b"abc", b"de"]), ValueError),
    ],
)
def test_download(monkeypatch, response, error):
    monkeypatch.setattr(fetch, "DOWNLOAD_LIMIT", 4)
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: contextlib.nullcontext(response))
    if error:
        with pytest.raises(error):
            fetch.download("https://a.example/x")
    else:
        assert fetch.download("https://a.example/x") == b"abc"


def test_fetch_of_a_repository_reads_its_tarball(monkeypatch):
    urls, long = [], "x" * 580
    files = {
        "r/a b.md": "A\n",
        "c.adoc": "= C\n\nx\n\n",
        "d.h": "1\r\n2",
        "e.xml": f"{long}\n",
    }
    files["f.rst"] = "F\n"

    def download(url):
        urls.append(url)
        return tarball([(name, text.encode()) for name, text in files.items()])

    monkeypatch.setattr(fetch, "download", download)
    blob = f"https://github.com/o/r/blob/{'c' * 40}"
    doc = Doc("a", "A", repo="o/r", ref="main")
    assert fetch.fetch(doc) == (
        "c" * 40,
        {
            "r/a b.md": f"Source: {blob}/r/a%20b.md\n\nA\n",
            # The lines have the numbers of the original.
            "c.adoc": f"= C\n\nx\n\n\nSource: {blob}/c.adoc?plain=1#L\n",
            "d.h": f"1\n2\n\nSource: {blob}/d.h#L\n",
            "e.xml": f"{'x' * 480}\n{'x' * 100}\n\nSource: {blob}/e.xml\n",
            "f.rst": f"F\n\nSource: {blob}/f.rst?plain=1#L\n",
        },
    )
    assert urls == ["https://codeload.github.com/o/r/tar.gz/refs/heads/main"]
    doc.site, doc.root = "https://a.example/{}.html", "r/"
    assert fetch.fetch(doc)[1]["a b.md"] == "Source: https://a.example/a-b.html\n\nA\n"


def test_fetch_of_a_source_file(monkeypatch):
    monkeypatch.setattr(fetch, "download", lambda url: b"a<b>c\n")
    doc = Doc("a", "A", urls=["https://github.com/o/r/raw/main/raw/x.rs"])
    source = "Source: https://github.com/o/r/blob/main/raw/x.rs#L\n"
    assert fetch.fetch(doc)[1] == {"x.rs": f"a<b>c\n\n{source}"}


@pytest.fixture
def pool(monkeypatch):
    """Use threads as workers, so that they see the monkeypatches of the test."""
    monkeypatch.setattr(fetch, "_pool", lambda: ThreadPoolExecutor(2))


def test_build_fetches_only_the_docs_that_changed(tmp_path, monkeypatch, pool):
    names = ["a", "b", "c"]
    docs = [Doc(n, f"About {n}.") for n in names]
    states, fetched, down = dict.fromkeys(names, "1"), [], {"c"}

    def get(doc):
        fetched.append(doc.name)
        if doc.name in down:
            raise httpx.ConnectError("down")
        return f"v{states[doc.name]}", {"d/f:1.txt": f"{doc.name}{states[doc.name]}\n"}

    def texts():
        files = [tmp_path / n / "d/f_1.txt" for n in names]
        return [f.read_text() if f.exists() else None for f in files]

    monkeypatch.setattr(fetch, "_state", lambda doc: states[doc.name])
    monkeypatch.setattr(fetch, "fetch", get)
    assert fetch.build(tmp_path, docs, names=[]) == [] and not fetched
    # A doc that fails does not stop the others.
    assert fetch.build(tmp_path, docs) == ["c"]
    assert texts() == ["a1\n", "b1\n", None]
    index = (tmp_path / "INDEX.md").read_text()
    checked = f"Checked: {date.today()}"
    assert f"## a/\n\nAbout a.\n\nVersion: v1\n{checked}\n" in index and "## c/" not in index
    fetched.clear()
    down.clear()
    states["a"] = "2"
    os.utime(tmp_path / "b" / fetch.STATE, (1, 1))
    assert fetch.build(tmp_path, docs) == [] and sorted(fetched) == ["a", "c"]
    assert texts() == ["a2\n", "b1\n", "c1\n"]
    # A check updates the time even if nothing changed.
    assert fetch.stored(tmp_path)["b"]["checked"] > 1
    # Another run can remove a doc at this moment.
    (tmp_path / "gone").mkdir()
    (tmp_path / "gone" / fetch.STATE).symlink_to(tmp_path / "none")
    assert set(fetch.stored(tmp_path)) == {"a", "b", "c"}
    shutil.rmtree(tmp_path / "gone")
    # A doc with a damaged state is fetched again.
    (tmp_path / "b" / fetch.STATE).write_text("")
    fetched.clear()
    assert fetch.build(tmp_path, docs) == [] and fetched == ["b"]
    # A changed doc that fails keeps its files, and the next build tries again.
    fetched.clear()
    down.add("b")
    states["b"] = "2"
    assert fetch.build(tmp_path, docs) == ["b"] and fetch.build(tmp_path, docs) == ["b"]
    assert fetched == ["b", "b"] and texts() == ["a2\n", "b1\n", "c1\n"]
    down.clear()
    states["a"] = "3"
    assert fetch.build(tmp_path, docs, ["a"]) == [] and texts() == ["a3\n", "b1\n", "c1\n"]
    assert "## b/" in (tmp_path / "INDEX.md").read_text()
    # Nothing temporary stays.
    assert {p.name for p in tmp_path.iterdir()} == {"a", "b", "c", "INDEX.md", fetch.WORK}
    assert all(p.suffix == ".lock" for p in (tmp_path / fetch.WORK).iterdir())


def test_a_write_that_fails_keeps_the_old_files(tmp_path, monkeypatch):
    doc = Doc("a", "A")
    fetch._write(tmp_path, doc, "v", "s", {"f.txt": "old"})
    # Both names become `a_b`, because Windows allows neither.
    with pytest.raises(FileExistsError):
        fetch._write(tmp_path, doc, "v", "s", {"a:b": "1", "a?b": "2"})
    rename = Path.rename

    def fail(path, target):
        if path.name == "new":
            raise PermissionError("in use")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(PermissionError):
        fetch._write(tmp_path, doc, "v", "s", {"f.txt": "new"})
    assert (tmp_path / "a/f.txt").read_text() == "old"


def test_a_write_clears_what_a_killed_run_left(tmp_path):
    left = tmp_path / fetch.WORK / "a/new"
    left.mkdir(parents=True)
    (left / "part.txt").write_text("x")
    fetch._write(tmp_path, Doc("a", "A"), "v", "s", {"f.txt": "x"})
    assert {p.name for p in (tmp_path / "a").iterdir()} == {"f.txt", fetch.STATE}


def test_two_builds_of_one_doc_fetch_it_once(tmp_path, monkeypatch, pool, caplog):
    caplog.set_level("INFO")
    fetched = []
    started, waits = threading.Event(), threading.Event()

    class Statuses(dict):
        def update(self, new):
            if new["a"].step == "waiting for another run":
                waits.set()

    def get(doc):
        fetched.append(doc.name)
        started.set()
        assert waits.wait(10)
        return "v", {"f.txt": "x"}

    monkeypatch.setattr(fetch, "_state", lambda doc: "1")
    monkeypatch.setattr(fetch, "fetch", get)
    docs = [Doc("a", "A")]
    with ThreadPoolExecutor(1) as other:
        first = other.submit(fetch.build, tmp_path, docs)
        assert started.wait(10)
        # The time of a file can be some milliseconds behind the clock.
        since = time.time() - 1
        assert fetch.build(tmp_path, docs, since=since, statuses=Statuses()) == []
        assert first.result() == []
    assert fetched == ["a"]
    assert "a: another run checked it" in caplog.messages


PARENT = """
import time
from agent_docs import fetch

if __name__ == "__main__":
    pool = fetch._pool()
    print(pool.submit(fetch.os.getpid).result(), flush=True)
    time.sleep(60)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a worker does not inherit the pipe")
def test_a_worker_stops_when_its_parent_is_killed(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(PARENT)
    with subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE, text=True) as parent:
        assert int(parent.stdout.readline())
        parent.kill()
        # The worker holds the other end of the pipe, so this ends only when it stops.
        assert parent.communicate(timeout=30)[0] == ""


def die(*args):
    os._exit(1)


def test_a_worker_that_dies_does_not_hang_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_refresh", die)
    with pytest.raises(BrokenProcessPool):
        fetch.build(tmp_path, [Doc("a", "A")])


def hang(*args):
    time.sleep(20)


def test_ctrl_c_stops_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_refresh", hang)
    start = time.monotonic()
    threading.Timer(1, _thread.interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        fetch.build(tmp_path, [Doc("a", "A")])
    assert time.monotonic() - start < 10


def test_an_sdk_doc_needs_a_mac(tmp_path, monkeypatch, pool):
    docs = [Doc("a", "A"), Doc("m", "M", sdk=["A.h"]), Doc("n", "N", compiler=["x"])]
    monkeypatch.setattr(fetch, "_state", lambda doc: "1")
    monkeypatch.setattr(fetch, "fetch", lambda doc: ("v", {"f.txt": "x"}))
    for xcrun, names in ((None, ["a"]), ("/usr/bin/xcrun", ["a", "m", "n"])):
        monkeypatch.setattr(config.shutil, "which", lambda name, xcrun=xcrun: xcrun)
        assert fetch.build(tmp_path, docs) == [] and list(fetch.stored(tmp_path)) == names


def test_state(monkeypatch):
    marks = {"etag": "1"}
    seen = []

    def head(url, **kw):
        seen.append(url)
        request = httpx.Request("HEAD", url)
        return httpx.Response(200, headers=marks, request=request)

    monkeypatch.setattr(httpx, "head", head)
    doc = Doc("a", "A", repo="o/r", ref="main")
    first = fetch._state(doc)
    assert fetch._state(doc) == first
    assert seen[0] == "https://codeload.github.com/o/r/tar.gz/refs/heads/main"
    marks["etag"] = "2"
    second = fetch._state(doc)
    doc.paths = ["x/*"]
    assert len({first, second, fetch._state(doc)}) == 3
    # An archived file has only the date of its original.
    marks.clear()
    marks["x-archive-orig-last-modified"] = "3"
    assert fetch._state(doc) != second
    # With no mark, a change cannot be seen, so this is an error.
    marks.clear()
    with pytest.raises(ValueError, match="no ETag"):
        fetch._state(doc)


def test_the_state_of_apple_docs_changes_each_week(monkeypatch):
    class Day(date):
        today = classmethod(lambda cls: cls(2027, 1, day))

    etag = "1"
    monkeypatch.setattr(fetch, "date", Day)
    monkeypatch.setattr(
        httpx,
        "head",
        lambda url, **kw: httpx.Response(
            200, headers={"etag": etag}, request=httpx.Request("HEAD", url)
        ),
    )
    doc = Doc("a", "A", apple=["a/y"])
    day = 10
    sunday = fetch._state(doc)
    day = 5
    assert fetch._state(doc) == sunday
    etag = "2"
    assert fetch._state(doc) != sunday
    etag, day = "1", 11
    assert fetch._state(doc) != sunday


def test_the_state_changes_with_the_code(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_xcrun", lambda arg: "1")
    doc = Doc("a", "A", sdk=["A.h"])
    first = fetch._state(doc)
    for module in (fetch, katex, markup, pdf):
        (tmp_path / "new.py").write_text("new")
        with monkeypatch.context() as patch:
            patch.setattr(module, "__file__", str(tmp_path / "new.py"))
            assert fetch._state(doc) != first


@pytest.mark.parametrize("name", ["../x", "/x", "a/../../x"])
def test_a_file_stays_inside_its_doc(tmp_path, name):
    with pytest.raises(ValueError, match="not inside"):
        fetch._write(tmp_path, Doc("a", "A"), "v", "s", {name: "x"})
    assert not (tmp_path / "a").exists()


@pytest.mark.parametrize("state", ["", "[]", "null", "{}", '{"version": "v"}'])
def test_a_damaged_state_is_no_state(tmp_path, state):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / fetch.STATE).write_text(state)
    assert fetch.stored(tmp_path) == {}


def test_tarball_size_limit(monkeypatch):
    monkeypatch.setattr(fetch, "DOC_LIMIT", 5)
    with pytest.raises(ValueError, match="more than 5 bytes"):
        fetch.tarball_files(tarball([("a", b"abc"), ("b", b"abc")]), [])


def test_tarball_paths():
    data = tarball([("d/a.md", b"A\n"), ("d/e/b.md", b"B\n"), ("x/c.md", b"C\n")])
    assert fetch.tarball_files(data, ["d/*.md"])[1] == {"d/a.md": "A\n"}
    assert set(fetch.tarball_files(data, ["d/**/*.md", "x/c.md"])[1]) == {
        *["d/a.md", "d/e/b.md", "x/c.md"]
    }
    assert set(fetch.tarball_files(data, ["d/**", "!**/b.*"])[1]) == {"d/a.md"}
    with pytest.raises(ValueError, match="no file matches .'!gone"):
        fetch.tarball_files(data, ["d/**", "!gone/*"])
    with pytest.raises(ValueError, match="no file matches .'gone"):
        fetch.tarball_files(data, ["d/*.md", "gone/*.md"])


def test_sdk_files(tmp_path, monkeypatch):
    headers = tmp_path / "System/Library/Frameworks/Metal.framework/Headers"
    headers.mkdir(parents=True)
    (headers / "A.h").write_text("a")
    (headers / "module.map").write_text("m")
    values = {"--show-sdk-path": str(tmp_path), "--show-sdk-version": "27.0"}

    def run(args, **_):
        return subprocess.CompletedProcess(args, 0, values[args[-1]] + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    pattern = "Metal.framework/Headers/*.h"
    files = {"Metal.framework/Headers/A.h": "a\n"}
    doc = Doc("m", "M", sdk=[pattern])
    assert fetch.fetch(doc) == ("macOS SDK 27.0", files)
    with pytest.raises(ValueError, match="no file matches"):
        fetch.sdk_files([pattern, "Gone.framework/*.h"])
    failed = subprocess.CompletedProcess([], 1, "", "no tools")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(ValueError, match="no tools"):
        fetch.sdk_files([pattern])


def test_compiler_files(tmp_path, monkeypatch):
    headers = tmp_path / "32023/include/metal"
    headers.mkdir(parents=True)
    (headers / "metal_integer").write_text("a")
    monkeypatch.setattr(fetch, "COMPILERS", tmp_path)
    monkeypatch.setattr(fetch.platform, "mac_ver", lambda: ("27.0", (), ""))
    doc = Doc("m", "M", compiler=["metal/metal_*"])
    version = "macOS 27.0, Metal compiler 32023"
    assert fetch.fetch(doc) == (version, {"metal/metal_integer": "a\n"})
    first = fetch._state(doc)
    (tmp_path / "32023").rename(tmp_path / "32024")
    assert fetch._state(doc) != first
    (tmp_path / "32025/include/metal").mkdir(parents=True)
    with pytest.raises(ValueError, match="2 Metal compilers"):
        fetch.fetch(doc)


APPLE_PAGE = """<!--
{
  "availability" : [
    "iOS: 8.0.0 -",
    "macOS: 10.11.0 - 13.0.0",
    "tvOS: -"
  ],
  "identifier" : "/documentation/Metal/MTLDevice/makeBuffer(length:)",
  "symbol" : {
    "preciseIdentifier" : "c:objc(pl)MTLDevice(im)newBufferWithLength:"
  },
  "title" : "makeBuffer(length:)"
}
-->

# makeBuffer(length:)

Makes a [`MTLBuffer`](/documentation/Metal/MTLBuffer). See <doc://com.apple.documentation/documentation/MetalFX>.

    Set     `length`     to a multiple of     [`x(_:)`](/documentation/Metal/x(_:))     bytes.

```
a     = b<c>     [[x]]
```

|Type                                                              |
|------------------------------------------------------------------|
|``doc://com.apple.metal/documentation/Metal/MTLTextureType/type1D``|

---

Copyright &copy; 2026 Apple Inc. All rights reserved. | [Terms of Use](https://a.example)
"""


def test_apple_page():
    name, text = markup.from_apple(APPLE_PAGE, "https://a.example/x")
    assert name == "Metal/MTLDevice/makeBuffer(length:)"
    assert [x for x in text.splitlines() if x] == [
        "# makeBuffer(length:)",
        "Source: https://a.example/x",
        "Symbol: `c:objc(pl)MTLDevice(im)newBufferWithLength:`",
        "Availability: iOS 8.0.0, macOS 10.11.0 (deprecated in 13.0.0)",
        "Makes a `MTLBuffer`. See `MetalFX`.",
        "    Set `length` to a multiple of `x(_:)` bytes.",
        *["```", "a     = b<c>     [[x]]", "```"],
        *["|Type   |", "|---|", "|`MTLTextureType/type1D`|"],
    ]
    # An article has no symbol and no versions.
    article = (
        '<!--\n{"identifier": "/documentation/Metal/an-article"}\n-->\n\n'
        "# An article\n\n## Overview\n\n### Use a `Heap`\n\n### Inherits From\n"
    )
    assert markup.from_apple(article, "u") == (
        "Metal/an-article",
        "# An article\n\nSource: u\n\n## Overview\n\n### Use a `Heap` {#Use-a-Heap}\n"
        "\n### Inherits From\n",
    )


def test_apple_files(monkeypatch):
    site = "https://developer.apple.com"
    makebuffer = "/documentation/metal/mtldevice/makebuffer(length:)"
    swift = [{"path": "/documentation/metal/mtldevice", "children": [{"path": makebuffer}]}]
    # A group has no path, and a framework can list a page of another one.
    objc = [
        {"children": [{"path": "/documentation/metal/mtlheap"}, {"path": "/documentation/x/y"}]}
    ]
    bodies = {
        f"{site}/tutorials/data/index/metal": json.dumps(
            {"interfaceLanguages": {"swift": swift, "occ": objc}}
        ),
        f"{site}/documentation/metal/mtldevice/makebuffer%28length%3A%29.md": APPLE_PAGE,
        f"{site}/documentation/metal/mtldevice.md": APPLE_PAGE,
        f"{site}/documentation/metal/mtlheap.md": APPLE_PAGE.replace("MTLDevice", "MTLHeap"),
    }
    failures = {f"{site}/documentation/metal/mtlheap.md": 2}
    pauses = []

    def download(url, client):
        if failures.get(url):
            failures[url] -= 1
            raise httpx.ReadTimeout("slow")
        return bodies[url].encode()

    monkeypatch.setattr(fetch, "download", download)
    monkeypatch.setattr(fetch.time, "sleep", pauses.append)
    version, files = fetch.apple_files(["metal/mtldevice", "metal/mtldevice/**", "metal/mtlheap"])
    assert len(version) == 12 and len(pauses) == 2
    # The members of a type are in its file.
    assert set(files) == {"Metal/MTLDevice.md", "Metal/MTLHeap.md"}
    assert files["Metal/MTLDevice.md"].count("# makeBuffer(length:)\n\nSource: ") == 2
    assert f"Source: {site}{quote(makebuffer)}\n" in files["Metal/MTLDevice.md"]
    with pytest.raises(ValueError, match="no page matches .'metal/gone"):
        fetch.apple_files(["metal/mtlheap", "metal/gone/**"])
    failures[f"{site}/documentation/metal/mtlheap.md"] = 3
    with pytest.raises(ValueError, match="mtlheap.md failed: ReadTimeout"):
        fetch.apple_files(["metal/mtlheap"])


def test_markdown():
    text = """---
title: "Name::F (d3d12.h)"
ms.date: 1
---

## -returns

See <a href="/x">the <b>F</b></a> and [**G**](/y(v=vs.85)), a<br/>b, `vector<float, 4>`, x &lt; y.
At most 2<sup>27</sup>, D3D12\\_HEAP, `F<DT>[[x]](y) \\_`, a&nbsp;b, a \\| b, s\\#.
\\# d

<ul>
<li>One</li>
</ul>
<table>
<tr><th>A</th>
<th>B</th></tr>
<tr><td>1
 2</td><td></td></tr>
</table>

```cpp
#include <d3d12.h>
a<b>c; [x](y)


```
"""
    lines = markup.clean("f.md", text).splitlines()
    assert lines[:7] == [
        "# Name::F (d3d12.h)",
        "",
        "## -returns",
        "",
        "See the F and **G**, a b, `vector<float, 4>`, x < y.",
        r"At most 2^(27), D3D12_HEAP, `F<DT>[[x]](y) \_`, a b, a \| b, s#.",
        r"\# d",
    ]
    assert lines[-4:] == ["a<b>c; [x](y)", "", "", "```"]
    for line in [" - One", "A | B", "1 2 |", "#include <d3d12.h>", "a<b>c; [x](y)"]:
        assert line in lines, line
    # A text with its own title keeps it, and other kinds of file do not change.
    assert markup.clean("f.md", "---\ntitle: T\n---\n# Own\n") == "# Own\n"
    assert markup.clean("f.adoc", text) == text


def test_html():
    text = """<style>x</style><h1>Spec</h1><h3 id=a></h3><p>One
<a href=#b>two</a><sup>(3)</sup><br>three<ul><li>item<li>
<div><p>in a block</p>more</div><ol><li><p>nested</p></ol><li><h4>head</h4></ul>
<pre>
op  dst
  x &lt; y
</pre>
<table><tr><td># a<td>b
<tr><td>c</td><td><p>d</p><p>e</p><ul><li>f</ul></table>
<h2>Next</h2>after<table><tr><td>e<h2>Last</h2>kept"""
    lines = [x for x in markup.clean("s.htm", text).splitlines() if x]
    assert lines == [
        *[
            "# Spec",
            # A heading with no text gives its slug to the next line.
            "One two (3) {#a}",
            "three",
            "- item",
            "- in a block",
            "  more",
            "  - nested",
            "- #### head",
            "op  dst",
            "  x < y",
        ],
        # A row or a table with no end tag keeps the text after it.
        *[" # a | b", "c | d e - f", "## Next", "after", "e", "## Last", "kept"],
    ]


def test_html_cells_that_cover_more_than_one_column_or_row():
    text = """<table><tr><th colspan=3>All</th></tr>
<tr><th rowspan=2>F<th colspan=2>Uses<th>Note<tr><th>a<th>b<th>c
<tr><td>x<td rowspan=2>1<td>2<td>n<tr><td>y<td>3<td>m</table>
<table><tr><td>z<td>4</table>e<sup>(e-15)</sup><img src=a/b.png><img alt="A b">"""
    assert markup.clean("s.htm", text).splitlines() == [
        *["All", "F | Uses | Uses | Note", "F | a | b | c", "x | 1 | 2 | n", "y | 1 | 3 | m"],
        *["z | 4", "e^(e-15)[image: b.png][image: A b]"],
    ]


def test_html_rows_of_two_cells():
    row = "<table><tr><td colspan={}>{}<td colspan=2>{}</table>"
    # A value of two columns, two color channels, and the name of a row before an arrow.
    assert markup.from_html(row.format(1, "x + y", "exact")) == "x + y | exact | exact\n"
    assert markup.from_html(row.format(2, "R", "X")) == "R | R | X | X\n"
    assert markup.from_html(row.format(9, "A_BIT", "↓")) == "A_BIT | ↓ | ↓\n"
    assert markup.from_html(row.format(0, "a", "b")) == "a | b | b\n"


def test_html_tables_with_a_staircase_of_names():
    text = """<table><tr><td colspan=3>B_BIT<td rowspan=3>↓<tr><td colspan=2>A_BIT<td rowspan=2>↓
<tr><td>Format<td>Planes<tr><td>F1<td>2<td>✓<td>†<tr><td>F2<td><td><td></table><p>Text"""
    assert markup.from_html(text).splitlines() == [
        "F1: Planes 2",
        "F1: A_BIT ✓",
        "F1: B_BIT †",
        "F2: none",
        "Text",
    ]
    # Two rows are not a staircase, and a header with no rows stays.
    rows = "<table><tr><td>Down<td>↓<tr><td>Next<td>↓<tr><td>Up<td>↑</table>"
    assert markup.from_html(rows).splitlines() == ["Down | ↓", "Next | ↓", "Up | ↑"]
    header = "<table><tr><td>B<td>↓<tr><td>A<td>↓<td>↓</table>"
    assert markup.from_html(header).splitlines() == ["B | ↓", "A | ↓ | ↓"]


def test_html_scripts():
    text = "<p>128 <sup>2</sup>, 2<sup>27</sup>, x<sub>0</sub>, f<sub>max</sub>"
    assert markup.from_html(text) == "128 [^2], 2^(27), x_0, f_(max)\n"


def test_html_of_a_vulkan_rule():
    text = (
        "<ul><li><p><a id=VUID-a-1></a> VUID-a-1<br>\nIf x<p>y<li>VUID-a-2<br><ul><li>z</ul></ul>"
    )
    assert markup.from_html(text).splitlines() == [
        *["- VUID-a-1: If x", "  y", "- VUID-a-2", "  - z"],
    ]


def test_html_drops_the_index_and_the_ids_of_links():
    text = "<p>a <a href=#x id=x:y-2>b</a><a name=c:d></a>"
    text += "<h2 id=index>Index</h2><h3>T</h3>a<h2>Refs</h2>r<h2 id=idl-index>IDL Index</h2><p>a"
    assert markup.from_html(text) == "a b {#c:d}\n## Refs\nr\n"


def make_pdf(content):
    """A PDF with one page of 200 x 200 points, and the font Courier as `/F`."""
    font = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Courier >> >>"
    page = "/Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< {page} /Resources << {font} >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
    ]
    out, offsets = "%PDF-1.4\n", []
    for n, text in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{text}\nendobj\n"
    rows = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    table = f"xref\n0 5\n0000000000 65535 f \n{rows}trailer\n<< /Size 5 /Root 1 0 R >>\n"
    return f"{out}{table}startxref\n{len(out)}\n%%EOF".encode()


def test_pdf_text():
    def show(x, y, text):
        return f"BT /F 10 Tf {x} {y} Td ({text}) Tj ET"

    content = [
        # The white background of inline code.
        *["1 1 1 rg 36 168 22 12 re f 60 168 22 12 re f 0 g", show(10, 170, "Use code here.")],
        # The rules of a table with two rows and two columns.
        # A table with two white cells with a border, and two gray cells with none.
        "1 1 1 rg 10 120 50 20 re B 60 120 50 20 re B",
        "0.9 g 10 100 50 20 re f 60 100 50 20 re f 0 g",
        *[show(15, 125, "a"), show(65, 125, "b c"), show(15, 105, "d"), show(10, 80, "End")],
    ]
    text = pdf.text(make_pdf("\n".join(content)))
    assert text == "[page 1]\nUse code here.\na | b c\nd | \nEnd\n"


def pdf_chars(*runs):
    """Characters 5 wide on one line, from runs of `(text, size, raise, gap before, font)`."""
    out, x = [], 0.0
    for text, size, up, gap, font in runs:
        x += gap
        for c in text:
            at = {"x0": x, "x1": x + 5, "top": 90 - up, "bottom": 100 - up, "doctop": 90 - up}
            out.append(at | {"text": c, "size": size, "fontname": f"ABCDEF+{font}"})
            x += 5
    return out


@pytest.mark.parametrize(
    ("runs", "text"),
    [
        ([("2", 10, 0, 0, "CMR10"), ("27", 7, 4, 0, "CMR7")], "2^(27)"),
        ([("c", 10, 0, 0, "CMMI10"), ("s", 7, -2, 0, "CMMI7")], "c_s"),
        # The numerator of a fraction is not an exponent.
        ([("(", 10, 0, 0, "CMR10"), ("a", 7, 4, 0, "CMMI7")], "(a"),
        ([("i", 10, 0, 0, "CMMI10"), ("2", 7, 4, 0, "NimbusRomNo9L")], "i[^2]"),
        # The footnote marks of Metal.
        ([("F", 16, 0, 0, "Helvetica"), ("1", 9, 7, 3.6, "Helvetica")], "F[^1]"),
        (
            [
                ("f", 10, 0, 0, "Helvetica"),
                ("2", 6, 4, 2, "Helvetica"),
                ("3", 6, 4, 2, "Helvetica"),
            ],
            "f[^2 3]",
        ),
    ],
)
def test_pdf_scripts(runs, text):
    chars = pdf_chars(*runs)
    pdf._scripts(chars)
    assert "".join(c["text"] for c in chars) == text


def test_pdf_hyphens():
    assert pdf._join("a trans-\nlated word, translated") == "a translated\nword, translated"
    assert pdf._join("MAX_TEXTURE-\nUNITS x") == "MAX_TEXTUREUNITS\nx"
    # The joined digits and letters are also in the text.
    for text in ("tables 8.10- 8.11 and 108", "f(x- 1) x1", "a- b ab", "A_EVALUA- 243, x"):
        assert pdf._join(text) == text


def test_markdown_tables():
    # The dashes and spaces that align a column go, but not a minus sign.
    assert markup.from_markdown("|     -2^31 | a      |\n|-------|") == "|   -2^31 | a   |\n|---|"
    text = "| a      | b |\n|--------|---|\n<table>x</p>y<tr><td>1</td></tr></table>\n"
    assert markup.clean("f.md", text) == "| a   | b |\n|---|---|\n\nx\ny\n1\n\n"
    # A row with no end, a cell that covers two rows, and a type that looks like a tag.
    text = """<table><tr><td rowspan=2>F<td>A&lt;x><tr><td>B<C>
<tr><td>G<td><table><tr><td>1<td>2<table><tr><td>5</table></table><tr><td>H<td>3</table>"""
    lines = [line for line in markup.clean("f.md", text).splitlines() if line]
    assert lines == ["F | A<x>", "F | B<C>", "G |", "1 | 2", "5", "H | 3"]


def test_valid_usage(monkeypatch):
    source = "Source: https://a.example/r/validusage.json\n\n"
    listed = "If:\n<ul><li>a</li><li>b</li></ul>\nthen c"
    rule = {"vuid": "VUID-vkCmdDraw-None-1", "text": "<code>a</code>\n<strong>must</strong> be 2"}
    monkeypatch.setattr(
        fetch,
        "download",
        lambda url: json.dumps(
            {"validation": {"A": {"core": [{"vuid": "V", "text": listed}]}}}
        ).encode(),
    )
    _, files = fetch.fetch(Doc("vuid", "V", urls=["https://a.example/r/validusage.json"]))
    assert files == {"validusage.md": f"{source}# A\n\nV: If: - a - b; then c\n"}
    text = json.dumps({"validation": {"vkCmdDraw": {"core": [rule]}, "B": {"core": [rule]}}})
    monkeypatch.setattr(fetch, "download", lambda url: text.encode())
    doc = Doc("vuid", "V", urls=["https://a.example/r/validusage.json"], site="https://b.example")
    _, files = fetch.fetch(doc)
    line = "VUID-vkCmdDraw-None-1: a must be 2\n"
    assert files == {
        "validusage.md": f"Source: https://b.example\n\n# vkCmdDraw\n\n{line}\n# B\n\n{line}"
    }


def test_a_mirror_is_only_for_the_download(monkeypatch):
    seen = []

    def head(url, **kw):
        seen.append(url)
        return httpx.Response(200, headers={"etag": "1"}, request=httpx.Request("HEAD", url))

    def download(url):
        seen.append(url)
        return b"int x;\n"

    monkeypatch.setattr(httpx, "head", head)
    monkeypatch.setattr(fetch, "download", download)
    urls = ["https://a.example/x/a.cpp", "https://b.example/b.cpp"]
    doc = Doc("a", "A", urls=urls, mirrors={"https://a.example/": "https://m.example/r/"})
    fetch._state(doc)
    _, files = fetch.fetch(doc)
    assert seen == ["https://m.example/r/x/a.cpp", "https://b.example/b.cpp"] * 2
    assert "Source: https://a.example/x/a.cpp#L" in files["a.cpp"]


def test_slugs():
    text = (
        "# T\n\n## A `b()` & c_d <!-- x -->\n```\n# no\n```c\n# no\n```\n## A\n## A\n## -remarks\n"
    )
    text += "## Own {#own}\n\nE f\n---\n"
    assert [x for x in markup.from_markdown(text).splitlines() if "{#" in x] == [
        *["## A `b()` & c_d <!-- x --> {#a-b--c_d}", "## A {#a}", "## A {#a-1}", "## Own {#own}"],
        "E f {#e-f}",
    ]
    html = """<h2 id="a b">One</h2><h3 id=b></h3><p><a id="ref-for-x"></a><a id="VUID-1"></a>two
<dfn id=c>three</dfn> four</p><a name=d></a><table><tr><td id=no>x</td></tr></table>
<pre>f(<dfn id=e>g</dfn>)
h</pre><p id=no>end"""
    assert [x for x in markup.from_html(html).splitlines() if x] == [
        *["## One {#a%20b}", "two three four {#b} {#c}", "x {#d}", "f(g) {#e}", "h", "end"]
    ]

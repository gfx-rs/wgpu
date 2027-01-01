"""The download of the docs and their conversion to text files.

`build` writes each doc to its own directory, and fetches only the docs that changed. A doc that
fails keeps its old files. Each doc has a lock, so any number of builds can share a directory.
pdfplumber parses the PDFs, so `docs.toml` must list only URLs that the user trusts. A line
`Source: <URL>` gives the original of a file, or of the page of Apple's docs below it.
"""

import contextlib
import hashlib
import io
import json
import logging
import multiprocessing
import os
import platform
import re
import shutil
import signal
import subprocess
import tarfile
import threading
import time
from collections.abc import MutableMapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import httpx
from filelock import FileLock, Timeout

from agent_docs import katex, markup, pdf, progress
from agent_docs.config import Doc

log = logging.getLogger(__name__)

# A run that waits for another run also waits for its timeouts, so these are short.
TIMEOUT = httpx.Timeout(60, connect=10)
DOWNLOAD_LIMIT = 512 * 1024 * 1024
# A tarball with more bytes of files than this is an error.
DOC_LIMIT = 512 * 1024 * 1024
# A larger file of a repository is not stored.
FILE_LIMIT = 8 * 1024 * 1024
# Claude Code's Grep tool leaves out lines of more than 500 bytes, and a character can be more than
# one byte.
WRAP = 480
TARBALL = "https://codeload.github.com/{repo}/tar.gz/refs/heads/{ref}"
BLOB = "https://github.com/{repo}/blob/{commit}/{path}"
APPLE = "https://developer.apple.com"
# The directory with a directory for the version of the Metal compiler.
COMPILERS = Path(
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/Current/Libraries/lib/clang"
)
# The tree of all pages of one framework.
APPLE_INDEX = APPLE + "/tutorials/data/index/{}"
APPLE_CONNECTIONS = 8
# The file in each doc that holds its version and state. Its mtime is the time of the last check.
STATE = ".state.json"
# The directory of the locks, and of the new files of a doc until they are complete.
WORK = ".work"
# The characters that a file name on Windows cannot have.
NOT_IN_NAMES = re.compile(r'[<>:"|?*\\]')


def download(url: str, client=httpx) -> bytes:
    """Return the body at `url`. Stop at `DOWNLOAD_LIMIT` bytes."""
    data = bytearray()
    with client.stream("GET", url, timeout=TIMEOUT, follow_redirects=True) as resp:
        resp.raise_for_status()
        if resp.url.scheme != "https":
            raise ValueError(f"{url} is not on https")
        # The size of the body on the wire, which GitHub does not give for a tarball.
        size = int(resp.headers.get("content-length", 0)) or None
        for chunk in resp.iter_bytes():
            data += chunk
            got = resp.num_bytes_downloaded
            progress.count(got, size, f"{got / 1e6:.1f} MB")
            if len(data) > DOWNLOAD_LIMIT:
                raise ValueError(f"{url} is larger than {DOWNLOAD_LIMIT} bytes")
    return bytes(data)


def tarball_files(data: bytes, paths: list[str]) -> tuple[str, dict[str, str]]:
    """Return the commit of a GitHub tarball and its text files, by path. `paths` are globs of files
    to keep, or to leave out if they start with `!`. Binary and large files are left out."""
    files, total, unmatched = {}, 0, set(paths)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar:
            # GitHub puts each file under `<name>-<ref>/`.
            name = member.name.partition("/")[2]
            if not member.isfile() or member.size > FILE_LIMIT:
                continue
            matches = {p for p in paths if PurePosixPath(name).full_match(p.removeprefix("!"))}
            unmatched -= matches
            if paths and (not matches or any(p.startswith("!") for p in matches)):
                continue
            total += member.size
            if total > DOC_LIMIT:
                raise ValueError(f"the tarball has more than {DOC_LIMIT} bytes of files")
            raw = tar.extractfile(member).read()
            if b"\0" not in raw:
                files[name] = raw.decode(errors="replace")
        # GitHub puts the commit in the global header.
        commit = tar.pax_headers.get("comment", "")
    if unmatched:
        raise ValueError(f"no file matches {sorted(unmatched)}")
    return commit, files


def _xcrun(arg: str) -> str:
    run = subprocess.run(["xcrun", "--sdk", "macosx", arg], capture_output=True, text=True)
    if run.returncode:
        raise ValueError(f"xcrun {arg} failed: {run.stderr.strip()}")
    return run.stdout.strip()


def sdk_files(patterns: list[str]) -> tuple[str, dict[str, str]]:
    """Return the version of the macOS SDK and the text of the headers that match the globs
    `patterns`, by path in the frameworks directory of the SDK."""

    root = Path(_xcrun("--show-sdk-path")) / "System/Library/Frameworks"
    return f"macOS SDK {_xcrun('--show-sdk-version')}", _headers(root, patterns)


def compiler_files(patterns: list[str]) -> tuple[str, dict[str, str]]:
    """Return the version of the Metal compiler of macOS and the text of its headers that match the
    globs `patterns`, by path in its `include` directory."""
    return _compiler_version(), _headers(_compiler() / "include", patterns)


def _compiler() -> Path:
    found = list(COMPILERS.glob("*/include/metal"))
    if len(found) != 1:
        raise ValueError(f"{len(found)} Metal compilers in {COMPILERS}")
    return found[0].parents[1]


def _compiler_version() -> str:
    return f"macOS {platform.mac_ver()[0]}, Metal compiler {_compiler().name}"


def _headers(root: Path, patterns: list[str]) -> dict[str, str]:
    files = {}
    for pattern in patterns:
        found = sorted(root.glob(pattern))
        if not found:
            raise ValueError(f"no file matches {[pattern]}")
        for path in found:
            files[path.relative_to(root).as_posix()] = path.read_text(errors="replace")
    return files


def _apple_indexes(patterns: list[str]) -> list[str]:
    """Return the URL of the index of each framework that the globs `patterns` name."""
    return [APPLE_INDEX.format(name) for name in sorted({p.split("/")[0] for p in patterns})]


def _apple_page(url: str, client: httpx.Client) -> tuple[str, str]:
    """Return the name and the text of one page. A few of the thousands of requests fail at random,
    so this tries three times."""
    for pause in (2, 10, None):
        try:
            return markup.from_apple(download(url, client).decode(), url.removesuffix(".md"))
        except (httpx.HTTPError, ValueError, KeyError) as error:
            if pause is None:
                raise ValueError(f"{url} failed: {error!r}") from error
            time.sleep(pause)


def apple_files(patterns: list[str]) -> tuple[str, dict[str, str]]:
    """Return the hashes of the indexes of Apple's docs, and the text of the pages that match the
    globs `patterns`. The pages of a type and its members are one file."""
    root = "/documentation/"
    paths, versions = set(), []

    def walk(nodes: list[dict]):
        for node in nodes:
            paths.add(node.get("path", ""))
            walk(node.get("children", []))

    with httpx.Client() as client, ThreadPoolExecutor(APPLE_CONNECTIONS) as pool:
        progress.step("downloading the index")
        for url in _apple_indexes(patterns):
            data = download(url, client)
            versions.append(hashlib.sha256(data).hexdigest()[:12])
            # Swift and Objective-C each have a tree.
            for tree in json.loads(data)["interfaceLanguages"].values():
                walk(tree)
        found = set()
        for pattern in patterns:
            matches = {p for p in paths if PurePosixPath(p).full_match(root + pattern)}
            if not matches:
                raise ValueError(f"no page matches {[pattern]}")
            found |= matches
        urls = [f"{APPLE}{quote(path)}.md" for path in sorted(found)]
        files = {}
        progress.step("downloading")
        pages = pool.map(lambda url: _apple_page(url, client), urls)
        for n, (name, text) in enumerate(pages, 1):
            progress.count(n, len(urls), f"{n}/{len(urls)} pages")
            file = "/".join(name.split("/")[:2]) + ".md"
            files[file] = f"{files[file]}\n{text}" if file in files else text
        return " ".join(versions), files


def _wrap(line: str) -> list[str]:
    """Cut a line at spaces into lines of at most `WRAP` characters."""
    out, start = [], 0
    while len(line) - start > WRAP:
        end = line.rfind(" ", start + 1, start + WRAP + 1)
        if end < 0:
            end = start + WRAP
        out.append(line[start:end])
        start = end + (line[end] == " ")
    return [*out, line[start:]]


def _repo_file(doc: Doc, commit: str, name: str, text: str) -> str:
    """The text of a file of a repository, with its source."""
    path = PurePosixPath(name)
    url = BLOB.format(repo=doc.repo, commit=commit, path=quote(name))
    if path.suffix in (".md", ".htm", ".html"):
        if doc.site:
            page = name.removeprefix(doc.root).removesuffix(path.suffix)
            url = doc.site.format(quote(page.replace(" ", "-")))
        return f"Source: {url}\n\n{_lines(markup.clean(name, text))}"
    return _source_file(url, text)


def _source_file(url: str, text: str) -> str:
    """Return the text of a file that is not converted, with its source `url` on GitHub."""
    lines = _lines(text)
    # The source is at the end, so that the line numbers match the original.
    if lines.rstrip().count("\n") == text.rstrip().count("\n"):
        # GitHub shows AsciiDoc and reStructuredText as a page, with no lines.
        url += "?plain=1#L" if url.endswith((".adoc", ".asciidoc", ".rst")) else "#L"
    return f"{lines}\nSource: {url}\n"


def _lines(text: str) -> str:
    """The text with `\\n` line breaks and no long line. The slugs of a long line go above it, so
    that no part of it comes before its slug."""
    out = []
    for line in text.splitlines():
        if len(line) > WRAP and (slugs := markup.SLUGS_AT_END.search(line)):
            out += _wrap(slugs[0].strip())
            line = line[: slugs.start()]
        out += _wrap(line)
    return "".join(f"{line}\n" for line in out)


def fetch(doc: Doc) -> tuple[str, dict[str, str]]:
    """Return the version and the text of each file of `doc`, by name. The version is a commit, the
    start of the SHA-256 of each file or index, or the version of the SDK or of the compiler."""
    if doc.repo:
        progress.step("downloading")
        data = download(TARBALL.format(repo=doc.repo, ref=doc.ref))
        progress.step("converting")
        commit, files = tarball_files(data, doc.paths)
        return commit, {
            name.removeprefix(doc.root): _repo_file(doc, commit, name, text)
            for name, text in files.items()
        }
    if doc.needs_mac:
        version, files = sdk_files(doc.sdk) if doc.sdk else compiler_files(doc.compiler)
        return version, {name: _lines(text) for name, text in files.items()}
    if doc.apple:
        version, files = apple_files(doc.apple)
        return version, {name: _lines(text) for name, text in files.items()}
    convert = {
        ".txt": pdf.text,
        ".html": lambda data: markup.from_html(data.decode()),
        ".md": markup.from_valid_usage,
    }
    files, versions = {}, []
    for n, (url, name) in enumerate(zip(doc.urls, doc.url_names(), strict=True), 1):
        part = f" {n}/{len(doc.urls)}:" if len(doc.urls) > 1 else ""
        progress.step(f"downloading{part}")
        data = download(doc.mirror(url))
        progress.step(f"converting{part}")
        versions.append(hashlib.sha256(data).hexdigest()[:12])
        if to_text := convert.get(PurePosixPath(name).suffix):
            files[name] = f"Source: {doc.site or url}\n\n{_lines(to_text(data))}"
        else:
            files[name] = _source_file(url.replace("/raw/", "/blob/", 1), data.decode())
    return " ".join(versions), files


def _state(doc: Doc) -> str:
    """Return a hash that changes with the source of `doc`, its config, or the code of the
    conversion. This downloads only the headers of each URL."""
    if doc.sdk:
        marks = [_xcrun("--show-sdk-build-version")]
    elif doc.compiler:
        marks = [_compiler_version()]
    else:
        # An index does not show that the text of a page changed, so the state changes each week.
        marks = [date.today().isocalendar()[:2]] if doc.apple else []
        urls = [TARBALL.format(repo=doc.repo, ref=doc.ref)] if doc.repo else doc.urls
        for url in map(doc.mirror, urls) if urls else _apple_indexes(doc.apple):
            headers = (
                httpx.head(url, timeout=TIMEOUT, follow_redirects=True).raise_for_status().headers
            )
            # The Internet Archive puts the date of the original file in a header of its own.
            modified = headers.get("last-modified") or headers.get("x-archive-orig-last-modified")
            if not (mark := headers.get("etag") or modified):
                raise ValueError(f"{url} has no ETag and no date")
            marks.append(mark)
    code = [
        Path(file).read_text("utf-8")
        for file in (__file__, katex.__file__, markup.__file__, pdf.__file__)
    ]
    source = [doc.repo, doc.ref, doc.paths, doc.sdk, doc.compiler, doc.urls, doc.apple]
    source += [doc.site, doc.root]
    return hashlib.sha256(json.dumps([marks, source, code]).encode()).hexdigest()


def _write(root: Path, doc: Doc, version: str, state: str, files: dict[str, str]) -> None:
    """Replace the directory of `doc`. The caller holds the lock of `doc`."""
    temp, path = root / WORK / doc.name, root / doc.name
    new, old = temp / "new", temp / "old"
    # A run that was killed can leave files here.
    shutil.rmtree(temp, ignore_errors=True)
    try:
        for name, text in files.items():
            if name.startswith("/") or ".." in name.split("/"):
                raise ValueError(f"{name} is not inside the doc")
            file = new / NOT_IN_NAMES.sub("_", name)
            file.parent.mkdir(parents=True, exist_ok=True)
            with open(file, "x", encoding="utf-8", newline="\n") as out:
                out.write(text)
        (new / STATE).write_text(json.dumps({"version": version, "state": state}))
        if path.exists():
            path.rename(old)
        try:
            new.rename(path)
        except OSError:
            if old.exists():
                old.rename(path)
            raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def stored(root: Path, name: str = "*") -> dict[str, dict]:
    """Return what is known of each doc below `root`, by name: its `version`, its `state`, and
    `checked`, the time of its last check. `name` limits this to one doc."""
    found = {}
    for file in sorted(root.glob(f"{name}/{STATE}")):
        # Another run can replace the directory at this moment. A damaged file is no state.
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            info = json.loads(file.read_text())
            found[file.parent.name] = {
                **{key: info[key] for key in ("version", "state")},
                "checked": file.stat().st_mtime,
            }
    return found


def _lock(root: Path, name: str) -> FileLock:
    """The lock of the doc `name`, or of `INDEX.md`. The OS frees it if the process dies."""
    return FileLock(root / WORK / f"{name}.lock")


def _refresh(
    root: Path, doc: Doc, since: float, statuses: MutableMapping | None
) -> tuple[bool, str]:
    """Bring `doc` up to date, unless another run checked it after `since`. Return whether that
    worked, and what happened as text, because some httpx errors do not survive pickling."""
    if statuses is not None:
        progress.report_to(lambda status: statuses.update({doc.name: status}))
    try:
        lock = _lock(root, doc.name)
        try:
            held = lock.acquire(blocking=False)
        except Timeout:
            progress.step("waiting for another run")
            if statuses is None:
                # A worker has no log handler, so only a warning goes to stderr.
                log.warning("%s: waiting for another run", doc.name)
            held = lock.acquire()
        with held:
            old = stored(root, doc.name).get(doc.name)
            if old and old["checked"] >= since:
                return True, "another run checked it"
            progress.step("checking")
            state = _state(doc)
            if old and old["state"] == state:
                (root / doc.name / STATE).touch()
                return True, "no change"
            version, files = fetch(doc)
            progress.step("writing")
            _write(root, doc, version, state, files)
            return True, "updated"
    except Exception as error:
        return False, f"{type(error).__name__}: {error}".partition("\n")[0]
    finally:
        if statuses is not None:
            statuses.pop(doc.name, None)


def _index(root: Path, docs: list[Doc]) -> None:
    """Write `INDEX.md`, the list of the docs below `root`."""
    with _lock(root, "INDEX.md"):
        found = stored(root)
        text = ""
        for doc in docs:
            if info := found.get(doc.name):
                checked = date.fromtimestamp(info["checked"])
                text += f"## {doc.name}/\n\n{_lines(doc.description)}\n"
                text += f"Version: {info['version']}\nChecked: {checked}\n\n"
        new = root / WORK / "INDEX.md"
        new.write_text(text, encoding="utf-8")
        new.replace(root / "INDEX.md")


def start_worker() -> None:
    """Set up a worker process: ignore Ctrl-C, and stop when the parent stops."""
    # Ctrl-C goes to each process of the terminal, and the parent stops the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def follow_parent():
        multiprocessing.parent_process().join()
        os._exit(1)

    # A worker does not notice that its parent was killed, and would wait for work forever.
    threading.Thread(target=follow_parent, daemon=True).start()


def _pool():
    return ProcessPoolExecutor(
        mp_context=multiprocessing.get_context("spawn"), initializer=start_worker
    )


def build(
    root: Path,
    docs: list[Doc],
    names: list[str] | None = None,
    since: float | None = None,
    # The `progress.Status` of each doc in the build, by name. The worker processes update it.
    statuses: MutableMapping | None = None,
) -> list[str]:
    """Bring the docs `names`, by default all, up to date below `root`, and return the names that
    failed. A doc that was checked after `since`, by default now, is up to date."""
    since = time.time() if since is None else since
    (root / WORK).mkdir(parents=True, exist_ok=True)
    failed = []
    others = multiprocessing.active_children()
    with _pool() as pool:
        jobs = {}
        for doc in docs:
            if names is not None and doc.name not in names:
                continue
            if doc.available():
                jobs[pool.submit(_refresh, root, doc, since, statuses)] = doc.name
            else:
                log.info("%s: skipped, it needs a Mac", doc.name)
        try:
            waiting = set(jobs)
            while waiting:
                # On Windows, Ctrl-C does not stop a wait that has no timeout.
                done, waiting = wait(waiting, timeout=0.5, return_when=FIRST_COMPLETED)
                for job in done:
                    worked, text = job.result()
                    if worked:
                        log.info("%s: %s", jobs[job], text)
                    else:
                        log.warning("%s: the fetch failed: %s", jobs[job], text)
                        failed.append(jobs[job])
        except BaseException:
            # A signal, or a worker that died. Do not wait for the other workers.
            for worker in multiprocessing.active_children():
                if worker not in others:
                    worker.terminate()
            raise
    _index(root, docs)
    return failed

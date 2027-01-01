"""The `agent-docs` command: list the docs, or get some and print where they are.

Results go to stdout. Progress and errors go to stderr.
"""

import argparse
import contextlib
import logging
import multiprocessing
import shutil
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator, MutableMapping
from concurrent.futures.process import BrokenProcessPool
from datetime import date
from multiprocessing.managers import SyncManager
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.progress_bar import ProgressBar
from rich.table import Table

from agent_docs import config, fetch
from agent_docs.config import Doc
from agent_docs.progress import Status

# The number of days before a doc is checked again.
MAX_AGE_DAYS = 7
QUEUED = Status("queued")


def store() -> Path:
    """Return the directory of the docs. It is in the main checkout, so that all its worktrees share
    it."""
    checkout = Path(__file__).parents[3]
    command = ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"]
    run = subprocess.run(command, cwd=checkout, capture_output=True, text=True)
    git_dir = Path(run.stdout.strip())
    if git_dir.name == ".git":
        checkout = git_dir.parent
    return checkout / "agent-docs" / "cache" / "docs"


def make_store(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # The main checkout can be on a branch that does not ignore the directory. With `*` in place of
    # `/*`, ripgrep would find nothing in a doc.
    ignore = root.parent / ".gitignore"
    if not ignore.exists():
        ignore.write_text("/*\n")


class Bars:
    """A bar for all docs, and one for each doc that is being fetched. rich renders it again for
    each frame."""

    def __init__(self, statuses: MutableMapping[str, Status]):
        self.total, self.statuses = len(statuses), statuses

    def __rich__(self) -> Table:
        statuses = self.statuses.copy()
        done = self.total - len(statuses)
        table = Table.grid(padding=(0, 2))
        # The names and the counts keep their width, so that no row wraps and moves the others.
        table.add_column(min_width=max(map(len, statuses), default=0))
        table.add_column()
        table.add_column(no_wrap=True)
        table.add_row("all", ProgressBar(self.total, done, width=24), f"{done}/{self.total} docs")
        for name, status in sorted(statuses.items()):
            if status != QUEUED:
                bar = ProgressBar(status.total, status.done, width=24)
                table.add_row(name, bar, f"{status.step} {status.text}")
        return table


@contextlib.contextmanager
def display(names: list[str]) -> Iterator[MutableMapping[str, Status] | None]:
    """Show the log, and on a terminal also bars for the docs `names`. Yield the statuses that the
    bars show, for `fetch.build` to update."""
    # rich assumes a terminal if `FORCE_COLOR` is set, so this asks stderr itself.
    if not sys.stderr.isatty():
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        yield None
        return
    console = Console(stderr=True)
    # The handler prints above the bars.
    handler = RichHandler(console=console, show_time=False, show_level=False, show_path=False)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[handler])
    manager = SyncManager(ctx=multiprocessing.get_context("spawn"))
    manager.start(initializer=fetch.start_worker)
    with manager:
        statuses = manager.dict(dict.fromkeys(names, QUEUED))
        with Live(Bars(statuses), console=console, refresh_per_second=10, transient=True):
            yield statuses


def age(checked: float) -> str:
    days = (date.today() - date.fromtimestamp(checked)).days
    return {0: "today", 1: "yesterday"}.get(days, f"{days} days ago")


def print_list(root: Path, docs: list[Doc]) -> None:
    found = fetch.stored(root)
    # A pipe gets one line for each doc.
    width = shutil.get_terminal_size((1000, 24)).columns
    print(f"{'DOC':<16} {'CHECKED':<12} WHAT IT IS")
    for doc in docs:
        if doc.name in found:
            state = age(found[doc.name]["checked"])
        else:
            state = "not fetched" if doc.available() else "needs a Mac"
        line = f"{doc.name:<16} {state:<12} {doc.summary}"
        print(textwrap.fill(line, width, subsequent_indent=" " * 30))
    print(f"\nTo get some of them, add their names to the command. They go to\n{root}")


def print_doc(path: Path, doc: Doc, checked: float) -> None:
    """Print where the doc in the directory `path` is, and how to search it."""
    # With the path of a single file, `rg` does not repeat it on each line.
    files = list(path.glob("[!.]*"))
    print(files[0] if len(files) == 1 and files[0].is_file() else path)
    width = min(98, shutil.get_terminal_size((100, 24)).columns - 2)
    about = f"Checked {age(checked)}. {doc.description}"
    print(textwrap.indent(textwrap.fill(about, width, break_on_hyphens=False), "  "))


def get(root: Path, docs: list[Doc], refresh: bool) -> None:
    """Fetch the `docs` that are missing or were not checked for `MAX_AGE_DAYS`, or all of them with
    `refresh`."""
    since = time.time() - (0 if refresh else MAX_AGE_DAYS * 24 * 3600)
    found = fetch.stored(root)
    due = [d for d in docs if d.name not in found or found[d.name]["checked"] < since]
    if due:
        make_store(root)
        names = [doc.name for doc in due]
        with display(names) as statuses:
            fetch.build(root, config.load(), names, since, statuses)


def main() -> None:
    docs = {doc.name: doc for doc in config.load()}
    parser = argparse.ArgumentParser(
        prog="agent-docs",
        description="Get the specs and API docs that wgpu depends on as text files, and print where"
        " they are. With no arguments, list them.",
    )
    parser.add_argument("names", nargs="*", metavar="NAME", help="a doc to get")
    parser.add_argument("--all", action="store_true", help="get every doc")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help=f"check for new versions now, not only after {MAX_AGE_DAYS} days",
    )
    args = parser.parse_args()
    if unknown := [name for name in args.names if name not in docs]:
        parser.error(
            f"unknown doc: {', '.join(unknown)}. Run agent-docs with no arguments for the list."
        )
    if args.refresh and not (args.names or args.all):
        parser.error("--refresh needs a NAME or --all")
    if args.names and args.all:
        parser.error("give a NAME or --all, not both")

    root = store()
    if not (args.names or args.all):
        print_list(root, list(docs.values()))
        return
    if args.all:
        wanted = [doc for doc in docs.values() if doc.available()]
    else:
        wanted = [docs[name] for name in dict.fromkeys(args.names)]
    try:
        get(root, wanted, args.refresh)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, BrokenProcessPool) as error:
        # The old copies are still good, for example if a sandbox makes the store read-only.
        print(f"the update stopped, so these can be old copies: {error}", file=sys.stderr)

    found = fetch.stored(root)
    if args.all:
        print(root)
    else:
        for doc in wanted:
            if doc.name in found:
                print_doc(root / doc.name, doc, found[doc.name]["checked"])
    if missing := [doc.name for doc in wanted if doc.name not in found]:
        raise SystemExit(f"could not get {', '.join(missing)}")

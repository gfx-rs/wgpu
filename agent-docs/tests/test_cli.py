import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest
from rich.console import Console

from agent_docs import cli, config, fetch
from agent_docs.config import Doc
from agent_docs.progress import Status


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run the command on the docs `a`, `b` and `mac`. `run.down` holds the names of the docs whose
    fetch fails, and `run.checks` counts the network checks."""

    def state(doc):
        run.checks += 1
        if doc.name in run.down:
            raise ValueError("no network")
        return "s"

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["agent-docs", *args])
        code = 0
        try:
            cli.main()
        except SystemExit as error:
            code = error.code
        return code, capsys.readouterr().out

    run.down, run.checks, run.root = set(), 0, tmp_path / "cache/docs"
    docs = [Doc("a", "The A spec. Search for x."), Doc("b", "B."), Doc("mac", "M.", sdk=["A.h"])]
    monkeypatch.setattr(config, "load", lambda: docs)
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "store", lambda: run.root)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(fetch, "_pool", lambda: ThreadPoolExecutor(2))
    monkeypatch.setattr(fetch, "_state", state)
    monkeypatch.setattr(fetch, "fetch", lambda doc: ("v", {"f.txt": "x"}))
    return run


def make_old(run, name, days):
    then = time.time() - days * 24 * 3600
    fetch.os.utime(run.root / name / fetch.STATE, (then, then))


def test_list(run):
    run("a")
    code, out = run()
    assert code == 0 and [line.split(maxsplit=1) for line in out.splitlines()[1:4]] == [
        ["a", "today        The A spec"],
        ["b", "not fetched  B"],
        ["mac", "needs a Mac  M"],
    ]


def test_only_a_fetch_makes_the_store(run):
    assert run()[0] == 0 and not run.root.parent.exists()
    run("a")
    assert (run.root.parent / ".gitignore").exists()


def test_the_text_fits_the_terminal(run, monkeypatch):
    monkeypatch.setenv("COLUMNS", "36")
    assert run()[1].splitlines()[1:3] == ["a                not fetched  The A", " " * 30 + "spec"]
    assert max(map(len, run("a")[1].splitlines()[1:])) <= 36


def test_get_keeps_the_other_docs_in_the_index(run):
    run("a")
    run("b")
    assert "## a/" in (index := (run.root / "INDEX.md").read_text()) and "## b/" in index


def test_get_uses_the_network_once_a_week(run):
    expected = f"{run.root / 'a/f.txt'}\n  Checked today. The A spec. Search for x.\n"
    assert run("a") == (0, expected) and run.checks == 1
    assert run("a") == (0, expected) and run.checks == 1
    assert run("--refresh", "a") == (0, expected) and run.checks == 2
    make_old(run, "a", 8)
    assert run("a") == (0, expected) and run.checks == 3


def test_get_keeps_an_old_copy_if_the_fetch_fails(run, caplog):
    caplog.set_level("INFO")
    run("a")
    make_old(run, "a", 8)
    run.down = {"a", "b"}
    code, out = run("a", "b")
    old = f"{run.root / 'a/f.txt'}\n  Checked 8 days ago. The A spec. Search for x.\n"
    assert code == "could not get b" and out == old
    assert "a: the fetch failed: ValueError: no network" in caplog.messages


@pytest.mark.parametrize("error", [PermissionError("read-only"), BrokenProcessPool("killed")])
def test_get_keeps_an_old_copy_if_the_build_stops(run, monkeypatch, error):
    def build(*args):
        raise error

    run("a")
    make_old(run, "a", 8)
    monkeypatch.setattr(fetch, "build", build)
    code, out = run("a")
    assert code == 0 and "Checked 8 days ago" in out


def test_get_all_leaves_out_what_this_computer_cannot_have(run):
    assert run("--all") == (0, f"{run.root}\n")
    assert set(fetch.stored(run.root)) == {"a", "b"}
    assert run("mac") == ("could not get mac", "")


def test_bad_arguments(run):
    assert (
        run("a", "nope")[0] == run("--refresh")[0] == run("--all", "a")[0] == 2 and run.checks == 0
    )


def test_the_worktrees_share_the_store_of_the_main_checkout(tmp_path, monkeypatch):
    def git(*args):
        user = ["-c", "user.name=a", "-c", "user.email=a@a.example"]
        command = ["git", "-C", main, *user, *args]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout

    main, other = tmp_path / "main", tmp_path / "other"
    main.mkdir()
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "--no-gpg-sign", "-m", "x")
    git("worktree", "add", "-q", other)
    for checkout in (main, other):
        file = checkout / "agent-docs/src/agent_docs/cli.py"
        file.parent.mkdir(parents=True)
        monkeypatch.setattr(cli, "__file__", str(file))
        root = cli.store()
        cli.make_store(root)
        assert root.samefile(main / "agent-docs/cache/docs")
    # With `*`, ripgrep finds nothing in a doc.
    assert (main / "agent-docs/cache/.gitignore").read_text() == "/*\n"
    (root / "a").mkdir()
    (root / "a/f.txt").write_text("x")
    shutil.rmtree(main / "agent-docs/src")
    assert git("status", "--short") == ""
    # Not in a git checkout.
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "x/agent-docs/src/agent_docs/cli.py"))
    (tmp_path / "x").mkdir()
    assert cli.store() == tmp_path / "x/agent-docs/cache/docs"


def test_bars():
    statuses = {name: cli.QUEUED for name in ("a", "b", "c")}
    bars = cli.Bars(statuses)
    del statuses["a"]
    statuses["b"] = Status("downloading", 1, 2, "1.0 MB")
    console = Console(width=80)
    with console.capture() as capture:
        console.print(bars)
    lines = [line.rstrip() for line in capture.get().splitlines()]
    assert len(lines) == 2 and lines[0].startswith("all") and lines[0].endswith("1/3 docs")
    assert lines[1].startswith("b") and "downloading 1.0 MB" in lines[1]


def test_the_bars_follow_the_workers(tmp_path, monkeypatch):
    # This URL refuses the connection, so the fetch fails in a real worker process.
    doc = Doc("a", "A", urls=["https://localhost:1/a.html"])
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    with cli.display(["a"]) as statuses:
        assert dict(statuses) == {"a": cli.QUEUED}
        assert fetch.build(tmp_path, [doc], statuses=statuses) == ["a"]
        assert dict(statuses) == {}


def test_no_bars_without_a_terminal(monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False, raising=False)
    with cli.display(["a"]) as statuses:
        assert statuses is None

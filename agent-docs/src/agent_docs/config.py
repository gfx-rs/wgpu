"""The list of the docs, `docs.toml`."""

import re
import shutil
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import PurePosixPath
from urllib.parse import urlparse

# The suffix of a converted file, by the suffix of its URL.
SUFFIXES = {".pdf": ".txt", ".html": ".html", ".htm": ".html", ".json": ".md"}
# A source file keeps its text and its suffix.
SUFFIXES |= {suffix: suffix for suffix in (".cpp", ".rs", ".toml", ".webidl")}


@dataclass
class Doc:
    """A spec or a set of docs, from one source: a branch of a GitHub repository (`repo` and `ref`),
    files (`urls`), headers of the macOS SDK (`sdk`), headers of the Metal compiler of macOS
    (`compiler`) or pages of Apple's docs (`apple`)."""

    name: str
    description: str
    """The first sentence is for the list. The rest is tips on how to search and cite the doc."""
    repo: str | None = None
    """The repository as `owner/name`."""
    ref: str | None = None
    """The branch."""
    paths: list[str] = field(default_factory=list)
    """Globs of the files of `repo` to keep. Empty: all. A glob that starts with `!` leaves files
    out."""
    urls: list[str] = field(default_factory=list)
    """The https URLs of PDFs, HTML pages, Vulkan's `validusage.json` and source files. A source
    file has the URL `https://github.com/<owner>/<name>/raw/<ref>/<path>`."""
    sdk: list[str] = field(default_factory=list)
    """Globs of headers in the frameworks directory of the macOS SDK."""
    compiler: list[str] = field(default_factory=list)
    """Globs of headers in the `include` directory of the Metal compiler of macOS."""
    apple: list[str] = field(default_factory=list)
    """Globs of pages below `developer.apple.com/documentation/`, in lower case. Each starts with a
    framework."""
    site: str | None = None
    """The URL to cite for a Markdown or HTML file, if it is not the source. `{}` is the path of the
    file with no suffix, and with `-` for each space."""
    root: str = ""
    """A prefix to remove from the paths of `repo` to get the file names."""
    mirrors: dict[str, str] = field(default_factory=dict)
    """URL prefixes. A file of `urls` that starts with a key downloads from the value instead."""

    def mirror(self, url: str) -> str:
        """Return the URL to download the file `url` of `urls` from."""
        for start, other in self.mirrors.items():
            if url.startswith(start):
                return other + url.removeprefix(start)
        return url

    def url_names(self) -> list[str]:
        """Return the name of the text file for each of the `urls`."""
        paths = [PurePosixPath(urlparse(url).path) for url in self.urls]
        return [p.stem + SUFFIXES[p.suffix] for p in paths if p.suffix in SUFFIXES]

    @property
    def summary(self) -> str:
        """The first sentence of the description."""
        return self.description.partition(". ")[0].removesuffix(".")

    @property
    def needs_mac(self) -> bool:
        return bool(self.sdk or self.compiler)

    def available(self) -> bool:
        """False for headers of macOS on another OS. macOS always has `xcrun`."""
        return not self.needs_mac or shutil.which("xcrun") is not None


def load(text: str | None = None) -> list[Doc]:
    """Return the docs of `text`, by default of `docs.toml`. A bad doc raises `ValueError`."""
    if text is None:
        text = resources.files("agent_docs").joinpath("docs.toml").read_text(encoding="utf-8")
    docs = [Doc(**doc) for doc in tomllib.loads(text)["doc"]]
    for doc in docs:
        _check(doc)
    if len({d.name for d in docs}) != len(docs):
        raise ValueError("two docs have the same name")
    return docs


def _check(doc: Doc) -> None:
    one = sum(map(bool, (doc.repo, doc.urls, doc.sdk, doc.compiler, doc.apple))) == 1
    if not one or bool(doc.repo) != bool(doc.ref) or (doc.paths and not doc.repo):
        raise ValueError(
            f"doc {doc.name}: give one of repo (with ref), urls, sdk, compiler or apple; paths"
            " needs repo"
        )
    # These globs read files of this computer.
    if any(".." in g.split("/") or g.startswith("/") for g in doc.sdk + doc.compiler):
        raise ValueError(f"doc {doc.name}: a glob of headers must stay in their directory")
    if any(not re.fullmatch(r"[a-z-]+/[^A-Z]+", g) for g in doc.apple):
        raise ValueError(f"doc {doc.name}: an apple glob must be framework/..., in lower case")
    if doc.repo and not re.fullmatch(r"[\w.-]+/[\w.-]+", doc.repo):
        raise ValueError(f"doc {doc.name}: repo must be owner/name")
    https = all(url.startswith("https://") for url in [*doc.urls, *doc.mirrors.values()])
    if not https or len(set(doc.url_names())) != len(doc.urls):
        raise ValueError(
            f"doc {doc.name}: each URL must be https, with its own file name that ends in"
            f" {', '.join(SUFFIXES)}"
        )

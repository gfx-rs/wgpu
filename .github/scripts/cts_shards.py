"""Chooses the number of CTS shard jobs for each platform, and records the times that it uses.

Usage:

    cts_shards.py plan <platform> <dir>  Print the shard matrix of <platform> as JSON.
    cts_shards.py record <dir> <jobs>    Add the times of each platform to the history.

<platform> is the name of a platform in `cts.yml`. <dir> holds `history.tsv`. <jobs> is a
file with the jobs of one attempt of the CTS workflow, from the GitHub API endpoint
`/repos/{owner}/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs`.

The shards of a platform finish at about: fixed cost + test time / shards, in seconds from
the start of the workflow run. `record` gets the
finish time from the job `<platform> / Shard <index>/<count>` that ends last, and the test
time from the `Run CTS` steps of those jobs. `plan` chooses the smallest shard count that
makes the finish time at most `FINISH_SECONDS`, up to `MAX_SHARDS`. It uses the medians of
the last `HISTORY_LENGTH` successful runs, so one slow run does not change the shard count.
"""

import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

# The target finish time of the shards, in seconds from the start of the workflow run. The
# CTS workflow ends about 20 seconds later, at about 7:00. The CI workflow takes about 6:50,
# so an earlier end gives nothing.
FINISH_SECONDS = 400

# The maximum shard count. If the fixed cost is near or above `FINISH_SECONDS`, more shards
# help little.
MAX_SHARDS = 16

# The number of runs in the history of each platform.
HISTORY_LENGTH = 5

# The times to use if a platform has no history.
DEFAULT_TEST_SECONDS = 30 * 60
DEFAULT_FIXED_SECONDS = 4 * 60

HISTORY_FILE = "history.tsv"


def read_history(timings: Path) -> list[tuple[str, float, float]]:
    """Returns the `(platform, test seconds, fixed seconds)` entries of the history, oldest first.

    Lines that do not parse are ignored, so a change of format cannot stop the CTS.
    """
    path = timings / HISTORY_FILE
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        try:
            platform, test, fixed = line.split("\t")
            entries.append((platform, float(test), float(fixed)))
        except ValueError:
            pass
    return entries


def seconds(timestamp: str) -> float:
    """Converts a GitHub API timestamp to seconds since the Unix epoch."""
    return datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%S%z").timestamp()


def plan(platform: str, timings: Path) -> None:
    history = [(t, f) for name, t, f in read_history(timings) if name == platform]
    if history:
        test = statistics.median(t for t, _ in history)
        fixed = statistics.median(f for _, f in history)
        source = f"median of {len(history)} runs"
    else:
        test = DEFAULT_TEST_SECONDS
        fixed = DEFAULT_FIXED_SECONDS
        source = "defaults"

    budget = FINISH_SECONDS - fixed
    count = (
        MAX_SHARDS if budget <= 0 else max(1, min(MAX_SHARDS, math.ceil(test / budget)))
    )
    print(
        f"{platform}: {test:.0f}s of tests and {fixed:.0f}s fixed cost ({source}), {count} shards",
        file=sys.stderr,
    )
    print(json.dumps([{"shard": i, "count": count} for i in range(1, count + 1)]))


def record(timings: Path, jobs_file: Path) -> None:
    jobs = json.loads(jobs_file.read_text())["jobs"]
    start = min(seconds(job["created_at"]) for job in jobs)
    shards = {}
    for job in jobs:
        platform, _, name = job["name"].partition(" / ")
        if name.startswith("Shard "):
            shards.setdefault(platform, []).append(job)
    if not shards:
        sys.exit("No shard jobs. Did the job names change?")

    history = read_history(timings)
    for platform, platform_jobs in shards.items():
        finish = max(seconds(job["completed_at"]) for job in platform_jobs) - start
        steps = [
            s for job in platform_jobs for s in job["steps"] if s["name"] == "Run CTS"
        ]
        if len(steps) != len(platform_jobs):
            sys.exit(f"{platform}: not one `Run CTS` step in each shard job")
        test = sum(seconds(s["completed_at"]) - seconds(s["started_at"]) for s in steps)
        fixed = finish - test / len(platform_jobs)
        history.append((platform, test, fixed))
        print(
            f"{platform}: {test:.0f}s of tests, {fixed:.0f}s fixed cost",
            file=sys.stderr,
        )

    kept = []
    for platform in shards:
        kept += [entry for entry in history if entry[0] == platform][-HISTORY_LENGTH:]
    (timings / HISTORY_FILE).write_text(
        "".join(f"{n}\t{t:.0f}\t{f:.0f}\n" for n, t, f in kept)
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "plan":
        plan(args[1], Path(args[2]))
    elif len(args) == 3 and args[0] == "record":
        record(Path(args[1]), Path(args[2]))
    else:
        sys.exit(__doc__)

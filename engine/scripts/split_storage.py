"""Persist split membership and materialize backend input folders for one command."""
import atexit
import json
import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory

_process_stack = ExitStack()
atexit.register(_process_stack.close)
_stack = ContextVar("input_directories", default=_process_stack)


@contextmanager
def input_scope():
    with ExitStack() as stack:
        token = _stack.set(stack)
        try:
            yield
        finally:
            _stack.reset(token)


def temporary_input_dir():
    return Path(_stack.get().enter_context(TemporaryDirectory(prefix="vision-inputs-")))


def link_dataset_file(source, destination):
    """Expose the same dataset file at an adapter path without copying bytes."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    try:
        os.link(source, destination)
    except OSError:
        try:
            destination.symlink_to(source)
        except OSError as exc:
            raise OSError(
                f"Cannot link {source} to {destination}. Put the dataset and temporary directory on the same "
                "hard-link-capable volume or enable file symbolic links."
            ) from exc
    return str(destination)


def save_split(run, dataset, source, split):
    """Record relative paths, including empty class and label directories."""
    entries = []
    for path in sorted(split.rglob("*")):
        name = path.relative_to(split).as_posix()
        entries.append(name + "/" if path.is_dir() else name)
    manifest = {"source": source.relative_to(dataset).as_posix(), "entries": entries}
    target = Path(run) / "split.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pending.replace(target)


def _relative(value):
    path = Path(value)
    if path.anchor or ".." in path.parts:
        raise ValueError(f"Invalid relative path in split manifest: {value}")
    return path


def run_split_dir(project, run):
    project, run = Path(project), Path(run)
    manifest = run / "split.json"
    if not manifest.exists():
        # Read older runs created with persistent split directories.
        previous = project.parents[2] / "dataset_views" / project.parent.name / project.name / run.name / "tmp_split"
        return previous if previous.is_dir() else run / "tmp_split"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    source = project / "dataset" / _relative(data["source"])
    split = temporary_input_dir()
    for entry in data["entries"]:
        path = _relative(entry)
        target = split / path
        if entry.endswith("/"):
            target.mkdir(parents=True, exist_ok=True)
        else:
            link_dataset_file(source.joinpath(*path.parts[1:]), target)
    return split

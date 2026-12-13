"""Archive the inputs, source revision, and outputs of a command-line run."""

from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
from shutil import copyfile
from subprocess import run
from tempfile import mkdtemp


CHANNELS = ("left", "right", "sub")
SOURCE_FILES = ("optimizer.py", "plot_response.py", "fit_report.py", "flex_export.py", "run_bundle.py")


def stereo_input_files(config):
    for index, measurement in enumerate(config["measurement_sets"], 1):
        for channel in CHANNELS:
            yield measurement[channel], f"measurement-{index}/{channel}"
    yield config["house_curve"], "house-curve"


def archive_config(config_path, directory, input_files):
    config_bytes = config_path.read_bytes()
    (directory / "original-config.json").write_bytes(config_bytes)
    config = json.loads(config_bytes)

    for entry, destination in input_files(config):
        source = config_path.parent / entry["file"]
        dest = directory / "inputs" / destination / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, dest)
        entry["file"] = dest.relative_to(directory).as_posix()

    snapshot = directory / "config.json"
    snapshot.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return snapshot


def archive_revision(directory, source_files):
    source = Path(__file__).resolve().parent

    def git(*args):
        try:
            result = run(["git", "-C", str(source), *args], capture_output=True, text=True)
        except FileNotFoundError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = status = None
    root = git("rev-parse", "--show-toplevel")
    if root and Path(root).resolve() == source:
        commit = git("rev-parse", "--verify", "HEAD")
        status = git("status", "--porcelain=v1", "--untracked-files=all", "--", *source_files)

    snapshot = None
    if not commit or status != "":
        captured = directory / "source"
        captured.mkdir()
        for name in source_files:
            copyfile(source / name, captured / name)
        snapshot = captured.name
    return {"commit": commit, "source_dirty": bool(status) if status is not None else None,
            "source_snapshot": snapshot}


@contextmanager
def capture_run(config_path, output_path, entry_point, *,
                input_files=stereo_input_files, source_files=SOURCE_FILES, subcommand=None):
    now = datetime.now(timezone.utc)
    output_path = output_path.absolute()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix=now.strftime("%Y-%m-%dT%H%M%S.%fZ-"), dir=output_path.parent))
    output = run_directory / output_path.name
    archive = run_directory / "reproduce"
    archive.mkdir()

    manifest = {
        "started_at_utc": now.isoformat(),
        "status": "running",
        "entry_point": entry_point,
        "output_name": output.name,
        "config": "config.json",
        "original_config": "original-config.json",
        "python": platform.python_version(),
        "requirements": "requirements.txt",
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    }
    manifest_path = archive / "run.json"
    if subcommand is not None:
        manifest["subcommand"] = subcommand

    def record():
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)

    try:
        manifest["git"] = archive_revision(archive, source_files)
        record()
        (archive / manifest["requirements"]).write_text(
            "".join(f"{name}=={version}\n" for name, version in manifest["packages"].items()
                    if name.lower().replace("_", "-") != "biquad-designer"),
            encoding="utf-8",
        )
        snapshot = archive_config(config_path.absolute(), archive, input_files)
        yield snapshot, output, {
            "manifest": manifest_path.relative_to(run_directory).as_posix(),
            "config": snapshot.relative_to(run_directory).as_posix(),
            **manifest["git"],
        }
    except BaseException as error:
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    else:
        manifest["status"] = "completed"
    finally:
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        record()

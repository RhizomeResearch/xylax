"""Smoke tests that keep the runnable examples under ``examples/`` working.

Every argparse example must print ``--help``. Run all scripts with small inputs
and local data fixtures. Plot examples write into ``tmp_path``, never ``docs/assets``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ARGPARSE_EXAMPLES = sorted(
    path
    for path in EXAMPLES.rglob("*.py")
    if "__pycache__" not in path.parts and "argparse" in path.read_text()
)

# Example (relative to examples/) -> extra CLI arguments; "{tmp}" becomes the example's
# own directory and "{small_image}" a 160 x 120 copy of the docs photo, which keeps
# NumPy rendering quick.
OFFLINE_RUNS: dict[str, tuple[str, ...]] = {
    "sources/folder_layouts.py": ("--work-dir", "{tmp}"),
    "sources/manifests.py": ("--work-dir", "{tmp}"),
    "sources/in_memory.py": (),
    "sources/wrap_any_sequence.py": (),
    "sources/custom_uri_scheme.py": ("--data-dir", "{tmp}"),
    "vision/custom_arrow_parquet_and_wrap.py": (
        "--route",
        "parquet",
        "--num-examples",
        "8",
        "--batch-size",
        "4",
        "--work-dir",
        "{tmp}",
    ),
    "vision/semantic_targets.py": (),
    "vision/maritime_conditions.py": ("{tmp}/frames", "{small_image}"),
    "vision/equinox_training_loop.py": ("--num-examples", "8"),
    "text/uk_lex_and_text_classification.py": (),
    "multimodal/vision_text_benchmarks.py": (),
}
# Plot example -> (extra CLI arguments, figures it must write).
PLOT_RUNS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "vision/plot_augmentations.py": (
        ("--samples", "2"),
        ("vision-augmentations.jpg", "vision-dinov2-crops.jpg"),
    ),
    "vision/plot_segmentation.py": (("--samples", "2"), ("vision-segmentation.jpg",)),
    "vision/plot_corruptions.py": (
        ("--image", "{small_image}", "--horizon-row", "74"),
        ("vision-corruptions.jpg", "vision-conditions.jpg"),
    ),
    "acoustic/plot_frontends.py": ((), ("acoustic-frontends.jpg",)),
    "acoustic/plot_augmentations.py": (
        ("--samples", "1"),
        ("acoustic-augmentations.jpg",),
    ),
    "acoustic/plot_corruptions.py": ((), ("acoustic-corruptions.jpg",)),
}

_OFFLINE = """
import socket
def offline(*args):
    raise RuntimeError("network disabled for example scripts")
socket.socket.connect = offline
"""

_HELP_PROBE = (
    _OFFLINE
    + """
import json, runpy, sys
failures = {}
for path in sys.argv[1:]:
    sys.argv = [path, "--help"]
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            failures[path] = f"exit {exc.code}"
    except Exception as exc:
        failures[path] = f"{type(exc).__name__}: {exc}"
    else:
        failures[path] = "did not exit after --help"
print(json.dumps(failures))
"""
)

# Runs every end-to-end example as ``__main__`` in one interpreter, each in its own
# working directory, so the suite pays the JAX/matplotlib start-up once instead of per
# example while the examples stay out of the pytest process (some register global
# source loaders). Results are rewritten after each example so a crash still
# attributes every finished one.
_RUN_PROBE = (
    _OFFLINE
    + """
import json, os, runpy, sys, traceback
results_path, plan = sys.argv[1], json.loads(sys.argv[2])
results = {}
for relative, path, cwd, arguments in plan:
    print(f"running {relative}", file=sys.stderr, flush=True)
    os.chdir(cwd)
    sys.argv = [path, *arguments]
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        results[relative] = None if exc.code in (0, None) else f"exit {exc.code}"
    except BaseException:
        results[relative] = traceback.format_exc()
    else:
        results[relative] = None
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
    with open(results_path, "w") as handle:
        json.dump(results, handle)
"""
)


def _arguments(template: tuple[str, ...], directory: Path) -> list[str]:
    if "{small_image}" in template:
        photo = EXAMPLES.parent / "docs" / "assets" / "inputs" / "scene.jpg"
        Image.open(photo).resize((160, 120)).save(directory / "small.jpg")
    return [
        arg.replace("{tmp}", str(directory)).replace(
            "{small_image}", str(directory / "small.jpg")
        )
        for arg in template
    ]


def _run(arguments: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MPLBACKEND": "Agg", "JAX_PLATFORMS": "cpu"}
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )


@pytest.fixture(scope="module")
def example_runs(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
):
    """Run the offline and plot examples once; map each to its outcome.

    Only the examples the session selected run, so a focused rerun of one example
    does not pay for all of them; with no example test selected, every one runs.
    """
    root = tmp_path_factory.mktemp("examples")
    runs = {relative: arguments for relative, arguments in OFFLINE_RUNS.items()}
    runs |= {
        relative: (*template, "--output-dir", "{tmp}")
        for relative, (template, _) in PLOT_RUNS.items()
    }
    selected = {
        item.callspec.params["relative"]
        for item in request.session.items
        if isinstance(item, pytest.Function)
        and item.function
        in (test_offline_example_runs, test_plot_example_writes_figures)
    }
    if selected:
        runs = {relative: runs[relative] for relative in selected if relative in runs}
    plan = []
    directories = {}
    for relative, template in sorted(runs.items()):
        directory = root / relative.replace("/", "-").removesuffix(".py")
        directory.mkdir()
        directories[relative] = directory
        plan.append(
            (
                relative,
                str(EXAMPLES / relative),
                str(directory),
                _arguments(template, directory),
            )
        )
    results_path = root / "results.json"
    result = _run(["-c", _RUN_PROBE, str(results_path), json.dumps(plan)], root)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    return results, directories, result.stderr[-4000:], result.returncode


def _assert_example_ran(example_runs, relative: str) -> Path:
    results, directories, stderr, _ = example_runs
    assert relative in results, f"runner stopped before {relative} finished:\n{stderr}"
    assert results[relative] is None, results[relative]
    return directories[relative]


def test_every_argparse_example_prints_help(tmp_path: Path) -> None:
    result = _run(["-c", _HELP_PROBE, *map(str, ARGPARSE_EXAMPLES)], tmp_path)
    assert result.returncode == 0, result.stderr
    failures = json.loads(result.stdout.strip().splitlines()[-1])
    assert failures == {}


@pytest.mark.parametrize(
    "modality,recipe", [("vision", "cifar10"), ("acoustic", "esc50_local")]
)
def test_dataset_catalog_lists_recipes(modality, recipe, tmp_path):
    result = _run(
        [str(EXAMPLES / modality / "popular_datasets.py"), "--list"], tmp_path
    )
    assert result.returncode == 0, result.stderr
    assert recipe in result.stdout


def test_every_example_has_a_cpu_run() -> None:
    # Both LaRS scripts have dedicated archive-to-output coverage in test_lars_local_example.py.
    lars = {
        "vision/lars_local_inventory.py",
        "vision/lars_segmentation_presets_plot.py",
    }
    assert {p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob("*.py")} == set(
        OFFLINE_RUNS
    ) | set(PLOT_RUNS) | set(FIXTURE_RUNS) | lars


def test_example_runner_exits_cleanly(example_runs) -> None:
    """The shared interpreter exits 0, so no example breaks interpreter shutdown."""
    _, _, stderr, returncode = example_runs
    assert returncode == 0, stderr


@pytest.mark.parametrize("relative", sorted(OFFLINE_RUNS))
def test_offline_example_runs(relative: str, example_runs) -> None:
    _assert_example_ran(example_runs, relative)


@pytest.mark.parametrize("relative", sorted(PLOT_RUNS))
def test_plot_example_writes_figures(relative: str, example_runs) -> None:
    directory = _assert_example_ran(example_runs, relative)
    for name in PLOT_RUNS[relative][1]:
        assert (directory / name).stat().st_size > 0, name


_SMALL = ("--batch-size", "2", "--num-workers", "0")

# Only external dataset acquisition is replaced. Each CLI still constructs and
# consumes its real source, preset and JAX device stage.
FIXTURE_RUNS = {
    "sources/hf_and_tfds.py": ((), "from_hf record keys:"),
    "vision/cifar10_classification.py": (
        (*_SMALL, "--cache-dir", "cache/cifar"),
        "image=(2, 3, 32, 32)",
    ),
    "vision/compute_cifar_channel_stats.py": (_SMALL, "std="),
    "vision/create_minic_corruptions.py": (_SMALL, "corruption=blur"),
    "vision/hf_vision_dataset.py": (_SMALL, "image=(2, 3, 32, 32)"),
    "vision/imagenet16_zenodo.py": ((*_SMALL, "--no-show"), "val_batches=1"),
    "vision/imagenet_class_folder.py": ((".", *_SMALL), "image=(2, 3, 224, 224)"),
    "vision/popular_datasets.py": ((*_SMALL, "--dataset", "cifar10"), "cifar10/"),
    "vision/shift_multitask.py": (("--root", "."), "restored to original pixels"),
    "vision/wilds_fmow.py": ((*_SMALL, "--local-ssd", "."), "image=(2, 3, 224, 224)"),
    "vision/benchmark_datasets.py": (("real_iad", "."), "real_iad_anomaly"),
    "acoustic/hf_audio_dataset.py": (_SMALL, "waveform="),
    "acoustic/create_audio_corruptions.py": (
        (*_SMALL, "--root", "."),
        "corruption=clipping",
    ),
    "acoustic/dcase2025_efficientat.py": ((*_SMALL, "--root", "."), "features="),
    "acoustic/compute_dcase_source_stats.py": ((*_SMALL, "--root", "."), "mean_shape="),
    "acoustic/popular_datasets.py": (
        (*_SMALL, "--dataset", "esc50_local", "--root", "."),
        "esc50_local/",
    ),
    "acoustic/esc50_and_speech_commands.py": (
        (*_SMALL, "--esc50-root", ".", "--mode", "eval"),
        "dataset=esc50",
    ),
}


def _local_data(root):
    import csv
    import shutil

    import numpy as np
    import soundfile as sf

    shutil.copyfile(
        Path(__file__).parent / "acoustic/fixtures/dcase2025/manifest.csv",
        root / "manifest.csv",
    )
    (root / "audio").mkdir()
    with (root / "manifest.csv").open() as manifest:
        for i, row in enumerate(csv.DictReader(manifest)):
            sf.write(
                root / row["path"], np.sin(np.arange(32000) * (i + 1) * 0.02), 32000
            )
    (root / "meta").mkdir()
    (root / "meta/esc50.csv").write_text(
        "filename,fold,target,category\neval-unknown-0007.wav,1,1,dog\neval-unknown-0008.wav,5,0,cat\n"
    )
    for label in range(2):
        folder = root / "train" / str(label)
        folder.mkdir(parents=True)
        Image.new("RGB", (32, 32), (label * 100, 50, 100)).save(folder / "sample.png")


def _hub_fixture(name, config, **kwargs):
    import datasets

    records = {"label": [0, 1]}
    if name == "mteb/speech-commands-mini":
        records["audio"] = [str(p) for p in sorted(Path("audio").glob("*.wav"))[:2]]
    else:
        key = {"uoft-cs/cifar10": "img", "ylecun/mnist": "image"}[name]
        records[key] = [str(p) for p in sorted(Path("train").glob("*/*.png"))]
    return datasets.Dataset.from_dict(records)


@pytest.mark.parametrize("relative", sorted(FIXTURE_RUNS))
def test_example_with_local_data(relative, monkeypatch, tmp_path, capsys):
    import runpy
    import socket

    import datasets

    def offline(*args):
        pytest.fail(f"{relative} attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(datasets, "load_dataset", _hub_fixture)
    _local_data(tmp_path)
    if relative == "vision/shift_multitask.py":
        from types import SimpleNamespace

        from test_vision_shift_source import _write_tree

        _write_tree(tmp_path)
        if sys.platform.startswith("linux"):
            # Exercise the real Grain preflight with Docker's default 64 MiB /dev/shm.
            statvfs = os.statvfs

            def runner_statvfs(path):
                if path == "/dev/shm":
                    return SimpleNamespace(f_bavail=16384, f_frsize=4096)
                return statvfs(path)

            monkeypatch.setattr(os, "statvfs", runner_statvfs)
    elif relative == "vision/wilds_fmow.py":
        from test_vision_wilds_sources import _install_fake_wilds

        _install_fake_wilds(monkeypatch)
    elif relative == "vision/benchmark_datasets.py":
        manifest = tmp_path / "realiad_jsons/realiad_jsons/audiojack.json"
        manifest.parent.mkdir(parents=True)
        path = "OK/S0001/audiojack_0001_OK_C1_time.jpg"
        image = tmp_path / "realiad_1024/audiojack" / path
        image.parent.mkdir(parents=True)
        Image.new("RGB", (4, 3)).save(image)
        manifest.write_text(
            json.dumps(
                {
                    "train": [
                        {
                            "category": "audiojack",
                            "image_path": path,
                            "anomaly_class": "OK",
                            "mask_path": None,
                        }
                    ]
                }
            )
        )
    elif relative == "vision/imagenet16_zenodo.py":
        from test_vision_zenodo_sources import (
            _install_v2_tiny_zenodo_record,
            _write_tiny_imagefolder_zip,
        )

        _install_v2_tiny_zenodo_record(
            monkeypatch,
            *_write_tiny_imagefolder_zip(tmp_path),
            dataset_id="8027520",
            filename="imagenet16.zip",
        )
    script = EXAMPLES / relative
    args, expected = FIXTURE_RUNS[relative]
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    runpy.run_path(str(script), run_name="__main__")
    assert expected in capsys.readouterr().out

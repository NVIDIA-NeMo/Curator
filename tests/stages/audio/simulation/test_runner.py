# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify transcript assembly and unsupported upstream configurations."""

import gzip
import json
import runpy
import sys
import wave
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_curator.stages.audio.simulation import _runner
from nemo_curator.stages.audio.simulation._runner import enrich_manifest, validate_config


@pytest.mark.parametrize(
    ("initial", "markov"),
    [
        ([1, 0, 0, 0], None),
        ([1 - 1e-8, 0, 0, 0], None),
        ([0, 1, 0, 0], [[1, 0, 0, 0], [1, 0, 0, 0], [float("nan")] * 4, [float("nan")] * 4]),
        ([0.25] * 4, [[1, 0, 0, 0]] * 4),
        ([1, 0, 0, 0], [[1, 0, 0, 0], *([[float("nan")] * 4] * 3)]),
    ],
)
def test_fitted_model_accepts_only_reachable_native_rows_without_mutation(
    initial: list[float], markov: list[list[float]] | None
) -> None:
    import numpy as np

    initial_array = np.asarray(initial, dtype=float)
    matrix = np.asarray(markov, dtype=float) if markov is not None else None
    before = initial_array.copy(), None if matrix is None else matrix.copy()
    _runner._validate_single_speaker_model(initial_array, matrix, 0, 4)
    np.testing.assert_array_equal(initial_array, before[0])
    if matrix is not None:
        np.testing.assert_array_equal(matrix, before[1])


@pytest.mark.parametrize(
    ("initial", "markov", "message"),
    [
        ([0, 1, 0, 0], None, "can switch speakers"),
        ([1 - 1e-12, 0, 1e-12, 0], None, "can switch speakers"),
        ([0, 1, 0, 0], [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], "can switch speakers"),
        ([0, 1, 0, 0], [[0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], "can switch speakers"),
        ([float("nan"), 0, 0, 0], None, "invalid reachable probabilities"),
        ([0, 0, 0, 0], None, "invalid reachable probabilities"),
        ([2, 0, 0, 0], None, "invalid reachable probabilities"),
        ([1.1, -0.1, 0, 0], None, "invalid reachable probabilities"),
        ([1, 0, 0], None, "invalid reachable probabilities"),
        ([1, 0, 0, 0], [[1, 0, 0, 0]], "invalid reachable probabilities"),
        ([1, 0, 0, 0], [[float("nan")] * 4] * 4, "invalid reachable probabilities"),
    ],
)
def test_fitted_model_rejects_switches_and_invalid_reachable_distributions(
    initial: list[float], markov: list[list[float]] | None, message: str
) -> None:
    import numpy as np

    with pytest.raises(ValueError, match=message):
        _runner._validate_single_speaker_model(
            np.asarray(initial, dtype=float), np.asarray(markov, dtype=float) if markov is not None else None, 0, 4
        )


def _fitted_config(tmp_path: Path, *, switch: bool) -> tuple[dict, Path]:
    pytest.importorskip("fastmss")
    from lhotse import SupervisionSet
    from lhotse.supervision import SupervisionSegment
    from omegaconf import OmegaConf

    recipes = Path(metadata.distribution("fastmss").locate_file("fastmss/recipes"))
    training = tmp_path / "fit.jsonl.gz"
    SupervisionSet.from_segments(
        SupervisionSegment(
            id=f"fit-{index}",
            recording_id="fit",
            start=2 * index,
            duration=1,
            channel=0,
            speaker=str(index % 2) if switch else "same",
        )
        for index in range(4)
    ).to_file(training)
    config = OmegaConf.to_container(OmegaConf.load(recipes / "default.yaml"), resolve=True)
    config.update(min_max_spk=[1, 1], hmm_fit_transitions_to=str(training), output_dir=str(tmp_path / "output"))
    return config, recipes / "sim.py"


@pytest.mark.parametrize("boost", [None, 2.0])
def test_original_hold_only_fitting_is_accepted_without_config_or_rng_changes(
    tmp_path: Path, boost: float | None
) -> None:
    pytest.importorskip("fastmss")
    import copy
    import random

    import numpy as np
    from fastmss import simulator
    from omegaconf import OmegaConf

    config, script = _fitted_config(tmp_path, switch=False)
    config["boost_overlap_factor"] = boost
    before = copy.deepcopy(config)
    native = simulator.ConversationalMeetingSimulator(OmegaConf.create(config), config["output_dir"], {})
    probabilities = np.asarray(native.hmm_params.p_ind).copy()
    matrix = np.asarray(native.hmm_params.p_markov).copy()
    # Upstream samples NumPy's global RNG; inspect that same state, not a new Generator.
    numpy_state, python_state = np.random.get_state(), random.getstate()  # noqa: NPY002
    _runner.validate_fitted_transitions(config, script)
    numpy_after, python_after = np.random.get_state(), random.getstate()  # noqa: NPY002
    np.testing.assert_equal(numpy_after, numpy_state)
    assert python_after == python_state
    assert config == before
    after = simulator.ConversationalMeetingSimulator(OmegaConf.create(config), config["output_dir"], {})
    np.testing.assert_array_equal(after.hmm_params.p_ind, probabilities)
    np.testing.assert_array_equal(after.hmm_params.p_markov, matrix)
    assert not Path(config["output_dir"]).exists()


def test_fitted_validation_preserves_literal_interpolation_in_resolved_paths(tmp_path: Path) -> None:
    directory = tmp_path / "${dataset}"
    directory.mkdir()
    config, script = _fitted_config(directory, switch=False)
    fitting_path = config["hmm_fit_transitions_to"]
    _runner.validate_fitted_transitions(config, script)
    assert config["hmm_fit_transitions_to"] == fitting_path
    assert not Path(config["output_dir"]).exists()


@pytest.mark.parametrize("markov", [False, True])
def test_original_incompatible_fitting_fails_before_generating(tmp_path: Path, markov: bool) -> None:
    config, script = _fitted_config(tmp_path, switch=True)
    config["use_markov"] = markov
    with pytest.raises(ValueError, match="fitted transition model"):
        _runner.validate_fitted_transitions(config, script)
    assert not Path(config["output_dir"]).exists()


@pytest.mark.parametrize("scope", ["no-fit", "multiple", "mixed", "later-stage", "completed"])
def test_fitted_validation_only_reads_active_exact_one_speaker_native_inputs(tmp_path: Path, scope: str) -> None:
    pytest.importorskip("fastmss")
    script = Path(metadata.distribution("fastmss").locate_file("fastmss/recipes/sim.py"))
    config = {"min_max_spk": [1, 1], "hmm_fit_transitions_to": "/must/not/be/read", "output_dir": str(tmp_path)}
    if scope == "no-fit":
        config["hmm_fit_transitions_to"] = None
    elif scope in {"multiple", "mixed"}:
        config["min_max_spk"] = [2, 4] if scope == "multiple" else [1, 4]
    elif scope == "later-stage":
        config["stage"] = 5
    else:
        marker = tmp_path / "manifests" / ".done_stage4"
        marker.parent.mkdir()
        marker.touch()
    _runner.validate_fitted_transitions(config, script)


@pytest.mark.parametrize("native_name", [False, True])
def test_custom_entry_points_keep_their_fitting_semantics(tmp_path: Path, native_name: bool) -> None:
    script = tmp_path / "recipes" / "sim.py" if native_name else tmp_path / "custom.py"
    script.parent.mkdir(exist_ok=True)
    script.touch()
    config = {"min_max_spk": [1, 1], "hmm_fit_transitions_to": "/must/not/be/read", "output_dir": str(tmp_path)}
    _runner.validate_fitted_transitions(config, script)


@pytest.mark.parametrize(
    "config",
    [
        {"min_max_spk": [0, 1]},
        {"min_max_spk": [3, 2]},
        {"save_anechoic": True, "save_spk": True, "reverberate": True},
        {"save_anechoic": True, "save_spk": True, "reverberate": True, "reverb_prob": 0},
        {"save_anechoic": True, "reverberate": False, "reverb_prob": 1},
    ],
)
def test_unsafe_engine_settings_are_rejected(config: dict) -> None:
    with pytest.raises(ValueError, match="FastMSS"):
        validate_config(config)


@pytest.mark.parametrize(
    "config",
    [
        {"min_max_spk": [1, 1]},
        {"min_max_spk": [1, 4]},
        {"min_max_spk": [1, 1], "use_markov": True},
        {"min_max_spk": [1, 1], "hmm_fit_transitions_to": "native-transitions.jsonl.gz"},
        {"min_max_spk": [2, 4], "max_concurrent_speakers": None},
        {"min_max_spk": [2, 4], "hmm_params": {"p_ind": [0, 0, 1, 0]}, "boost_overlap_factor": 2.0},
        {"min_max_spk": [2, 2]},
        {"save_anechoic": False, "reverberate": False},
        {"save_anechoic": True, "save_spk": True, "reverberate": True, "reverb_prob": 1},
    ],
)
def test_supported_settings_are_accepted(config: dict) -> None:
    validate_config(config)


@pytest.mark.parametrize("missing_text", [False, True])
def test_transcripts_use_recording_identity_and_start_order(tmp_path: Path, missing_text: bool) -> None:
    manifest = tmp_path / "nemo_manifest.json"
    rows = [
        {"audio_filepath": "/audio/renamed.wav", "duration": 4, "custom": "preserved"},
        {"audio_filepath": "/audio/other.wav", "text": "existing transcript"},
    ]
    original = "".join(json.dumps(row) + "\n" for row in rows)
    manifest.write_text(original)
    directory = tmp_path / "manifests"
    directory.mkdir()
    with gzip.open(directory / "synth-source-train-recordings.jsonl.gz", "wt") as output:
        output.write(json.dumps({"id": "meeting", "sources": [{"source": "/audio/renamed.wav"}]}))
    segments = [
        {"recording_id": "meeting", "id": "c", "start": 1, "duration": 2, "text": "later"},
        {"recording_id": "meeting", "id": "b", "start": 0, "duration": 2, "text": "overlap"},
        {"recording_id": "unrelated", "id": "x", "start": 0, "text": "exclude"},
        {"recording_id": "meeting", "id": "a", "start": 0, "duration": 2, "text": " привет "},
    ]
    if missing_text:
        segments[0]["text"] = None
    with gzip.open(directory / "synth-source-train-supervisions.jsonl.gz", "wt", encoding="utf-8") as output:
        output.write("".join(json.dumps(segment) + "\n" for segment in segments))
    if missing_text:
        with pytest.raises(ValueError, match="missing supervision transcripts"):
            enrich_manifest(tmp_path)
        assert manifest.read_text() == original
    else:
        enrich_manifest(tmp_path)
        actual = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        assert actual == [{**rows[0], "text": "привет overlap later"}, rows[1]]


def test_missing_supervisions_fail_instead_of_emitting_unlabelled_meetings(tmp_path: Path) -> None:
    (tmp_path / "nemo_manifest.json").write_text(json.dumps({"audio_filepath": "/audio/meeting.wav"}))
    with pytest.raises(ValueError, match="missing supervision transcripts"):
        enrich_manifest(tmp_path)


@pytest.fixture
def runner_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Use real Hydra composition and script execution without simulator dependencies."""
    installation = tmp_path / "installed toolkit"
    root = installation / "fastmss"
    recipes = root / "recipes"
    recipes.mkdir(parents=True)
    (recipes / "default.yaml").write_text("n_meetings: 7\nmin_max_spk: [2, 2]\noutput_dir: null\n")
    script = recipes / "sim.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "from hydra import compose, initialize_config_dir\n"
        "from omegaconf import OmegaConf\n"
        "args = dict(arg.split('=', 1) for arg in sys.argv[1:] if arg.startswith('--'))\n"
        "with initialize_config_dir(config_dir=args['--config-path'], version_base=None):\n"
        "    cfg = compose(config_name=args['--config-name'], overrides=[arg for arg in sys.argv[1:] if not arg.startswith('--')])\n"
        "    observed = OmegaConf.to_container(cfg, resolve=True)\n"
        "output = Path(cfg.output_dir)\n"
        "output.mkdir(exist_ok=True)\n"
        "observed.update(script=sys.argv[0], import_dir=sys.path[0], root=os.environ['FASTMSS_ROOT'], config_dir=args['--config-path'])\n"
        "(output / 'observed.json').write_text(json.dumps(observed))\n"
        "(output / 'nemo_manifest.json').write_text(json.dumps({'text': 'existing reference', 'custom': 'preserved'}) + '\\n')\n"
    )
    configs = tmp_path / "user configs"
    configs.mkdir()
    output = tmp_path / "generated meetings"
    config = configs / "meeting.yaml"
    config.write_text(
        "defaults: [default, _self_]\n"
        "hydra:\n  searchpath: ['file://${oc.env:FASTMSS_ROOT}/recipes']\n"
        f"output_dir: {json.dumps(str(output))}\n"
        f"data_dir: {json.dumps(str(tmp_path / 'protected data'))}\n"
        f"rir_dir: {json.dumps(str(tmp_path / 'protected rirs'))}\n"
    )
    package = SimpleNamespace(
        files=["fastmss/recipes/sim.py", "fastmss/recipes/default.yaml"],
        locate_file=lambda path: installation / path,
    )
    original_distribution = metadata.distribution
    monkeypatch.setattr(
        metadata, "distribution", lambda name: package if name == "fastmss" else original_distribution(name)
    )
    monkeypatch.setenv("FASTMSS_ROOT", str(root))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", ["_runner.py", str(script), f"--config-path={configs}", "--config-name=meeting"])
    return SimpleNamespace(root=root, script=script, config=config, output=output)


def _speech_inputs(tmp_path: Path, rates: tuple[int, ...]) -> tuple[dict, object]:
    lhotse = pytest.importorskip("lhotse")
    cuts = []
    for index, rate in enumerate(rates):
        path = tmp_path / f"source-{index}.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(rate)
            audio.writeframes(b"\x00\x00" * rate)
        cuts.append(lhotse.Recording.from_file(path).to_cut())
    cutset = lhotse.CutSet.from_cuts(cuts)
    cutset.to_file(tmp_path / "speech_train.jsonl.gz")
    return {
        "manifest_dir": str(tmp_path),
        "manifest_prefix": "speech",
        "dset_splits": ["train"],
        "samplerate": 16000,
    }, cutset


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_runner_rejects_source_sample_rate_before_entrypoint(
    runner_recipe: SimpleNamespace, tmp_path: Path, sample_rate: int
) -> None:
    from omegaconf import OmegaConf

    inputs, _ = _speech_inputs(tmp_path, (16000, sample_rate))
    with runner_recipe.config.open("a") as stream:
        stream.write(OmegaConf.to_yaml(inputs))
    with pytest.raises(ValueError, match=rf"source-1.*{sample_rate} Hz.*16000 Hz.*Resample"):
        _runner.main()
    assert not runner_recipe.output.exists()


@pytest.mark.parametrize("stage", [0, 4])
def test_runner_checks_cached_sample_rate_when_preparation_is_reused(
    runner_recipe: SimpleNamespace, tmp_path: Path, stage: int
) -> None:
    from omegaconf import OmegaConf

    inputs, cuts = _speech_inputs(tmp_path, (8000,))
    cached = tmp_path / "protected data" / "manifests"
    cached.mkdir(parents=True)
    cuts.to_file(cached / "all_cuts.jsonl.gz")
    if stage == 0:
        (cached / ".done_stage1").touch()
    inputs.update(manifest_dir=str(tmp_path / "unavailable source"), stage=stage)
    with runner_recipe.config.open("a") as stream:
        stream.write(OmegaConf.to_yaml(inputs))
    with pytest.raises(ValueError, match=r"all_cuts.*8000 Hz.*16000 Hz.*Resample"):
        _runner.main()
    assert not runner_recipe.output.exists()


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_runner_accepts_effective_sample_rate_after_lhotse_resampling(
    runner_recipe: SimpleNamespace, tmp_path: Path, sample_rate: int
) -> None:
    from omegaconf import OmegaConf

    inputs, cuts = _speech_inputs(tmp_path, (sample_rate,))
    audio = tmp_path / "source-0.wav"
    original = audio.read_bytes()
    cuts.resample(16000).to_file(tmp_path / "speech_train.jsonl.gz")
    with runner_recipe.config.open("a") as stream:
        stream.write(OmegaConf.to_yaml(inputs))
    _runner.main()
    assert (runner_recipe.output / "observed.json").is_file()
    assert audio.read_bytes() == original


def test_runner_sample_rate_uses_resolved_cli_override(runner_recipe: SimpleNamespace, tmp_path: Path) -> None:
    from omegaconf import OmegaConf

    inputs, _ = _speech_inputs(tmp_path, (8000,))
    inputs["samplerate"] = 8000
    with runner_recipe.config.open("a") as stream:
        stream.write(OmegaConf.to_yaml(inputs))
    sys.argv.append("samplerate=16000")
    with pytest.raises(ValueError, match=r"8000 Hz.*16000 Hz"):
        _runner.main()


def test_runner_sample_rate_validates_planned_inputs(runner_recipe: SimpleNamespace, tmp_path: Path) -> None:
    inputs, _ = _speech_inputs(tmp_path, (24000,))
    inputs.update(n_meetings=1, duration=1, min_max_spk=[2, 2])
    planned = runner_recipe.config.with_name("planned.json")
    planned.write_text(json.dumps(inputs))
    sys.argv.extend([f"--planned-config={planned}", "--isolate-work-dirs"])
    with pytest.raises(ValueError, match=r"24000 Hz.*16000 Hz"):
        _runner.main()
    assert not (planned.parent / "observed.json").exists()


def test_runner_sample_rate_does_not_block_manifest_only_stage(runner_recipe: SimpleNamespace) -> None:
    with runner_recipe.config.open("a") as stream:
        stream.write(
            "samplerate: 16000\nmanifest_dir: /unavailable\nmanifest_prefix: source\ndset_splits: [train]\nstage: 5\n"
        )
    _runner.main()
    assert (runner_recipe.output / "observed.json").is_file()


@pytest.mark.parametrize(
    ("script_path", "isolate", "cap"),
    [
        (None, False, -1),
        (None, True, 2),
        ("recipes/sim.py", False, -1),
        ("recipes/sim.py", True, 2),
        ("./recipes/sim.py", True, 2),
        ("fastmss/recipes/sim.py", True, 2),
    ],
)
def test_runner_executes_selected_recipe_with_effective_defaults_and_limits(
    runner_recipe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, isolate: bool, cap: int, script_path: str | None
) -> None:
    original = runner_recipe.config.read_bytes()
    if script_path is not None:
        sys.argv[1] = script_path
        sys.argv.append("--installed-fastmss")
        monkeypatch.setenv("FASTMSS_ROOT", "/obsolete-installation")
    if isolate:
        sys.argv.append("--isolate-work-dirs")
    sys.argv.append(f"--max-meetings={cap}")
    _runner.main()
    observed = json.loads((runner_recipe.output / "observed.json").read_text())
    assert observed["n_meetings"] == (7 if cap == -1 else cap)
    assert observed["min_max_spk"] == [2, 2]
    assert observed["root"] == str(runner_recipe.root)
    assert observed["script"] == str(runner_recipe.script)
    assert observed["import_dir"] == str(runner_recipe.script.parent)
    assert Path(observed["data_dir"]) == (
        runner_recipe.output / "data" if isolate else runner_recipe.config.parent.parent / "protected data"
    )
    assert Path(observed["rir_dir"]) == (
        runner_recipe.output / "rir" if isolate else runner_recipe.config.parent.parent / "protected rirs"
    )
    assert json.loads((runner_recipe.output / "nemo_manifest.json").read_text()) == {
        "text": "existing reference",
        "custom": "preserved",
    }
    assert runner_recipe.config.read_bytes() == original
    assert not (runner_recipe.config.parent.parent / "protected data").exists()
    assert not (runner_recipe.config.parent.parent / "protected rirs").exists()


def test_runner_script_entrypoint_executes_recipe(runner_recipe: SimpleNamespace) -> None:
    runpy.run_path(_runner.__file__, run_name="__main__")
    assert json.loads((runner_recipe.output / "observed.json").read_text())["n_meetings"] == 7


@pytest.mark.parametrize("cap", [0, -2])
def test_runner_rejects_invalid_cap_before_executing_recipe(runner_recipe: SimpleNamespace, cap: int) -> None:
    sys.argv.append(f"--max-meetings={cap}")
    with pytest.raises(ValueError, match="max_meetings must be positive"):
        _runner.main()
    assert not runner_recipe.output.exists()


@pytest.mark.parametrize("count", ["0", "-1", "true", "2.5"])
def test_runner_rejects_invalid_meeting_count_before_execution(runner_recipe: SimpleNamespace, count: str) -> None:
    sys.argv.extend(["--max-meetings=1", f"n_meetings={count}"])
    with pytest.raises(ValueError, match="n_meetings must be a positive integer"):
        _runner.main()
    assert not runner_recipe.output.exists()


def test_runner_reports_missing_worker_distribution(
    runner_recipe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> None:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    sys.argv.append("--installed-fastmss")
    with pytest.raises(RuntimeError, match="install nemo-curator") as error:
        _runner.main()
    assert isinstance(error.value.__cause__, metadata.PackageNotFoundError)
    assert not runner_recipe.output.exists()


@pytest.mark.parametrize("files", [None, ["fastmss/recipes/another.py"]])
def test_runner_rejects_distribution_without_requested_recipe(
    runner_recipe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, files: list[str] | None
) -> None:
    monkeypatch.setattr(metadata, "distribution", lambda _name: SimpleNamespace(files=files))
    sys.argv[1] = "recipes/sim.py"
    sys.argv.append("--installed-fastmss")
    with pytest.raises(FileNotFoundError, match="does not provide the recipe"):
        _runner.main()
    assert not runner_recipe.output.exists()


@pytest.mark.parametrize("empty", [False, True])
def test_enrichment_leaves_missing_or_empty_manifests_for_parent_diagnostics(tmp_path: Path, empty: bool) -> None:
    manifest = tmp_path / "nemo_manifest.json"
    if empty:
        manifest.touch()
    enrich_manifest(tmp_path)
    assert manifest.exists() == empty
    if empty:
        assert manifest.read_bytes() == b""


@pytest.mark.parametrize("override", ["n_meetings=8", "duration=5"])
def test_planned_native_bounds_are_verified_before_recipe_execution(
    runner_recipe: SimpleNamespace, override: str
) -> None:
    sys.argv.extend(
        [
            "--expected-meetings=7",
            "--expected-duration=2",
            "++duration=2",
            override if override.startswith("n_meetings") else "++duration=5",
        ]
    )
    with pytest.raises(ValueError, match="changed since request planning"):
        _runner.main()
    assert not runner_recipe.output.exists()


@pytest.mark.parametrize("cap", [2, -1])
def test_native_bounded_or_isolated_execution_freezes_dependent_settings(
    runner_recipe: SimpleNamespace, cap: int
) -> None:
    original_data = str(runner_recipe.config.parent.parent / "protected data")
    runner_recipe.config.write_text(
        runner_recipe.config.read_text()
        + "\nseed: ${n_meetings}\ncache_alias: ${data_dir}\nliteral: '\\${unresolved}'\n"
    )
    sys.argv.extend(["--isolate-work-dirs", f"--max-meetings={cap}"])
    _runner.main()
    observed = json.loads((runner_recipe.output / "observed.json").read_text())
    assert observed["n_meetings"] == (7 if cap == -1 else cap)
    assert observed["seed"] == 7
    assert observed["cache_alias"] == original_data
    assert observed["literal"] == "${unresolved}"
    assert observed["data_dir"] == str(runner_recipe.output / "data")


def test_frozen_config_cannot_silently_change_other_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="changed during serialization"):
        _runner._frozen_arguments({"seed": 4}, str(tmp_path), ["seed=1"])


def test_isolated_runner_places_frozen_yaml_under_output_even_with_external_tmpdir(
    runner_recipe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    before = {path.name: path.read_bytes() for path in runner_recipe.config.parent.iterdir()}
    monkeypatch.setenv("TMPDIR", str(runner_recipe.config.parent))
    monkeypatch.setattr(tempfile, "tempdir", None)
    sys.argv.append("--isolate-work-dirs")
    _runner.main()
    observed = json.loads((runner_recipe.output / "observed.json").read_text())
    assert Path(observed["config_dir"]).is_relative_to(runner_recipe.output)
    assert {path.name: path.read_bytes() for path in runner_recipe.config.parent.iterdir()} == before

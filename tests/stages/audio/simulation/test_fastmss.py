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

"""Exercise the installed FastMSS, child processes and manifest I/O."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_curator.backends.ray_actor_pool import RayActorPoolExecutor
from nemo_curator.pipeline import Pipeline
from nemo_curator.stages.audio._agent._conformance import assert_agent_ready
from nemo_curator.stages.audio.common import ManifestReaderStage
from nemo_curator.stages.audio.simulation import (
    FastMSS,
    MultiSpeakerSimulationManifestReaderStage,
    MultiSpeakerSimulationStage,
)
from nemo_curator.tasks import EmptyTask, FileGroupTask

_ENTRY_POINT = """
import json
import os
import sys
import time
import wave
from pathlib import Path

from hydra import compose, initialize_config_dir

args = dict(arg.split("=", 1) for arg in sys.argv[1:])
name = args["--config-name"]
with initialize_config_dir(config_dir=args["--config-path"], version_base=None):
    cfg = compose(config_name=name, overrides=[arg for arg in sys.argv[1:] if not arg.startswith("--")])
assert cfg.n_jobs >= 1
assert cfg.save_rttm and cfg.save_nemo_manifest
output = Path(json.loads(args["output_dir"]))
assert str(output) == cfg.output_dir
(output / "arguments.json").write_text(json.dumps(args))
assert os.environ["OMP_NUM_THREADS"] == "1"
assert os.environ["MKL_NUM_THREADS"] == "1"
assert str(Path.cwd()) in os.environ["PYTHONPATH"].split(os.pathsep)
if name == "failure":
    print("intentional child error", flush=True)
    sys.exit(9)
if name == "timeout":
    time.sleep(30)
if name == "missing":
    sys.exit(0)
if name == "empty":
    (output / "nemo_manifest.json").touch()
    sys.exit(0)
audio = output / "meeting.wav"
with wave.open(str(audio), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(b"\\x00\\x00" * 1600)
rttm = output / "meeting.rttm"
rttm.write_text("SPEAKER meeting 1 0.000 0.100 <NA> <NA> speaker-1 <NA> <NA>\\n")
row = {"audio_filepath": str(audio), "duration": 0.1, "text": "hello", "rttm_filepath": str(rttm), "num_speakers": 1, "custom_provenance": name}
(output / "nemo_manifest.json").write_text(json.dumps(row) + "\\n")
"""


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "FastMSS checkout"
    script = root / "recipes" / "sim.py"
    script.parent.mkdir(parents=True)
    script.write_text(_ENTRY_POINT, encoding="utf-8")
    return root


def _config(tmp_path: Path, name: str = "meetings") -> Path:
    config = tmp_path / "configs with spaces" / f"{name}.yaml"
    config.parent.mkdir(exist_ok=True)
    config.write_text("n_meetings: 1\noutput_dir: null\nn_jobs: 1\nstage: 0\nduration: 1\n", encoding="utf-8")
    return config


def test_subprocess_to_audio_tasks_preserves_annotations_and_lineage(checkout: Path, tmp_path: Path) -> None:
    config = _config(tmp_path)
    task = FileGroupTask(dataset_name="simulation", data=[str(config)], _metadata={"source": "reference"})
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout),
        output_dir=str(tmp_path / "generated meetings"),
        jobs_per_config=2,
        overrides=["duration=0.1"],
    )
    groups = stage.process(task)
    rows = ManifestReaderStage().process(groups[0])
    assert len(rows) == 1
    row = rows[0]
    assert row.dataset_name == "simulation"
    assert row._metadata == task._metadata
    assert groups[0]._stage_perf == task._stage_perf
    assert groups[0]._stage_perf is not task._stage_perf
    assert row.data["text"] == "hello"
    assert row.data["custom_provenance"] == "meetings"
    assert Path(row.data["audio_filepath"]).is_file()
    assert Path(row.data["rttm_filepath"]).read_text().startswith("SPEAKER meeting")
    args = json.loads((Path(groups[0].data[0]).parent / "arguments.json").read_text())
    assert args["--config-path"] == str(config.parent)
    assert args["n_jobs"] == "2"
    assert args["duration"] == "0.1"
    assert args["++save_rttm"] == "true"
    assert args["++save_nemo_manifest"] == "true"
    assert stage.resources.cpus == 2


def test_same_named_configs_and_retries_use_separate_output_directories(checkout: Path, tmp_path: Path) -> None:
    first = _config(tmp_path)
    other = tmp_path / "other" / "meetings.yaml"
    other.parent.mkdir()
    other.write_text(first.read_text())
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    groups = stage.process(FileGroupTask(dataset_name="simulation", data=[str(first), str(other)]))
    repeated = stage.process(FileGroupTask(dataset_name="simulation", data=[str(first)]))
    paths = [group.data[0] for group in [*groups, *repeated]]
    assert len(set(paths)) == 3
    assert all(Path(path).is_file() for path in paths)


def test_custom_entry_point(checkout: Path, tmp_path: Path) -> None:
    (checkout / "sim_im_masr.py").write_text(_ENTRY_POINT)
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout), output_dir=str(tmp_path / "output"), script_path="sim_im_masr.py"
    )
    groups = stage.process(FileGroupTask(dataset_name="simulation", data=[str(_config(tmp_path))]))
    assert Path(groups[0].data[0]).is_file()


@pytest.mark.parametrize(
    ("package_root", "script_path"),
    [
        (False, "recipes/sim.py"),
        (True, "recipes/sim.py"),
        (False, "./recipes/sim.py"),
        (False, "fastmss/recipes/sim.py"),
    ],
)
def test_namespaced_checkout_uses_its_own_engine_and_defaults(
    checkout: Path, tmp_path: Path, package_root: bool, script_path: str
) -> None:
    package = checkout / "fastmss"
    package.mkdir()
    (package / "__init__.py").write_text("checkout_identity = 'selected checkout'\n")
    recipes = (checkout / "recipes").rename(package / "recipes")
    (recipes / "default.yaml").write_text("native_default: inherited from selected checkout\n")
    script = recipes / "sim.py"
    script.write_text(
        _ENTRY_POINT
        + "\nimport fastmss\n"
        + "assert fastmss.checkout_identity == 'selected checkout'\n"
        + "assert Path(fastmss.__file__).resolve().parent == Path(__file__).resolve().parent.parent\n"
        + "assert cfg.native_default == 'inherited from selected checkout'\n"
    )
    config = _config(tmp_path)
    config.write_text(
        "defaults: [default, _self_]\n"
        "hydra:\n  searchpath: ['file://${oc.env:FASTMSS_ROOT}/recipes']\n" + config.read_text()
    )
    original = {path: path.read_bytes() for path in package.rglob("*") if path.is_file()}
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(package if package_root else checkout),
        script_path=script_path,
        output_dir=str(tmp_path / "output"),
        isolate_work_dirs=True,
    )
    groups = stage.process(FileGroupTask(dataset_name="namespaced checkout", data=[str(config)]))
    row = MultiSpeakerSimulationManifestReaderStage().process(groups[0])[0]
    assert row.data.text == "hello"
    assert Path(row.data.rttm_filepath).is_file()
    assert {path: path.read_bytes() for path in package.rglob("*") if path.is_file()} == original


def test_child_failure_keeps_diagnostic_log_and_emits_no_manifest(checkout: Path, tmp_path: Path) -> None:
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    with pytest.raises(RuntimeError, match=r"exit code 9.*intentional child error"):
        stage.process(FileGroupTask(dataset_name="simulation", data=[str(_config(tmp_path, "failure"))]))
    logs = list((tmp_path / "output").glob("*/fastmss.log"))
    assert len(logs) == 1
    assert "intentional child error" in logs[0].read_text()
    assert not list((tmp_path / "output").glob("*/nemo_manifest.json"))


@pytest.mark.parametrize("name", ["missing", "empty"])
def test_successful_exit_requires_nonempty_manifest(checkout: Path, tmp_path: Path, name: str) -> None:
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    with pytest.raises(RuntimeError, match="nonempty recording manifest"):
        stage.process(FileGroupTask(dataset_name="simulation", data=[str(_config(tmp_path, name))]))


def test_timeout_stops_child(checkout: Path, tmp_path: Path) -> None:
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout), output_dir=str(tmp_path / "output"), timeout_seconds=0.2
    )
    with pytest.raises(subprocess.TimeoutExpired):
        stage.process(FileGroupTask(dataset_name="simulation", data=[str(_config(tmp_path, "timeout"))]))
    assert not list((tmp_path / "output").glob("*/nemo_manifest.json"))


@pytest.mark.parametrize("override", ["output_dir=/other", "+n_jobs=12", "~save_rttm", "stage=4", "--help"])
def test_rejects_overrides_that_break_output_or_resource_contract(
    checkout: Path, tmp_path: Path, override: str
) -> None:
    with pytest.raises(ValueError, match="override"):
        MultiSpeakerSimulationStage(
            fastmss_root=str(checkout), output_dir=str(tmp_path / "output"), overrides=[override]
        )


def test_rejects_missing_script_and_config(checkout: Path, tmp_path: Path) -> None:
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    with pytest.raises(ValueError, match="YAML config"):
        stage.process(FileGroupTask(dataset_name="simulation", data=[str(tmp_path / "missing.yaml")]))
    stage.script_path = "missing.py"
    with pytest.raises(FileNotFoundError, match="entry point"):
        stage.process(FileGroupTask(dataset_name="simulation", data=[]))


@pytest.mark.parametrize("kwargs", [{"jobs_per_config": 0}, {"timeout_seconds": 0}, {"script_path": "../sim.py"}])
def test_rejects_invalid_configuration(checkout: Path, tmp_path: Path, kwargs: dict) -> None:
    with pytest.raises(ValueError, match=r"jobs_per_config|timeout_seconds|script_path"):
        MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"), **kwargs)


def test_composite_discovers_yaml_and_runs_each_shard(checkout: Path, tmp_path: Path) -> None:
    config = _config(tmp_path)
    composite = FastMSS(
        config_paths=str(config),
        fastmss_root=str(checkout),
        output_dir=str(tmp_path / "output"),
        python_executable=sys.executable,
    )
    partition, simulate, reader = composite.decompose_and_apply_with()
    groups = partition.process(EmptyTask())
    rows = [row for group in groups for output in simulate.process(group) for row in reader.process(output)]
    assert len(rows) == 1
    assert rows[0].data["duration"] == 0.1
    assert_agent_ready(composite, run=False, expected_cardinality="1:N fan-out")


def test_simulation_contract_matches_real_process_boundary(checkout: Path, tmp_path: Path) -> None:
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    config = _config(tmp_path)
    assert_agent_ready(
        stage,
        fixture_factory=lambda: FileGroupTask(dataset_name="simulation", data=[str(config)]),
        expected_cardinality="1:N fan-out",
    )


def test_pipeline_executes_composite_on_actor_pool(checkout: Path, tmp_path: Path) -> None:
    pipeline = Pipeline(
        name="fastmss_cli_boundary",
        stages=[
            FastMSS(
                config_paths=str(_config(tmp_path)),
                fastmss_root=str(checkout),
                output_dir=str(tmp_path / "pipeline-output"),
            )
        ],
    )
    results = pipeline.run(RayActorPoolExecutor(show_progress=False))
    assert len(results) == 1
    assert results[0].data["text"] == "hello"
    assert Path(results[0].data["audio_filepath"]).is_file()


def _aligned_sources(tmp_path: Path, sample_rate: int, speaker_count: int, utterances: int = 1) -> Path:
    pytest.importorskip("lhotse")
    pytest.importorskip("pyroomacoustics")
    import numpy as np
    import soundfile as sf
    from lhotse import CutSet, MonoCut, Recording
    from lhotse.supervision import AlignmentItem, SupervisionSegment

    sources = tmp_path / "sources"
    sources.mkdir()
    cuts = []
    duration = 0.6
    for index in range(speaker_count):
        frequency = 220 + 110 * index
        audio = sources / f"speaker-{index}.wav"
        samples = 0.05 * np.sin(2 * np.pi * frequency * np.arange(int(sample_rate * duration)) / sample_rate)
        sf.write(audio, samples, sample_rate)
        recording = Recording.from_file(audio)
        for utterance in range(utterances):
            supervision = SupervisionSegment(
                id=f"utterance-{index}-{utterance}",
                recording_id=recording.id,
                start=0,
                duration=duration,
                channel=0,
                text="hello world",
                speaker=f"speaker-{index}",
                alignment={"word": [AlignmentItem("hello", 0, 0.3), AlignmentItem("world", 0.3, 0.3)]},
            )
            cuts.append(
                MonoCut(
                    id=f"cut-{index}-{utterance}",
                    start=0,
                    duration=duration,
                    channel=0,
                    recording=recording,
                    supervisions=[supervision],
                )
            )
    CutSet.from_cuts(cuts).resample(16000).to_file(sources / "source_train.jsonl.gz")
    return sources


@pytest.mark.parametrize("sample_rate", [8000, 16000, 24000])
@pytest.mark.parametrize("speaker_count", [1, 2])
def test_real_upstream_generates_audio_and_diarization_reference(
    tmp_path: Path, sample_rate: int, speaker_count: int
) -> None:
    import numpy as np
    import soundfile as sf
    from omegaconf import OmegaConf

    sources = _aligned_sources(tmp_path, sample_rate, speaker_count)
    config = _config(tmp_path)
    OmegaConf.save(
        OmegaConf.create(
            {
                "defaults": ["default", "_self_"],
                "hydra": {"searchpath": ["file://${oc.env:FASTMSS_ROOT}/recipes"]},
                "manifest_dir": str(sources),
                "manifest_prefix": "source",
                "dset_splits": ["train"],
                "min_spk_utt": 1,
                "split_fa_factor": None,
                "seed": 42,
                "n_meetings": 5,
                "duration": 2,
                "min_max_spk": [speaker_count, speaker_count],
                "max_concurrent_speakers": speaker_count,
            }
        ),
        config,
    )
    stage = MultiSpeakerSimulationStage(
        output_dir=str(tmp_path / "generated"),
        overrides=[
            "duration=2",
            "hmm_params.p_ind=[1,0,0,0]" if speaker_count == 1 else "hmm_params.p_ind=[0,0,1,0]",
            "save_spk=true",
        ],
        isolate_work_dirs=True,
        max_meetings=1,
        timeout_seconds=60,
    )
    from nemo_curator.stages.audio.simulation import MultiSpeakerSimulationManifestReaderStage

    original_config = config.read_bytes()
    output = stage.process(FileGroupTask(dataset_name="upstream-smoke", data=[str(config)]))
    assert config.read_bytes() == original_config
    assert (Path(output[0].data[0]).parent / "data" / "manifests" / ".done_stage1").is_file()
    MultiSpeakerSimulationManifestReaderStage().process(output[0])
    rows = ManifestReaderStage().process(output[0])
    assert len(rows) == 1
    row = rows[0].data
    waveform, actual_rate = sf.read(row["audio_filepath"])
    assert actual_rate == 16000
    assert np.isfinite(waveform).all()
    assert np.max(np.abs(waveform)) > 0
    assert row["duration"] == pytest.approx(len(waveform) / actual_rate, abs=1e-5)
    audio_path = Path(row["audio_filepath"])
    for index in range(speaker_count):
        frequency = 220 + 110 * index
        speaker_audio, speaker_rate = sf.read(audio_path.with_stem(f"{audio_path.stem}-spk-speaker-{index}"))
        frequencies = np.fft.rfftfreq(len(speaker_audio), 1 / speaker_rate)
        peak = frequencies[np.argmax(np.abs(np.fft.rfft(speaker_audio))[1:]) + 1]
        assert speaker_rate == actual_rate
        assert peak == pytest.approx(frequency, abs=2)
    annotations = Path(row["rttm_filepath"]).read_text().splitlines()
    assert {line.split()[7] for line in annotations} == {f"speaker-{index}" for index in range(speaker_count)}
    assert row["num_speakers"] == speaker_count
    if speaker_count > 1:
        turns = [
            (float(parts[3]), float(parts[3]) + float(parts[4]), parts[7]) for parts in map(str.split, annotations)
        ]
        assert any(
            a_speaker != b_speaker and min(a_end, b_end) > max(a_start, b_start)
            for a_start, a_end, a_speaker in turns
            for b_start, b_end, b_speaker in turns
        )
    with gzip.open(
        next((Path(output[0].data[0]).parent / "manifests").glob("*-supervisions.jsonl.gz")), "rt"
    ) as source:
        supervisions = sorted(
            (json.loads(line) for line in source), key=lambda segment: (segment["start"], segment["id"])
        )
    assert row["text"] == " ".join(segment["text"].strip() for segment in supervisions)
    assert "hello world" in row["text"]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ("min_max_spk: [0, 1]\n", "1 <= minimum"),
        ("save_spk: true\nsave_anechoic: true\nreverberate: true\nreverb_prob: 0.5\n", "reverb_prob=1"),
    ],
)
def test_resolved_config_is_rejected_before_engine_starts(
    checkout: Path, tmp_path: Path, settings: str, message: str
) -> None:
    config = _config(tmp_path)
    with config.open("a") as output:
        output.write(settings)
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    with pytest.raises(RuntimeError, match="exit code"):
        stage.process(FileGroupTask(dataset_name="simulation", data=[str(config)]))
    assert message in next((tmp_path / "output").glob("*/fastmss.log")).read_text()
    assert not list((tmp_path / "output").glob("*/arguments.json"))
    assert not list((tmp_path / "output").glob("*/nemo_manifest.json"))


def test_preflight_uses_cli_overrides_over_yaml_settings(checkout: Path, tmp_path: Path) -> None:
    config = _config(tmp_path)
    with config.open("a") as output:
        output.write("min_max_spk: [1, 1]\nsave_anechoic: true\nreverberate: true\nreverb_prob: 0.5\n")
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout),
        output_dir=str(tmp_path / "output"),
        overrides=["min_max_spk=[2,2]", "reverb_prob=1"],
    )
    groups = stage.process(FileGroupTask(dataset_name="simulation", data=[str(config)]))
    assert ManifestReaderStage().process(groups[0])[0].data["text"] == "hello"


@pytest.mark.parametrize(
    "settings",
    [
        {"min_max_spk": [1, 1], "hmm_params": {"p_ind": [0.25, 0.25, 0.25, 0.25]}},
        {"min_max_spk": [1, 1], "use_markov": True},
        {"min_max_spk": [1, 1], "hmm_fit_transitions_to": "/native/supervisions.jsonl.gz"},
        {"min_max_spk": [1, 4], "max_concurrent_speakers": None, "boost_overlap_factor": 2.0},
    ],
)
def test_native_turn_taking_options_pass_through_unchanged(checkout: Path, tmp_path: Path, settings: dict) -> None:
    from omegaconf import OmegaConf

    config = _config(tmp_path)
    OmegaConf.save(OmegaConf.merge(OmegaConf.load(config), settings), config)
    original = config.read_bytes()
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout), output_dir=str(tmp_path / "output"), isolate_work_dirs=True, max_meetings=1
    )
    groups = stage.process(FileGroupTask(dataset_name="native-options", data=[str(config)]))
    observed = json.loads((Path(groups[0].data[0]).parent / "effective_config.json").read_text())
    assert {key: observed[key] for key in settings} == settings
    assert config.read_bytes() == original


@pytest.mark.parametrize(
    ("speaker_count", "fitted", "compatible"),
    [(1, False, True), (2, False, True), (3, False, True), (4, False, True), (1, True, False), (1, True, True)],
)
def test_original_paper_recipes_match_direct_fastmss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speaker_count: int, fitted: bool, compatible: bool
) -> None:
    pytest.importorskip("fastmss")
    pytest.importorskip("lhotse")
    pytest.importorskip("pyroomacoustics")
    from importlib.metadata import distribution

    import soundfile as sf
    from hydra import compose, initialize_config_dir
    from lhotse import SupervisionSet
    from lhotse.supervision import SupervisionSegment
    from omegaconf import OmegaConf

    sources = _aligned_sources(tmp_path, 16000, 4, utterances=5)
    package = distribution("fastmss")
    recipes = Path(package.locate_file("fastmss/recipes"))
    variant = "nsf_estimate_clean" if fitted else "clean"
    recipe = recipes / "paper" / "diarization" / variant / f"librispeech_{speaker_count}spk.yaml"
    original = recipe.read_bytes()
    monkeypatch.setenv("SIM_OUT_ROOT", str(tmp_path / "unused-output"))
    monkeypatch.setenv("MANIFEST_DIR", str(tmp_path))
    monkeypatch.setenv("MUSAN_ROOT", str(tmp_path / "unused-noise"))
    if fitted:
        training = tmp_path / "notsofar1" / "notsofar1_sdm_train_set_240825.1_train_supervisions.jsonl.gz"
        training.parent.mkdir()
        SupervisionSet.from_segments(
            SupervisionSegment(
                id=f"fit-{index}",
                recording_id="fit",
                start=2 * index,
                duration=1,
                channel=0,
                speaker="same" if compatible else str(index % 2),
            )
            for index in range(4)
        ).to_file(training)
    common = [
        "n_meetings=1",
        f"duration={2 if fitted else 0.1}",
        f"manifest_dir={json.dumps(str(sources))}",
        "manifest_prefix=source",
        "dset_splits=[train]",
    ]
    direct = tmp_path / "direct"
    managed = [
        f"output_dir={json.dumps(str(direct))}",
        f"data_dir={json.dumps(str(direct / 'data'))}",
        f"rir_dir={json.dumps(str(direct / 'rirs'))}",
        "n_jobs=1",
        "save_rttm=true",
        "save_nemo_manifest=true",
    ]
    with initialize_config_dir(config_dir=str(recipe.parent), version_base=None):
        expected = OmegaConf.to_container(
            compose(config_name=recipe.stem, overrides=[*common, *managed]), resolve=True
        )
    native = subprocess.run(  # noqa: S603 - pinned installed entry point and test-owned paths
        [
            sys.executable,
            str(recipes / "sim.py"),
            f"--config-path={recipe.parent}",
            f"--config-name={recipe.stem}",
            *common,
            *managed,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    stage = MultiSpeakerSimulationStage(
        output_dir=str(tmp_path / "curator"),
        overrides=common,
        isolate_work_dirs=True,
        max_meetings=1,
        timeout_seconds=120,
    )
    task = FileGroupTask(dataset_name="original-recipe", data=[str(recipe)])
    if native.returncode:
        # This pinned upstream model fits a switch-only distribution for one speaker.
        assert fitted, native.stdout + native.stderr
        assert "cannot be empty" in native.stderr, native.stdout + native.stderr
        with pytest.raises(RuntimeError, match="fitted transition model can switch speakers"):
            stage.process(task)
        assert not list((tmp_path / "curator").rglob("*.wav"))
        assert not list((tmp_path / "curator").rglob(".done_stage1"))
        assert recipe.read_bytes() == original
        return
    assert native.returncode == 0, native.stdout + native.stderr
    group = stage.process(task)[0]
    observed = json.loads((Path(group.data[0]).parent / "effective_config.json").read_text())
    for config in (expected, observed):
        for key in ("output_dir", "data_dir", "rir_dir"):
            config.pop(key)
    assert observed == expected
    for manifest in [direct / "nemo_manifest.json", Path(group.data[0])]:
        (row,) = [json.loads(line) for line in manifest.read_text().splitlines()]
        labels = {line.split()[7] for line in Path(row["rttm_filepath"]).read_text().splitlines()}
        assert len(labels) == speaker_count
        assert sf.info(row["audio_filepath"]).samplerate == 16000
    assert recipe.read_bytes() == original


@pytest.mark.parametrize("sample_rate", [8000, 24000])
def test_sample_rate_mismatch_fails_pipeline_before_engine_runs(
    checkout: Path, tmp_path: Path, sample_rate: int
) -> None:
    import wave

    lhotse = pytest.importorskip("lhotse")
    from omegaconf import OmegaConf

    audio_path = tmp_path / "speech.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\x00\x00" * sample_rate)
    cut = lhotse.Recording.from_file(audio_path).to_cut()
    lhotse.CutSet.from_cuts([cut]).to_file(tmp_path / "speech_train.jsonl.gz")
    config = _config(tmp_path)
    with config.open("a") as stream:
        stream.write(
            OmegaConf.to_yaml(
                {
                    "manifest_dir": str(tmp_path),
                    "manifest_prefix": "speech",
                    "dset_splits": ["train"],
                    "samplerate": 16000,
                }
            )
        )
    stage = MultiSpeakerSimulationStage(fastmss_root=str(checkout), output_dir=str(tmp_path / "output"))
    with pytest.raises(RuntimeError, match=rf"{sample_rate} Hz.*16000 Hz.*Resample"):
        stage.process(FileGroupTask(dataset_name="sample-rate", data=[str(config)]))
    assert not list((tmp_path / "output").glob("*/arguments.json"))
    assert not list((tmp_path / "output").rglob("*.wav"))


def test_real_runner_isolates_yaml_and_override_caches_and_preserves_yaml_identity(checkout: Path, tmp_path: Path):
    config = _config(tmp_path)
    config.with_suffix(".yml").write_text("n_meetings: 99\n")
    outside_data = tmp_path / "protected-data"
    outside_rir = tmp_path / "protected-rir"
    with config.open("a") as stream:
        stream.write(f"data_dir: {outside_data}\nrir_dir: {outside_rir}\n")
    original = config.read_bytes()
    script = checkout / "recipes" / "sim.py"
    script.write_text(
        script.read_text().replace(
            "assert cfg.n_jobs >= 1",
            "assert cfg.n_jobs >= 1\nassert cfg.n_meetings == 1\nassert Path(cfg.data_dir).parent == Path(cfg.output_dir)\nassert Path(cfg.rir_dir).parent == Path(cfg.output_dir)\nPath(cfg.data_dir).mkdir()\nPath(cfg.rir_dir).mkdir()",
        )
    )
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout),
        output_dir=str(tmp_path / "output"),
        isolate_work_dirs=True,
        max_meetings=1,
        overrides=["n_meetings=8", f"data_dir={outside_data}"],
    )
    groups = stage.process(FileGroupTask(dataset_name="test", data=[str(config)]))
    assert len(groups) == 1
    assert ManifestReaderStage().process(groups[0])[0].data.custom_provenance == "meetings"
    assert not outside_data.exists()
    assert not outside_rir.exists()
    assert config.read_bytes() == original
    with pytest.raises(ValueError, match=r"\.yaml"):
        stage.process(FileGroupTask(dataset_name="test", data=[str(config.with_suffix(".yml"))]))


def test_planned_configuration_cannot_silently_ignore_additional_overrides(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no additional overrides"):
        MultiSpeakerSimulationStage(
            output_dir=str(tmp_path / "generated"),
            isolate_work_dirs=True,
            max_meetings=1,
            planned_config={"n_meetings": 4, "seed": 4},
            overrides=["seed=1"],
        )
    assert not (tmp_path / "generated").exists()


def test_meeting_reader_rejects_rttm_that_would_merge_whitespace_speaker_ids(tmp_path: Path) -> None:
    audio = tmp_path / "meeting.wav"
    audio.touch()
    rttm = tmp_path / "meeting.rttm"
    rttm.write_text("SPEAKER meeting 0 0 0.6 <NA> <NA> Speaker 0 <NA> <NA>\n")
    manifest = tmp_path / "nemo_manifest.json"
    manifest.write_text(
        json.dumps({"audio_filepath": str(audio), "duration": 1, "text": "hello", "rttm_filepath": str(rttm)}) + "\n"
    )
    with pytest.raises(ValueError, match="RTTM"):
        MultiSpeakerSimulationManifestReaderStage().process(
            FileGroupTask(dataset_name="invalid_rttm", data=[str(manifest)])
        )


def test_isolated_native_worker_redirects_ambient_temp_paths(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    before = {path.name: path.read_bytes() for path in config.parent.iterdir()}
    monkeypatch.setenv("TMPDIR", str(config.parent))
    script = checkout / "recipes" / "sim.py"
    script.write_text(
        script.read_text().replace(
            "assert cfg.n_jobs >= 1",
            "assert cfg.n_jobs >= 1\nimport tempfile\nassert Path(tempfile.gettempdir()) == Path(cfg.output_dir)",
        )
    )
    stage = MultiSpeakerSimulationStage(
        fastmss_root=str(checkout), output_dir=str(tmp_path / "output"), isolate_work_dirs=True, max_meetings=1
    )
    assert stage.process(FileGroupTask(dataset_name="temp_isolation", data=[str(config)]))
    assert {path.name: path.read_bytes() for path in config.parent.iterdir()} == before

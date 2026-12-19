# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""``config_hash`` is the confirm gate: what the user approved is what runs.

Its invariants were held only by the implementation. Each one below is load-bearing for a
workflow that breaks silently -- an approval that stops matching, or a gate that stops
distinguishing -- rather than for anything a type checker or a passing pipeline would catch.
"""

from __future__ import annotations

import pytest

from nemo_curator.stages.audio.audio_agent.recipe import Recipe, StageRef

_BASE = {
    "stages": [{"ref": "MonoConversionStage", "params": {"a": 1, "b": 2}}],
    "inputs": {"x": "/d", "y": 2},
    "preset": "p",
}


def _hash(payload: dict) -> str:
    return Recipe.from_dict(payload).freeze().config_hash


def test_asr_card_presets_build_with_explicit_duration_budgets() -> None:
    from nemo_curator.stages.audio.audio_agent.index import get_index
    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    for name, params in get_index().card("ASRStage")["presets"].items():
        recipe = Recipe.from_dict({"stages": [{"ref": "ASRStage", "params": params}]}).freeze()
        before = recipe.config_hash
        stages, errors = build_stages(recipe)
        assert not errors, (name, errors)
        assert stages is not None
        assert stages[0].max_audio_sec_per_actor >= stages[0].max_inference_duration_s
        assert recipe.config_hash == before


def test_missing_asr_budget_is_reported_without_mutating_the_recipe() -> None:
    from nemo_curator.stages.audio.audio_agent.index import get_index
    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    params = dict(get_index().card("ASRStage")["presets"]["english_parakeet"])
    params.pop("max_audio_sec_per_actor")
    recipe = Recipe.from_dict({"stages": [{"ref": "ASRStage", "params": params}]}).freeze()
    before = recipe.to_dict()
    stages, errors = build_stages(recipe)
    assert stages is None
    assert "max_audio_sec_per_actor" in str(errors)
    assert recipe.to_dict() == before


def test_an_adapter_that_cannot_be_imported_is_reported_before_the_run() -> None:
    from nemo_curator.stages.audio.audio_agent.index import get_index
    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    params = dict(get_index().card("ASRStage")["presets"]["english_parakeet"])
    params["adapter_target"] = "nemo_curator.models.audio.asr.no_such_module.NoSuchAdapter"
    stages, issues = build_stages(Recipe.from_dict({"stages": [{"ref": "ASRStage", "params": params}]}))

    assert stages is None
    assert [issue["code"] for issue in issues] == ["adapter_import_error"]
    assert "no_such_module" in issues[0]["message"]


def test_a_composite_child_adapter_that_cannot_be_imported_is_reported_before_the_run() -> None:
    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    config = {"vad": {"adapter_target": "nemo_curator.models.audio.vad.no_such_module.NoSuchAdapter"}}
    recipe = Recipe.from_dict({"stages": [{"ref": "AudioDataFilterStage", "params": {"config": config}}]})
    stages, issues = build_stages(recipe)

    assert stages is None
    assert [issue["code"] for issue in issues] == ["adapter_import_error"]
    assert "AudioDataFilterStage -> VADSegmentationStage" in issues[0]["message"]


@pytest.mark.parametrize(
    ("ref", "adapter_target", "package"),
    [
        ("VADSegmentationStage", "nemo_curator.models.audio.vad.whisperx.WhisperXVADAdapter", "whisperx"),
        (
            "InferenceDiarizationStage",
            "nemo_curator.models.audio.speaker_diarization.pyannote.PyAnnoteDiarizationAdapter",
            "pyannote.audio",
        ),
    ],
)
def test_a_package_an_adapter_requires_is_reported_before_the_run(
    monkeypatch: pytest.MonkeyPatch, ref: str, adapter_target: str, package: str
) -> None:
    import importlib.util

    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == package else find_spec(name, *a))
    recipe = Recipe.from_dict({"stages": [{"ref": ref, "params": {"adapter_target": adapter_target}}]})
    stages, issues = build_stages(recipe)

    assert stages is None
    assert [issue["code"] for issue in issues] == ["adapter_import_error"]
    assert package in issues[0]["message"]


def test_a_stage_with_a_runtime_env_leaves_its_adapter_packages_to_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "whisperx" else find_spec(name, *a)
    )
    params = {
        "adapter_target": "nemo_curator.models.audio.vad.whisperx.WhisperXVADAdapter",
        "runtime_env": {"pip": ["whisperx"]},
    }
    stages, issues = build_stages(Recipe.from_dict({"stages": [{"ref": "VADSegmentationStage", "params": params}]}))

    assert issues == []
    assert stages is not None
    assert stages[0].runtime_env == {"pip": ["whisperx"]}


def test_a_runtime_env_that_installs_nothing_keeps_the_adapter_package_check(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "whisperx" else find_spec(name, *a)
    )
    params = {
        "adapter_target": "nemo_curator.models.audio.vad.whisperx.WhisperXVADAdapter",
        "runtime_env": {"env_vars": {"HF_HUB_OFFLINE": "1"}},
    }
    stages, issues = build_stages(Recipe.from_dict({"stages": [{"ref": "VADSegmentationStage", "params": params}]}))

    assert stages is None
    assert [issue["code"] for issue in issues] == ["adapter_import_error"]


def test_an_adapter_kwargs_key_the_adapter_does_not_take_is_reported_before_the_run() -> None:
    from nemo_curator.stages.audio.audio_agent.recipe import build_stages

    params = {"adapter_kwargs": {"model_path": "/models/diar.nemo"}}  # the adapter takes model_id
    stages, issues = build_stages(Recipe.from_dict({"stages": [{"ref": "SpeakerSeparationStage", "params": params}]}))

    assert stages is None
    assert [issue["code"] for issue in issues] == ["bad_params"]
    assert "model_path" in issues[0]["message"]
    assert "model_id" in issues[0]["fix"]


class TestTheConfirmGateAnchor:
    def test_a_round_trip_through_to_dict_keeps_the_hash(self) -> None:
        """The host is handed a hash by ``validate`` and passes the recipe back to ``run`` as a
        dict. If the trip out and back moved the hash, every approval would be refused as an
        integrity failure, and the message would blame the host for changing the plan."""
        recipe = Recipe.from_dict(_BASE).freeze()

        assert Recipe.from_dict(recipe.to_dict()).compute_hash() == recipe.compute_hash()

    def test_the_hash_does_not_depend_on_key_order(self) -> None:
        """Between the two calls the recipe passes through a language model, which re-emits
        JSON with its keys wherever it likes. Order-sensitivity here would read as a tampering
        refusal on a recipe nobody tampered with -- intermittently, which is worse."""
        shuffled = {
            "preset": "p",
            "inputs": {"y": 2, "x": "/d"},
            "stages": [{"params": {"b": 2, "a": 1}, "ref": "MonoConversionStage"}],
        }

        assert _hash(shuffled) == _hash(_BASE)

    def test_the_recomputable_annotations_do_not_touch_the_hash(self) -> None:
        """``run`` attaches these to the saved recipe itself, so they arrive back on the next
        call. The docstring on ``_canonical`` calls the hash portable and the comment above
        ``config_hash`` warns that widening it breaks already-frozen recipes: pick one of these
        up and every shipped recipe's approval stops matching, on a machine that merely planned
        or ran differently.
        """
        annotated = Recipe.from_dict(_BASE).freeze().to_dict()
        annotated.update(
            {
                "machine_plan": {"workers": 8},
                "data_derived": {"observed_sample_rate": 16000},
                "config_strategy": [{"param": "a", "source": "data_informed"}],
                "knowledge_version": "9",
                "parent_run_id": "run-2026-08-16",
            }
        )

        assert Recipe.from_dict(annotated).compute_hash() == _hash(_BASE)

    @pytest.mark.parametrize(
        ("label", "mutation"),
        [
            ("a stage param", {"stages": [{"ref": "MonoConversionStage", "params": {"a": 1, "b": 3}}]}),
            ("the stage ref", {"stages": [{"ref": "ResampleAudioStage", "params": {"a": 1, "b": 2}}]}),
            ("an input", {"inputs": {"x": "/other", "y": 2}}),
            ("the preset", {"preset": "q"}),
        ],
    )
    def test_a_change_to_what_runs_moves_the_hash(self, label: str, mutation: dict) -> None:
        """The other half of the gate. A hash that ignored any of these would let an approval
        for one pipeline authorise a different one."""
        assert _hash({**_BASE, **mutation}) != _hash(_BASE), label

    # The acceptance contract's place in the gate -- inside ``config_hash``, outside
    # ``semantic_hash`` -- is already pinned by test_reuse.py::test_acceptance_change_leaves
    # _semantic_hash_alone, which asserts all three hashes at once.

    def test_planning_preference_round_trips_without_changing_any_hash(self) -> None:
        easy = Recipe.from_dict(
            {
                **_BASE,
                "planning_preference": {
                    "schema_version": 1,
                    "curation_mode": "refine_later",
                    "source": "explicit_user_choice",
                },
            }
        ).freeze()
        fast = Recipe.from_dict(
            {
                **_BASE,
                "planning_preference": {
                    "schema_version": 1,
                    "curation_mode": "fast_first",
                    "source": "inferred_from_request",
                },
            }
        ).freeze()
        old = Recipe.from_dict(_BASE).freeze()

        assert easy.to_dict()["planning_preference"] == easy.planning_preference
        assert "planning_preference" not in old.to_dict()
        assert (
            (
                easy.config_hash,
                easy.semantic_hash,
                easy.contract_hash,
            )
            == (
                fast.config_hash,
                fast.semantic_hash,
                fast.contract_hash,
            )
            == (
                old.config_hash,
                old.semantic_hash,
                old.contract_hash,
            )
        )
        assert Recipe.from_dict(easy.to_dict()).planning_preference == easy.planning_preference

    @pytest.mark.parametrize(
        "bad",
        [
            "refine_later",
            {},
            {
                "schema_version": 2,
                "curation_mode": "refine_later",
                "source": "explicit_user_choice",
            },
            {
                "schema_version": 1,
                "curation_mode": "always_checkpoint",
                "source": "explicit_user_choice",
            },
            {
                "schema_version": 1,
                "curation_mode": "fast_first",
                "source": "guessed_from_folder",
            },
            {
                "schema_version": 1,
                "curation_mode": ["refine_later"],
                "source": "explicit_user_choice",
            },
            {
                "schema_version": 1,
                "curation_mode": "fast_first",
                "source": {"kind": "explicit_user_choice"},
            },
        ],
    )
    def test_invalid_present_planning_preference_is_actionable(
        self,
        bad: object,
    ) -> None:
        with pytest.raises(ValueError, match="planning_preference"):
            Recipe.from_dict({**_BASE, "planning_preference": bad})


class TestAMalformedStageEntrySaysWhatIsWrong:
    """``validate`` exists to hand a host something it can act on. A recipe malformed in the
    ``stages`` shape has always said so by name; ``params`` had no such check and fell through
    to whatever ``dict()`` raised -- for a string, a message about update sequence elements,
    and for a list, a ``TypeError``, which is not the type the rest of this parser raises.
    """

    @pytest.mark.parametrize("bad", ["sample_rate=16000", [1, 2], 7, ("a", "b", "c")])
    def test_params_that_are_not_a_mapping_are_named(self, bad: object) -> None:
        with pytest.raises(ValueError, match="'params' must be a mapping") as caught:
            StageRef.from_dict({"ref": "MonoConversionStage", "params": bad})

        assert "MonoConversionStage" in str(caught.value), "the host has to know which stage"

    @pytest.mark.parametrize(
        ("params", "expected"),
        [(None, {}), ({}, {}), ({"a": 1}, {"a": 1}), ([("a", 1)], {"a": 1})],
    )
    def test_everything_that_parsed_before_still_parses(self, params: object, expected: dict) -> None:
        """The conversion itself is untouched, including a list of key/value pairs, which
        ``dict()`` has always accepted."""
        assert StageRef.from_dict({"ref": "S", "params": params}).params == expected

    @pytest.mark.parametrize("bad", ["oops", [1, 2], 7])
    def test_recipe_inputs_that_are_not_a_mapping_are_named(self, bad: object) -> None:
        """``inputs`` sat one line away from ``stages`` and landed the same way ``params`` did."""
        with pytest.raises(ValueError, match="'inputs' must be a mapping"):
            Recipe.from_dict({"stages": [], "inputs": bad})

    @pytest.mark.parametrize(
        ("inputs", "expected"), [(None, {}), ({}, {}), ({"a": 1}, {"a": 1}), ([("a", 1)], {"a": 1})]
    )
    def test_inputs_that_parsed_before_still_parse(self, inputs: object, expected: dict) -> None:
        assert Recipe.from_dict({"stages": [], "inputs": inputs}).inputs == expected

    def test_every_malformed_shape_raises_one_error_type(self) -> None:
        """``acceptance.py`` calls it "one public schema-error type" and suppresses ruff's
        TRY004 to keep it. A host that catches ``ValueError`` to turn a bad recipe into a
        message would otherwise miss the two shapes that used to surface a ``TypeError``.
        """
        malformed = [
            {"stages": {"ref": "S"}},
            {"stages": ["MonoConversionStage"]},
            {"stages": [{"ref": "S", "params": [1, 2]}]},
            {"stages": [], "inputs": [1, 2]},
            {"stages": [], "acceptance_criteria": [{"nope": 1}]},
        ]
        for payload in malformed:
            with pytest.raises(ValueError):  # noqa: PT011
                Recipe.from_dict(payload)


@pytest.mark.parametrize(
    "setting",
    [
        {"batch_size": 2},
        {"resources": {"gpus": 1}},
        {"num_workers": 2},
        {"runtime_env": {"env_vars": {"OMP_NUM_THREADS": "2"}}},
    ],
)
def test_execution_settings_are_bound_to_recipe_identity(setting: dict[str, object]) -> None:
    baseline = Recipe.from_dict({"stages": [{"ref": "AudioToDocumentStage"}]}).freeze()
    changed = Recipe.from_dict({"stages": [{"ref": "AudioToDocumentStage", "params": setting}]}).freeze()

    assert changed.semantic_hash != baseline.semantic_hash
    assert changed.stages[0].semantic_params() == setting


def test_batch_sensitive_serialization_changes_the_step_chain() -> None:
    from nemo_curator.stages.audio.audio_agent.artifacts import step_keys
    from nemo_curator.stages.audio.io.convert import AudioToDocumentStage
    from nemo_curator.tasks import AudioTask

    converter = AudioToDocumentStage()
    tasks = [AudioTask(data={"text": "a"}), AudioTask(data={"text": "b", "speaker_id": "s"})]
    singleton_rows = [converter.process_batch([task])[0].data.to_json(orient="records", lines=True) for task in tasks]
    combined_rows = converter.process_batch(tasks)[0].data.to_json(orient="records", lines=True)
    assert "".join(singleton_rows) != combined_rows

    recipes = [
        Recipe.from_dict({"stages": [{"ref": "AudioToDocumentStage", "params": {"batch_size": size}}]}).freeze()
        for size in (1, 2)
    ]
    assert step_keys(recipes[0], "stat:batch-sensitive") != step_keys(recipes[1], "stat:batch-sensitive")

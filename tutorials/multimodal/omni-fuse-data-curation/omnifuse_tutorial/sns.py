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

"""Symmetric Nucleus Subsampling (SNS): keep only the raw and annotation content that explain each other."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import easydict
import ffmpeg
import librosa
import numpy as np
import soundfile as sf
import spacy
import torch
from huggingface_hub import snapshot_download
from lighthouse.models import CGDETRPredictor
from loguru import logger
from PIL import Image, ImageOps
from torch.nn import functional
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from omnifuse_tutorial.config import EMBEDDING_DIM
from omnifuse_tutorial.data import cosine, fingerprint, unit
from omnifuse_tutorial.models import OmniEmbed
from omnifuse_tutorial.nvidia_api import NvidiaApi

if TYPE_CHECKING:
    from collections.abc import Iterable

    from spacy.language import Language

    from omnifuse_tutorial.config import ExperimentConfig, SNSConfig

MI_EPS = 0.05
EMBEDDING_BATCH_SIZE = 16
MAX_VIDEO_SEGMENTS = 5
MAX_AUDIO_SEGMENTS = 5
MIN_SEGMENT_DURATION = 2.0
GROUNDING_DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
AMDETR_REPO_ID = "lighthouse-emnlp2024/AM-DETR"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
MEDIA = ("image", "audio", "video")
SNS_PROMPTS = {
    "image": "Describe the annotation-relevant visual content in this image in detail.",
    "audio": "Transcribe and describe the annotation-relevant sounds in this audio in detail.",
    "video": "Describe the annotation-relevant events and actions in this video in detail.",
}


class SNS:
    """Forward SNS trims the raw side to annotation-relevant content; backward SNS trims annotation sentences.

    A candidate is kept only if it passes the mutual-information gate
    `sim(candidate) >= mi_ratio * max(sim(original), MI_EPS)`.
    Descriptions come from the NVIDIA API, similarity from local Omni-Embed, and media extraction from
    Grounding-DINO (image), AM-DETR (audio), and CG-DETR (video).
    """

    def __init__(self, config: ExperimentConfig):
        self.config, self.dim, self._eee, self.api = config.sns, EMBEDDING_DIM, config.eee, None
        self.modalities = tuple(sorted({pool.modality for pool in config.data_pools}))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.omni = OmniEmbed(device)
        self.extractor = ForwardExtractor(config.sns, config.run_dir / "sns" / "media", device)
        self.nlp: Language | None = None
        self.text_cache, self.media_cache, self.descriptions = {}, {}, {}

    def download(self) -> None:
        """Download all local SNS models required by the configured direction and data pools."""
        if not self.config.enabled:
            return
        self.omni.download()
        if self.config.direction in {"forward", "bidirectional"}:
            self.extractor.download(self.modalities)

    def load(self) -> None:
        """Load all local SNS tokenizers/processors and models onto the target device from local cache."""
        if not self.config.enabled:
            return
        self.omni.load_processor()
        self.omni.load_model()
        if self.config.direction in {"forward", "bidirectional"}:
            self.nlp = load_spacy()
            self.extractor.load(self.modalities)

    def process_record(self, record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return the SNS-updated record and its manifest row."""
        try:
            return self._process(record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[{}] SNS failed, keeping original: {}: {}", record.get("pair_id"), type(exc).__name__, exc)
            raw_val, ann_val = record.get("raw_text"), record.get("annotation")
            output = {
                **record,
                "sns_raw_text": (raw_val.strip() or None) if isinstance(raw_val, str) else None,
                "sns_annotation": ann_val.strip() if isinstance(ann_val, str) else "",
            }
            manifest = self._manifest(record, output, self.config.enabled, accepted=False, reason="processing_error")
            return output, {
                **manifest,
                "status": "error",
                "error": {"type": type(exc).__name__, "message": str(exc)[:1000]},
            }

    def _process(self, record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.config.enabled:
            output = {**record, "sns_raw_text": record.get("raw_text"), "sns_annotation": record.get("annotation")}
            return output, self._manifest(record, output, enabled=False, accepted=False, reason="disabled")
        raw_val, ann_val = record.get("raw_text"), record.get("annotation")
        output = {
            **record,
            "sns_raw_text": (raw_val.strip() or None) if isinstance(raw_val, str) else None,
            "sns_annotation": ann_val.strip() if isinstance(ann_val, str) else "",
        }
        result, decisions = output, []
        if self.config.direction in {"forward", "bidirectional"}:
            result, decision = self._forward(output)
            decisions.append(decision)
        if self.config.direction in {"backward", "bidirectional"}:
            backward, decision = self._backward(output)
            result = {**result, "sns_annotation": backward["sns_annotation"]} if decisions else backward
            decisions.append(decision)
        accepted = any(decision.get("accepted") for decision in decisions)
        manifest = self._manifest(record, result, enabled=True, accepted=accepted, reason="processed")
        return result, {**manifest, "decisions": decisions}

    def _manifest(self, original: dict, output: dict, enabled: bool, accepted: bool, reason: str) -> dict[str, Any]:
        return {
            "pair_id": original["pair_id"],
            "pool": original["pool"],
            "modality": original["modality"],
            "enabled": enabled,
            "direction": self.config.direction,
            "accepted": accepted,
            "reason": reason,
            "original_raw_path": original.get("raw_path"),
            "original_annotation": original.get("annotation"),
            "sns_raw_text": output.get("sns_raw_text"),
            "sns_annotation": output.get("sns_annotation"),
            "thresholds": {
                "mi_eps": MI_EPS,
                **{key: value for key, value in vars(self.config).items() if key.startswith(("mi_", "tau_"))},
            },
        }

    def _forward(self, record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.nlp is None:
            msg = "SNS.load() must be called before running forward SNS."
            raise RuntimeError(msg)
        annotation = next(
            (v.strip() for k in ("sns_annotation", "annotation") if isinstance(v := record.get(k), str) and v.strip()),
            "",
        )
        if record["modality"] != "text":
            return self._forward_media(record, annotation)
        raw_val = record.get("raw_text")
        raw = raw_val.strip() if isinstance(raw_val, str) else ""
        components = annotation_components(annotation, self.nlp)
        sentences = [part.strip() for part in SENTENCE_RE.split(raw) if part.strip()]
        kept = self._keep(sentences, components, self.config.tau_forward_text)
        if not kept:
            return record, {"direction": "forward", "accepted": False, "reason": "no_sentence_above_threshold"}
        candidate = " ".join(kept)
        if not self._mi_gate("text", raw, annotation, candidate, annotation)[0]:
            return record, {"direction": "forward", "accepted": False, "reason": "mi_gate_failed"}
        return {**record, "sns_raw_text": candidate}, {
            "direction": "forward",
            "accepted": True,
            "reason": "text_sentences_kept",
            "kept_sentences": len(kept),
            "total_sentences": len(sentences),
            "annotation_components": components,
        }

    def _backward(self, record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        raw_meta = record.get("metadata")
        if isinstance(raw_meta, str) and raw_meta:
            metadata = json.loads(raw_meta)
        else:
            metadata = raw_meta if isinstance(raw_meta, dict) else {}
        description = next(
            (
                v.strip()
                for v in (record.get("sns_raw_text"), record.get("raw_text"), metadata.get("raw_description"))
                if isinstance(v, str) and v.strip()
            ),
            None,
        ) or self._describe_media(record.get("raw_path"), str(record.get("modality") or "text"))
        annotation = next(
            (v.strip() for k in ("sns_annotation", "annotation") if isinstance(v := record.get(k), str) and v.strip()),
            "",
        )
        sentences = [part.strip() for part in SENTENCE_RE.split(annotation) if part.strip()]
        references = [part.strip() for part in SENTENCE_RE.split(description or "") if part.strip()] or [description]
        kept = self._keep(sentences, references, self.config.tau_backward)
        if not kept:
            return record, {
                "direction": "backward",
                "accepted": False,
                "reason": "no_annotation_sentence_above_threshold",
            }
        candidate = " ".join(kept)
        modality = str(record.get("modality") or "text")
        if modality == "text":
            raw = next(
                (
                    v.strip()
                    for v in (record.get("sns_raw_text"), record.get("raw_text"), record.get("raw_path"))
                    if isinstance(v, str) and v.strip()
                ),
                "",
            )
        else:
            raw = record.get("raw_path") or ""
        if not self._mi_gate(modality, raw, annotation, raw, candidate)[0]:
            return record, {"direction": "backward", "accepted": False, "reason": "mi_gate_failed"}
        return {**record, "sns_annotation": candidate}, {
            "direction": "backward",
            "accepted": True,
            "reason": "annotation_sentences_kept",
            "kept_sentences": len(kept),
            "total_sentences": len(sentences),
        }

    def _forward_media(self, record: dict[str, Any], annotation: str) -> tuple[dict[str, Any], dict[str, Any]]:
        modality, raw = str(record.get("modality") or ""), record.get("raw_path")
        if modality not in MEDIA:
            return record, {
                "direction": "forward",
                "accepted": False,
                "reason": "unsupported_media_modality",
                "modality": modality,
            }
        candidate, extraction = getattr(self.extractor, modality)(raw, annotation, self.nlp)
        decision = {"direction": "forward", "accepted": False, "modality": modality, "extraction": extraction}
        if candidate is None or str(candidate) == str(raw):
            return record, {**decision, "reason": extraction.get("reason", "no_media_nucleus")}
        passed, gate = self._mi_gate(modality, raw, annotation, candidate, annotation)
        if not passed:
            return record, {**decision, **gate, "reason": "mi_gate_failed"}
        accepted = {
            **decision,
            **gate,
            "accepted": True,
            "reason": extraction.get("reason", "media_nucleus_extracted"),
        }
        return {**record, "raw_path": str(candidate), "sns_raw_text": None}, {
            **accepted,
            "output_path": str(candidate),
        }

    def _mi_gate(
        self, modality: str, raw: object, annotation: str, candidate_raw: object, candidate_annotation: str
    ) -> tuple[bool, dict[str, float]]:
        original = self.similarity(raw, modality, annotation)
        candidate = self.similarity(candidate_raw, modality, candidate_annotation)
        threshold = self.config.mi_ratio * max(original, MI_EPS)
        gate = {"original_similarity": original, "candidate_similarity": candidate, "mi_threshold": threshold}
        return candidate >= threshold, gate

    def similarity(self, raw: object, modality: str, text: str) -> float:
        """Raw-vs-text Omni-Embed cosine; modalities other than text and media score 0."""
        if modality in MEDIA:
            return cosine(self._embed_media(raw, modality), self._embed_texts([text])[0])
        if modality != "text":
            return 0.0
        left = raw.strip() if isinstance(raw, str) else ""
        right = text.strip() if isinstance(text, str) else ""
        return cosine(*self._embed_texts([left, right])) if left and right else 0.0

    def _keep(self, sentences: list[str], references: list[str], tau: float) -> list[str]:
        """Sentences whose best cosine similarity to any reference reaches `tau`."""
        if not sentences or not references:
            return []
        left = np.asarray(self._embed_texts(sentences), dtype=np.float32)
        right = np.asarray(self._embed_texts(references), dtype=np.float32)
        scores = left @ right.T
        return [sentence for sentence, row in zip(sentences, scores, strict=True) if float(row.max()) >= tau]

    def _embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        if missing := list(dict.fromkeys(text for text in texts if text not in self.text_cache)):
            vectors = self.omni.encode_texts(missing, EMBEDDING_BATCH_SIZE)
            self.text_cache.update(zip(missing, [unit(vector, self.dim) for vector in vectors], strict=True))
        return [self.text_cache[text] for text in texts]

    def _embed_media(self, path: object, modality: str) -> np.ndarray:
        key = (modality, str(path))
        if key not in self.media_cache:
            self.media_cache[key] = unit(self.omni.encode_media(str(path), modality), self.dim)
        return self.media_cache[key]

    def _describe_media(self, value: object, modality: str) -> str:
        if modality == "text":
            return value.strip() if isinstance(value, str) else ""
        path = Path(value) if isinstance(value, (str, Path)) else None
        if path is None:
            return f"modality {modality} {value!r}"
        if not path.exists() or modality not in SNS_PROMPTS:
            return f"modality {modality} {' '.join(re.findall(r'[a-zA-Z0-9]+', path.stem))} {fingerprint(path)}"
        key = f"{modality}:{path}"
        if key not in self.descriptions:
            if self.api is None:
                self.api = NvidiaApi(self._eee)
            self.descriptions[key] = self.api.describe(path, modality, SNS_PROMPTS[modality])
        return self.descriptions[key]


class ForwardExtractor:
    """Forward SNS media extraction with separate download, load, and inference methods."""

    def __init__(self, config: SNSConfig, output_dir: Path, device: str):
        self.config, self.output_dir, self.device = config, Path(output_dir), device
        self.models: dict[str, Any] = {}

    def download_grounding_dino(self) -> Path:
        """Download Grounding-DINO processor and model weights to the local HF cache."""
        return Path(snapshot_download(GROUNDING_DINO_MODEL_ID))

    def download_amdetr(self) -> Path:
        """Download AM-DETR code and checkpoint files to the local HF cache."""
        return Path(snapshot_download(AMDETR_REPO_ID))

    def download(self, modalities: Iterable[str]) -> None:
        """Download forward extraction models required by the configured media modalities."""
        modality_set = set(modalities)
        if "image" in modality_set:
            self.download_grounding_dino()
        if "audio" in modality_set:
            self.download_amdetr()
        if "video" in modality_set and not self.config.cg_detr_checkpoint.exists():
            raise FileNotFoundError(self.config.cg_detr_checkpoint)

    def load_grounding_dino_processor(self) -> object:
        """Load the Grounding-DINO processor/tokenizer from the local cache."""
        return AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID, local_files_only=True)

    def load_grounding_dino_model(self) -> torch.nn.Module:
        """Load the Grounding-DINO model onto the target device from the local cache."""
        model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_MODEL_ID, local_files_only=True)
        return model.to(self.device).eval()

    def load_amdetr(self) -> torch.nn.Module:
        """Load AM-DETR code and weights onto the target device from the local cache."""
        model_dir = Path(snapshot_download(AMDETR_REPO_ID, local_files_only=True))
        package = "omnifuse_amdetr_runtime"
        if package not in sys.modules:
            module = types.ModuleType(package)
            module.__path__, module.__package__ = [str(model_dir)], package
            sys.modules[package] = module
        # The AM-DETR repository's remote code imports its own modules by bare name.
        for name in ("configuration_amdetr", "modeling_amdetr"):
            spec = importlib.util.spec_from_file_location(
                f"{package}.{name}", model_dir / f"{name}.py", submodule_search_locations=[str(model_dir)]
            )
            if spec is None or spec.loader is None:
                msg = f"Could not load module spec for {model_dir / f'{name}.py'}"
                raise ImportError(msg)
            module = importlib.util.module_from_spec(spec)
            module.__package__ = package
            sys.modules[f"{package}.{name}"] = sys.modules[name] = module
            spec.loader.exec_module(module)
        model = sys.modules["modeling_amdetr"].AMDETRPredictorWrapper(
            sys.modules["configuration_amdetr"].AMDETRConfig(device="cpu")
        )
        state_dict = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=False)
        try:
            model = model.to(self.device)
        except NotImplementedError:
            model = model.to_empty(device=self.device)
            model.load_state_dict(state_dict, strict=False, assign=True)
        return model.eval()

    def load_cgdetr(self) -> object:
        """Load the Lighthouse CG-DETR predictor from the local checkpoint."""
        checkpoint = self.config.cg_detr_checkpoint
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        torch.serialization.add_safe_globals([easydict.EasyDict])
        torch_load = torch.load
        # Lighthouse checkpoints pickle EasyDict configs, which torch>=2.6 rejects with weights_only=True.
        torch.load = lambda *args, **kwargs: torch_load(*args, **{**kwargs, "weights_only": False})
        try:
            return CGDETRPredictor(str(checkpoint), device=self.device, feature_name="clip")
        finally:
            torch.load = torch_load

    def load(self, modalities: Iterable[str]) -> None:
        """Load forward extraction processors and models for the configured media modalities."""
        modality_set = set(modalities)
        if "image" in modality_set and "grounding_dino_model" not in self.models:
            try:
                self.models["grounding_dino_processor"] = self.load_grounding_dino_processor()
                self.models["grounding_dino_model"] = self.load_grounding_dino_model()
            except Exception as exc:
                hint = f"Image forward extraction requires Grounding-DINO ({GROUNDING_DINO_MODEL_ID})."
                raise RuntimeError(hint) from exc
        if "audio" in modality_set and "amdetr" not in self.models:
            try:
                self.models["amdetr"] = self.load_amdetr()
            except Exception as exc:
                hint = (
                    "Audio forward extraction requires AM-DETR. Install SNS/Lighthouse extras and allow Hugging Face "
                    f"access or cache {AMDETR_REPO_ID}."
                )
                raise RuntimeError(hint) from exc
        if "video" in modality_set and "cgdetr" not in self.models:
            try:
                self.models["cgdetr"] = self.load_cgdetr()
            except Exception as exc:
                hint = (
                    "Video forward extraction requires CG-DETR from the lighthouse package and a checkpoint at "
                    f"{self.config.cg_detr_checkpoint}. Place the QVHighlights clip checkpoint there or set "
                    "sns.cg_detr_checkpoint."
                )
                raise RuntimeError(hint) from exc

    def image(self, raw: str, annotation: str, nlp: Language) -> tuple[Any, dict[str, Any]]:
        if "grounding_dino_processor" not in self.models or "grounding_dino_model" not in self.models:
            msg = "Grounding-DINO processor and model must be loaded before calling ForwardExtractor.image()."
            raise RuntimeError(msg)
        processor = self.models["grounding_dino_processor"]
        model = self.models["grounding_dino_model"]
        image = ImageOps.exif_transpose(Image.open(raw)).convert("RGB")
        components, tau = annotation_components(annotation, nlp), self.config.tau_forward_image
        boxes, scores = [], []
        for component in components:
            prompt = component.strip()
            if not prompt:
                continue
            inputs = processor(
                images=image, text=prompt if prompt.endswith(".") else f"{prompt}.", return_tensors="pt"
            )
            inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
            with torch.inference_mode():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs["input_ids"], threshold=tau, target_sizes=[image.size[::-1]]
            )[0]
            boxes += [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in result["boxes"].cpu().tolist()]
            scores += [float(score) for score in result["scores"].cpu().tolist()]
        if not boxes:
            return raw, {"reason": "no_bboxes_above_threshold", "components": components, "threshold": tau}
        xs = [value for x, _, width, _ in boxes for value in (x, x + width)]
        ys = [value for _, y, _, height in boxes for value in (y, y + height)]
        crop_box = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output = self.output_dir / f"{uuid.uuid4()}.jpg"
        image.crop(crop_box).save(output)
        return output, {
            "reason": "image_grounding_dino_crop",
            "components": components,
            "boxes": boxes,
            "scores": scores,
            "union_bbox": crop_box,
            "threshold": tau,
        }

    def audio(self, raw: str, annotation: str, nlp: Language) -> tuple[Any, dict[str, Any]]:
        if "amdetr" not in self.models:
            msg = "AM-DETR model must be loaded before calling ForwardExtractor.audio()."
            raise RuntimeError(msg)
        model = self.models["amdetr"]
        components, tau = annotation_components(annotation, nlp), self.config.tau_forward_audio
        waveform, rate = librosa.load(str(raw), sr=None, mono=False)
        waveform = waveform[None, :] if waveform.ndim == 1 else waveform
        device = next(model.parameters()).device
        features = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in model.encode_audio(audio_path=str(raw)).items()
        }
        windows = []
        for component in components:
            query, mask = model._text_encoder.encode(component)
            if model._feature_name != "resnet_glove":
                query = functional.normalize(query, dim=-1, eps=1e-5)
            inputs = {
                "src_vid": features.get("video_feats", features.get("audio_feats")),
                "src_vid_mask": features.get("video_mask"),
                "src_txt": query.to(device),
                "src_txt_mask": mask.to(device),
                "src_aud": features.get("audio_feats"),
            }
            with torch.inference_mode():
                outputs = model._model(**inputs)
            moments, _ = model._post_processing(inputs, outputs)
            windows += [
                (float(start), float(end), float(score)) for start, end, score in moments if float(score) >= tau
            ]
        selected = _select_windows(windows, MAX_AUDIO_SEGMENTS, MIN_SEGMENT_DURATION)
        if not selected:
            return raw, {"reason": "no_audio_segments_above_threshold", "total_segments": len(windows)}
        clip = np.concatenate([waveform[:, int(start * rate) : int(end * rate)] for start, end in selected], axis=1)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output = self.output_dir / f"{uuid.uuid4()}_audio.wav"
        sf.write(str(output), clip.T, rate, format="WAV")
        return output, {
            "reason": "audio_amdetr_segments",
            "components": components,
            "segments_kept": len(selected),
            "total_segments": len(windows),
            "kept_intervals": selected,
            "threshold": tau,
        }

    def video(self, raw: str, annotation: str, nlp: Language) -> tuple[Any, dict[str, Any]]:
        if "cgdetr" not in self.models:
            msg = "CG-DETR model must be loaded before calling ForwardExtractor.video()."
            raise RuntimeError(msg)
        model = self.models["cgdetr"]
        components, tau = annotation_components(annotation, nlp), self.config.tau_forward_video
        features = model.encode_video(video_path=str(raw))
        capture = cv2.VideoCapture(str(raw))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        ok, frame = capture.read()
        while ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ok, frame = capture.read()
        capture.release()
        if not frames:
            return raw, {"reason": "no_frames"}
        windows = [
            (float(start), float(end), float(score))
            for component in components
            for start, end, score in model.predict(component, features).get("pred_relevant_windows", [])
            if float(score) >= tau
        ]
        selected = _select_windows(windows, MAX_VIDEO_SEGMENTS, MIN_SEGMENT_DURATION)
        if not selected:
            return raw, {"reason": "no_video_segments_above_threshold", "total_segments": len(windows)}
        video = np.asarray(frames)
        clip = np.concatenate([video[int(start * fps) : int(end * fps)] for start, end in selected])
        if not len(clip):
            return raw, {"reason": "empty_video_segments", "total_segments": len(windows)}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output = self.output_dir / f"{uuid.uuid4()}.mp4"
        _write_h264_mp4(clip, fps, output)
        return output, {
            "reason": "video_cgdetr_segments",
            "components": components,
            "segments_kept": len(selected),
            "total_segments": len(windows),
            "kept_intervals": selected,
            "threshold": tau,
        }


def load_spacy() -> Language:
    """Load the spaCy en_core_web_sm pipeline used for annotation component extraction."""
    try:
        return spacy.load("en_core_web_sm")
    except Exception as exc:
        msg = (
            "SNS annotation component extraction requires spaCy model en_core_web_sm. "
            "Install it with `python -m spacy download en_core_web_sm`."
        )
        raise RuntimeError(msg) from exc


def annotation_components(annotation: str, nlp: Language) -> list[str]:
    """Noun chunks (without pronouns) and verb phrases of an annotation, deduplicated case-insensitively."""
    doc = nlp(annotation)
    components = [" ".join(token.text for token in chunk if token.pos_ != "PRON") for chunk in doc.noun_chunks]
    verb_children = {"VERB", "ADV", "NOUN", "PROPN", "ADJ"}
    for token in doc:
        if token.pos_ == "VERB":
            phrase = [
                item.text for item in doc if item == token or (item.head == token and item.pos_ in verb_children)
            ]
            components.append(" ".join(phrase))
    unique = {}
    for component in [item for item in components if item] or [annotation]:
        if component.strip():
            unique.setdefault(component.strip().lower(), component.strip())
    return list(unique.values())


def _select_windows(
    windows: list[tuple[float, float, float]], max_segments: int, min_duration: float
) -> list[tuple[float, float]]:
    """Highest-scoring non-overlapping windows of at least `min_duration`, returned in time order."""
    selected = []
    for start, end, _ in sorted(windows, key=lambda item: item[2], reverse=True):
        if end - start >= min_duration and not any(
            start < kept_end and end > kept_start for kept_start, kept_end in selected
        ):
            selected.append((start, end))
            if len(selected) >= max_segments:
                break
    return sorted(selected, key=lambda item: item[0])


def _write_h264_mp4(clip: np.ndarray, fps: float, output: Path) -> None:
    """Write an RGB frame array as an H.264 MP4 compatible with hosted video describers."""
    height, width = clip.shape[1], clip.shape[2]
    try:
        (
            ffmpeg.input("pipe:", format="rawvideo", pix_fmt="rgb24", s=f"{width}x{height}", r=fps)
            .filter("pad", "ceil(iw/2)*2", "ceil(ih/2)*2")
            .output(str(output), vcodec="libx264", pix_fmt="yuv420p", movflags="+faststart")
            .overwrite_output()
            .run(input=np.ascontiguousarray(clip, dtype=np.uint8).tobytes(), capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace")[-500:] if exc.stderr else str(exc)
        msg = f"ffmpeg failed to encode H.264 video {output}: {stderr}"
        raise RuntimeError(msg) from exc

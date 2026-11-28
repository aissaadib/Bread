"""Finding clips with TextTiling over sentence embeddings (upstream ClipsAI).

Modifications from upstream (see ../UPSTREAM.md): the embedder may be injected,
``final_clips`` no longer uses a mutable default, and an empty transcript
returns no clips instead of failing inside PyTorch.
"""

from __future__ import annotations

import logging

from .clip import Clip
from .exceptions import ClipFinderError
from .text_embedder import TextEmbedder
from .texttiler import TextTiler, TextTilerConfigManager
from ..transcribe.transcription import Transcription
from ..utils.pytorch import get_compute_device, assert_compute_device_available
from ..utils.utils import find_missing_dict_keys

import torch

BOUNDARY = 1


class ClipFinder:
    """Finds clips within a transcription using the TextTiling Algorithm."""

    def __init__(
        self,
        device: str | None = None,
        min_clip_duration: int = 15,
        max_clip_duration: int = 900,
        cutoff_policy: str = "high",
        embedding_aggregation_pool_method: str = "max",
        smoothing_width: int = 3,
        window_compare_pool_method: str = "mean",
        text_embedder: TextEmbedder | None = None,
    ) -> None:
        config_manager = ClipFinderConfigManager()
        config_manager.assert_valid_config(
            {
                "cutoff_policy": cutoff_policy,
                "embedding_aggregation_pool_method": embedding_aggregation_pool_method,
                "max_clip_duration": max_clip_duration,
                "min_clip_duration": min_clip_duration,
                "smoothing_width": smoothing_width,
                "window_compare_pool_method": window_compare_pool_method,
            }
        )
        if device is None:
            device = get_compute_device()
        assert_compute_device_available(device)
        self._device = device
        self._cutoff_policy = cutoff_policy
        self._embedding_aggregation_pool_method = embedding_aggregation_pool_method
        self._min_clip_duration = min_clip_duration
        self._max_clip_duration = max_clip_duration
        self._smoothing_width = smoothing_width
        self._window_compare_pool_method = window_compare_pool_method
        self._text_embedder = text_embedder

    def find_clips(self, transcription: Transcription) -> list[Clip]:
        """Return the clips ClipsAI selects for this transcription."""
        sentences = []
        sentences_info = transcription.get_sentence_info()
        for sentence_info in sentences_info:
            sentences.append(sentence_info["sentence"])
        if not sentences:
            return []

        text_embedder = self._text_embedder or TextEmbedder(device=self._device)
        sentence_embeddings = text_embedder.embed_sentences(sentences)
        if sentence_embeddings.numel() == 0:
            return []

        clips = []
        if transcription.end_time <= self._max_clip_duration:
            full_media_clip = {}
            full_media_clip["start_char"] = 0
            full_media_clip["end_char"] = len(transcription.get_char_info())
            full_media_clip["start_time"] = 0
            full_media_clip["end_time"] = transcription.end_time
            full_media_clip["norm"] = 1.0
            clips.append(full_media_clip)

        # <3 min clips
        for k in [5, 7]:
            clips = self._text_tile_multiple_rounds(
                sentences_info, sentence_embeddings, k, self._min_clip_duration,
                self._max_clip_duration, clips,
            )

        # 3+ min clips
        for k in [11, 17]:
            clips = self._text_tile_multiple_rounds(
                sentences_info, sentence_embeddings, k, 180, self._max_clip_duration, clips,
            )

        # 10+ min clips
        for k in [37, 53, 73, 97]:
            clips = self._text_tile_multiple_rounds(
                sentences_info, sentence_embeddings, k, 600, self._max_clip_duration, clips,
            )

        return [
            Clip(info["start_time"], info["end_time"], info["start_char"], info["end_char"])
            for info in clips
        ]

    def _text_tile_multiple_rounds(
        self,
        clips: list[dict],
        clip_embeddings: torch.Tensor,
        k: int,
        min_clip_duration: int,
        max_clip_duration: int,
        final_clips: list[dict] | None = None,
    ) -> list[dict]:
        if final_clips is None:
            final_clips = []
        self._text_tile_round = 0
        while len(clip_embeddings) > 8:
            self._text_tile_round += 1
            super_clips, super_clip_embeddings = self._text_tile(clips, clip_embeddings, k)
            new_clips = self._remove_duplicates(
                super_clips, final_clips, min_clip_duration, max_clip_duration
            )
            final_clips += new_clips
            clips = super_clips
            clip_embeddings = super_clip_embeddings
        return final_clips

    def _text_tile(self, clips: list[dict], clip_embeddings: torch.Tensor,
                   k: int) -> tuple[list, torch.Tensor]:
        if len(clip_embeddings) != len(clips):
            err = (
                "Length of embeddings ({}) does not match length of clip ({})"
                "".format(len(clip_embeddings), len(clips))
            )
            logging.error(err)
            raise ClipFinderError(err)

        texttiler = TextTiler(self._device)
        if k >= len(clip_embeddings):
            k = 3
        boundaries, super_clip_embeddings = texttiler.text_tile(
            clip_embeddings, k, self._window_compare_pool_method,
            self._embedding_aggregation_pool_method, self._smoothing_width, self._cutoff_policy,
        )

        num_clips = len(clips)
        super_clips = []
        clip_start_idx = 0
        clip_end_idx = None
        super_clip_num = 0
        for i in range(num_clips):
            if boundaries[i] == BOUNDARY:
                clip_end_idx = i
                super_clip = {}
                super_clip["start_char"] = clips[clip_start_idx]["start_char"]
                super_clip["end_char"] = clips[clip_end_idx]["end_char"]
                super_clip["start_time"] = clips[clip_start_idx]["start_time"]
                super_clip["end_time"] = clips[clip_end_idx]["end_time"]
                super_clip["norm"] = torch.linalg.norm(
                    super_clip_embeddings[super_clip_num], dim=0, ord=2
                ).item()
                super_clips.append(super_clip)
                clip_start_idx = clip_end_idx
                super_clip_num += 1
        return super_clips, super_clip_embeddings

    def _remove_duplicates(self, potential_clips: list[dict], clips_to_check_against: list[dict],
                           min_duration_secs: int, max_duration_secs: int) -> list[dict]:
        filtered_clips = []
        for clip in potential_clips:
            clip_duration = clip["end_time"] - clip["start_time"]
            if clip_duration < min_duration_secs:
                continue
            if clip_duration > max_duration_secs:
                continue
            if self._is_duplicate(clip, clips_to_check_against):
                continue
            filtered_clips.append(clip)
        return filtered_clips

    def _is_duplicate(self, potential_clip: dict, clips_to_check_against: list[dict]) -> bool:
        for clip in clips_to_check_against:
            start_time_diff = abs(potential_clip["start_time"] - clip["start_time"])
            end_time_diff = abs(potential_clip["end_time"] - clip["end_time"])
            if (start_time_diff + end_time_diff) < 15:
                return True
        return False


class ClipFinderConfigManager(TextTilerConfigManager):
    """Validates ClipFinder configuration settings."""

    def __init__(self) -> None:
        super().__init__()

    def impute_default_config(self, config: dict) -> dict:
        default_values = {
            "compute_device": "cpu",
            "cutoff_policy": "high",
            "embedding_aggregation_pool_method": "max",
            "min_clip_time": 15,
            "max_clip_time": 900,
            "smoothing_width": 3,
            "window_compare_pool_method": "mean",
        }
        for key in default_values.keys():
            if key not in config:
                config[key] = default_values[key]
        return config

    def check_valid_config(self, texttile_config: dict) -> str | None:
        required_keys = [
            "cutoff_policy",
            "embedding_aggregation_pool_method",
            "max_clip_duration",
            "min_clip_duration",
            "smoothing_width",
            "window_compare_pool_method",
        ]
        missing_keys = find_missing_dict_keys(texttile_config, required_keys)
        if len(missing_keys) != 0:
            return "TextTiler missing configuration settings: {}".format(missing_keys)

        err = self.check_valid_clip_times(
            texttile_config["min_clip_duration"], texttile_config["max_clip_duration"]
        )
        if err is not None:
            return err

        setting_checkers = {
            "cutoff_policy": self.check_valid_cutoff_policy,
            "embedding_aggregation_pool_method": self.check_valid_embedding_aggregation_pool_method,
            "smoothing_width": self.check_valid_smoothing_width,
            "window_compare_pool_method": self.check_valid_window_compare_pool_method,
        }
        for setting, checker in setting_checkers.items():
            err = checker(texttile_config[setting])
            if err is not None:
                return err
        return None

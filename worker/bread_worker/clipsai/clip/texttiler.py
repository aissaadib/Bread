"""Topical segmentation with TextTiling over sentence embeddings (upstream ClipsAI).

TextTiling was created by Marti A. Hearst (https://aclanthology.org/J97-1003.pdf).
TextTiling over BERT embeddings follows https://arxiv.org/abs/2106.12978.

Only modification from upstream: the unused ``FileSystemManager`` import is gone
and a short-signal guard keeps SciPy's smoothing from raising on two gaps.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from .exceptions import TextTilerError
from ..utils.config_manager import ConfigManager
from ..utils.pytorch import max_magnitude_2d, get_compute_device, assert_compute_device_available
from ..utils.utils import find_missing_dict_keys

import numpy
import torch
import torch.nn.functional as F

BOUNDARY = 1


class TextTiler:
    """Groups embeddings into topical segments using the TextTiling algorithm."""

    def __init__(self, device: str | None = None) -> None:
        if device is None:
            device = get_compute_device()
        assert_compute_device_available(device)
        self._device = device
        self._config_checker = TextTilerConfigManager()

    def text_tile(
        self,
        embeddings: torch.Tensor,
        k: int = 7,
        window_compare_pool_method: str = "mean",
        embedding_aggregation_pool_method: str = "max",
        smoothing_width: int = 3,
        cutoff_policy: str = "high",
    ) -> tuple[list, torch.Tensor]:
        """Segment ``embeddings`` and return boundary flags plus pooled segments."""
        config = {
            "k": k,
            "window_compare_pool_method": window_compare_pool_method,
            "embedding_aggregation_pool_method": embedding_aggregation_pool_method,
            "smoothing_width": smoothing_width,
            "cutoff_policy": cutoff_policy,
        }
        self._config_checker.assert_valid_config(config)

        N, E = embeddings.shape
        if k >= N:
            new_k = max(N // 5, 2)
            logging.warning(
                "%s is not enough embeddings to have gaps for comparison using a k "
                "value of %s. A new value of %s will be used instead.", N, k, new_k,
            )
            k = new_k
        if smoothing_width >= N:
            smoothing_width = 2

        unsmoothed_gap_scores = self._calc_gap_scores(embeddings, k, window_compare_pool_method)
        gap_scores = self._smooth_scores(unsmoothed_gap_scores, smoothing_width)
        depth_scores = self._calc_depth_scores(gap_scores)
        boundaries = self._identify_boundaries(depth_scores, cutoff_policy)
        pooled_embeddings = self._pool_embedding_groups(
            embeddings, boundaries, embedding_aggregation_pool_method
        )
        return list(boundaries), pooled_embeddings

    def _calc_gap_scores(self, embeddings: torch.Tensor, k: int, pool_method: str) -> torch.Tensor:
        pool = self._get_pool_method(pool_method)
        N, E = embeddings.shape
        num_gaps = N - 1
        gap_scores = torch.empty((num_gaps)).to(self._device)
        for gap in range(num_gaps):
            left_window_start = max(0, gap - k + 1)
            left_window_end = right_window_start = gap + 1
            right_window_end = min(gap + 1 + k, N)
            pooled_left_window = pool(embeddings[left_window_start:left_window_end], dim=0)
            pooled_right_window = pool(embeddings[right_window_start:right_window_end], dim=0)
            gap_scores[gap] = F.cosine_similarity(pooled_left_window, pooled_right_window, dim=0)
        return gap_scores

    def _smooth_scores(self, scores: torch.Tensor, smoothing_width: int) -> torch.Tensor:
        gap_scores_np_array = scores.cpu().detach().numpy()
        if smoothing_width < 3 or gap_scores_np_array.size < smoothing_width:
            return torch.Tensor(gap_scores_np_array)
        return torch.Tensor(
            list(smooth(x=numpy.array(gap_scores_np_array[:]), window_len=smoothing_width,
                        window="flat"))
        )

    def _calc_depth_scores(self, gap_scores: torch.Tensor) -> torch.Tensor:
        depth_scores = torch.zeros(len(gap_scores)).to(self._device)
        for gap in range(len(gap_scores)):
            gap_score = gap_scores[gap]
            left_peak = gap_score
            for i in range(gap, -1, -1):
                if gap_scores[i] >= left_peak:
                    left_peak = gap_scores[i]
                else:
                    break
            right_peak = gap_score
            for i in range(gap, len(gap_scores), 1):
                if gap_scores[i] >= right_peak:
                    right_peak = gap_scores[i]
                else:
                    break
            depth_scores[gap] = (left_peak - gap_score) + (right_peak - gap_score)
        return depth_scores

    def _identify_boundaries(self, depth_scores: torch.Tensor, cutoff_policy: str) -> torch.Tensor:
        N = len(depth_scores) + 1
        boundaries = torch.empty((N)).to(self._device)

        avg = torch.mean(depth_scores)
        stdev = torch.std(depth_scores, unbiased=False)

        if cutoff_policy == "average":
            cutoff = avg
        elif cutoff_policy == "high":
            cutoff = avg + stdev
        elif cutoff_policy == "low":
            cutoff = avg - stdev
        else:
            err = "cutoff_policy must be 'average', 'high', or 'low' not '{}'".format(cutoff_policy)
            logging.error(err)
            raise TextTilerError(err)

        for i in range(len(depth_scores)):
            is_boundary = True
            if depth_scores[i] <= cutoff:
                is_boundary = False
            left_neighbor = depth_scores[max(0, i - 1)]
            right_neighbor = depth_scores[min(i + 1, len(depth_scores) - 1)]
            if depth_scores[i] < left_neighbor:
                is_boundary = False
            if depth_scores[i] < right_neighbor:
                is_boundary = False
            if depth_scores[i] == left_neighbor and depth_scores[i] == right_neighbor:
                is_boundary = False
            boundaries[i] = 1 if is_boundary is True else 0
        boundaries[N - 1] = BOUNDARY
        return boundaries

    def _pool_embedding_groups(self, embeddings: torch.Tensor, boundaries: list,
                               pool_method: str) -> torch.Tensor:
        pool = self._get_pool_method(pool_method)
        N, E = embeddings.shape
        pooled_embeddings = []
        cur_group = []
        for i in range(0, N):
            cur_group.append(embeddings[i, :].reshape(1, E))
            if boundaries[i] == BOUNDARY:
                cur_group = torch.concat(tuple(cur_group))
                pooled_embeddings.append(pool(cur_group, dim=0))
                cur_group = []
        return torch.stack(tuple(pooled_embeddings))

    def _get_pool_method(self, pool_method: str) -> Callable[[torch.Tensor], torch.Tensor]:
        if pool_method == "mean":
            return torch.mean
        elif pool_method == "max":
            return max_magnitude_2d
        err = "pool_method must be 'mean' or 'max' not '{}'".format(pool_method)
        logging.error(err)
        raise TextTilerError(err)


# Pasted from the SciPy cookbook: https://www.scipy.org/Cookbook/SignalSmooth
def smooth(x, window_len=3, window="flat"):
    if x.ndim != 1:
        raise ValueError("smooth only accepts 1 dimension arrays.")
    if x.size < window_len:
        raise ValueError("Input vector needs to be bigger than window size.")
    if window_len < 3:
        return x
    if window not in ["flat", "hanning", "hamming", "bartlett", "blackman"]:
        raise ValueError(
            "Window is on of 'flat', 'hanning', 'hamming', 'bartlett', 'blackman'"
        )
    s = numpy.r_[2 * x[0] - x[window_len:1:-1], x, 2 * x[-1] - x[-1:-window_len:-1]]
    if window == "flat":
        w = numpy.ones(window_len, "d")
    else:
        w = eval("numpy." + window + "(window_len)")
    y = numpy.convolve(w / w.sum(), s, mode="same")
    return y[window_len - 1: -window_len + 1]


class TextTilerConfigManager(ConfigManager):
    """Validates TextTiler configuration settings."""

    def __init__(self) -> None:
        super().__init__()

    def check_valid_config(self, texttile_config: dict) -> str | None:
        required_keys = [
            "cutoff_policy",
            "embedding_aggregation_pool_method",
            "k",
            "smoothing_width",
            "window_compare_pool_method",
        ]
        missing_keys = find_missing_dict_keys(texttile_config, required_keys)
        if len(missing_keys) != 0:
            return "TextTiler missing configuration settings: {}".format(missing_keys)

        setting_checkers = {
            "cutoff_policy": self.check_valid_cutoff_policy,
            "embedding_aggregation_pool_method": self.check_valid_embedding_aggregation_pool_method,
            "k": self.check_valid_k,
            "smoothing_width": self.check_valid_smoothing_width,
            "window_compare_pool_method": self.check_valid_window_compare_pool_method,
        }
        for setting, checker in setting_checkers.items():
            err = checker(texttile_config[setting])
            if err is not None:
                return err
        return None

    def check_valid_k(self, k: int) -> str | None:
        err = self._type_checker.check_type(k, "k", int)
        if err is not None:
            return err
        if k < 2:
            return "k value must be 2 or greater, not '{}'".format(k)
        return None

    def check_valid_pool_method(self, pool_method: str) -> str | None:
        pool_methods = ["mean", "max"]
        if pool_method not in pool_methods:
            return "pool_method must be one of {} not '{}'".format(pool_methods, pool_method)
        return None

    def check_valid_window_compare_pool_method(self, pool_method: str) -> str | None:
        return self.check_valid_pool_method(pool_method)

    def check_valid_embedding_aggregation_pool_method(self, pool_method: str) -> str | None:
        return self.check_valid_pool_method(pool_method)

    def check_valid_smoothing_width(self, smoothing_width: int) -> str | None:
        err = self._type_checker.check_type(smoothing_width, "smoothing_width", int)
        if err is not None:
            return err
        if smoothing_width < 3:
            return "smoothing_width must be greater than 2, not '{}'".format(smoothing_width)
        return None

    def check_valid_cutoff_policy(self, cutoff_policy: str) -> str | None:
        cutoff_policies = ["average", "low", "high"]
        if cutoff_policy not in cutoff_policies:
            return "cutoff_policy must be one of {} not '{}'".format(cutoff_policies, cutoff_policy)
        return None

    def check_valid_clip_times(self, min_clip_duration: float, max_clip_duration: float) -> str | None:
        self._type_checker.check_type(min_clip_duration, "min_clip_duration", (float, int))
        self._type_checker.check_type(max_clip_duration, "max_clip_duration", (float, int))
        if min_clip_duration < 0:
            return "min_clip_duration must be 0 or greater, not {}".format(min_clip_duration)
        if max_clip_duration <= min_clip_duration:
            return (
                "max_clip_duration of {} must be greater than "
                "min_clip_duration of {}".format(max_clip_duration, min_clip_duration)
            )
        return None

"""WhisperX-compatible transcription data model (upstream ClipsAI).

Character, word and sentence level timestamps are derived from ``char_info``.
Bread builds ``char_info`` from Faster-Whisper word timestamps (see
``bread_worker/clipsai_adapter.py``), so the same ``Transcription`` contract the
ClipsAI ``ClipFinder`` expects is preserved.

Modifications from upstream (see ../UPSTREAM.md): NLTK's punkt data is loaded
from Bread's bundled copy instead of downloading at import time, JSON file
storage is removed, and empty input produces an empty transcription.
"""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path

from .exceptions import TranscriptionError
from .transcription_element import Sentence, Word, Character
from ..utils.type_checker import TypeChecker

import nltk
from nltk.tokenize import sent_tokenize

_NLTK_READY = False
_NLTK_PUNKT_DIR = Path("tokenizers") / "punkt_tab" / "english"
# Exactly the files ``nltk.tokenize.punkt.load_punkt_params`` opens.
_NLTK_PUNKT_FILES = (
    "collocations.tab",
    "sent_starters.txt",
    "abbrev_types.txt",
    "ortho_context.tab",
)
_EXTENDED_PREFIX = "\\\\?\\"


def _strip_extended_prefix(value: str) -> str:
    """Return the ordinary Windows form of an extended-length path.

    NLTK builds punkt file names with ``f"{lang_dir}/collocations.tab"``. Windows
    rejects a forward slash inside a ``\\\\?\\`` path with ``[Errno 22]``, so an
    extended prefix must never reach ``nltk.data.path``. Only leading prefixes
    are removed and no separator is rewritten, so ordinary paths, paths with
    spaces and already-normal paths pass through unchanged.
    """
    if os.name != "nt":
        return value
    while value.startswith(_EXTENDED_PREFIX):
        remainder = value[len(_EXTENDED_PREFIX):]
        if remainder.upper().startswith("UNC\\"):
            value = "\\\\" + remainder[4:]
        elif remainder.startswith(_EXTENDED_PREFIX):
            value = remainder
        elif len(remainder) >= 2 and remainder[0].isalpha() and remainder[1] == ":":
            value = remainder
        else:
            # Volume-GUID and device paths have no ordinary equivalent.
            break
    return value


def _path_key(value: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(value)))


def _usable_root(candidate: Path) -> Path | None:
    """Return an absolute, prefix-free root whose punkt data is readable."""
    try:
        root = candidate.expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
    except (OSError, ValueError):
        return None
    if os.name == "nt" and str(root).startswith(_EXTENDED_PREFIX):
        # NLTK cannot read an extended-length root and no other name exists for
        # a volume-GUID path, so let a lower-priority root be used instead.
        return None
    try:
        for name in _NLTK_PUNKT_FILES:
            with (root / _NLTK_PUNKT_DIR / name).open("rb") as handle:
                if not handle.read(1):
                    return None
    except (OSError, ValueError):
        return None
    return root


def _sanitize_data_path() -> None:
    """Strip extended prefixes NLTK may have inherited from the environment."""
    for index, entry in enumerate(nltk.data.path):
        text = os.fspath(entry)
        stripped = _strip_extended_prefix(text)
        if stripped != text:
            nltk.data.path[index] = stripped


def ensure_nltk_data() -> None:
    """Register Bread's bundled NLTK data so sentence tokenizing stays offline.

    Roots are registered highest priority first, so an explicit
    ``BREAD_NLTK_DATA`` wins over the bundled copy and the working directory.
    Only roots with all punkt files readable are registered, and repeated calls
    are no-ops.
    """
    global _NLTK_READY
    if _NLTK_READY:
        return
    _sanitize_data_path()
    ordered: list[Path] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    explicit = os.environ.get("BREAD_NLTK_DATA", "").strip()
    if explicit:
        candidates.append(Path(_strip_extended_prefix(explicit)))
    bundled = Path(_strip_extended_prefix(os.fspath(Path(__file__).resolve())))
    candidates.append(bundled.parents[3] / "nltk_data")
    candidates.append(Path.cwd() / "worker" / "nltk_data")
    for candidate in candidates:
        root = _usable_root(candidate)
        if root is None:
            continue
        key = _path_key(root)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(root)
    if ordered:
        registered = [str(root) for root in ordered]
        keys = {_path_key(entry) for entry in registered}
        nltk.data.path[:] = registered + [
            entry for entry in nltk.data.path if _path_key(entry) not in keys
        ]
    try:
        sent_tokenize("Bread checks the bundled tokenizer.")
    except LookupError as exc:  # pragma: no cover - only on a broken installation
        raise TranscriptionError(
            "The bundled NLTK punkt data is missing; reinstall Bread or set BREAD_NLTK_DATA."
        ) from exc
    except OSError as exc:
        raise TranscriptionError(
            "The bundled NLTK punkt data could not be read; reinstall Bread or point "
            f"BREAD_NLTK_DATA at a readable folder. ({exc})"
        ) from exc
    _NLTK_READY = True


class Transcription:
    """WhisperX transcription data with character, word and sentence timings."""

    def __init__(self, transcription: dict) -> None:
        self._source_software = None
        self._created_time = None
        self._language = None
        self._num_speakers = None
        self._char_info = None
        self._text = None
        self._word_info = None
        self._sentence_info = None

        self._type_checker = TypeChecker()
        self._type_checker.assert_type(transcription, "transcription", dict)
        self._init_from_dict(transcription)

    @property
    def source_software(self) -> str:
        return self._source_software

    @property
    def created_time(self) -> datetime:
        return self._created_time

    @property
    def language(self) -> str:
        return self._language

    @property
    def start_time(self) -> float:
        return 0.0

    @property
    def end_time(self) -> float:
        char_info = self.get_char_info()
        for i in range(len(char_info) - 1, -1, -1):
            if char_info[i]["end_time"] is not None:
                return char_info[i]["end_time"]
            if char_info[i]["start_time"] is not None:
                return char_info[i]["start_time"]
        return 0.0

    @property
    def text(self) -> str:
        return self._text

    @property
    def characters(self) -> list[Character]:
        chars = []
        for char_info in self.get_char_info():
            chars.append(Character(
                start_time=char_info["start_time"],
                end_time=char_info["end_time"],
                word_index=char_info["work_index"],
                sentence_index=char_info["sentence_index"],
                text=char_info["char"],
            ))
        return chars

    @property
    def words(self) -> list[Word]:
        words = []
        for word_info in self.get_word_info():
            words.append(Word(
                start_time=word_info["start_time"],
                end_time=word_info["end_time"],
                start_char=word_info["start_char"],
                end_char=word_info["end_char"],
                text=word_info["word"],
            ))
        return words

    @property
    def sentences(self) -> list[Sentence]:
        sentences = []
        for sentence_info in self.get_sentence_info():
            sentences.append(Sentence(
                start_time=sentence_info["start_time"],
                end_time=sentence_info["end_time"],
                start_char=sentence_info["start_char"],
                end_char=sentence_info["end_char"],
                text=sentence_info["sentence"],
            ))
        return sentences

    def get_char_info(self, start_time: float = None, end_time: float = None) -> list:
        self._assert_valid_times(start_time, end_time)
        char_info = self._char_info
        if start_time is None and end_time is None:
            return char_info
        start_index = self.find_char_index(start_time, type_of_time="start")
        end_index = self.find_char_index(end_time, type_of_time="end")
        return char_info[start_index: end_index + 1]

    def get_word_info(self, start_time: float = None, end_time: float = None) -> list:
        self._assert_valid_times(start_time, end_time)
        word_info = self._word_info
        if start_time is None and end_time is None:
            return word_info
        start_index = self.find_word_index(start_time, type_of_time="start")
        end_index = self.find_word_index(end_time, type_of_time="end")
        return word_info[start_index: end_index + 1]

    def get_sentence_info(self, start_time: float = None, end_time: float = None) -> list:
        self._assert_valid_times(start_time, end_time)
        sentence_info = self._sentence_info
        if start_time is None and end_time is None:
            return sentence_info
        start_index = self.find_sentence_index(start_time, type_of_time="start")
        end_index = self.find_sentence_index(end_time, type_of_time="end")
        return sentence_info[start_index: end_index + 1]

    def find_char_index(self, target_time: float, type_of_time: str) -> int:
        return self._find_index(self.get_char_info(), target_time, type_of_time)

    def find_word_index(self, target_time: float, type_of_time: str) -> int:
        return self._find_index(self.get_word_info(), target_time, type_of_time)

    def find_sentence_index(self, target_time: float, type_of_time: str) -> int:
        return self._find_index(self.get_sentence_info(), target_time, type_of_time)

    def _find_index(self, transcript_info: list[dict], target_time: float,
                    type_of_time: str) -> int:
        if not transcript_info:
            return 0
        transcript_start = self.start_time
        transcript_end = self.end_time
        if (transcript_start <= target_time <= transcript_end) is False:
            err = (
                "target_time '{}' seconds is not within the range of the transcript "
                "times: {} - {}".format(target_time, self.start_time, self.end_time)
            )
            logging.error(err)
            raise TranscriptionError(err)

        left, right = 0, len(transcript_info) - 1
        while left <= right:
            mid = left + (right - left) // 2
            start_time = transcript_info[mid]["start_time"]
            end_time = transcript_info[mid]["end_time"]
            if start_time <= target_time <= end_time:
                return mid
            elif target_time > end_time:
                left = mid + 1
            elif target_time < start_time:
                right = mid - 1

        if type_of_time == "start":
            return left - 1 if left == len(transcript_info) else left
        return right + 1 if right == -1 else right

    def _init_from_dict(self, transcription: dict) -> None:
        self._assert_valid_transcription_data(transcription)
        time_created = transcription["time_created"]
        if isinstance(time_created, str):
            time_created = datetime.strptime(time_created, "%Y-%m-%d %H:%M:%S.%f")
        self._created_time = time_created
        self._source_software = transcription["source_software"]
        self._language = transcription["language"]
        self._num_speakers = transcription["num_speakers"]
        self._char_info = transcription["char_info"]
        self._build_text()
        self._build_word_info()
        self._build_sentence_info()

    def _assert_valid_transcription_data(self, transcription: dict) -> None:
        transcription_keys_correct_data_types = {
            "source_software": (str),
            "time_created": (datetime, str),
            "language": (str),
            "num_speakers": (int, type(None)),
            "char_info": (list),
        }
        self._type_checker.assert_dict_elems_type(
            transcription, transcription_keys_correct_data_types
        )
        for char_info in transcription["char_info"]:
            self._type_checker.assert_type(char_info, "char_info", dict)
        char_dict_keys_correct_data_types = {
            "char": (str),
            "start_time": (float, type(None)),
            "end_time": (float, type(None)),
            "speaker": (int, type(None)),
        }
        for char_dict in transcription["char_info"]:
            self._type_checker.are_dict_elems_of_type(
                char_dict, char_dict_keys_correct_data_types
            )

    def _build_text(self) -> str:
        text = ""
        for char_info in self.get_char_info():
            text += char_info["char"]
        self._text = text

    def _build_word_info(self) -> list[dict]:
        char_info = self.get_char_info()
        word_info = []
        cur_word = ""
        cur_word_start_char_idx = None
        cur_word_start_time = None
        cur_word_end_time = None
        cur_word_idx = 0
        prev_char_info = {"char": " ", "start_time": None, "end_time": None, "speaker": None}
        last_recorded_time = 0

        if not char_info:
            self._word_info = []
            return []

        i = 0
        for i, cur_char_info in enumerate(char_info):
            cur_char = cur_char_info["char"]
            prev_char = prev_char_info["char"]

            if self._is_word_start(prev_char, cur_char):
                cur_word = ""
                cur_word_start_char_idx = i
                if cur_char_info["start_time"] is not None:
                    cur_word_start_time = cur_char_info["start_time"]
                else:
                    cur_word_start_time = last_recorded_time

            if self._is_word_end(prev_char, cur_char):
                new_word_info = {
                    "word": cur_word,
                    "start_char": cur_word_start_char_idx,
                    "end_char": i,
                    "start_time": cur_word_start_time,
                    "end_time": cur_word_end_time,
                    "speaker": None,
                }
                word_info.append(new_word_info)
                cur_word_idx += 1
                cur_word_start_char_idx = None
                cur_word = ""

            cur_char_info["work_index"] = cur_word_idx

            if cur_char_info["end_time"] is not None:
                last_recorded_time = cur_char_info["end_time"]
            elif cur_char_info["start_time"] is not None:
                last_recorded_time = cur_char_info["start_time"]
            cur_word_end_time = last_recorded_time
            cur_word += cur_char
            prev_char_info = cur_char_info

        new_word_info = {
            "word": cur_word,
            "start_char": cur_word_start_char_idx,
            "end_char": i + 1,
            "start_time": cur_word_start_time,
            "end_time": cur_word_end_time,
            "speaker": None,
        }
        word_info.append(new_word_info)
        self._char_info = char_info
        self._word_info = word_info
        return word_info

    def _is_space(self, char: str) -> bool:
        return char == " "

    def _is_word_start(self, prev_char: str, char: str) -> bool:
        is_word_start = self._is_space(prev_char) is True
        return is_word_start and (self._is_space(char) is False)

    def _is_word_end(self, char: str, next_char: str) -> bool:
        is_word_end = self._is_space(char) is False
        return is_word_end and (self._is_space(next_char) is True)

    def _build_sentence_info(self) -> None:
        char_info = self.get_char_info()
        if not char_info:
            self._sentence_info = []
            return
        ensure_nltk_data()
        sentences = sent_tokenize(self.text)
        sentence_info = []
        cur_sentence_start_char_idx = None
        cur_sentence_start_time = None
        cur_char_idx = 0
        last_recorded_time = 0.0

        for i, cur_sentence in enumerate(sentences):
            # NLTK drops the space between sentences; skip it in char_info.
            if cur_char_idx < len(char_info) and char_info[cur_char_idx]["char"] == " ":
                char_info[cur_char_idx]["sentence_index"] = i
                cur_char_idx += 1

            for j, sentence_char in enumerate(cur_sentence):
                if cur_char_idx >= len(char_info):
                    break
                cur_char_info = char_info[cur_char_idx]
                if cur_sentence[j] != cur_char_info["char"]:
                    cur_char_idx = self._realign_char_idx_with_sentence(
                        char_info, cur_char_idx, cur_sentence[j], 3
                    )
                    cur_char_info = char_info[cur_char_idx]

                if j == 0:
                    cur_sentence_start_char_idx = cur_char_idx
                    if cur_char_info["start_time"] is not None:
                        cur_sentence_start_time = cur_char_info["start_time"]
                    else:
                        cur_sentence_start_time = last_recorded_time

                if cur_char_info["end_time"] is not None:
                    last_recorded_time = cur_char_info["end_time"]
                elif cur_char_info["start_time"] is not None:
                    last_recorded_time = cur_char_info["start_time"]

                cur_char_info["sentence_index"] = i
                cur_char_idx += 1

            sentence_info.append({
                "sentence": cur_sentence,
                "start_char": cur_sentence_start_char_idx,
                "start_time": cur_sentence_start_time,
                "end_char": cur_char_idx,
                "end_time": last_recorded_time,
            })
        self._char_info = char_info
        self._sentence_info = sentence_info

    def _realign_char_idx_with_sentence(self, char_info: list[dict], char_idx: int,
                                         correct_char: str, search_window_size: int) -> int:
        if char_idx < 0 or char_idx >= len(char_info):
            err_msg = (
                "char_idx must be between 0 and {} (length of char_info), not '{}'"
                "".format(len(char_info), char_idx)
            )
            logging.error(err_msg)
            raise ValueError(err_msg)
        if search_window_size <= 1:
            err_msg = "search_window_size must be greater than 0, not '{}'".format(
                search_window_size
            )
            logging.error(err_msg)
            raise ValueError(err_msg)

        for offset in range(1, search_window_size * 2):
            target = char_idx - offset
            if 0 <= target < len(char_info) and char_info[target]["char"] == correct_char:
                return target
            target = char_idx + offset
            if 0 <= target < len(char_info) and char_info[target]["char"] == correct_char:
                return target

        err_msg = (
            "Realigning char_idx '{}' with the correct starting character '{}' for the "
            "sentence failed.".format(char_idx, correct_char)
        )
        raise TranscriptionError(err_msg)

    def _assert_valid_times(self, start_time: float, end_time: float) -> None:
        if type(start_time) is not type(end_time):
            err = (
                "start_time and end_time must both be None or both be floats, not "
                "'{}' (start_time) and '{}' (end_time)".format(start_time, end_time)
            )
            logging.error(err)
            raise TranscriptionError(err)
        if start_time is None and end_time is None:
            return
        if start_time < 0:
            err = "start_time must be greater than or equal to 0."
            logging.error(err)
            raise TranscriptionError(err)
        if end_time > self.end_time:
            err = (
                "end_time ({} seconds) must be less than or equal to the transcript's "
                "end time ({} seconds)".format(end_time, self.end_time)
            )
            logging.error(err)
            raise TranscriptionError(err)
        if start_time >= end_time:
            err = (
                "start_time ({} seconds) must be less than end_time ({} seconds)."
                "".format(start_time, end_time)
            )
            logging.error(err)
            raise TranscriptionError(err)

    def __str__(self) -> str:
        return self.text

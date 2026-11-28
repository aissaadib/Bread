"""Sentence, word and character elements of a transcription (upstream ClipsAI)."""


class TranscriptionElement:
    """Base class for a timed element in a transcription."""

    def __init__(self, start_time: float, end_time: float, start_char: int,
                 end_char: int, text: str) -> None:
        self._start_time = start_time
        self._end_time = end_time
        self._start_char = start_char
        self._end_char = end_char
        self._text = text

    @property
    def start_time(self) -> float:
        return self._start_time

    @property
    def end_time(self) -> float:
        return self._end_time

    @property
    def start_char(self) -> int:
        return self._start_char

    @property
    def end_char(self) -> int:
        return self._end_char

    @property
    def text(self) -> str:
        return self._text

    def to_dict(self) -> dict:
        return {
            "start_time": self._start_time,
            "end_time": self._end_time,
            "start_char": self._start_char,
            "end_char": self._end_char,
            "text": self._text,
        }

    def __str__(self) -> str:
        return self._text

    def __eq__(self, other: "TranscriptionElement") -> bool:
        return (
            self._start_time == other.start_time
            and self._end_time == other.end_time
            and self._start_char == other.start_char
            and self._end_char == other.end_char
            and self._text == other.text
        )

    def __ne__(self, __value: object) -> bool:
        return not self.__eq__(__value)

    def __bool__(self) -> bool:
        return bool(self._text)


class Sentence(TranscriptionElement):
    pass


class Word(TranscriptionElement):
    pass


class Character:
    """A single character with its timings and word/sentence indices."""

    def __init__(self, start_time: float, end_time: float, word_index: int,
                 sentence_index: int, text: str) -> None:
        self._start_time = start_time
        self._end_time = end_time
        self._word_index = word_index
        self._sentence_index = sentence_index
        self._text = text

    @property
    def start_time(self) -> float:
        return self._start_time

    @property
    def end_time(self) -> float:
        return self._end_time

    @property
    def word_index(self) -> int:
        return self._word_index

    @property
    def sentence_index(self) -> int:
        return self._sentence_index

    @property
    def text(self) -> str:
        return self._text

    def to_dict(self) -> dict:
        return {
            "start_time": self._start_time,
            "end_time": self._end_time,
            "word_index": self._word_index,
            "sentence_index": self._sentence_index,
            "text": self._text,
        }

    def __str__(self) -> str:
        return self._text

    def __eq__(self, other: "Character") -> bool:
        return (
            self._start_time == other.start_time
            and self._end_time == other.end_time
            and self._word_index == other.word_index
            and self._sentence_index == other.sentence_index
            and self._text == other.text
        )

    def __ne__(self, __value: object) -> bool:
        return not self.__eq__(__value)

    def __bool__(self) -> bool:
        return bool(self._text)

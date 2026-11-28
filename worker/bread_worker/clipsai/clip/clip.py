"""A class to represent the clip object (upstream ClipsAI)."""


class Clip:
    """A clip defined by its time range and character range in a transcription."""

    def __init__(
        self,
        start_time: float,
        end_time: float,
        start_char: int,
        end_char: int,
    ) -> None:
        self._start_time = start_time
        self._end_time = end_time
        self._start_char = start_char
        self._end_char = end_char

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

    def copy(self) -> "Clip":
        return Clip(self._start_time, self._end_time, self._start_char, self._end_char)

    def to_dict(self) -> dict:
        return {
            "start_time": self._start_time,
            "end_time": self._end_time,
            "start_char": self._start_char,
            "end_char": self._end_char,
        }

    def __str__(self) -> str:
        return (
            f"Clip(start_time={self._start_time}, end_time={self._end_time}, "
            f"start_char={self._start_char}, end_char={self._end_char})"
        )

    def __eq__(self, __other: object) -> bool:
        if not isinstance(__other, Clip):
            return False
        return (
            self._start_time == __other.start_time
            and self._end_time == __other.end_time
            and self._start_char == __other.start_char
            and self._end_char == __other.end_char
        )

    def __ne__(self, __other: object) -> bool:
        return not self.__eq__(__other)

    def __bool__(self) -> bool:
        return (
            bool(self._start_time)
            and bool(self._end_time)
            and bool(self._start_char)
            and bool(self._end_char)
        )

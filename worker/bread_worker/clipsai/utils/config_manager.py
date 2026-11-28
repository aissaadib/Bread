"""Abstract configuration manager for ClipsAI model classes (upstream ClipsAI)."""

import abc

from .exceptions import ConfigError
from .type_checker import TypeChecker


class ConfigManager(abc.ABC):
    """Base class for configuration validation."""

    def __init__(self) -> None:
        self._type_checker = TypeChecker()

    def impute_default_config(self, config: dict) -> dict:
        return config

    @abc.abstractmethod
    def check_valid_config(self, config: dict) -> str | None:
        pass

    def is_valid_config(self, config: dict) -> bool:
        return self.check_valid_config(config) is None

    def assert_valid_config(self, config: dict) -> None:
        error = self.check_valid_config(config)
        if error is not None:
            raise ConfigError(error)

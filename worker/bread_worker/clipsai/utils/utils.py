"""Random utility functions (upstream ClipsAI)."""


def find_missing_dict_keys(data: dict, required_keys: list) -> list:
    """Return the keys in ``required_keys`` that are missing from ``data``."""
    missing_keys = []
    for key in required_keys:
        if key not in data.keys():
            missing_keys.append(key)
    return missing_keys

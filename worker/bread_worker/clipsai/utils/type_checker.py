"""Checking the types of variables, lists, and dictionaries (upstream ClipsAI)."""

import logging


class TypeChecker:
    """Type checks used by ClipsAI's configuration managers."""

    def check_type(self, data, data_label: str, correct_types: tuple) -> str | None:
        if isinstance(data, correct_types) is False:
            msg = (
                "Variable '{}' with value '{}' must be one of the following types: "
                "'{}', not type '{}'".format(data_label, data, [correct_types], type(data))
            )
            return msg
        return None

    def is_type(self, data, correct_types: tuple) -> bool:
        return self.check_type(data, correct_types) is None

    def assert_type(self, data, data_label: str, correct_types: tuple) -> None:
        msg = self.check_type(data, data_label, correct_types)
        if msg is not None:
            logging.error(msg)
            raise TypeError(msg)

    def check_list_types(self, data: list, data_labels: list, correct_types: tuple) -> str | None:
        self.assert_type(data, "data", list)
        self.assert_type(data_labels, "data_labels", list)
        if len(data) != len(data_labels):
            err_msg = (
                "Length of list 'data' ({}) must be equal to the length of list "
                "'data_labels_len ({})".format(len(data), len(data_labels))
            )
            logging.error(err_msg)
            raise ValueError(err_msg)
        for i in range(len(data)):
            msg = self.check_type(data[i], data_labels[i], correct_types)
            if msg is not None:
                return msg
        return None

    def are_list_elems_of_type(self, data: list, correct_types: tuple) -> bool:
        return self.check_list_types(data, correct_types) is None

    def assert_list_elems_type(self, data: list, data_labels: list, correct_types: tuple) -> None:
        msg = self.check_list_types(data, data_labels, correct_types)
        if msg is not None:
            logging.error(msg)
            raise TypeError(msg)

    def check_dict_types(self, data: dict, correct_types: dict) -> str | None:
        data_keys = data.keys()
        correct_types_keys = correct_types.keys()
        if len(correct_types_keys - data_keys) > 0:
            err = (
                "Keys '{}' are in 'correct_data_types' but are not in 'data'"
                "".format(correct_types_keys - data_keys)
            )
            logging.error(err)
            raise KeyError(err)
        for key in correct_types.keys():
            msg = self.check_type(data[key], key, correct_types[key])
            if msg is not None:
                return msg
        return None

    def are_dict_elems_of_type(self, data: dict, correct_types: dict) -> bool:
        return self.check_dict_types(data, correct_types) is None

    def assert_dict_elems_type(self, data: dict, correct_types: dict) -> None:
        msg = self.check_dict_types(data, correct_types)
        if msg is not None:
            logging.error(msg)
            raise TypeError(msg)

from dataclasses import dataclass
from typing import Any, Type


@dataclass
class InstantiateConfig:
    """Base config class for instantiating the class specified in the _target attribute."""

    _target: Type

    def instantiate(self, **kwargs) -> Any:
        """
        Returns the instantiated object using the config.
        Takes all fields from the dataclass as arguments to the target constructor,
        excluding internal/special fields starting with underscore.
        Additional kwargs will override the dataclass fields.
        """
        # Get all fields from the dataclass, excluding _target and other internal fields
        config_dict = {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("_")  # Skip _target and other internal fields
        }

        # Override with any additional kwargs
        config_dict.update(kwargs)

        # Instantiate the target class with all the parameters
        return self._target(**config_dict)

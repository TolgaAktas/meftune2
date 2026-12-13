from dataclasses import dataclass

from omegaconf import MISSING

from meftune.configuration.schema import ConfiguredAdapter, DatasetConfig


@dataclass
class GSM8KConfig(DatasetConfig):
    harness_task: str = MISSING


class GSM8K(ConfiguredAdapter):
    settings_type = GSM8KConfig

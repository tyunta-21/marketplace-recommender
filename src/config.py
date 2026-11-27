"""config.yaml loading with `--set a.b=value` overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def load_config(path: str = "config.yaml", overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return apply_overrides(cfg, overrides or [])


# open-ended mappings: new keys are allowed (e.g. a weight for an event type not listed in config.yaml)
OPEN_MAPS = {"event_weights"}


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        node = cfg
        *path, last = key.strip().split(".")
        for p in path:
            if not isinstance(node.get(p), dict):
                raise KeyError(f"unknown setting '{key}': check the spelling or run `git pull` for new settings")
            node = node[p]
        if last not in node and ".".join(path) not in OPEN_MAPS:
            raise KeyError(f"unknown setting '{key}': check the spelling or run `git pull` for new settings")
        node[last] = yaml.safe_load(raw)
    return cfg

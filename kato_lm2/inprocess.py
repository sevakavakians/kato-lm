"""A KATO node in this process, for screening options quickly.

Optional. It needs two packages that the rest of kato_lm2 does not:

- ``kato-modules-node``, which builds one node from KATO's own matching and
  scoring classes and re-implements none of them. It is a separate, private
  package and is not part of this repository.
- ``kato`` itself, at the version the experiment pins, with ``rapidfuzz`` and
  ``redis`` at the versions KATO locks.

Without them this module raises ImportError when a node is made, and the rest
of kato_lm2 works unchanged against a live KATO.

No figure from this node is used before the parity gate has held it equal to a
live KATO of the same version on the same spans and questions, field for field
(``experiments/squad/parity_gate.py``).

The node has no candidate-filter stage: like a live KATO with an empty
``filter_pipeline``, every pattern that reaches ``recall_threshold`` is
returned. A session that asks for a filter stage is refused.
"""

from __future__ import annotations

import dataclasses
from importlib import metadata

_SESSION_ONLY = ("filter_pipeline", "jaccard_threshold", "jaccard_min_overlap", "process_predictions",
                 "use_token_matching")


def _load():
    try:
        from kato_modules.node import InProcessNode as Node
        from kato_modules.node import NodeConfig
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the in-process node needs the packages kato-modules-node and kato (see kato_lm2/inprocess.py); "
            "use a live KATO through kato_lm2.node.RestNode instead") from error
    return Node, NodeConfig


class InProcessNode:
    """The methods of ``kato_lm2.node.RestNode``, on a node held in this process."""

    def __init__(self, node_id: str, session: dict | None = None):
        self._Node, self._NodeConfig = _load()
        self.node_id = node_id
        self.session_config = {}
        self._node = self._Node(node_id, self._NodeConfig())
        self.configure(**(session or {}))

    def info(self) -> dict:
        return {"version": metadata.version("kato"), "node": "in process"}

    def configure(self, **config) -> None:
        if config.get("filter_pipeline"):
            raise ValueError("the in-process node has no candidate-filter stage; filter_pipeline must be empty")
        if config.get("use_token_matching") is False:
            raise ValueError("the in-process node matches tokens, as use_token_matching does")
        self.session_config.update(config)
        fields = {f.name for f in dataclasses.fields(self._NodeConfig)}
        unknown = sorted(set(config) - fields - set(_SESSION_ONLY))
        if unknown:
            raise ValueError(f"settings the in-process node does not know: {unknown}")
        self._node.config = dataclasses.replace(self._node.config, **{k: v for k, v in config.items() if k in fields})

    def config(self) -> dict:
        return dict(self.session_config)

    def learn(self, symbols: list[str], metadata: dict | None = None) -> str | None:
        return self._node.learn([[s] for s in symbols], metadata=metadata or None)

    def learn_many(self, items: list[tuple[list[str], dict | None]]) -> list[str | None]:
        return [self.learn(symbols, metadata) for symbols, metadata in items]

    def predict(self, symbols: list[str]) -> dict:
        return self._node.predict([[s] for s in symbols])

    def pattern(self, name: str) -> dict:
        found = self._node.pattern(name)
        if found is None:
            raise KeyError(name)
        return found

    def count(self) -> int:
        return self._node.pattern_count

    def clear_all(self) -> None:
        self._node = self._Node(self.node_id, self._node.config)

    def close(self) -> None:
        pass

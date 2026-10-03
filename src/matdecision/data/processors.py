"""Composed batch inputs: encoders own tokenization, builders own graph format."""

from matdecision.core.config import ensure_builtins, representation
from matdecision.core.registry import GRAPH_BUILDERS
from matdecision.core.interfaces import GraphBuilder


class TextInput:
    def __init__(self, encoder, config, task, context_tokens=0):
        self.encoder = encoder
        self.representation = representation(config)
        self.task = task
        self.budget = config.get("max_tokens", 512) - context_tokens
        if self.budget < 1:
            raise ValueError("Context tokens exhaust the text budget")

    def __call__(self, rows):
        return self.encoder.tokenize(
            [self.representation(row) for row in rows], self.task.spec, self.budget
        )


def graph_input(config):
    ensure_builtins()
    options = config.get("graph", {})
    builder = GRAPH_BUILDERS.create(options.get("builder", "periodic"), options)
    if not isinstance(builder, GraphBuilder):
        raise TypeError("Graph builder must expose version and __call__")
    return builder

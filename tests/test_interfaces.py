"""Black-box extension and failure-contract tests; no built-in engine edits needed."""

import copy
import json
import sys
import numpy as np
import pytest
import torch
from torch import nn
from conftest import tiny_config
from matdecision.core import DecisionEncoder, registry
from matdecision.core.config import ensure_builtins, normalize_config, load_plugins
from matdecision.core.registry import Registry
from matdecision.io import write_json, write_rows, read_json
from matdecision.runtime import (
    build_model,
    loader,
    load_dataset,
    infer,
    save_checkpoint,
    load_checkpoint,
    Collator,
)
from matdecision.train import run
from matdecision.evaluate import evaluate


class AlternativeDecision(DecisionEncoder):
    """Intentionally has no .tokenizer and no .backbone attributes."""

    hidden_size = 8
    test_only = True

    def __init__(self, classes):
        super().__init__()
        self.encode = nn.Linear(1, 8)
        self.readout = nn.Linear(8, len(classes))

    def tokenize(self, states, task, max_tokens):
        return {"length": torch.tensor([[len(s) / 100] for s in states])}

    def hidden(self, tokens, graph_tokens=None):
        result = self.encode(tokens["length"])
        return result if graph_tokens is None else result + graph_tokens.mean(1)

    def score(self, hidden):
        return self.readout(hidden)


def test_registry_rejects_duplicates_and_unknown():
    r = Registry("test")
    r.register("a", lambda: 3)
    assert r.create("a") == 3
    with pytest.raises(ValueError, match="Duplicate"):
        r.register("a", lambda: 4)
    with pytest.raises(ValueError, match="available"):
        r.create("absent")
    with pytest.raises(ValueError, match="schema"):
        normalize_config({"mode": "pure", "schema_version": 999})


def test_unrelated_decision_encoder_roundtrip(dataset, tmp_path):
    ensure_builtins()
    registry.DECISION_ENCODERS.register(
        "test_alternative", lambda config, classes: AlternativeDecision(classes)
    )
    config = tiny_config(dataset)
    config["decision"] = {"family": "test_alternative"}
    model, saved = run(config, tmp_path / "alternative")
    assert not hasattr(model.decision, "tokenizer")
    assert saved["format_version"] == 2
    assert any(k.startswith("decision.encode.") for k in saved["state"])
    evaluate(tmp_path / "alternative/best.pt", tmp_path / "evaluation")


@pytest.mark.parametrize("loss_name", ["mse", "loss"])
def test_new_task_model_dataset_end_to_end(tmp_path, monkeypatch, loss_name):
    ensure_builtins()
    load_plugins(["examples.extension_demo"])
    from examples.extension_demo import NumericRegression

    monkeypatch.setattr(NumericRegression, "loss_name", loss_name)
    root = tmp_path / "numeric-data"
    rows = [
        dict(id=str(i), group=str(i), features=[i / 20, 1.0], label=i / 10 + 1.0)
        for i in range(24)
    ]
    split = {
        part: [str(i) for i in values]
        for part, values in dict(
            train=range(12), val=range(12, 16), cal=range(16, 20), test=range(20, 24)
        ).items()
    }
    write_rows(root / "rows.jsonl", rows)
    write_json(root / "split.json", split)
    write_json(
        root / "task.json", {"id": "numeric", "target_kind": "example_regression"}
    )
    config = dict(
        mode="example_numeric",
        plugins=["examples.extension_demo"],
        dataset={"provider": "example_numeric_jsonl"},
        data_dir=str(root),
        device="cpu",
        train={"epochs": 2, "batch_size": 4, "lr": 0.1},
    )
    model, saved = run(config, tmp_path / "numeric")
    report = evaluate(tmp_path / "numeric/best.pt", tmp_path / "numeric-eval")
    assert np.isfinite(report["test"]["raw"]["mae"])
    assert (
        read_json(tmp_path / "numeric-eval/calibration.json")["calibrator"]["name"]
        == "identity"
    )
    assert f"val_{loss_name}" in read_json(tmp_path / "numeric/history.json")[0]
    assert all(
        "probabilities" not in row
        for row in [
            json.loads(s)
            for s in (tmp_path / "numeric-eval/test_predictions.jsonl")
            .read_text()
            .splitlines()
        ]
    )


def test_legacy_checkpoint_predictions_and_version_guards(dataset, tmp_path):
    config = tiny_config(dataset)
    partitions, task, metadata = load_dataset(config)
    model = build_model(config, task).eval()
    expected = infer(model, loader(partitions["test"], model, config, task), "cpu")[2]
    path = tmp_path / "legacy.pt"
    # Exact original format: no interface manifest or normalized config version.
    torch.save(
        dict(
            format_version=1,
            config=config,
            task=task,
            metadata=metadata,
            state=model.state_dict(),
        ),
        path,
    )
    restored, _ = load_checkpoint(path)
    np.testing.assert_allclose(
        expected,
        infer(restored, loader(partitions["test"], restored, config, task), "cpu")[2],
        atol=1e-7,
    )
    save_checkpoint(tmp_path / "v2.pt", model, config, task, metadata)
    saved = torch.load(tmp_path / "v2.pt", weights_only=True)
    saved["interfaces"]["model"]["version"] = 999
    torch.save(saved, tmp_path / "invalid-api.pt")
    with pytest.raises(ValueError, match="API"):
        load_checkpoint(tmp_path / "invalid-api.pt")
    saved["format_version"] = 999
    torch.save(saved, tmp_path / "future.pt")
    with pytest.raises(ValueError, match="format"):
        load_checkpoint(tmp_path / "future.pt")


def test_checkpoint_does_not_import_declared_plugins(dataset, tmp_path, monkeypatch):
    module = tmp_path / "untrusted_module.py"
    marker = tmp_path / "executed"
    module.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    config = tiny_config(dataset)
    _, task, metadata = load_dataset(config)
    model = build_model(config, task)
    config["plugins"] = ["untrusted_module"]
    save_checkpoint(tmp_path / "model.pt", model, config, task, metadata)
    load_checkpoint(tmp_path / "model.pt")
    assert not marker.exists()


def test_mixed_label_batch_rejected(dataset):
    config = tiny_config(dataset)
    parts, task, _ = load_dataset(config)
    model = build_model(config, task)
    rows = copy.deepcopy(parts["train"][:2])
    del rows[1]["label"]
    with pytest.raises(ValueError, match="mix"):
        Collator(model, config, task)(rows)


def test_swappable_graph_builder_encoder_optimizer_calibrator_and_store(
    dataset, tmp_path
):
    from matdecision.core import GraphEncoder, Calibrator
    from matdecision.checkpoints import TorchCheckpointStore

    ensure_builtins()
    events = []

    class Graph:
        def __init__(self, values):
            self.values = values
            self.batch = torch.arange(len(values))

        def to(self, device):
            self.values = self.values.to(device)
            self.batch = self.batch.to(device)
            return self

    class Builder:
        version = "test-1"

        def __call__(self, rows):
            events.append("graph")
            return Graph(
                torch.tensor(
                    [[len(row["structure"]["sites"])] for row in rows],
                    dtype=torch.float32,
                )
            )

    class Encoder(GraphEncoder):
        hidden_size = 8

        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(1, 8)

        def forward(self, graph):
            nodes = self.layer(graph.values)
            return nodes, nodes

    class Scale(Calibrator):
        def fit(self, outputs, targets):
            events.append("cal")
            self.scale = 2.0

        def transform(self, outputs):
            return np.asarray(outputs) / getattr(self, "scale", 1.0)

        def state_dict(self):
            return {"scale": getattr(self, "scale", 1.0)}

        def load_state_dict(self, state):
            self.scale = state["scale"]

    class Store(TorchCheckpointStore):
        def write(self, path, payload):
            events.append("write")
            super().write(path, payload)

        def read(self, path):
            events.append("read")
            return super().read(path)

    def optimizer(groups, settings):
        events.append("sgd")
        return torch.optim.SGD(groups, lr=settings["lr"])

    registry.GRAPH_BUILDERS.register("test_graph_builder", lambda config: Builder())
    registry.GRAPH_ENCODERS.register("test_graph_encoder", lambda config: Encoder())
    registry.CALIBRATORS.register("test_scale", lambda config: Scale())
    registry.CHECKPOINT_STORES.register("test_store", Store)
    registry.OPTIMIZERS.register("test_sgd", optimizer)
    config = tiny_config(dataset, "gnn")
    config["graph"].update(encoder="test_graph_encoder", builder="test_graph_builder")
    config["train"]["optimizer"] = "test_sgd"
    config["checkpoint"] = {"store": "test_store"}
    config["calibration"] = {"name": "test_scale"}
    run(config, tmp_path / "plugins")
    evaluate(
        tmp_path / "plugins/best.pt", tmp_path / "plugins-eval", store="test_store"
    )
    assert {"graph", "sgd", "write", "read", "cal"} <= set(events)
    assert read_json(tmp_path / "plugins-eval/calibration.json")["calibrator"][
        "state"
    ] == {"scale": 2.0}


def test_registered_source_grouper_and_splitter(tmp_path, monkeypatch):
    from matdecision.core import SourceImporter, ImportResult
    from matdecision.prepare import main
    from matdecision.data.contracts import group_split

    ensure_builtins()
    events = []

    class Importer(SourceImporter):
        def load(self, raw, task):
            events.append("import")
            return ImportResult(raw, [])

    def group(rows):
        events.append("group")
        for row in rows:
            row["group"] = row["id"]

    def split(rows, seed):
        events.append("split")
        return group_split(rows, seed)

    registry.SOURCES.register("test_source", Importer)
    registry.GROUPERS.register("test_groups", group)
    registry.SPLITTERS.register("test_split", split)
    write_json(
        tmp_path / "source.json",
        [dict(id=str(i), label=i % 2, composition="NaCl") for i in range(30)],
    )
    write_json(
        tmp_path / "task.json",
        dict(
            id="test",
            target_kind="classification",
            question="Metal?",
            classes=["no", "yes"],
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--format",
            "test_source",
            "--source",
            str(tmp_path / "source.json"),
            "--task",
            str(tmp_path / "task.json"),
            "--output",
            str(tmp_path / "data"),
            "--group-mode",
            "test_groups",
            "--split-strategy",
            "test_split",
        ],
    )
    main()
    assert events == ["import", "group", "split"]


def test_missing_warmstart_key_rejected(dataset, tmp_path):
    from matdecision.runtime import portable_state

    config = tiny_config(dataset, "gnn")
    _, task, metadata = load_dataset(config)
    model = build_model(config, task)
    state = portable_state(model, config)
    del state[next(key for key in state if key.startswith("gnn."))]
    path = tmp_path / "incomplete.pt"
    torch.save(
        dict(
            format_version=1, config=config, task=task, metadata=metadata, state=state
        ),
        path,
    )
    fusion = tiny_config(dataset, "f1")
    fusion["graph"]["checkpoint"] = str(path)
    with pytest.raises(ValueError, match="Incomplete"):
        build_model(fusion, task, metadata)

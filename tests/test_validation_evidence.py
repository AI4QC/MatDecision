"""Audit failures must remain failures when labels, graph inputs or files change."""

import copy
import pytest
import torch
from scripts.validation_evidence import batch_hashes, file_hash, assert_unchanged


def test_input_evidence_covers_token_order_labels_and_edges():
    from torch_geometric.data import Data

    batch = dict(
        ids=["a", "b"],
        labels=torch.tensor([0, 1]),
        tokens={"input_ids": torch.tensor([[2, 3], [4, 5]])},
        graph=Data(edge_index=torch.tensor([[0, 1], [1, 0]])),
    )
    expected = batch_hashes([batch])
    assert expected == batch_hashes([copy.deepcopy(batch)])
    for field in ("labels", "tokens", "graph"):
        altered = copy.deepcopy(batch)
        if field == "labels":
            altered[field][0] = 1
        elif field == "tokens":
            altered[field]["input_ids"][0] = altered[field]["input_ids"][0].flip(0)
        else:
            altered[field].edge_index[0, 0] = 1
        assert batch_hashes([altered]) != expected


def test_protected_file_mutation_is_rejected(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id":"a","label":0}\n')
    manifest = {str(path): file_hash(path)}
    assert_unchanged(manifest)
    path.write_text('{"id":"a","label":1}\n')
    with pytest.raises(AssertionError, match="Protected input changed"):
        assert_unchanged(manifest)

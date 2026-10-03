"""Dataset storage adapters; split and task rules remain shared contracts."""

from pathlib import Path
from matdecision.core.interfaces import DatasetBundle, DatasetProvider
from matdecision.core.config import representation, task_adapter
from matdecision.data.contracts import validate_rows, validate_split, PARTITIONS
from matdecision.io import read_json, read_rows, file_hash, digest


class JsonlDatasetProvider(DatasetProvider):
    def load(self, config):
        root = Path(config["data_dir"])
        rows, task, split = (
            read_rows(root / "rows.jsonl"),
            read_json(root / "task.json"),
            read_json(root / "split.json"),
        )
        validate_rows(rows, task)
        split_hash = validate_split(rows, split)
        if split.get("split_hash", split_hash) != split_hash:
            raise ValueError("Stored split hash does not match split contents")
        by_id = {row["id"]: row for row in rows}
        partitions = {part: [by_id[key] for key in split[part]] for part in PARTITIONS}
        task_adapter(task).validate_training(partitions["train"])
        metadata = dict(
            rows_sha256=file_hash(root / "rows.jsonl"),
            split_hash=split_hash,
            task_hash=digest(task),
            representation=config.get("representation", "compact"),
            representation_version=representation(config).version,
            protocol=split.get("protocol", "user_supplied"),
        )
        return DatasetBundle(partitions, task, metadata)

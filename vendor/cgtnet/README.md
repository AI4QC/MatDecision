# CGTNet source snapshot

This directory holds a snapshot (2026-09-29) of the `cgtnet_next` Python source of CGTNet. File hashes are listed in [source_manifest.json](source_manifest.json).

MatDecision uses it as the `cgtnet_r` graph encoder: [`src/matdecision/models/gnn.py`](../../src/matdecision/models/gnn.py) imports `CGTNetR` from [cgtnet_next/models.py](cgtnet_next/models.py) and reuses its `encode`, adding mean pooling and a classification head. The snapshot is read-only; it is not modified by MatDecision, and no pretrained weights are included. An editable install of the full repository is required, since the adapter loads this directory from the repository tree.

[requirements-upstream.txt](requirements-upstream.txt) records the environment of the source project. Its CUDA extensions and Python version describe where the code came from and are not meant to be installed as the MatDecision training environment.

## License

CGTNet is the MatDecision team's own work. Like the rest of this repository, this directory is released under the [MIT License](../../LICENSE). [SOURCE_REPOSITORY_LICENSE.txt](SOURCE_REPOSITORY_LICENSE.txt) is the license text (CC BY-NC 4.0) found at the root of the source project and is kept only as a provenance record.

# CGTNet 参考代码

此目录保存 `matdata` 项目中 `cgtnet_recovered/nextgen` 的 `cgtnet_next` Python 源码快照，供后续实现 GNN 适配器时查阅。文件哈希见 [source_manifest.json](source_manifest.json)。

模型入口见 [cgtnet_next/models.py](cgtnet_next/models.py)。当前尚未接入 MatDecision 的训练流程，也未复制预训练权重。原环境记录保存在 [requirements-upstream.txt](requirements-upstream.txt)，其中 CUDA 扩展和 Python 版本是来源环境说明，不能作为当前决策模型训练环境直接安装。

CGTNet 是本项目团队自己的工作。本目录在 MatDecision 仓库中与其余代码一样按仓库根目录的 [MIT 许可](../../LICENSE) 发布。[SOURCE_REPOSITORY_LICENSE.txt](SOURCE_REPOSITORY_LICENSE.txt) 是 `matdata` 来源项目根目录的许可文本（CC BY-NC 4.0），仅作来源记录保留。

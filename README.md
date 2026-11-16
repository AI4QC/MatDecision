# Paper Outline 审阅包

当前阶段：Paper Outline。正文主线：精度、效率和预测不确定性。

- `current/paper-outline.md`：可直接填写的完整大纲。
- `current/claim-evidence.md`：论点、定位证据、反例和待补项。
- `current/evidence-notes.md`：证据口径与核对范围。
- `sources/`：固定来源快照和 `source-index.json`。
- `manifests/`：每版纳入文件与 SHA-256。
- `reviews/`：完整独立审阅。
- `decisions/`：主代理对审阅意见的处理。
- `iteration-state.json`：批次编排状态，不是论文成果。

本目录是独立 Git 成果仓库，分支 `writing-paper`。查看各版使用 `git log --oneline` 与 `git show <commit>:current/paper-outline.md`。README 和状态文件仅作导航与编排；审阅的论文范围以各版 manifest 为准。最多五个完成版本，提前收敛则停止，最终等待作者审阅。本批不推送、不增加训练、不进入下一阶段。

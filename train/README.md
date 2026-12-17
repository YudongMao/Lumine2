# Lumine2 训练环境与代码框架（ms-swift）

本目录基于 Lumine 2 论文（arXiv:2612.02332v1 §5）搭建单卡 H20 的 `ms-swift` 训练框架，与现有 SASH 推理镜像（`lumine2-sash-sm90:v1`）保持环境同源且完全隔离。

## 目录结构

- `train/Dockerfile`：基于 `lumine2-sash-sm90:v1` 增量叠装 `ms-swift==4.6.2`、`peft`、`accelerate`、`qwen-vl-utils`、`datasets`、`tensorboard` 与 `tilelang`（解决 Hopper SM90 + Triton >= 3.4 下 `fla` 的 GDN 反向 bug #640），锁定 `torch`/`transformers==5.14.1`/`fla`/`causal-conv1d`/`flash-attn`/`flash_attn_3` 版本不漂移。
- `train/compose.yaml`、`train/guard.py`、`train/run.sh`：训练容器编排与共享主机安全闸门（要求先停 `lumine2-server-1`、不触碰其他容器、GPU 空闲 >= 60 GiB、宿主机 `MemAvailable >= 32 GiB`、磁盘保留 >= 20 GiB）；所有产物写入 `.runtime/train/`。
- `train/scripts/check_template.py`：逐 token 核对 `ms-swift` 模板编码与 SASH `_tokenise()` 的一致性，验证 720p = 880 视觉 token、无 `<think>` 隐式前缀、以及多轮 `"loss": false/true` 掩码精确。
- `train/scripts/merge_for_sash.py`：将 LoRA 合并为 BF16 safetensors，并自动从基座 `/models` 回填被 `transformers` 忽略的 15 个 `mtp.*` 权重、重建索引并做全量键集/shape/dtype 校验。
- `train/scripts/verify_sash_load.py`：调用 `sash.engine.load_weights()` 实机验证合并权重可被 SASH 零报错加载。
- `train/configs/stage1_action.sh`、`stage2_reasoning.sh`：对齐论文两阶段（Stage 1 反应式动作 / Stage 2 冻结 ViT + 情节历史掩码的思考与动作）的 LoRA 训练入口骨架。
- `train/configs/megatron_multigpu_ref.sh`：未来多卡集群升级到论文原版 Megatron-SWIFT（TP=4、128K packing、多模态 MTP 联合训练）的参考脚本。

## 常用命令

在仓库根目录执行：

```bash
bash train/run.sh build                              # 构建增量训练镜像 lumine2-train-sm90:v1
bash train/run.sh check-template                     # 模板与 loss mask 一致性审计（CPU，无需停推理）
bash deploy/run.sh stop && bash train/run.sh dry-run # 合成数据 2 步训练 -> 合并回填 MTP -> SASH 加载全链路验收
bash train/run.sh train-stage1 /runtime/train/data.jsonl
bash train/run.sh train-stage2 /runtime/train/data.jsonl
bash train/run.sh merge /runtime/train/outputs/.../checkpoint-xxx /runtime/train/merged/strinova-v1
bash train/run.sh verify-merged /runtime/train/merged/strinova-v1
```

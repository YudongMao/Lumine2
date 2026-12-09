# Lumine2 容器化部署（Linux SM90）

本目录用于以单一 Git 仓库管理 Lumine2 服务端容器运行环境，将 Python 3.13 与全部 GPU 依赖打包进固定版本镜像，并与源码及模型权重解耦。

## 目录分工

- `deploy/Dockerfile`：多阶段构建，默认 `runtime` 阶段包含 CUDA 13.0、`/opt/venv`（PyTorch cu130、`causal-conv1d`、`flash-attn`、`flash_attn_3` 及 `server/pyproject.toml` 全部依赖）；`release` 阶段在此基础上打入 `server/` 与 `deploy/` 代码快照。
- `deploy/compose.yaml`：以非 root、只读根文件系统、6 CPU / 32 GiB RAM / 8 GiB `/dev/shm`、GPU 0 与回环端口 `127.0.0.1:18100` 启动服务；源码以只读挂载，权重在 `../models`（只读），Triton/Inductor 缓存与 `server.jsonl` 日志在 `../.runtime`。
- `deploy/guard.py`：在启动与运行期巡检共享主机资源阈值（宿主机可用内存 >= 32 GiB、磁盘预留 >= 20 GiB、烟测空闲显存 >= 28 GiB、启动空闲显存 >= 42 GiB / 在线余量 >= 24 GiB），超限时仅停止本容器子进程组。
- `deploy/checkpoint.py`：下载并校验固定修订 `LumineResearch/Lumine2@64536d015fde3c5b519b05b314ada4c64beb646f` 权重。
- `deploy/fa3-wheel.sh`：当未提供预编 wheel 时，在镜像构建阶段用 CUDA 13 原生 NVCC 离线构建 Hopper FA3 v2.8.3。

## 常用命令

在仓库根目录执行：

```bash
bash deploy/run.sh status         # 查看磁盘、内存、显存与容器状态
bash deploy/run.sh build          # 构建运行时镜像（lumine2-sash-sm90:v1）
bash deploy/run.sh weights        # 下载并校验 18 GiB 权重至 models/
bash deploy/run.sh check-weights  # 复查 models/ 权重完整性
bash deploy/run.sh smoke          # 运行官方 sash.check_install --smoke
bash deploy/run.sh start          # 启动 SASH 服务端（127.0.0.1:18100）
bash deploy/run.sh health         # 查询 /health 状态
bash deploy/run.sh logs           # 查看服务端日志
bash deploy/run.sh stop           # 停止服务并释放显存
```

## 团队 Git 协作约定

1. **保持当前 `origin` 协作**：当前仓库已 fork 自官方仓库，团队日常开发直接围绕 `origin` 分支与 PR 协作；模型权重（`models/`）、运行缓存（`.runtime/`）、本机镜像配置（`deploy/.env`）与临时 wheel（`deploy/wheelhouse/*.whl`）均被忽略，严禁提交进仓库。
2. **按需同步官方上游**：仅在需要合入官方更新时，由负责人临时添加官方远端并检查依赖差异：
   ```bash
   git remote add upstream <官方仓库地址>
   git fetch upstream
   git diff HEAD upstream/main -- server/pyproject.toml server/install.sh
   ```
3. **依赖升级必须递增镜像版本**：只要 `server/pyproject.toml` 或 FA3/CUDA 依赖发生变化，请同步更新 `deploy/Dockerfile`，递增镜像标签（例如 `lumine2-sash-sm90:v2`，不要复用 `latest`），并在 `deploy/compose.yaml` 中更新默认标签后推送到私有镜像仓，避免团队成员代码与容器镜像版本脱节。
4. **保持官方安装/启动脚本原样**：不修改 `server/install.sh` 与 `server/start.sh`，端口、虚拟环境与缓存目录均通过 `deploy/compose.yaml` 环境变量注入。

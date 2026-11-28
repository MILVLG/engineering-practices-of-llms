# 实验一环境配置说明（昇腾 910B Docker 环境）

本实验统一采用 Docker 镜像交付，镜像内置：
- Ubuntu 22.04（ARM64 / `aarch64`）
- CANN `8.0.RC3`（Toolkit + Kernels-910B + NNAL）
- Python `3.10` 虚拟环境（`/opt/venv`，已加入默认 `PATH`）
- `torch==2.5.1`、`torch-npu==2.5.1.post1`、`numpy==1.25.2`、`transformers==4.43.2`、`peft==0.7.1`
- Ascend `apex`（已带 `--cpp_ext` 编译安装）
- `MindSpeed`（commit `4ea42a23`）以及 `datasets`、`pyarrow`、`matplotlib`、`pandas`、`tiktoken`、`sentencepiece` 等依赖

## 方式一：直接使用已部署的容器（学生推荐）

助教已在每组服务器上加载镜像并启动 4 卡容器 `ep1_lab`，直接进入容器即可开展实验：

```bash
docker exec -it ep1_lab /bin/bash
cd /data/ep1/MindSpeed-LLM
npu-smi info
```

## 方式二：在同构昇腾服务器上导入镜像并启动 4 卡容器（助教 / 管理员）

1. 导入导出的镜像压缩包：

```bash
docker load -i ep1-ascend__cann8.0.rc3-pt2.5.1-py3.10.tar.gz
```

2. 启动 4 卡容器（以映射 NPU 0-3、宿主机 `/data/ep1` 为例）：

```bash
docker run -dit \
  --name ep1_lab \
  --restart unless-stopped \
  --shm-size=64g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device=/dev/davinci0 \
  --device=/dev/davinci1 \
  --device=/dev/davinci2 \
  --device=/dev/davinci3 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /data/ep1:/data/ep1 \
  ep1-ascend:cann8.0.rc3-pt2.5.1-py3.10
```

如需在同一台 8 卡服务器上启动第二组 4 卡容器，将 `--name` 改为 `ep1_lab_g2`，设备改为 `/dev/davinci4` ~ `/dev/davinci7`，挂载目录改为对应组的工作目录即可。

3. 若需将仓库代码以可编辑模式安装进容器环境（可选，直接从 `/data/ep1/MindSpeed-LLM` 运行时通常非必需）：

```bash
docker exec -it ep1_lab pip install --no-deps --no-build-isolation -e /data/ep1/MindSpeed-LLM
```

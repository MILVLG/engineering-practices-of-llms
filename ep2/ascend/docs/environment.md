# 昇腾环境与依赖

实跑环境使用 910B1、Ascend HDK 26.2.rc1、Python 3.12、torch 2.10.0、torch-npu 2.10.0.post7 和 vLLM Ascend 0.30.0。宿主机需要与镜像兼容的昇腾驱动、Docker 和设备访问权限。已有课程容器时请核对版本、可见卡数和数据盘挂载点。EP1 的旧版 Megatron 环境与本实验的 FSDP2 环境不同。

## 从空工作目录创建容器

在宿主机上执行。将课程代码挂载到 `/lesson`，将自己的持久化数据盘目录挂载到 `/work`。先查看分配给本组的设备及已有容器映射，避免使用其他小组的卡。

```bash
git clone https://github.com/MILVLG/engineering-practices-of-llms.git
export COURSE="$PWD/engineering-practices-of-llms"
export WORK="$HOME/ep2-work"  # 建议替换为数据盘目录
mkdir -p "$WORK"
npu-smi info
read -rp '输入分配的四个物理 NPU 编号（空格分隔）: ' -a cards
[[ ${#cards[@]} == 4 ]] || exit 1
devices=()
for id in "${cards[@]}"; do devices+=(--device "/dev/davinci$id"); done
docker run -it --name "ep2-$USER" --shm-size 16g \
  "${devices[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v "$WORK:/work" -v "$COURSE:/lesson:ro" --entrypoint bash quay.io/ascend/vllm-ascend:v0.30.0
```

## 安装训练与评测环境

在容器内执行。各仓库固定到本次适配的提交。补丁让每个半轮同时导出可续训的分布式状态和可评测的 Hugging Face 权重。在自己的工作目录中应用一次即可。

```bash
cd /work
git clone https://github.com/Ascend/MindSpeed.git ms
git -C ms checkout e0cb2dbd6d413dba528fe1aeeeba75348d20600d
git clone https://github.com/Ascend/MindSpeed-LLM.git llm
git -C llm checkout 20dcdb311e9c3041f9ac3e32cf2d1d913671a432
git -C llm apply --check /lesson/ep2/ascend/scripts/half_epoch.patch
git -C llm apply /lesson/ep2/ascend/scripts/half_epoch.patch
git -C llm apply --check /lesson/ep2/ascend/scripts/pocket-template.patch
git -C llm apply /lesson/ep2/ascend/scripts/pocket-template.patch
git clone https://github.com/AISBench/benchmark.git ais
git -C ais checkout 6af960100be4ba9e41c26f9676284bd3d77c7557

python -m venv --system-site-packages /work/train-env
/work/train-env/bin/pip install transformers==4.57.1 datasets==3.6.0 accelerate==1.16.0 peft==0.17.1 huggingface-hub==0.36.2
/work/train-env/bin/pip install --no-deps megatron-core==0.12.1
python -m venv /work/swan
/work/swan/bin/pip install swanlab==0.10.6
python -m venv --system-site-packages /work/ais-env
/work/ais-env/bin/pip install 'setuptools<70' wheel
/work/ais-env/bin/pip install --no-build-isolation /work/ais
```

训练在 `train-env` 中执行。评测时退出训练环境，保留镜像自带的 vLLM 和 transformers 组合。AISBench 客户端单独使用 `ais-env`。HumanEval 评分另在支持 Bubblewrap 的 Linux CPU 环境中执行，详见[实验指导](../README.md#5-模型评估)。

# 昇腾环境与依赖

实跑环境使用昇腾 910B（64 GiB HBM × 4）、Ascend HDK 26.2.rc1、CANN 9.2.1、Python 3.12.16、`torch 2.10.0`、`torch-npu 2.10.0.post7` 与 `vLLM Ascend 0.30.0`。宿主机需要与镜像兼容的昇腾驱动、Docker 和设备访问权限。已有课程容器时请核对驱动版本、可见卡数和数据盘挂载点。

与早期 MindSpeed-RL（CANN 8.2 + Megatron）方案不同，本实验在统一镜像内使用 `ms-swift`（`torch_npu` 后端）直接读取实验二产出的 Hugging Face `safetensors` 检查点完成 4 卡 GRPO 后训练，无需 HF ↔ MCore 权重转换；评测沿用实验二的 `vLLM Ascend + AISBench` 推理与 `EvalScope 1.14.1` 评分口径。

## 1. 拉取镜像与创建 4 卡容器

在宿主机上执行。将课程代码挂载到 `/lesson`（只读），将持久化数据盘目录挂载到 `/work`，并将实验二 SFT 检查点以只读方式挂载到 `/work/init-model`。先执行 `npu-smi info` 查看空闲物理卡号，避免占用其他小组设备。

```bash
# 拉取基础镜像（国内教育网可优先使用南大镜像源再 tag 回原名）
docker pull quay.nju.edu.cn/ascend/vllm-ascend:v0.30.0
docker tag quay.nju.edu.cn/ascend/vllm-ascend:v0.30.0 quay.io/ascend/vllm-ascend:v0.30.0
# 或直接拉取官方源：docker pull quay.io/ascend/vllm-ascend:v0.30.0

git clone https://github.com/MILVLG/engineering-practices-of-llms.git
export COURSE="$PWD/engineering-practices-of-llms"
export WORK="/data/ep3-work"                       # 建议替换为有足够空间的数据盘目录
export INIT_MODEL="/data/admin1/ep2/formal/run/checkpoint-28863"  # 实验二 SFT 权重路径
mkdir -p "$WORK"/{datasets,cache,eval}

npu-smi info
read -rp '输入分配的四个物理 NPU 编号（空格分隔，如 0 1 2 3）: ' -a cards
[[ ${#cards[@]} == 4 ]] || exit 1
devices=()
for id in "${cards[@]}"; do devices+=(--device "/dev/davinci$id"); done

NPU_SMI_BIN="$(command -v npu-smi || echo /usr/local/sbin/npu-smi)"
docker run -itd --name "ep3-$USER" --shm-size 16g --net=host \
  "${devices[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$NPU_SMI_BIN:/usr/local/bin/npu-smi:ro" \
  -v "$WORK:/work" \
  -v "$INIT_MODEL:/work/init-model:ro" \
  -v "$COURSE:/lesson:ro" \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.30.0

docker exec -it "ep3-$USER" bash
```

建议在宿主机先进入 `tmux new -s ep3-ascend`（或 `screen -S ep3_train`），再执行 `docker exec -it "ep3-$USER" bash`，便于实时监控与断线恢复。

## 2. 安装训练与评测隔离环境

在容器内执行。为了保留镜像自带的 `vLLM Ascend` 与 `transformers` 组合，训练（`grpo-env`）与 AISBench 客户端（`ais-env`）分别安装在独立的 `--system-site-packages` 虚拟环境中（继承镜像的 `torch 2.10.0` 与 `torch_npu 2.10.0.post7`）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
export PIP_INDEX_URL=https://mirrors.bfsu.edu.cn/pypi/web/simple/

# 1) GRPO 训练虚拟环境（ms-swift + 可验证奖励依赖，锁定 numpy/pyarrow 保留镜像 torch_npu）
python3 -m venv --system-site-packages /work/grpo-env
cat > /work/grpo-constraints.txt << 'EOF'
numpy==1.26.4
pyarrow==21.0.0
transformers==4.57.6
trl==0.29.1
huggingface-hub==0.36.2
EOF
/work/grpo-env/bin/pip install --upgrade-strategy only-if-needed -c /work/grpo-constraints.txt \
  ms-swift==4.6.1 trl==0.29.1 transformers==4.57.6 datasets==4.8.4 accelerate==1.16.0 \
  peft==0.17.1 huggingface-hub==0.36.2 math-verify==0.9.0 msgspec==0.22.0 \
  pyarrow==21.0.0 nltk langdetect tensorboard swanlab

# 仅在 grpo-env 内屏蔽容器全局 vLLM（vllm 0.30.0 要求 transformers v5，不影响退出后的 vllm serve）
cat > /work/grpo-env/lib/python3.12/site-packages/sitecustomize.py << 'PY'
import importlib.util as _iu
import sys

sys.path = [p for p in sys.path if not p.startswith("/vllm-workspace")]
sys.meta_path = [f for f in sys.meta_path if "vllm" not in repr(f).lower()]
_orig_find_spec = _iu.find_spec


def _filtered_find_spec(name, package=None):
    if name == "vllm" or name.startswith("vllm."):
        return None
    return _orig_find_spec(name, package)


_iu.find_spec = _filtered_find_spec
PY

# 验证 NPU 与核心依赖导入
/work/grpo-env/bin/python -c 'import torch, torch_npu, swift, trl, math_verify; print("torch:", torch.__version__, "torch_npu:", torch_npu.__version__, "swift:", swift.__version__, "npus:", torch.npu.device_count())'

# 2) 离线 NLTK 数据（IFEval 奖励与评测通用）
export NLTK_DATA=/work/cache/nltk-data
/work/grpo-env/bin/python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab

# 3) AISBench 评测客户端环境（沿用实验二固定提交）
if [[ ! -d /work/eval/ais ]]; then
  git clone https://github.com/AISBench/benchmark.git /work/eval/ais
  git -C /work/eval/ais checkout 6af960100be4ba9e41c26f9676284bd3d77c7557
fi
python3 -m venv --system-site-packages /work/ais-env
/work/ais-env/bin/pip install 'setuptools<70' wheel 'pyarrow==19.0.1'
/work/ais-env/bin/pip install --no-build-isolation -c /work/grpo-constraints.txt /work/eval/ais
```

## 3. 评测评分环境

训练在 `grpo-env` 中执行；评测推理时退出 `grpo-env`，保留镜像自带的 `vLLM Ascend` 与 `transformers` 组合，并通过 `/work/ais-env/bin/ais_bench` 生成预测文件。随后的离线评分（`score_ep3.py`）仅需支持 `bubblewrap` 与 `libseccomp2` 的 Linux CPU 环境，详见[实验指导](../README.md#5-模型评估)：

```bash
python3 -m venv /work/score-env
/work/score-env/bin/pip install evalscope==1.14.1 nltk langdetect
```

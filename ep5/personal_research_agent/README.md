# Personal Research Agent 使用手册

**研记**在自己的电脑上运行。你可以用自然语言记录实验、查笔记、调研论文，让助手根据当天笔记推荐论文、生成简报。

按第 1 节启动工作台后，按[实验五作业要求](../实验5：LLM%20Agent开发.md)提交**笔记保存成功和当日简报各 1 张截图**即可完成基础任务。操作见[记录笔记](#notes)和[生成简报](#daily)。无需编写代码或配置外部账号。其他功能按需体验。

| 使用场景 | 跳转到 |
| --- | --- |
| 本机运行 | [1. 安装与启动](#install) · [2. 笔记与问答](#notes) |
| 论文与简报 | [3. 自主检索](#search) · [4. 每日推荐和简报](#daily) · [5. 离线演示](#demo) · [6. 定时任务](#schedule) |
| 可选外部服务 | [7. 微信 ClawBot](#wechat) · [8. 飞书](#feishu) · [9. 端云协同与环境变量](#cloud) |
| 查阅 | [10. 终端命令](#cli) · [11. 数据文件](#files) · [12. 常见问题](#help) |

<a name="install"></a>

## 1. 安装环境、下载模型、启动工作台

请使用 **64 位 Python 3.12** 和下表所列的系统架构。本项目使用独立的 `.venv`，只需安装本目录的 [requirements.txt](./requirements.txt)。

**默认使用 Qwen3-4B-Instruct-2507 的 4-bit 量化模型。** 建议使用 16 GB 内存的电脑。直接执行 `setup` 即可安装，程序不会按内存大小自动更换模型。

| 本机环境 | 默认推理方式 | 4B 权重 |
| --- | --- | --- |
| Apple Silicon Mac（原生 arm64 Python） | MLX-LM | [MLX 4-bit，约 2.26 GB](https://modelscope.cn/models/mlx-community/Qwen3-4B-Instruct-2507-4bit) |
| Windows x64 或 Linux（glibc，x86-64 或 ARM64） | llama.cpp，CPU | [GGUF Q4_K_M，约 2.50 GB](https://modelscope.cn/models/unsloth/Qwen3-4B-Instruct-2507-GGUF) |

`setup` 只下载所选模型的文件，优先使用 ModelScope，备用来源为 Hugging Face，并用 SHA-256 校验。无需下载全精度权重、安装 PyTorch 或准备独立显卡。表中列出的是权重文件大小，运行时还需为输入文本、推理缓存和系统应用留出内存。

**内存实测**　在一台配备 16 GB 统一内存的 M4 Mac mini 上，用默认 4B 模型和 MLX 完成了笔记、论文推荐、简报等测试。macOS 记录的测试进程内存占用峰值约为 3.33 GB。这个数值不包含浏览器和其他应用。输入更长、候选论文更多或使用不同推理后端时，占用会变化。

请先下载并解压[课程仓库](https://github.com/MILVLG/engineering-practices-of-llms)，或打开已有的仓库。首次安装依赖和下载权重需要联网。打开终端，进入包含 `ep5` 的课程仓库根目录。已经进入 `ep5/personal_research_agent` 的同学请跳过第一行 `cd`。

### 准备 Python（任选一种）

- **已有 Python 或从 [Python 官网](https://www.python.org/downloads/)安装**　Windows 运行 `py -3.12 --version`，macOS / Linux 运行 `python3.12 --version`。确认显示 `Python 3.12.x` 后，直接执行下方对应系统的安装命令。
- **使用 Conda**　在可使用 `conda` 的终端里从 `conda-forge` 创建环境。已有 `pra312` 时跳过第一行。

```sh
conda create -n pra312 --override-channels -c conda-forge python=3.12 -y
conda activate pra312
python --version
```

看到 `Python 3.12.x` 后，**仅使用 Conda 的同学**将下方创建虚拟环境那一行换成 `python -m venv .venv`，其余命令在同一终端执行。启动脚本固定使用项目内的 `.venv`，请保留创建它的 Python 环境。

**首次运行时**，根据操作系统选择下面的一组命令，逐行执行。前四行依次进入项目目录、创建虚拟环境、安装依赖并检查安装结果。最后两行分别用 `setup` 下载并校验模型，用 `web` 启动工作台。遇到错误时请查看[常见问题](#help)。

### Windows PowerShell

无需激活虚拟环境或修改脚本执行策略。

```powershell
cd ep5\personal_research_agent
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\research.cmd setup
.\research.cmd web
```

如果找不到 `py`，可先执行 `python --version`。确认是 3.12 后，用 `python -m venv .venv` 创建环境。Windows 上的 `.\research.cmd` 等价于 `.\.venv\Scripts\python.exe -m pra`。

### macOS 或 Linux

```bash
cd ep5/personal_research_agent
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
./research setup
./research web
```

若提示 `Permission denied`，运行一次 `chmod +x research` 后重试。也可以用 `.venv/bin/python -m pra` 代替 `./research`。

`pip check` 应显示 `No broken requirements found.`。等 `setup` 显示「文件校验通过」后再启动 `web`，按[打开工作台](#start)继续。

<a name="models"></a>

### 可选的模型参数

- **4B 默认版**　Windows 用 `.\research.cmd setup --size 4b`，macOS / Linux 用 `./research setup --size 4b`，与直接执行 `setup` 等效。
- **1.7B 轻量版**　Windows 用 `.\research.cmd setup --size 1.7b`，macOS / Linux 用 `./research setup --size 1.7b`。可下载 [MLX 4-bit](https://modelscope.cn/models/mlx-community/Qwen3-1.7B-4bit) 或 [GGUF Q4_K_M](https://modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF)，约 1 GB。

1.7B 开启了思考模式，处理请求可能更慢。它的指令遵循和语义理解能力较弱，可能分错笔记主题、遗漏实验数值或待办、漏推荐相关论文，偶尔也会返回格式错误。请对照原文核对简报。

如需切换，按 Ctrl+C 停服，执行所选的 `setup` 命令，再运行 `web`。下次启动会沿用最近成功安装的规格。重新执行不带 `--size` 的 `setup` 会选回默认 4B。

**已有兼容的量化权重。** 可以跳过 `setup`，在每次启动时用全局参数 `--model` 指定实际路径。Apple Silicon Mac 传入包含配置、分词器和权重的 MLX 4-bit 目录，例如 `./research --model "$HOME/models/qwen3-1.7b" web`。Windows 或 Linux 传入具体的 GGUF 文件，例如 `.\research.cmd --model "D:\models\Qwen3-1.7B-Q4_K_M.gguf" web` 或 `./research --model "$HOME/models/Qwen3-1.7B-Q4_K_M.gguf" web`。

<a name="start"></a>

### 打开、停止、再次启动

1. 终端打印 `研记 · http://127.0.0.1:8765` 后，打开[本机工作台](http://127.0.0.1:8765/)，在页面底部确认工作区为 `workspace`。**请保持终端运行**，首次使用模型时才会加载权重。
2. 使用结束后，在终端按 **Ctrl+C** 停止服务。单独关闭浏览器不会停止服务。
3. **再次启动时**，进入 `ep5/personal_research_agent` 目录，运行下表中的一条启动命令即可。无需重新安装依赖或下载模型。更改端口时，浏览器也要改用相同端口。

| 启动方式 | Windows PowerShell | macOS / Linux |
| --- | --- | --- |
| 正常使用 | `.\research.cmd web` | `./research web` |
| 全程离线 | `.\research.cmd --mode offline web` | `./research --mode offline web` |
| 改用 [8767 端口](http://127.0.0.1:8767/) | `.\research.cmd web --port 8767` | `./research web --port 8767` |


<a name="notes"></a>

## 2. 在工作台记录和查询笔记

### 保存第一条笔记

1. 左上角确认工作日期是今天。已选中当天时，「今天」按钮会变灰。选择消息框上方的「离线」，此时可以直接使用本地模型。
2. 把下面这一整段复制到空消息框。按 **Enter** 发送，**Shift+Enter** 换行。也可以点「记笔记」自动填入开头，再自己写内容。

> 帮我记一下，今天做三维视觉定位时，场景里有两把红椅子。颜色分不出目标，得看它在桌子的哪一边。换个视角后，左右关系可能会反过来。明天要做一次视角翻转测试。

3. 等待「助手回复」出现「已记录在……」和一串编号。在「研究笔记」里找到相同的编号和原文。展开「查看执行过程」可看到识别意图、选择主题、写入文件等步骤。

基础任务的第一张截图要保留回复、编号和对应原文。不要重复发送同一段笔记。随后直接[生成简报](#generate)即可，无需先查询笔记或联网获取论文。

<a name="query"></a>

### 查询笔记和普通问答

- 发送「查一下我的笔记，为什么只看颜色找不到目标？」核对回答是否提到椅子和桌子的相对位置。回复下方会列出来源主题、日期和笔记编号。
- 在「研究笔记」旁的「全部主题」筛选条目。切换日期可查看历史笔记、当天的推荐和简报。页面右上角的刷新按钮会重新读取工作区。
- 再问「推荐什么乐器给初学者？」观察普通问答和笔记查询的执行过程有何不同。普通问答不会写入笔记。
- 点击回复右上角的「×」清除本标签页该日缓存的问答，已保存的笔记与调研记录仍会保留。想查文件可跳到[数据保存位置](#files)。

<a name="search"></a>

## 3. 按主题调研论文和网页

**无需先记笔记。** 使用普通 `web` 启动的工作台，点击「自主检索」。如果页面只有「离线」，请先按 Ctrl+C 停止服务，再按第 1 节的「正常使用」命令重启。

1. 发送「我想调研一下 Spatial Intelligence 相关的论文」。
2. 观察输入框上方的进度和检索词。完成后查看「助手回复」中的来源和「主题荐读」的推荐理由。点击带箭头的标题打开原文。在「查看执行过程」中可看到使用的工具、返回数量和是否进行了第二轮搜索。
3. 如需自己控制关键词，在联网调研回复下方的「调研主题」中输入 `Spatial Intelligence`，点击「在 arXiv 搜索」。默认模式下会直接用该短语搜索，展示最多 6 条摘要片段。
4. 发送「请联网查一下计算机视觉的资料」，体验网页检索。默认使用维基百科。

自主检索时，本地模型最多检索两轮、精选三个来源。工具读取论文摘要和网页片段，结论请核对原文。成功的调研记录会按日期和主题保存，右侧显示最近的成功结果。未命中时会尝试本地记录，旧结果可能仍在，请核对主题和当前回复。

**想找刚搜到的论文，请看「主题荐读」。** 主题调研不会自动写入笔记、更新每日候选池或改变已读状态。要保存自己的阅读心得，发送「帮我记一下，……」。

<a name="daily"></a>

## 4. 根据笔记推荐论文并生成每日简报

### 获取每日论文

1. 确认当前日期有研究笔记，选择「自主检索」。在「每日论文推荐」中点「联网获取 arXiv」。默认从 `cs.CV`、`cs.AI`、`cs.CL` 获取最近提交的最多 12 篇论文，组成当天的候选池。工作日期是这份列表的保存日期，选择过去的日期不会回溯历史投稿。
2. 看到候选篇数后点「根据笔记推荐」，也可以发送「根据我今天的笔记，推荐几篇论文。」助手会过滤已读和历史推荐，选出 0 至 2 篇。当天如果没有匹配结果，可直接生成简报，或使用[离线演示](#demo)体验推荐。
3. 查看推荐理由和阅读问题，点击「笔记」及其编号定位到推荐依据。读过后点「标为已读」。这篇论文会保留在当天记录中，后续推荐会排除它。

**候选数和推荐数是两回事。** 当天有候选时，「联网获取 arXiv」会隐藏。若显示 0 篇候选，切到「自主检索」后仍可再次获取。有候选但未选出论文时，可以补充相关笔记后再推荐。第一次选出论文后，当日清单固定，「根据笔记推荐」会隐藏。离线时可准备[本地候选文件](#files)。

<a name="generate"></a>

### 生成和下载简报

助手读取所选日期的笔记，复用当天已有的推荐，或从当天的论文池中过滤已读和历史推荐后选文。本地模型逐条总结笔记，程序只保留能在原文中逐字找到的待办。如果某条笔记没有提取到有效待办，程序会再查找「明天要……」「待办：……」等明确的计划原句。建议把计划单独写成一句，便于核对。最后，程序把总结、论文和待办合并为 Markdown 简报。

1. 确认当前日期下有刚保存的笔记，点击右上角「生成简报」或「更新简报」。**简报会自动打开**。核对日期、「今日学习」和「下一步」，例如红椅子示例中的视角翻转测试。基础任务第二张截图保留这三项即可。
2. 当天只有笔记也能生成简报。已标为读过的当日推荐会列入「已读论文」，其余推荐列入「值得读的论文」。只打开论文链接不会记录已读。点击「下载 Markdown」保存副本。
3. 生成后又补记笔记或标记已读时，在「每日简报」中点「更新并阅读」。若按钮仍显示「阅读简报」，点击时也会检查最新记录，内容过期会重新生成。当日已有笔记但尚无推荐时，补充有效候选后也会重新筛选。手动更新不会触发微信推送。

<a name="demo"></a>

## 5. 用内置数据离线体验两天

下载权重后，在项目目录按 Ctrl+C 停止正在运行的服务，然后选择一组命令。第一条会调用真实本地模型处理[模拟输入](./sample/inputs.json)，不访问外部服务。等到出现「演示完成」，再运行终端给出的第二条命令。重复运行时，请把 `--workspace demo` 中的 `demo` 替换为本次生成的目录名。

**Windows PowerShell**

```powershell
.\research.cmd demo
.\research.cmd --mode offline --workspace demo web --port 8766
```

**macOS / Linux**

```bash
./research demo
./research --mode offline --workspace demo web --port 8766
```

打开 [2026 年 5 月 18 日的演示](http://127.0.0.1:8766/?date=2026-05-18)，输入「查一下我的笔记，为什么只看颜色找不到目标？」核对回复中的笔记编号 U01，检查两篇荐读是否分别关注同色物体消歧和视角变化。点击日期右箭头查看 5 月 19 日，观察推荐如何转向大语言模型的工具调用记录。可参考[演示结果对照](./docs/离线演示.md)。

![离线演示中查询笔记 U01、查看每日论文推荐和简报](../pictures/workbench.png)

`demo` 会复制 `sample/`，重复运行会创建 `demo-2/`、`demo-3/` 等新目录。参考论文为课程虚构数据，不含可推送的 arXiv 链接。完成后按 Ctrl+C，按第 1 节重新启动普通 `web`，回到 [8765 端口的个人工作台](http://127.0.0.1:8765/)。

<a name="schedule"></a>

## 6. 每天定时生成简报

普通 `web` 已包含定时任务，默认每天按本机时间 **21:00** 生成当天简报。保持电脑唤醒、服务运行即可。关机或退出后不会执行，重启电脑后需重新启动服务。

如需改变时间，先按 Ctrl+C 停止当前服务，然后选择下列任意一种方式。示例中的 `20:30` 可以替换为其他 24 小时制时间。

| 希望的行为 | Windows PowerShell | macOS / Linux |
| --- | --- | --- |
| 正常联网，适用于已绑定的微信推送 | `.\research.cmd web --time 20:30` | `./research web --time 20:30` |
| 保留网页，未绑定微信时也自动获取候选 | `.\research.cmd web --time 20:30 --auto-fetch` | `./research web --time 20:30 --auto-fetch` |
| 只运行定时任务，不开网页 | `.\research.cmd schedule --time 20:30` | `./research schedule --time 20:30` |
| 仅用本地数据，保留网页 | `.\research.cmd --mode offline web --time 20:30` | `./research --mode offline web --time 20:30` |

要验证定时任务，将 `20:30` 改为今天几分钟后的本机时间，并在到点前启动。**验证微信用第一行，只验证离线简报用最后一行。** 定时任务处理本机当天的记录，与网页选中的日期无关。完成后查看终端输出，刷新工作台，或直接打开 `workspace/reports/` 中当天的 Markdown 文件。

同一工作区只运行一个 `web` 或 `schedule`。`--auto-fetch` 只影响定时任务，不能和 `--mode offline` 一起使用。未开启自动获取且未绑定微信时，定时任务只使用本地已有候选。启用微信后，联网服务在缺少候选时会尝试获取论文并推送。

<a name="wechat"></a>

## 7. 在个人微信接收每日论文（可选）

只在本人的电脑和私人工作区操作，避免投屏展示二维码。演示论文没有真实 arXiv 链接，请回到个人工作台，选择「自主检索」，先按[第 4 节](#daily)获取真实论文。**绑定后，启动联网服务就会启用定时推送**。只想看看内容时，无需绑定，执行下表的「仅预览」即可。

按 Ctrl+C 停服。下表每行代表一种操作，**请按表后的步骤选择命令**。

| 操作 | Windows PowerShell | macOS / Linux |
| --- | --- | --- |
| 首次绑定 | `.\research.cmd bind-wechat` | `./research bind-wechat` |
| 仅预览，不发送 | `.\research.cmd push-wechat --dry-run` | `./research push-wechat --dry-run` |
| 启动服务，按指定时间推送 | `.\research.cmd web --time 20:30` | `./research web --time 20:30` |
| 重新扫码 | `.\research.cmd bind-wechat --replace` | `./research bind-wechat --replace` |
| 解除本机绑定 | `.\research.cmd unbind-wechat` | `./research unbind-wechat` |

1. 在项目目录执行「首次绑定」，用本人微信扫描终端二维码并在手机确认。如需 PIN，只在本机终端输入。核对是本人扫码后输入 `y`。凭据存于 `workspace/.clawbot.json`。
2. 给绑定的 ClawBot 私聊发送 `/help` 以开启回复窗口。独立绑定只用于论文投递，不会即时回答这条指令。
3. 执行「仅预览」，核对可推送的标题。要验证定时推送，将表中的 `20:30` 换成今天几分钟后的本机时间，执行「启动服务」。保持电脑唤醒、终端运行。`--mode offline web` 会关闭微信推送。
4. 选择今天和「自主检索」，展开「微信与飞书」。到点后刷新工作区，核对推送时间和「已受理」状态，再到微信私聊确认实际送达。

**当天要验证定时推送，请勿先点「立即推送当日论文」。** 手动和定时推送共用记录，同一工作区每天只受理一份。只想手动发送时，核对标题后点该按钮并确认。结果未知时先核对微信，避免重复提交。

每次仅发送日期、至多两篇论文的标题及 arXiv 链接。优先使用当日笔记推荐，其次是主题荐读和分类候选。没有符合条件的新论文时不会发送。

按[微信 ClawBot 维护者说明](https://github.com/Tencent/openclaw-weixin/issues/204)，机器人只能在你最近一次发消息后 24 小时内回复。窗口关闭时，当天的定时论文会等待新私聊，当天恢复后才尝试补发。手动推送需要自行重试。停用、复用已有 DailyBot 绑定及异常处理详见[微信指南](./docs/微信与飞书.md)。

需要暂停外发时，可停服并改用全程离线启动。要解除绑定，停服后执行表中最后一行，再重启服务。使用过旧版服务号的同学还需清除 `PRA_WECHAT_SENDKEY`。

<a name="feishu"></a>

## 8. 读取飞书资料和同步笔记（可选）

飞书和微信可以单独使用。先配置一种访问身份，确认能读到一份测试资源，再决定是否同步。下面以自建应用访问新版云文档为例。只使用个人令牌、知识库或多维表格时，可按[微信与飞书指南](./docs/微信与飞书.md)第 2、3 节选择对应配置，无需额外创建云文档。

### 8.1 准备文档和授权

1. 在飞书新建一份用于实验的新版云文档《实验五测试笔记》。写入「下周验证相机视角改变后定位是否稳定」，然后复制包含 `/docx/` 的文档链接。
2. 长期使用可在[飞书开发者后台](https://open.feishu.cn/app)创建自建应用，开启机器人能力。申请 `docx:document` 读写权限，仅读取可用 `docx:document:readonly`。按所在组织要求审批并发布应用，取得 App ID 和 App Secret。
3. 请文档所有者在「… → 更多 → 添加文档应用」中选择该应用，授予阅读或编辑权限。接口权限和[目标文档权限](https://open.feishu.cn/document/uAjLw4CM/ugTN1YjL4UTN24CO1UjN/trouble-shooting/how-to-add-permissions-to-app)都需满足。
4. 停止服务。在项目目录按所用终端**逐行执行**以下命令，提示出现时再输入真实值。启动前用只读命令核对测试句。首次建议保持 `PRA_FEISHU_AUTO_SYNC=off`。

**Windows PowerShell**

```powershell
Remove-Item Env:PRA_FEISHU_USER_ACCESS_TOKEN -ErrorAction SilentlyContinue
$env:PRA_FEISHU_APP_ID = Read-Host 'App ID'
$env:PRA_FEISHU_APP_SECRET = [System.Net.NetworkCredential]::new('', (Read-Host 'App Secret' -AsSecureString)).Password
$env:PRA_FEISHU_DOCX_URL = Read-Host '飞书云文档链接'
$env:PRA_FEISHU_AUTO_SYNC = 'off'
.\research.cmd read-feishu --target docx
.\research.cmd web
```

**macOS / Linux（Bash 或 zsh）**

```bash
unset PRA_FEISHU_USER_ACCESS_TOKEN
printf 'App ID > '
IFS= read -r PRA_FEISHU_APP_ID
printf 'App Secret > '
IFS= read -r -s PRA_FEISHU_APP_SECRET
printf '\n飞书云文档链接 > '
IFS= read -r PRA_FEISHU_DOCX_URL
export PRA_FEISHU_APP_ID PRA_FEISHU_APP_SECRET PRA_FEISHU_DOCX_URL
export PRA_FEISHU_AUTO_SYNC=off
./research read-feishu --target docx
./research web
```

临时试用也可以在[飞书 API 调试台](https://open.feishu.cn/document/tools-and-sdks/api-explorer-guide)获取已授权的个人 `user_access_token`，只设置 `PRA_FEISHU_USER_ACCESS_TOKEN`，不同时设置 App ID 和 App Secret。令牌过期后需重新获取。两种身份均可在获得权限后访问个人资料，详细配置见[授权指南](./docs/微信与飞书.md)。

### 8.2 读取、提问、手动同步

1. 刷新个人工作台，选择「自主检索」，展开「微信与飞书 → 飞书资料与笔记」。选择已配置的云文档，留空问题，点击「读取内容」，核对测试句。
2. 在问题栏输入「下周要验证什么？」并点击「读取并提问」。查看本地回答和引用片段。想临时查看其他资料，可选「粘贴链接 · 只读」，粘贴已获授权的飞书链接。临时链接不能用于写入。
3. 在主消息框也可以输入「读取飞书云文档」或「请总结飞书知识库」。需要先配置对应的固定目标。飞书问答使用本机模型，读取内容不会自动保存为研究笔记。
4. 若想试同步，选择一个没有个人笔记的日期，在主消息框发送「帮我记一下，今天用两条模拟数据检查了论文去重。」

**同步会真实写入飞书。** 同步范围包括当天各主题的笔记编号、日期、主题和完整正文，也可能包括之前离线保存的笔记。含保密指示和疑似密钥的笔记会跳过，仍需自行检查内容和协作者可见范围。

在仅有测试笔记的日期选择固定目标，点「同步当日笔记」并确认。在飞书核对新增文字和笔记编号。再回到工作台，保持同一目标，**清空问题后点「读取内容」**，核对同一编号和正文。

### 8.3 选择其他目标和自动同步

| 目标 | 配置项 | 读取与写入范围 |
| --- | --- | --- |
| 新版云文档 | `PRA_FEISHU_DOCX_URL` | 读取正文。在页面根层按 ID 追加或更新研记文本块，检测到正文冲突时停止覆盖 |
| 知识库 Wiki | `PRA_FEISHU_WIKI_URL` | 使用 `/wiki/` 链接，列出直接子页面，读写当前节点关联的云文档或数据表。需要 Wiki 和对应资源权限 |
| 个人或团队多维表格 | `PRA_FEISHU_BASE_URL` | 使用 `/base/…?table=…` 链接，可带 `view=`。未指定表时只列目录。写入按整张表匹配 ID，需要「笔记ID」「日期」「主题」「正文」四个文本字段 |

**连接 Wiki 或多维表格**　先按[授权指南](./docs/微信与飞书.md)为应用或个人身份开通对应权限。若要同步到表格，先按上表创建四个文本字段。按 Ctrl+C 停服，保留当前终端中的身份配置。只执行需要的目标对应行，按提示输入自己的链接，再启动服务。

**Windows PowerShell**

```powershell
$env:PRA_FEISHU_WIKI_URL = Read-Host 'Wiki 链接'
$env:PRA_FEISHU_BASE_URL = Read-Host '多维表格链接'
.\research.cmd web
```

**macOS / Linux**

```bash
printf 'Wiki 链接 > '
IFS= read -r PRA_FEISHU_WIKI_URL
export PRA_FEISHU_WIKI_URL
printf '多维表格链接 > '
IFS= read -r PRA_FEISHU_BASE_URL
export PRA_FEISHU_BASE_URL
./research web
```

刷新工作台，在「飞书资源」下拉框中切换到 Wiki 或多维表格。先点「读取内容」，核对页面标题或记录，再按第 8.2 节同步并读回。

**读回范围**　工作台最多显示前 3 万个字符。多维表格只预览所选视图的前 50 行，同步会在整张表中查找笔记编号。建议用短文档、关联短文档的 Wiki 页面或无筛选的空表测试。若飞书已有记录但预览中找不到，先检查长度、视图和筛选条件。

**自动同步**　新配置默认手动同步。可将 `PRA_FEISHU_AUTO_SYNC` 设置为 `docx`、`wiki` 或 `base`，在同一终端重启后只向一个目标自动同步新笔记。例如停服后，在 PowerShell 中运行 `$env:PRA_FEISHU_AUTO_SYNC = 'docx'`，在 Bash 或 zsh 中运行 `export PRA_FEISHU_AUTO_SYNC=docx`。重启后检查工作台提示，再记一条测试笔记，到目标文档中核对结果。设为 `off` 并重启可以关闭。本地 Markdown 会保留，飞书的修改不会自动回写本机。详见[各资源授权、关闭与排错](./docs/微信与飞书.md)。

<a name="cloud"></a>

## 9. 端云协同与环境变量（可选）

### 9.1 三种模式的区别

| 模式 | 数据流向 |
| --- | --- |
| 自主检索 | 本机模型做决策，检索词发给 arXiv 或网页服务。网页检索默认使用维基百科 |
| 离线 | 当前请求使用本机笔记、调研缓存和候选池，关闭该页的联网读写 |
| 端云协同 | 本机检索，云端辅助初筛公开候选，本机核对并整理。发给模型服务的内容包括检索词、候选序号、公开标题和摘要片段。外部建议无效时本机继续处理 |

网页「离线」只作用于当前标签页。要让整个进程及定时任务离线，请使用 `--mode offline web`。不要在公开检索词里写入敏感资料。飞书问答只使用本地模型。

### 9.2 配置云端模型

为兼容 Chat Completions 的模型服务准备接口地址、模型 ID 和 API Key。外部地址需使用 HTTPS，服务商可能按使用量计费。**仅使用本地推理、联网搜索、微信或飞书时可以跳过此步骤。**

按 Ctrl+C 停服，替换下方的示例地址和模型 ID。地址填写到服务商给出的 API 根路径，程序会补上 `/chat/completions`。逐行执行，等终端出现提示时再输入密钥。

**Windows PowerShell**

```powershell
$env:PRA_CLOUD_BASE_URL = 'https://api.example.com/v1'
$env:PRA_CLOUD_MODEL = 'your-model-id'
$env:PRA_CLOUD_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'API Key' -AsSecureString)).Password
.\research.cmd --mode hybrid web
```

**macOS / Linux**

```bash
export PRA_CLOUD_BASE_URL='https://api.example.com/v1'
export PRA_CLOUD_MODEL='your-model-id'
printf 'API Key > '
IFS= read -r -s PRA_CLOUD_API_KEY
printf '\n'
export PRA_CLOUD_API_KEY
./research --mode hybrid web
```

刷新工作台，选择「端云协同」，发送「我想调研一下 Spatial Intelligence 相关的论文」。展开「查看执行过程」，在**同一次请求**中核对两条记录。

| 执行记录 | 出现条件 |
| --- | --- |
| 已取得云端建议，交给本机复核 | 本次联网检索取得公开资料，且云端返回的建议通过校验 |
| 本机核对来源并保存 | 本机复核后至少选出并保存一条来源。纯本机筛选也可出现这条记录 |

只有本地缓存时不会调用云端，请检查网络或换一个公开主题。若显示「已回退至本地模型」，检查地址、模型 ID、密钥及服务是否可用。若只出现第一条记录，说明本机尚未选出并保存有效来源。切回「自主检索」即可停止当前标签页的云端辅助。

<a name="brave"></a>

### 9.3 可选的网页搜索服务

默认的维基百科检索无需密钥。如果已经有 Brave Search API Key，可先停服，再在项目目录按所用系统配置。输入密钥后重新启动网页，选择「自主检索」，确认模式说明中显示 Brave Search。只会更换网页检索服务，论文仍通过 arXiv 检索。

**Windows PowerShell**

```powershell
$env:PRA_BRAVE_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Brave Search API Key' -AsSecureString)).Password
.\research.cmd web
```

**macOS / Linux**

```bash
printf 'Brave Search API Key > '
IFS= read -r -s PRA_BRAVE_API_KEY
printf '\n'
export PRA_BRAVE_API_KEY
./research web
```

### 9.4 环境变量速查

**默认启动不需要设置环境变量。** 程序读取启动终端的环境变量，不自动加载 `.env`。不要把真实密钥写入代码、命令历史、聊天框或截图。

| 环境变量 | 用途 |
| --- | --- |
| `PRA_DEVICE` | 建议留空。Apple Silicon Mac 默认使用 `mlx`，Windows 和 Linux 默认使用 `cpu`。只有自行安装支持 CUDA 的 llama.cpp 绑定后才可指定 `cuda` |
| `PRA_BRAVE_API_KEY` | 可选。改用 Brave Search 检索网页，未设置时使用维基百科 |
| `PRA_CLOUD_BASE_URL`、`PRA_CLOUD_API_KEY`、`PRA_CLOUD_MODEL` | 端云协同需要三项，使用兼容 Chat Completions 的服务。远端需 HTTPS，服务商可能计费 |
| `PRA_FEISHU_APP_ID` + `PRA_FEISHU_APP_SECRET` 或 `PRA_FEISHU_USER_ACCESS_TOKEN` | 选择飞书应用身份或个人身份，按第 8 节配置 |
| `PRA_FEISHU_DOCX_URL`、`PRA_FEISHU_WIKI_URL`、`PRA_FEISHU_BASE_URL`、`PRA_FEISHU_AUTO_SYNC` | 固定读写目标和自动同步开关 |
| `PRA_FEISHU_APP_TOKEN` + `PRA_FEISHU_TABLE_ID` | 兼容旧版多维表格配置，与 `PRA_FEISHU_BASE_URL` 互斥。保留旧版应用身份四项配置时会自动同步，仅读取请显式设置 `off` |
| `PRA_WECHAT_SENDKEY` | 旧版服务号兼容项。ClawBot 无需此项，未绑定时设置它会启用旧通道 |
| `PRA_LIVE=1` | 仅运行自动测试时使用，额外调用本地模型 |

<a name="cli"></a>

## 10. 在终端使用助手（可选）

网页和终端使用相同的工作区。优先使用网页即可。想尝试终端时，先在项目目录按 Ctrl+C 停止当前服务，避免同时加载两份模型。下表每一行都是独立示例。笔记、推荐、简报和已读操作会更新对应工作区。

| 操作 | Windows PowerShell | macOS / Linux |
| --- | --- | --- |
| 查看帮助 | `.\research.cmd --help` | `./research --help` |
| 连续对话，输入 `/exit` 退出 | `.\research.cmd chat` | `./research chat` |
| 记一条笔记 | `.\research.cmd ask "帮我记一下，明天做视角翻转测试。"` | `./research ask "帮我记一下，明天做视角翻转测试。"` |
| 离线查笔记 | `.\research.cmd --mode offline ask "查一下我的笔记，明天要做什么测试？"` | `./research --mode offline ask "查一下我的笔记，明天要做什么测试？"` |
| 让本地模型自主调研 | `.\research.cmd ask "调研 Spatial Intelligence 相关论文"` | `./research ask "调研 Spatial Intelligence 相关论文"` |
| 指定 arXiv 检索词 | `.\research.cmd search "Spatial Intelligence"` | `./research search "Spatial Intelligence"` |
| 按指定分类获取当日候选 | `.\research.cmd --categories cs.CL,cs.AI fetch` | `./research --categories cs.CL,cs.AI fetch` |
| 按当天笔记推荐 | `.\research.cmd recommend` | `./research recommend` |
| 生成当天简报 | `.\research.cmd report` | `./research report` |
| 将演示中当天推荐的论文标为已读 | `.\research.cmd --workspace demo read --date 2026-05-18 P101` | `./research --workspace demo read --date 2026-05-18 P101` |
| 更新演示中指定日期的简报 | `.\research.cmd --workspace demo report --date 2026-05-18` | `./research --workspace demo report --date 2026-05-18` |

最后两行需要先运行[离线演示](#demo)。请使用实际的演示目录名和当天推荐过的论文 ID。参数 `--mode`、`--workspace`、`--model`、`--categories` 放在子命令之前，`--date`、`--target`、`--time`、`--port` 等放在相应子命令之后。相对路径从本项目目录解析。若自定义工作区，微信绑定、启动和推送都要用同一个 `--workspace`。

<a name="files"></a>

## 11. 数据保存在哪里

以下路径均相对于 `ep5/personal_research_agent/`。个人工作区默认为 `workspace/`。

| 位置 | 内容 |
| --- | --- |
| `models/selected.txt` | 最近成功安装的模型规格 |
| `models/qwen3-1.7b/`、`models/qwen3-4b/` | 对应的 MLX 4-bit 模型目录，可核对 [1.7B 文件清单](./pra/qwen3-1.7b.sha256.json)和 [4B 文件清单](./pra/qwen3-4b.sha256.json) |
| `models/gguf/` | llama.cpp 使用的 `Qwen3-1.7B-Q4_K_M.gguf` 或 `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` |
| `workspace/notes/*.md` | 每个主题一个 Markdown 文件。添加新主题时新建同名文件，首行写一级标题 |
| `workspace/papers/YYYY-MM-DD.json` | 每日候选池，示例见[模拟候选](./sample/papers/2026-05-18.json) |
| `workspace/research/YYYY-MM-DD.json` | 按主题保存的调研记录 |
| `workspace/reports/YYYY-MM-DD.md` | 每日简报。同日重新生成时更新同一文件 |
| `workspace/state.json` | 已读论文、推荐快照、简报更新标记、微信投递和飞书同步状态 |
| `workspace/.clawbot.json` | 微信绑定及会话信息，仅限本人保管 |

- **增加笔记主题。** 在 `workspace/notes/` 新建 UTF-8 格式的 `机器人学.md`，首行写 `# 机器人学`。刷新工作区后可在主题列表中看到它。已有笔记以 `## YYYY-MM-DD · ID` 分隔，请保留这些标题，便于引用。
- **用自己的离线论文池。** 选择一个尚无候选文件的日期，将 [JSON 样例](./sample/papers/2026-05-18.json)复制到 `workspace/papers/`，按所选日期命名。每条记录需要 `id`、`title`、`abstract`，可附 `url`。回到同一天，刷新工作区并添加相关笔记，即可点「根据笔记推荐」。只想体验效果时，直接运行第 5 节的演示即可。

工作台只监听本机回环地址，供单人使用。笔记和绑定信息以明文保存在本机，请使用自己的账户和私人工作区。`sample/` 是公开样例，请勿放入个人数据。不要分享工作区、二维码、令牌或带密钥的截图。

<a name="help"></a>

## 12. 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到 Python 或启动脚本 | 检查 `py -3.12 --version`（Windows）或 `python3.12 --version`（macOS / Linux），确认终端位于包含 `research.cmd` 和 `requirements.txt` 的项目目录 |
| 安装依赖失败、提示缺少模块或 `ModuleNotFoundError` | 使用[第 1 节](#install)中 `.venv` 的 Python 重新执行安装依赖和 `pip check` 两行，再重启。Windows / Linux 安装预编译包还需能访问 GitHub Releases |
| `pip check` 通过但 `setup` 提示缺少 `mlx_lm` 或 `llama_cpp` | 架构不匹配时 pip 可能跳过推理依赖。自动选择后端时若缺少该依赖，`setup` 会停止下载。按[下方命令](#architecture)核对 Python 版本和架构，再按第 1 节安装对应依赖并重试 |
| 模型下载中断或校验失败 | 检查网络和剩余磁盘空间，用刚才的 `setup` 命令和相同的 `--size` 参数重试。程序会跳过校验通过的文件，服务器支持续传时还会尝试接续未完成的下载 |
| 页面打不开 | 确认终端显示服务地址且未退出。端口占用时停止旧进程，或用 `web --port 8767` 并访问对应地址 |
| 页面能打开，发消息时提示未找到本地模型 | 首次推理才加载权重。按 Ctrl+C 停服，在本项目目录执行 `.\research.cmd setup`（Windows）或 `./research setup`（macOS / Linux），校验成功后重新运行 `web`。自备模型请核对 `--model` 路径 |
| 发送后等待很久 | 首次请求会加载模型。先看页面进度和终端输出。网页等待超过 180 秒时，本机任务可能仍在运行。请先点右上角「刷新工作区」，核对结果后再决定是否重发 |
| 推理慢或内存不足 | 关闭占用内存较大的应用，按 Ctrl+C 停服，使用[轻量版安装命令](#models)，再用 `web` 启动。也可缩短单次输入，减少推理时的内存开销 |
| Windows 或 Linux 无法加载 GGUF | 检查系统架构、Python 版本及 `requirements.txt` 的安装输出。默认预编译包使用 CPU，若之前手动设置了 `PRA_DEVICE=cuda`，请清除该设置并重启服务 |
| 没有论文或笔记 | 先核对日期和工作区。调研用「自主检索」，个性化推荐需要当天笔记与候选池。模拟样例在 2026 年 5 月 18 日和 19 日 |
| 简报仍显示「今日无新增笔记」 | 核对日期和页面底部的工作区，确认「研究笔记」里有对应原文。点「刷新工作区」，再点「更新并阅读」或右上角「更新简报」。主题调研和打开论文链接不会自动生成笔记 |
| 只看到「离线」或找不到联网按钮 | 以 `--mode offline web` 启动时需要改用普通 `web` 重启。选「自主检索」。当天有候选时获取按钮隐藏，候选为 0 篇时可再次获取。有推荐记录时推荐按钮隐藏 |
| 显示「候选文件异常」 | 仍可生成笔记简报，程序会保留原文件。检查 `workspace/papers/YYYY-MM-DD.json` 的读取权限和[JSON 数组格式](./sample/papers/2026-05-18.json)，核对每条记录的 `id`、`title` 和 `abstract`。修复后刷新工作区再更新简报 |
| 「端云协同」是灰色 | 检查三项 `PRA_CLOUD_*` 变量和接口地址，在设置它们的终端重启服务并刷新网页 |
| 微信未送达 | 核对服务、绑定工作区、真实 arXiv 链接和私聊窗口。先查看投递状态，避免重复发送 |
| 飞书按钮未出现或读写失败 | 核对联网模式、启动终端的凭证、固定目标、应用权限、文档协作权限和表格字段。只读链接不会显示同步按钮 |

<a name="architecture"></a>

**检查项目的 Python 版本和架构**　进入 `ep5/personal_research_agent` 后运行对应命令。Apple Silicon Mac 若显示 `x86_64`，请换用原生 arm64 Python 创建项目环境。

| 系统 | 命令 | 预期输出 |
| --- | --- | --- |
| Windows x64 | `.\.venv\Scripts\python.exe -c "import platform; print(platform.python_version(), platform.machine())"` | `3.12.x AMD64` |
| Apple Silicon Mac | `.venv/bin/python -c "import platform; print(platform.python_version(), platform.machine())"` | `3.12.x arm64` |
| Linux（glibc） | `.venv/bin/python -c "import platform; print(platform.python_version(), platform.machine())"` | `3.12.x x86_64` 或 `3.12.x aarch64` |

<details>
<summary>可选的自动检查（不影响日常使用）</summary>

第一条测试命令使用临时工作区和模拟数据，无需模型权重或真实账号。开启 `PRA_LIVE=1` 后会调用已安装的真实模型，并检查示例中的具体推荐和待办。建议使用默认 4B 运行这组测试。1.7B 的推荐篇目或摘要可能不同，个别断言可能失败。基础作业无需运行这些测试。

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
$env:PRA_LIVE = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:PRA_LIVE
```

**macOS / Linux**

```bash
.venv/bin/python -m unittest discover -s tests -v
PRA_LIVE=1 .venv/bin/python -m unittest discover -s tests -v
```

</details>

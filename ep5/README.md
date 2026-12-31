# 实验五：在本地运行 Personal Research Agent

## 实验目的

在自己的电脑上运行「研记」，用本地 Qwen 模型和 LangGraph 管理研究笔记、查找论文、生成每日简报。启动服务后，按[实验五作业要求](./实验5：LLM%20Agent开发.md)提交**笔记保存成功和当日简报各 1 张截图**即可完成基础任务，无需编写代码、提交报告或绑定个人账号。

## 第一步　准备环境

1. 下载[课程仓库](https://github.com/MILVLG/engineering-practices-of-llms)并解压，或打开已有的仓库。在能看到 `ep0`、`ep1`、`ep5` 的这一层打开终端。
2. 使用 **Apple Silicon Mac、Windows x64 或 Linux（glibc，x86-64 / ARM64）**，建议内存 16 GB，无需独立显卡。课程默认使用 Qwen3-4B-Instruct-2507 的 4-bit 量化模型，权重约 2.3–2.5 GB。
3. 准备对应架构的 **64 位 Python 3.12**。Windows 运行 `py -3.12 --version`，macOS / Linux 运行 `python3.12 --version`，应显示 `Python 3.12.x`。命令不可用或使用 Conda 时，见[环境准备](./personal_research_agent/README.md#install)。

## 第二步　安装并启动

首次安装需要联网，只安装本项目的依赖。按操作系统选择一组命令，逐行执行。若已进入 `ep5/personal_research_agent`，请跳过第一行。若已激活 Python 3.12 的 Conda 环境，请将第二行换为 `python -m venv .venv`。

**Windows PowerShell**

```powershell
cd ep5\personal_research_agent
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\research.cmd setup
.\research.cmd web
```

**macOS / Linux**

```bash
cd ep5/personal_research_agent
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
./research setup
./research web
```

`pip check` 应显示 `No broken requirements found.`。`setup` 下载并校验模型，完成后再运行 `web`。若 macOS 或 Linux 提示 `Permission denied`，在项目目录运行一次 `chmod +x research` 后重试。

## 第三步　打开工作台

保持终端运行，看到服务地址后用浏览器打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。首次进入个人工作区时没有笔记。

**保存笔记**　确认日期是今天，选择「离线」，复制下面这段话到消息框，按 Enter 发送。

> 帮我记一下，今天做三维视觉定位时，场景里有两把红椅子。颜色分不出目标，得看它在桌子的哪一边。换个视角后，左右关系可能会反过来。明天要做一次视角翻转测试。

首次请求需要加载模型，请等到「已记录在……」和笔记编号出现。**第 1 张图**截取这条回复和「研究笔记」中的对应原文。

**生成简报**　保持同一天，点击右上角「生成简报」或「更新简报」。生成后简报会自动打开。**第 2 张图**截取日期、「今日学习」和「下一步」，核对是否提到红椅子的定位问题和视角翻转测试。离线时「值得读的论文」可以为空。按[实验五作业要求](./实验5：LLM%20Agent开发.md)提交这两张图即可。遇到问题可查看[排查方法](./personal_research_agent/README.md#help)。

按 **Ctrl+C** 停止服务。下次进入 `ep5/personal_research_agent` 后，只需运行 `.\research.cmd web`（Windows）或 `./research web`（macOS / Linux）。不需要重复下载模型。

![研记工作台的离线演示，展示笔记问答、论文推荐和简报](./pictures/workbench.png)

*图中使用[两天的演示数据](./personal_research_agent/README.md#demo)。完成基础任务无需运行演示。*

## 继续体验各项功能（可选）

可用[工作台操作示例](./实验5：LLM%20Agent开发.md)快速试用，也可以按[项目 README 使用手册](./personal_research_agent/README.md)逐步配置和使用各项功能。

| 想体验的功能 | 操作入口 |
| --- | --- |
| 记录笔记、按主题查找、查看助手调用了哪些工具 | [工作台与笔记](./personal_research_agent/README.md#notes) |
| 按主题搜索论文和网页，例如 Spatial Intelligence | [自主检索与主题荐读](./personal_research_agent/README.md#search) |
| 根据笔记推荐论文、标为已读、生成并下载简报 | [每日论文与简报](./personal_research_agent/README.md#daily) |
| 没有网络或今天没有合适的论文 | [用内置样例体验两天的推荐和简报](./personal_research_agent/README.md#demo) |
| 调整每日时间、自动获取论文、仅运行定时任务 | [定时运行](./personal_research_agent/README.md#schedule) |
| 在个人微信接收论文 | [绑定微信 ClawBot](./personal_research_agent/README.md#wechat) |
| 阅读飞书资料、提问、同步笔记 | [云文档、知识库 Wiki 与多维表格](./personal_research_agent/README.md#feishu) |
| 让云端模型协助筛选公开资料 | [端云协同与环境变量](./personal_research_agent/README.md#cloud) |
| 从终端使用助手、找到本地数据 | [命令行](./personal_research_agent/README.md#cli) · [文件位置](./personal_research_agent/README.md#files) |

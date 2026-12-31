"""终端入口。运行 python -m pra --help 查看命令。"""
import argparse
import json
import os
import shutil
import signal
import sys
import threading
from datetime import date
from pathlib import Path

from . import BASE, LAUNCHER
from .model import LocalModel
from .weights import SIZES, install


def parse_args():
    p = argparse.ArgumentParser(prog=LAUNCHER, description="研记 · 本地个人科研助手")
    from .autonomy import MODES
    p.add_argument("--mode", choices=MODES, default="auto", help="auto 本机自主检索，offline 仅本地，hybrid 端云协同")
    p.add_argument("--workspace", type=Path, default=BASE / "workspace", help="笔记和简报所在目录")
    p.add_argument("--model", type=Path, help="本地 Qwen3 的 MLX 4-bit 目录或 Q4_K_M.gguf 文件")
    p.add_argument("--categories", default="cs.CV,cs.AI,cs.CL", help="arXiv 分类，以逗号分隔")
    cmd = p.add_subparsers(dest="command", required=True)
    setup = cmd.add_parser("setup", help="安装 Qwen3 4-bit 模型")
    setup.add_argument("--size", type=str.lower, choices=SIZES, default="4b",
                       help="4b 标准版（默认），1.7b 轻量版")
    bind = cmd.add_parser("bind-wechat", help="扫码绑定本人的微信 ClawBot，或复用 DailyBot")
    bind.add_argument("--dailybot", type=Path, help="已绑定 ClawBot 的 DailyBot 项目目录，仅读取")
    bind.add_argument("--replace", action="store_true", help="替换当前工作区的微信绑定")
    cmd.add_parser("unbind-wechat", help="移除当前工作区的 ClawBot 本地绑定")
    cmd.add_parser("demo", help="在新的 demo 目录执行两天的模拟任务")
    cmd.add_parser("chat", help="进入持续对话，输入 /exit 退出")
    for key, desc in {"ask": "自然语言记录、提问、生成简报或闲聊", "recommend": "推荐当日论文",
                      "report": "生成当日学习简报", "read": "把指定论文 ID 标记已读",
                      "push-wechat": "将指定日期的论文推送到个人微信",
                      "sync-feishu": "将指定日期的笔记同步到已配置的飞书目标",
                      "read-feishu": "读取飞书云文档、Wiki 页面或多维表格，支持本机问答",
                      "search": "按指定主题联网搜索 arXiv",
                      "fetch": "联网获取最新 arXiv 候选并保存当前快照"}.items():
        action = cmd.add_parser(key, help=desc)
        action.add_argument("--date", default=date.today().isoformat(), help="工作日期 YYYY-MM-DD")
        if key in ("sync-feishu", "read-feishu"):
            target = action.add_mutually_exclusive_group()
            target.add_argument("--target", choices=("docx", "wiki", "base"), help="使用预先配置的飞书目标")
            if key == "read-feishu":
                target.add_argument("--url", help="临时读取的飞书链接，不能用于写入")
                action.add_argument("--question", dest="text", default="", help="交给本机模型的问题，省略时显示原文")
        if key == "push-wechat":
            action.add_argument("--dry-run", action="store_true", help="仅预览本地论文，绝不发送")
        if key in ("ask", "read", "search"):
            action.add_argument("text", help={"ask": "自然语言输入", "read": "论文 ID", "search": "研究主题"}[key])
    for key, desc in {"web": "打开本地网页服务并定时生成简报", "schedule": "只运行定时任务"}.items():
        action = cmd.add_parser(key, help=desc)
        action.add_argument("--time", default="21:00", help="每日触发时间，默认 21:00")
        action.add_argument("--auto-fetch", action="store_true", help="定时任务缺少本地论文时联网获取")
        if key == "web":
            action.add_argument("--port", type=int, default=8765)
    return p.parse_args()


def show(result):
    print(" → ".join(result["trace"]), file=sys.stderr, flush=True)
    print(result["answer"], flush=True)
    for item in result.get("results", []):
        print(f"- {item['title']}  {item['url'] or item['id']}")


def demo(model):
    from .agent import Agent

    # 每次实验都从固定样例开始，保留已有演示和个人目录。
    root = BASE / "demo"
    n = 1
    while root.exists() or root.is_symlink():
        n += 1
        root = BASE / f"demo-{n}"
    shutil.copytree(BASE / "sample", root)
    print(f"模拟数据 · {root}", flush=True)
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    for day in sorted({item["date"] for item in inputs}):
        agent = Agent(root, model, mode="offline")
        for item in inputs:
            if item["date"] == day:
                print("\n", item["id"], item["text"], flush=True)
                show(agent.handle("ask", day, item["text"], note_id=item["id"]))
        # 重建工作流，确保晚间简报通过持久化记录找回当天推荐。
        show(Agent(root, model, mode="offline").handle("report", day))
    print(f"\n演示完成 · {LAUNCHER} --mode offline --workspace {root.name} web --port 8766")


def serve(agent, args):
    from .schedule import scheduler

    runner = scheduler(agent, args.time, args.auto_fetch)
    server = None
    if args.command == "web":
        from .server import make_server
        server = make_server(agent, args.port)
        print(f"研记 · http://127.0.0.1:{server.server_port}", flush=True)
    print(f"每日 {args.time} 生成简报 · 工作区 {agent.root} · Ctrl+C 停止", flush=True)
    if agent.integrations.wechat:
        print(f"微信论文推送已启用 · {agent.integrations.channel} · 缺少候选时将联网获取 arXiv", flush=True)
    if agent.integrations.feishu:
        from .feishu_resources import LABELS
        fs = agent.integrations.feishu
        setting = f"自动同步到{LABELS[fs.auto]}" if fs.auto else "未开启自动同步"
        print(f"飞书 · {fs.identity} · 可按链接读取 · {setting}", flush=True)
    runner.start()
    try:
        if server:
            server.serve_forever()
        else:
            threading.Event().wait()
    finally:
        runner.shutdown()
        if server:
            server.server_close()


def main():
    if os.name == "posix":
        os.umask(0o077)
    args = parse_args()
    if args.mode == "offline" and (args.command == "setup" or getattr(args, "auto_fetch", False)):
        raise ValueError("离线模式不允许下载模型或定时联网")
    if args.command == "setup":
        if args.model:
            raise ValueError("--model 用于直接运行已有模型。安装课程权重请使用 setup --size")
        return install(args.size)
    from . import clawbot
    from .storage import initialize, validate_day

    args.workspace = args.workspace.expanduser().absolute()
    if args.command in ("bind-wechat", "unbind-wechat"):
        if args.command == "bind-wechat" and args.mode == "offline":
            raise ValueError("离线模式不允许绑定微信")
        initialize(args.workspace)
        if args.command == "unbind-wechat":
            clawbot.unbind(args.workspace)
            return print("已移除研记的本地 ClawBot 绑定。请重启服务。")
        clawbot.bind(args.workspace, args.dailybot, replace=args.replace)
        return print(f"已连接本人微信 ClawBot。请在私聊中发送 /help，启动或重启 {LAUNCHER} web。")
    from .agent import Agent

    model = LocalModel(args.model)
    if args.command == "demo":
        return demo(model)
    from .feishu import FeishuNotes
    from .wechat import WeChatPush

    online = args.mode != "offline" and not getattr(args, "dry_run", False)
    # 旧版服务号仅在未绑定 ClawBot 且显式配置了 SendKey 时使用。两者不相互补投。
    bot = clawbot.load(args.workspace) if online else None
    legacy = WeChatPush.from_env() if online and not bot else None
    try:
        feishu = FeishuNotes.from_env(strict=True) if online else None
    except ValueError as exc:
        if args.command in ("read-feishu", "sync-feishu"):
            raise
        print(f"飞书未启用 · {exc}", file=sys.stderr)
        feishu = None
    agent = Agent(args.workspace, model, args.categories.split(","), mode=args.mode,
                  wechat=bot or legacy, feishu=feishu)
    if args.command == "push-wechat" and args.dry_run:
        validate_day(args.date)
        return show(agent.integrations.preview(args.date, legacy=not clawbot.configured(args.workspace)
                                               and bool(os.getenv("PRA_WECHAT_SENDKEY"))))
    if args.command in ("web", "schedule"):
        print(f"本地模型 · {model.name}", flush=True)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        return serve(agent, args)
    if args.command == "chat":
        while True:
            text = input("研记 › ").strip()
            if text == "/exit":
                break
            if text:
                try:
                    show(agent.handle("ask", date.today().isoformat(), text))
                except (ValueError, OSError, RuntimeError) as exc:
                    print(exc, file=sys.stderr)
    else:
        target = getattr(args, "target", None) or getattr(args, "url", "")
        show(agent.handle(args.command, args.date, getattr(args, "text", ""), feishu_target=target))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"研记 · {exc}")

"""本机时区的每日任务。启用微信推送或 --auto-fetch 时允许补充缺失或为空的候选池。"""
import logging
import re
from datetime import date

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from .clawbot import ClawBot
from .papers import list_papers

LOG = logging.getLogger(__name__)


def daily(agent, auto_fetch=False, day=None):
    day = day or date.today().isoformat()
    notify = bool(agent.integrations.wechat) and agent.mode != "offline"
    fetch_status = None
    if agent.mode != "offline" and (notify or auto_fetch):
        try:
            if not list_papers(agent.root, day, set()):
                fetch_status = agent.handle("fetch", day)["answer"]
        except (OSError, ValueError, RuntimeError) as exc:
            LOG.warning("论文更新失败，继续生成笔记简报。%s", exc)
    # 即使模型生成简报出错，也可从已保存的主题或候选池推送。推送失败不影响简报。
    result = None
    try:
        result = agent.handle("report", day)
        if fetch_status:
            result["trace"].insert(0, fetch_status)
    finally:
        if notify:
            try:
                status = agent.integrations.push(day, scheduled=True)
            except (OSError, ValueError, RuntimeError):
                status = "微信推送状态异常，请核对微信及本地工作区。"
            if result is None:
                LOG.warning("本地简报生成失败。%s", status)
            else:
                result["trace"].append(status)
    print(" · ".join(result["trace"]), flush=True)
    return result


def _resume(integrations):
    try:
        result = integrations.retry_waiting(date.today().isoformat())
        if result:
            print(result, flush=True)
    except (OSError, ValueError, RuntimeError):
        LOG.warning("检查待发微信论文失败，请核对工作区与微信绑定。")


def scheduler(agent, when, auto_fetch):
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", when):
        raise ValueError("请用 24 小时制指定时间，如 21:00")
    hour, minute = map(int, when.split(":"))
    agent.integrations.time = when
    runner = BackgroundScheduler()
    runner.add_job(daily, CronTrigger(hour=hour, minute=minute),
                   args=[agent, auto_fetch], coalesce=True, max_instances=1,
                   misfire_grace_time=3 * 3600)
    if isinstance(agent.integrations.wechat, ClawBot):
        runner.add_job(_resume, "interval", minutes=1, args=[agent.integrations], coalesce=True, max_instances=1)
    return runner

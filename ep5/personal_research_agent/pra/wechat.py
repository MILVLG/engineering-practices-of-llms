"""Server酱 Turbo 微信服务号。只允许发送论文标题及规范化的 arXiv 链接。"""

import json
import os
import re
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlencode

from .papers import _ARXIV_ID
from .storage import validate_day

_TIMEOUT = 10
_MAX_RESPONSE = 64 * 1024
_MAX_PAPERS = 10
_ARXIV = re.compile(r"https://arxiv\.org/abs/" + _ARXIV_ID)
_MARKUP = str.maketrans("<>[]\\&", "＜＞［］＼＆")


def public_papers(picks: list[dict]) -> list[dict]:
    """只复制白名单字段，合并同一论文的版本。推荐原因和阅读问题可能包含私人笔记。"""
    papers = {}
    for pick in picks:
        if not isinstance(pick, dict):
            continue
        url, title = pick.get("url"), pick.get("title")
        if not isinstance(url, str) or not isinstance(title, str) or len(url) > 160:
            continue
        match = _ARXIV.fullmatch(url)
        if not match or match[1] in papers:
            continue
        title = " ".join(title.split())
        if not title or not title.isprintable():
            continue
        if len(title) > 240:
            title = title[:239] + "…"
        papers[match[1]] = {"title": title, "url": "https://arxiv.org/abs/" + match[1]}
        if len(papers) >= _MAX_PAPERS:
            break
    return list(papers.values())


def markdown(day: str, papers: list[dict]) -> str:
    """预览和实际发送共用正文。标题只能出现在链接文字中。"""
    validate_day(day)
    lines = [
        f"{n}. [{item['title'].translate(_MARKUP)}]({item['url']})"
        for n, item in enumerate(public_papers(papers), 1)
    ]
    return "\n\n".join([f"## {day} 每日论文", *(lines or ["暂无可推送的 arXiv 论文。"])])


class Rejected(RuntimeError):
    """确定没有提交或网关明确拒绝。其他错误可能发生在受理之后。"""


class WeChatPush:
    def __init__(self, key: str):
        if not re.fullmatch(r"SCT[A-Za-z0-9_-]{1,200}", key):
            raise ValueError("请配置 Server酱 Turbo 的 SendKey")
        self._key = key

    @classmethod
    def from_env(cls) -> "WeChatPush | None":
        try:
            return cls(os.getenv("PRA_WECHAT_SENDKEY", "").strip())
        except ValueError:
            return None

    def send(self, day: str, papers: list[dict]) -> None:
        """成功表示推送服务已受理。发送结果不明时不自动重试，避免重复通知。"""
        items = public_papers(papers)
        if not items:
            raise Rejected("暂无可推送的 arXiv 论文")
        try:
            body = markdown(day, items)
        except ValueError:
            raise Rejected("推送日期无效") from None
        # 指定微信服务号，避免使用账号中的其他默认通道。隐藏详情页中的调用 IP。
        payload = urlencode({"title": f"{day} 每日论文 · {len(items)} 篇", "desp": body,
                             "channel": "9", "noip": "1"}).encode("ascii")
        try:
            # SendKey 位于请求路径，不跟随重定向，不输出 URL 或服务商错误文本。
            conn = HTTPSConnection("sctapi.ftqq.com", timeout=_TIMEOUT)
            try:
                conn.request("POST", f"/{self._key}.send", payload,
                             {"Content-Type": "application/x-www-form-urlencoded"})
                response = conn.getresponse()
                if response.status in (400, 401, 403, 404, 405, 413, 414, 415, 422, 429):
                    raise Rejected(f"微信推送请求被拒绝（HTTP {response.status}）")
                if response.status != 200:
                    raise RuntimeError(f"微信推送请求失败（HTTP {response.status}）")
                raw = response.read(_MAX_RESPONSE + 1)
            finally:
                conn.close()
        except TimeoutError:
            raise RuntimeError("微信推送超时，请在 Server酱确认是否已受理") from None
        except (OSError, HTTPException, ValueError):
            raise RuntimeError("微信推送连接异常，请在 Server酱确认是否已受理") from None
        if len(raw) > _MAX_RESPONSE:
            raise RuntimeError("微信推送响应过大")
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            raise RuntimeError("微信推送响应无法解析") from None
        if not isinstance(data, dict) or type(data.get("code")) is not int:
            raise RuntimeError("微信推送响应格式异常")
        if data["code"] != 0:
            raise Rejected("微信推送未获受理，请检查 Server酱通道、密钥和配额")

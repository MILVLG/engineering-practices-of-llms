"""只请求固定检索 API，不访问搜索结果中的网址。"""

import hashlib
import html
import json
import os
import re
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_MAX_BYTES = 512 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        # 禁止被重定向到其他站点，尤其不能转发 Brave 的订阅令牌。
        return None


def _get(url: str, token: str) -> dict:
    provider = "Brave Search" if token else "维基百科"
    request = Request(url, headers={"Accept": "application/json",
                                    "User-Agent": "PersonalResearchAgent/1.0 (local desktop; Python urllib)"})
    if token:
        if not re.fullmatch(r"[!-~]+", token):
            raise ValueError("请检查 PRA_BRAVE_API_KEY 的格式")
        request.add_unredirected_header("X-Subscription-Token", token)
    try:
        # 继承 macOS 的系统代理配置，避免绕开用户网络设置。
        with build_opener(_NoRedirect()).open(request, timeout=8) as response:
            body = response.read(_MAX_BYTES + 1)
    except HTTPError as exc:
        reason = "请求受限，请稍后重试" if exc.code == 429 else "检索服务暂不可用"
        if token and exc.code in (401, 403, 422):
            reason = "请检查 PRA_BRAVE_API_KEY 和订阅权限"
        raise RuntimeError(f"{provider} HTTP {exc.code}，{reason}") from None
    except (OSError, HTTPException):
        raise RuntimeError(f"{provider} 连接失败或超时，请检查网络后重试") from None
    if len(body) > _MAX_BYTES:
        raise RuntimeError(f"{provider} 返回的数据过大")
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise RuntimeError(f"{provider} 未返回有效 JSON") from None
    if not isinstance(data, dict) or "error" in data:
        raise RuntimeError(f"{provider} 未返回有效检索结果")
    return data


def _plain(text, size):
    if not isinstance(text, str):
        return ""
    # 去除搜索高亮标签。结果可能来自任意站点，作为模型的外部资料处理。
    text = html.unescape(re.sub(r"<[^<>]{0,256}>", "", text[:4096]))
    text = " ".join(text.split()).translate(str.maketrans("<>", "＜＞"))
    return "".join(ch for ch in text if ch.isprintable())[:size]


def _public_link(url):
    """只保留常规 HTTPS 域名链接，不接受 IP、本机域名或内嵌用户凭据。"""
    if not isinstance(url, str) or len(url) > 2048 or not url.isprintable() or re.search(r'[\s\\<>"\[\]]', url):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = parts.netloc.lower()
    return (parts.scheme == "https" and not host.endswith((".local", ".localhost", ".internal"))
            and re.fullmatch(r"(?:[a-z0-9][a-z0-9-]{0,62}\.)+[a-z]{2,63}", host) is not None)


def provider():
    return "Brave Search" if os.getenv("PRA_BRAVE_API_KEY", "").strip() else "维基百科"


def search_web(query: str, limit: int = 5) -> list[dict]:
    """有密钥时用 Brave，其余查询按检索词语言使用维基百科。无匹配返回空列表。"""
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("网页检索数量必须是 1 至 10 的整数")
    if (not isinstance(query, str) or len(query) > 140 or not query.isprintable()
            or not any(ch.isalnum() for ch in query)):
        raise ValueError("请输入 1 至 140 字的有效网页检索关键词")
    query = " ".join(query.split())
    token = os.getenv("PRA_BRAVE_API_KEY", "").strip()
    if token:
        endpoint = "https://api.search.brave.com/res/v1/web/search"
        data = _get(endpoint + "?" + urlencode({"q": query, "count": limit}), token)
        web = data.get("web")
        rows = web.get("results") if isinstance(web, dict) else None
        if web is None and data.get("type") == "search":
            return []
    else:
        lang = "zh" if re.search(r"[\u3400-\u9fff]", query) else "en"
        domain = f"https://{lang}.wikipedia.org"
        endpoint = domain + "/w/rest.php/v1/search/page"
        rows = _get(endpoint + "?" + urlencode({"q": query, "limit": limit}), "").get("pages")

    if not isinstance(rows, list):
        raise RuntimeError("网页检索结果格式异常")  # noqa: TRY004 — 上游服务返回的数据格式错误
    results = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        if token:
            url = item.get("url")
            excerpt = item.get("description")
        else:
            key = item.get("key")
            if not isinstance(key, str) or not key.isprintable() or key in ("", ".", ".."):
                continue
            url = domain + "/wiki/" + quote(key, safe=":")
            excerpt = item.get("excerpt") or item.get("description")
        title, abstract = _plain(item.get("title"), 240), _plain(excerpt, 800)
        if not title or not abstract or not _public_link(url) or url in results:
            continue
        key = "W" + hashlib.sha256(url.encode()).hexdigest()[:12]
        results[url] = {"id": key, "title": title, "abstract": abstract, "url": url}
        if len(results) == limit:
            break
    if rows and not results:
        raise RuntimeError("网页检索未返回可引用的 HTTPS 来源或摘要")
    return list(results.values())

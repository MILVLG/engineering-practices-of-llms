"""飞书应用或个人身份访问。临时链接只用于读取，写入仅使用服务端配置的目标。"""

import hashlib
import json
import os
import re
from http.client import HTTPException, HTTPSConnection
from threading import Lock
from time import monotonic
from uuid import UUID

from .feishu_docx import read_doc, upsert_doc
from .feishu_resources import ID as _ID
from .feishu_resources import LABELS, MAX_READ, Resource, parse_resource, read_base
from .feishu_wiki import get_node, list_children

_TIMEOUT = 8
_MAX_BYTES = 256 * 1024
_FIELDS = {"id": "笔记ID", "date": "日期", "topic": "主题", "text": "正文"}


def _request(method, path, payload=None, *, token=None):
    # 凭证和笔记分别发往固定的官方主机。http.client 不自动跟随重定向。
    host = "accounts.feishu.cn" if token is None else "open.feishu.cn"
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    limit = _MAX_BYTES if token is None else 4 * 1024 * 1024
    try:
        conn = HTTPSConnection(host, timeout=_TIMEOUT)
        try:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"飞书请求失败（HTTP {response.status}）")
            raw = response.read(limit + 1)
        finally:
            conn.close()
        if len(raw) > limit:
            raise RuntimeError("飞书响应过大")
        data = json.loads(raw)
    except (OSError, HTTPException):
        raise RuntimeError("飞书连接失败或超时") from None
    except (ValueError, RecursionError):
        raise RuntimeError("飞书响应格式无效") from None
    # 服务端错误详情可能包含用户字段或凭证，不能直接展示。
    if not isinstance(data, dict) or type(data.get("code")) is not int:
        raise RuntimeError("飞书响应缺少状态码")
    if data["code"] != 0:
        raise RuntimeError(f"飞书请求失败（错误码 {data['code']}）")
    return data


def _record_id(record):
    value = record.get("record_id") if isinstance(record, dict) else None
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise RuntimeError("飞书未返回有效的记录编号")
    return value


class FeishuNotes:
    def __init__(self, app_id="", app_secret="", app_token="", table_id="", *,
                 user_token="", docx="", wiki="", base="", auto=""):
        if user_token:
            if app_id or app_secret or not re.fullmatch(r"[!-~]{1,16384}", user_token):
                raise ValueError("飞书个人访问令牌与应用凭证请仅配置一种")
        elif not _ID.fullmatch(app_id) or not re.fullmatch(r"[!-~]{1,512}", app_secret):
            raise ValueError("请填写飞书 App ID 与 App Secret，或单独提供个人访问令牌")
        self.identity = "个人身份" if user_token else "应用身份"
        self._app_id = app_id
        self._secret = app_secret
        self._user_token = user_token
        self._resources = {kind: parse_resource(value, kind) for kind, value in
                           (("docx", docx), ("wiki", wiki), ("base", base)) if value}
        if app_token or table_id:
            if base or not _ID.fullmatch(app_token) or not _ID.fullmatch(table_id):
                raise ValueError("多维表格请填写完整的 App Token 和 Table ID，或单独提供表格链接")
            self._resources["base"] = Resource("base", app_token, table_id)
        # 保留原四项配置的自动同步行为。新增的阅读目标默认不接收笔记。
        self.auto = ("base" if app_id and app_token else "") if not auto else ("" if auto == "off" else auto)
        if self.auto and self.auto not in self.writable:
            raise ValueError("请将 PRA_FEISHU_AUTO_SYNC 设置为已配置的写入目标，或设为 off")
        self._lock = Lock()
        self._token = ""
        self._expires = 0

    @property
    def targets(self):
        return tuple(self._resources)

    @property
    def writable(self):
        return tuple(k for k, r in self._resources.items() if k != "base" or r.table)

    def scope(self, target):
        # 只保存目标标识的摘要，避免切换目标后误显示另一份文档的同步状态。
        r = self._resources[target]
        value = [self.identity, self._app_id, target, r.token, r.table]
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()

    @classmethod
    def from_env(cls, *, strict=False):
        names = {"app_id": "APP_ID", "app_secret": "APP_SECRET", "user_token": "USER_ACCESS_TOKEN",
                 "app_token": "APP_TOKEN", "table_id": "TABLE_ID", "base": "BASE_URL",
                 "docx": "DOCX_URL", "wiki": "WIKI_URL", "auto": "AUTO_SYNC"}
        values = {k: os.getenv("PRA_FEISHU_" + name, "").strip() for k, name in names.items()}
        if not any(values.values()):
            return None
        try:
            return cls(**values)
        except ValueError:
            if strict:
                raise
            return None

    def _access_token(self):
        if self._user_token:
            return self._user_token
        now = monotonic()
        if self._token and now < self._expires:
            return self._token
        data = _request("POST", "/oauth/v3/token", {
            "grant_type": "client_credentials", "client_id": self._app_id, "client_secret": self._secret,
        })
        token, ttl = data.get("access_token"), data.get("expires_in")
        if (not isinstance(token, str) or not re.fullmatch(r"[!-~]{1,16384}", token)
                or type(ttl) is not int or ttl <= 0):
            raise RuntimeError("飞书应用凭证响应无效")
        self._token = token
        self._expires = now + min(ttl, 7200) - 60
        return token

    def _call(self, method, path, payload=None):
        try:
            result = _request(method, path, payload, token=self._access_token())
        except RuntimeError:
            self._expires = 0
            raise
        if not isinstance(result.get("data"), dict):
            raise RuntimeError("飞书响应缺少数据")  # noqa: TRY004
        return result["data"]

    def _select(self, target, *, write=False):
        choices = self.writable if write else self.targets
        if not target:
            target = self.auto or (choices[0] if len(choices) == 1 else "")
        if target in choices:
            return self._resources[target]
        if not write and target and target not in LABELS:
            return parse_resource(target)
        raise ValueError("请指定已配置的飞书同步目标" if write else "请选择已配置的资源或提供飞书链接")

    @staticmethod
    def _wiki_resource(resource, node):
        kind = {"docx": "docx", "bitable": "base"}.get(node["obj_type"])
        if not kind:
            return None
        if kind == "docx" and resource.table:
            raise ValueError("Wiki 链接选择了数据表，但节点内容为云文档")
        return Resource(kind, node["obj_token"], resource.table, resource.view)

    def read(self, target=""):
        resource = self._select(target)
        label = LABELS[resource.kind]
        with self._lock:
            parts = []
            if resource.kind == "wiki":
                node = get_node(self._call, resource.token)
                parts.append("知识库 · " + node["title"])
                if node["has_child"]:
                    try:
                        children = list_children(self._call, node)
                    except RuntimeError:
                        parts.append("〔未能列出下级页面，请检查知识库目录权限或选择更具体的节点〕")
                    else:
                        parts.append("下级页面\n" + "\n".join(
                            f"· {c['title']}（{c['obj_type']}）" for c in children))
                resource = self._wiki_resource(resource, node)
            if resource is None:
                parts.append("该类型的 Wiki 节点仅展示目录，正文支持新版云文档和多维表格。")
            elif resource.kind == "docx":
                parts.append(read_doc(self._call, resource.token) or "文档正文为空。")
            else:
                parts.append(read_base(self._call, resource))
        text = "\n\n".join(parts)
        if len(text) > MAX_READ:
            text = text[:MAX_READ] + "\n〔已截取前 30000 字〕"
        return label, text

    def _find(self, note_id, path):
        # 只读取 ID 列。最多取两条就能判断是否存在重复 ID。
        data = self._call("POST", path + "/search?page_size=2", {
            "field_names": ["笔记ID"],
            "filter": {"conjunction": "and", "conditions": [
                {"field_name": "笔记ID", "operator": "is", "value": [note_id]},
            ]},
        })
        items = data.get("items") if isinstance(data, dict) else None
        # 空响应只在明确返回总数 0 时允许省略 items。
        if items is None and isinstance(data, dict) and data.get("total") == 0:
            items = []
        if not isinstance(items, list):
            raise RuntimeError("飞书记录查询结果无效")  # noqa: TRY004 — 上游接口格式错误
        if data.get("has_more") or len(items) > 1 or data.get("total", len(items)) != len(items):
            raise RuntimeError("飞书记录不唯一，请检查笔记ID列")
        if not items:
            return None
        record = items[0]
        record_id = _record_id(record)
        fields = record.get("fields")
        key = fields.get("笔记ID") if isinstance(fields, dict) else None
        # 文本列可能返回富文本片段数组，必须逐字核对，不接受近似匹配。
        if isinstance(key, list) and all(isinstance(x, dict) and isinstance(x.get("text"), str) for x in key):
            key = "".join(x["text"] for x in key)
        if key != note_id:
            raise RuntimeError("飞书笔记ID不匹配，已停止写入")
        return record_id

    def _upsert_table(self, path, note):
        payload = {"fields": {field: note[k] for k, field in _FIELDS.items()}}
        existing = self._find(note["id"], path)
        if existing:
            data = self._call("PUT", path + "/" + existing, payload)
        else:
            digest = hashlib.sha256((path + "/" + note["id"]).encode()).digest()
            key = UUID(bytes=digest[:16], version=4)
            data = self._call("POST", path + f"?client_token={key}", payload)
        saved = _record_id(data.get("record"))
        if existing and saved != existing:
            raise RuntimeError("飞书返回的记录编号不一致")
        return saved

    def upsert(self, note: dict, target="") -> str:
        if (not isinstance(note, dict) or not all(isinstance(note.get(k), str) and note[k].strip() for k in _FIELDS)
                or not _ID.fullmatch(note["id"])):
            raise RuntimeError("飞书同步所需的笔记字段无效")
        resource = self._select(target, write=True)
        with self._lock:
            if resource.kind == "wiki":
                node = get_node(self._call, resource.token)
                resource = self._wiki_resource(resource, node)
                if resource is None:
                    raise ValueError("Wiki 同步目标必须是新版云文档或多维表格数据表")
            if resource.kind == "docx":
                return upsert_doc(self._call, resource.token, note)
            return self._upsert_table(resource.records, note)

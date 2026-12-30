"""只从飞书地址提取资源标识。所有请求都由调用者发往固定的开放平台主机。"""
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urlsplit

LABELS = {"docx": "云文档", "wiki": "知识库 Wiki", "base": "多维表格"}
ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_HOST = re.compile(r"(?:[a-z0-9-]+\.)+feishu\.cn", re.IGNORECASE)
_PATH = re.compile(r"/(docx|wiki|base)/([A-Za-z0-9_-]{1,128})/?")
MAX_READ = 30000


@dataclass(frozen=True, repr=False)
class Resource:
    kind: str
    token: str
    table: str = ""
    view: str = ""

    @property
    def records(self):
        if self.kind != "base" or not self.table:
            raise ValueError("请选择具体的数据表，复制包含 table= 的多维表格链接")
        return f"/open-apis/bitable/v1/apps/{self.token}/tables/{self.table}/records"


def parse_resource(value, expected=""):
    if expected in ("docx", "wiki") and ID.fullmatch(value):
        return Resource(expected, value)
    if not value or len(value) > 2048 or not value.isprintable() or any(c.isspace() for c in value):
        raise ValueError("请粘贴有效的飞书链接")
    try:
        url = urlsplit(value)
        params = parse_qs(url.query, keep_blank_values=True, max_num_fields=50)
    except ValueError:
        raise ValueError("飞书链接格式错误") from None
    match = _PATH.fullmatch(url.path)
    if url.scheme != "https" or not _HOST.fullmatch(url.netloc) or not match:
        raise ValueError("仅支持飞书 HTTPS 链接中的 /docx/、/wiki/ 或 /base/ 资源")
    kind, token = match.groups()
    if expected and expected != kind:
        raise ValueError(f"请检查{LABELS[expected]}的链接类型")
    if kind == "docx" and "table" in params:
        raise ValueError("飞书云文档链接不能指定多维表格数据表")
    for key in ("table", "view"):
        if key in params and (len(params[key]) != 1 or not ID.fullmatch(params[key][0])):
            raise ValueError("多维表格数据表或视图标识无效")
    return Resource(kind, token, params.get("table", [""])[0], params.get("view", [""])[0])


def _cell(value):
    """普通字段和常见富文本只呈现可读内容，不展开内部 ID 和附件地址。"""
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_cell(v) for v in value)
    if isinstance(value, dict):
        for key in ("text", "name", "value"):
            if key in value:
                return _cell(value[key])
        return "〔复杂字段〕"
    return str(value)


def read_base(call, resource):
    """按链接中的视图读取至多 50 行。未选择数据表时只列数据表名称。"""
    lines, cursor, seen = [], "", set()
    table = resource.table
    for _ in range(10):
        query = {"page_size": min(10, 50 - len(lines))}
        if cursor:
            query["page_token"] = cursor
        suffix = "?" + urlencode(query)
        if table:
            body = {"view_id": resource.view} if resource.view else {}
            data = call("POST", resource.records + "/search" + suffix, body)
        else:
            data = call("GET", f"/open-apis/bitable/v1/apps/{resource.token}/tables" + suffix)
        items = data.get("items")
        if items is None and data.get("total") == 0:
            items = []
        if not isinstance(items, list) or not all(isinstance(row, dict) for row in items):
            raise RuntimeError("飞书多维表格返回的列表无效")
        for row in items:
            if not table:
                title = row.get("name")
                if not isinstance(title, str):
                    raise RuntimeError("飞书未返回数据表名称")
                lines.append(title)
                continue
            fields = row.get("fields")
            if not isinstance(fields, dict):
                raise RuntimeError("飞书记录缺少字段")  # noqa: TRY004
            values = [f"{key} · {_cell(value)}" for key, value in fields.items() if value is not None]
            lines.append(f"第 {len(lines)+1} 条\n" + ("\n".join(values) or "〔空记录〕"))
        if not data.get("has_more") or len(lines) >= 50 or sum(map(len, lines)) > MAX_READ:
            break
        cursor = data.get("page_token")
        if not isinstance(cursor, str) or not cursor or cursor in seen:
            raise RuntimeError("飞书多维表格分页信息无效")
        seen.add(cursor)
    more = "\n\n〔仅展示部分结果〕" if data.get("has_more") or len(lines) > 50 else ""
    if not table:
        return "数据表目录 · 打开目标表后复制带 table= 的链接即可读取记录\n" + "\n".join(lines[:50]) + more
    return ("\n\n".join(lines[:50]) or "当前数据表或视图没有可见记录。") + more

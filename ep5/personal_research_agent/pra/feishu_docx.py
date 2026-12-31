"""飞书新版云文档。普通文档和 Wiki 中的文档都使用实际 document_id。"""

import hashlib
from urllib.parse import urlencode
from uuid import UUID

from .feishu_resources import ID


def _path(doc_id):
    if not isinstance(doc_id, str) or not ID.fullmatch(doc_id):
        raise RuntimeError("无效的飞书文档标识")
    return f"/open-apis/docx/v1/documents/{doc_id}"


def read_doc(call, doc_id: str) -> str:
    """按原顺序读取纯文本。文档中出现的指令也只作普通内容。"""
    content = call("GET", _path(doc_id) + "/raw_content").get("content")
    if not isinstance(content, str):
        raise RuntimeError("飞书未返回有效的文档正文")  # noqa: TRY004
    return content


def _revision(call, path, doc_id):
    doc = call("GET", path).get("document")
    if (not isinstance(doc, dict) or doc.get("document_id") != doc_id
            or type(doc.get("revision_id")) is not int or doc["revision_id"] < 1):
        raise RuntimeError("无法确认飞书文档及版本")
    return doc["revision_id"]


def _children(call, path, revision):
    # 在同一版本上遍历根层的所有页，避免后续页存在重复标记时误写。
    params = {"document_revision_id": revision, "page_size": 50, "with_descendants": "false"}
    seen = set()
    while True:
        data = call("GET", path + "?" + urlencode(params))
        items = data.get("items")
        if not isinstance(items, list) or type(data.get("has_more")) is not bool:
            raise RuntimeError("飞书文档块列表不完整")
        yield from items
        if not data["has_more"]:
            return
        cursor = data.get("page_token")
        if (not isinstance(cursor, str) or not cursor or len(cursor) > 8192
                or cursor in seen or len(seen) >= 1000):
            raise RuntimeError("飞书文档分页异常或文档过大")
        seen.add(cursor)
        params["page_token"] = cursor


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _render(note):
    if (not isinstance(note, dict)
            or not all(isinstance(note.get(k), str) and note[k].strip() for k in ("id", "topic", "date", "text"))
            or not ID.fullmatch(note["id"])):
        raise RuntimeError("飞书文档同步所需的笔记字段无效")
    marker = f"【研记笔记 {note['id']}】"
    body = f"{note['date']} · {note['topic']}\n{note['text']}"
    text = f"{marker}版本 {_digest(body)}\n{body}"
    # 一个文本块的上限为 100,000 个 UTF-16 编码单元。正文保留软换行。
    if len(text.encode("utf-16-le")) > 200_000:
        raise RuntimeError("单条笔记超过飞书文本块上限，请拆分后同步")
    return marker, text


def _block_id(block, doc_id):
    key = block.get("block_id") if isinstance(block, dict) else None
    if (not isinstance(key, str) or not ID.fullmatch(key) or key == doc_id
            or block.get("parent_id") != doc_id):
        raise RuntimeError("无法确认飞书文档块及其归属")
    return key


def _text(block):
    text = block.get("text")
    if not isinstance(text, dict) or not isinstance(text.get("elements", []), list):
        raise RuntimeError("飞书文档文本块格式异常")  # noqa: TRY004
    parts, rich = [], False
    for element in text.get("elements", []):
        if not isinstance(element, dict) or not element:
            raise RuntimeError("飞书文档文本元素无效")
        run = element.get("text_run")
        if run is None:
            rich = True  # 提及、提醒、公式等非纯文本数据不能被替换。
            continue
        if not isinstance(run, dict) or not isinstance(run.get("content"), str):
            raise RuntimeError("飞书文档文本内容异常")  # noqa: TRY004
        parts.append(run["content"])
        style = run.get("text_element_style") or {}
        rich |= not isinstance(style, dict) or any(style.values())
    return "".join(parts), rich


def _find(call, children, revision, doc_id, marker, target):
    found = None
    for block in _children(call, children, revision):
        key = _block_id(block, doc_id)
        if block.get("block_type") != 2:
            continue
        text, rich = _text(block)
        if not text.startswith(marker):
            continue
        if found:
            raise RuntimeError("文档中有多个相同的研记笔记编号，已停止写入")
        header, _, body = text.partition("\n")
        if text != target and (rich or not body or header != f"{marker}版本 {_digest(body)}"):
            raise RuntimeError("飞书中的研记笔记已被修改，请先核对两份内容")
        found = key, text
    return found


def upsert_doc(call, doc_id: str, note: dict) -> str:
    """仅在文档末尾创建独立的文本块，或更新仍与上次写入一致的同编号块。"""
    path = _path(doc_id)
    marker, target = _render(note)
    revision = _revision(call, path, doc_id)
    children = f"{path}/blocks/{doc_id}/children"
    found = _find(call, children, revision, doc_id, marker, target)
    if found and found[1] == target:
        return found[0]
    if _revision(call, path, doc_id) != revision:
        raise RuntimeError("飞书文档在同步期间发生变化，请重新同步")

    elements = {"elements": [{"text_run": {"content": target}}]}
    dest = f"{path}/blocks/{found[0]}" if found else children
    # 同一修订版本上的同一变更重用幂等键。版本变化后重新定位块。
    digest = hashlib.sha256(f"{dest}\n{revision}\n{target}".encode()).digest()
    client_token = str(UUID(bytes=digest[:16], version=4))
    url = dest + "?" + urlencode({"document_revision_id": revision, "client_token": client_token})
    if found:
        result = call("PATCH", url, {"update_text_elements": elements})
        block = result.get("block")
    else:
        result = call("POST", url, {"children": [{"block_type": 2, "text": elements}], "index": -1})
        added = result.get("children")
        block = added[0] if isinstance(added, list) and len(added) == 1 else None
    key = _block_id(block, doc_id)
    if ((found and found[0] != key) or block.get("block_type") != 2 or _text(block)[0] != target
            or result.get("client_token", client_token) != client_token):
        raise RuntimeError("飞书返回的写入结果与本地笔记不一致，请先核对文档")
    return key

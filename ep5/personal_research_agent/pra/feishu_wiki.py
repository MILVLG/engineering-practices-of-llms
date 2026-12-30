"""查询已授权的飞书 Wiki 节点，区分知识库节点与实际挂载的云文档资源。"""

from urllib.parse import urlencode

from .feishu_resources import ID

_SPACES = "/open-apis/wiki/v2/spaces"
_PAGE_SIZE = 50
_MAX_PAGES = 20
_FIELDS = ("node_token", "space_id", "obj_type", "obj_token", "title", "has_child")


def _valid_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def _node(item):
    # 只向上层提供定位、列目录和选择内容接口所需的字段，忽略创建者等额外信息。
    if (not isinstance(item, dict)
            or not all(_valid_id(item.get(key)) for key in ("node_token", "space_id", "obj_token", "obj_type"))
            or not isinstance(item.get("title"), str) or not isinstance(item.get("has_child"), bool)):
        raise RuntimeError("飞书知识库节点信息无效")
    return {key: item[key] for key in _FIELDS}


def get_node(call, token: str) -> dict:
    """从 /wiki/ 链接的节点标识获取实际资源类型和标识，包括 docx 和 bitable。"""
    if not _valid_id(token):
        raise RuntimeError("飞书知识库节点标识无效")
    data = call("GET", _SPACES + "/get_node?" + urlencode({"token": token}))
    node = _node(data.get("node") if isinstance(data, dict) else None)
    if node["node_token"] != token:
        raise RuntimeError("飞书返回的知识库节点与请求不一致")
    return node


def list_children(call, node: dict) -> list[dict]:
    """按顺序列出当前节点的直接子节点，不递归遍历整个知识库。"""
    if not isinstance(node, dict) or not all(_valid_id(node.get(key)) for key in ("space_id", "node_token")):
        raise RuntimeError("飞书知识库父节点标识无效")
    space, parent = node["space_id"], node["node_token"]
    path = f"{_SPACES}/{space}/nodes?"
    params = {"parent_node_token": parent, "page_size": _PAGE_SIZE}
    children, cursors, nodes = [], set(), {parent}
    for _ in range(_MAX_PAGES):
        data = call("GET", path + urlencode(params))
        if (not isinstance(data, dict) or not isinstance(data.get("has_more"), bool)
                or not isinstance(data.get("items"), list) or len(data["items"]) > _PAGE_SIZE):
            raise RuntimeError("飞书知识库子节点列表无效")
        for item in data["items"]:
            child = _node(item)
            if (child["space_id"] != space or item.get("parent_node_token", parent) != parent
                    or child["node_token"] in nodes):
                raise RuntimeError("飞书知识库子节点重复或归属不一致")
            nodes.add(child["node_token"])
            children.append(child)
        # 飞书会过滤不可见的节点，中间某页为空时也需要继续翻页。
        if not data["has_more"]:
            return children
        cursor = data.get("page_token")
        if (not isinstance(cursor, str) or not cursor.strip() or len(cursor) > 4096
                or not cursor.isprintable() or cursor in cursors):
            raise RuntimeError("飞书知识库分页信息无效")
        cursors.add(cursor)
        params["page_token"] = cursor
    raise RuntimeError("飞书知识库子目录页数过多，请选择更具体的节点")

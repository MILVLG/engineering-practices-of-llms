"""只在用户点名飞书资源时读取。远程资料不进入公开检索或云端模型。"""
import re

from .autonomy import private_text
from .decisions import Answer, decide
from .notes import _terms

_LINK = re.compile(r"https?://(?:[a-z0-9-]+\.)+feishu\.cn/[^\s，。；、！？《》<>]+", re.IGNORECASE)
_NAMED = re.compile(
    r"^(?:请|帮我|请帮我)?(?:读取|阅读|打开|查看|查一下|看看|总结|概括|根据|查找)"
    r"(?:我的)?飞书(?:的)?\s*(云文档|文档|知识库(?:\s*Wiki)?|Wiki|个人多维表格|多维表格)", re.IGNORECASE)


def read_command(text):
    links = list(_LINK.finditer(text))
    if links:
        if len(links) != 1:
            raise ValueError("每次请提供一个飞书链接")
        link = links[0]
        target = link.group().rstrip(".,;)）】")
        question = (text[:link.start()] + " " + text[link.end():]).strip(" ：:，。")
        if re.search(r"(?:不要|别|禁止|不用|不允许|无需)(?:再)?(?:访问|打开|读取|查看|连接|查询)|"
                     r"同步到|写入|上传|保存到|记录到|帮我记|记一下", question):
            raise ValueError("未访问飞书。链接仅用于读取，写入请在工作台选择已配置的同步目标")
        if re.fullmatch(r"(?:请|帮我|请帮我)?(?:读取|阅读|查看|打开|看看)(?:这个|这篇)?(?:飞书)?(?:链接|云文档|文档|知识库|多维表格)?", question):
            question = ""
        return target, question
    match = _NAMED.match(text)
    if not match:
        return None
    name = match[1]
    key = "base" if "表格" in name else "docx" if "文档" in name else "wiki"
    question = text[match.end():].strip(" ：:，。？")
    if not question and any(x in text for x in ("总结", "概括")):
        question = "概括主要内容和结论"
    return key, question


def read_feishu(client, target, question, model, progress=None):
    if private_text(question):
        raise ValueError("请求包含保密要求、离线指示或疑似凭据，未连接飞书")
    if not client:
        raise ValueError("飞书尚未配置。请按「微信与飞书」中的指南设置应用凭证或个人访问令牌")
    if progress:
        progress("正在读取指定的飞书资源")
    label, content = client.read(target)
    trace = [f"读取飞书{label} · 未写入笔记"]
    result = {"answer": content, "trace": trace, "transient": True}
    if not question:
        return result
    if progress:
        progress("正在用本机模型核对飞书资料")
    # 本地按片段取证，限制输入量。模型既拿不到链接和凭据，也没有调用工具的入口。
    terms = _terms(question)
    fragments = {f"F{i//800+1}": content[i:i+800] for i in range(0, len(content), 800)}
    ranked = sorted(fragments, key=lambda key: len(terms & _terms(fragments[key])), reverse=True)
    selected = {k: fragments[k] for k in ranked[:7]}
    response = decide(model, Answer, {"question": question, "notes": [
        {"id": key, "text": value} for key, value in selected.items()]})
    trace.append(f"本机问答 · 参考 {len(selected)}/{len(fragments)} 个片段")
    ids = list(dict.fromkeys(response.ids))
    if ids and all(key in selected for key in ids):
        evidence = "\n\n".join(f"〔{key}〕{selected[key]}" for key in ids)
        result["answer"] = f"{response.answer}\n\n依据 · 飞书{label}\n{evidence}"
    else:
        result["answer"] = f"在读取的飞书{label}片段中没有找到足够依据。\n\n{content}"
    return result

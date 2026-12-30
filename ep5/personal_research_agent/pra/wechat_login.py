"""仅在本机终端发起 ClawBot 本人绑定，返回经本人确认的账号。"""

import re
import sys
from getpass import getpass
from time import monotonic, sleep

import qrcode

from .clawbot import ROOT_URL, account, origin, request


def _show_code():
    try:
        data = request(ROOT_URL, "get_bot_qrcode", body={"local_token_list": []}, params={"bot_type": "3"})
    except (RuntimeError, OSError, ValueError):
        raise RuntimeError("获取微信绑定码失败，请检查网络后重试。") from None
    ticket, content = data.get("qrcode"), data.get("qrcode_img_content")
    if not all(isinstance(s, str) and s.strip() and len(s) <= 4096 for s in (ticket, content)):
        raise ValueError("微信未返回有效的绑定码。")
    print("请用本人的微信扫码并在手机上确认绑定 ClawBot。请勿分享二维码和 PIN。")
    qr = qrcode.QRCode(border=4)
    qr.add_data(content)
    try:
        qr.print_ascii(tty=True)
    except qrcode.exceptions.DataOverflowError:
        raise ValueError("微信绑定码过长，请重新获取。") from None
    return ticket


def _poll(ticket):
    host, pin = ROOT_URL, ""
    deadline = monotonic() + 240
    while monotonic() < deadline:
        params = {"qrcode": ticket}
        if pin:
            params["verify_code"] = pin
        try:
            data = request(host, "get_qrcode_status", params=params, timeout=35)
        except (OSError, RuntimeError):
            # 状态查询是长轮询，网络超时后继续等待。异常中可能含有票据和 PIN。
            sleep(2)
            continue
        status = data.get("status")
        if status == "confirmed":
            return account(data)
        if status in ("expired", "verify_code_blocked"):
            return None
        if status == "scaned_but_redirect":
            domain = data.get("redirect_host")
            if not isinstance(domain, str):
                raise ValueError("微信未返回有效的区域地址。")
            host = origin("https://" + domain)
        elif status == "scaned":
            pin = ""
            print("已扫码，等待手机确认。", flush=True)
        elif isinstance(status, str) and "need_verifycode" in status:
            pin = getpass("请输入手机微信显示的数字 PIN，输入时不显示 › ")
            if not re.fullmatch(r"[0-9]{1,12}", pin):
                raise ValueError("PIN 应为手机上显示的数字。")
        elif status == "binded_redirect":
            raise ValueError("微信提示已绑定，请检查现有 ClawBot 配置。")
        elif status != "wait":
            raise ValueError("微信未能完成绑定，请检查手机提示后重试。")
        sleep(1)
    raise RuntimeError("等待扫码超时，请重新运行 bind-wechat。")


def pair() -> dict:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("请在本机交互终端中运行 bind-wechat。")
    for attempt in range(3):
        if attempt:
            print("绑定码已失效，正在获取新的二维码。")
        result = _poll(_show_code())
        if result is not None:
            if input("确认刚才由你本人扫码，允许研记向该微信推送论文？[y/N] ").strip().lower() != "y":
                raise ValueError("已取消，研记未保存绑定信息。")
            return result
    raise RuntimeError("微信绑定码已多次失效，请稍后再试。")

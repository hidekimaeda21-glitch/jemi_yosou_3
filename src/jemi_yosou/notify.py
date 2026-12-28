"""Discord / LINE 通知モジュール（標準ライブラリのみ・未設定時は安全スキップ）。

設定可能な環境変数（`.env` またはOS環境変数）:
  - DISCORD_WEBHOOK_URL       : Discord Webhook URL
  - LINE_CHANNEL_ACCESS_TOKEN : LINE Messaging API チャネルアクセストークン
  - LINE_USER_ID              : LINE Messaging API 送信先ユーザーID
  - LINE_NOTIFY_TOKEN         : （任意・互換用）LINE Notify互換トークン
  - LINE_NOTIFY_URL           : （任意・互換用）LINE Notify互換エンドポイントURL
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

logger = logging.getLogger(__name__)

_LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
_DEFAULT_LINE_NOTIFY_URL = "https://notify-api.line.me/api/notify"
_USER_AGENT = "JemiYosou3-Notifier/3.2"


def send_discord(
    message: str,
    webhook_url: Optional[str] = None,
    title: Optional[str] = None,
    timeout: float = 10.0,
) -> str:
    """Discord Webhookへ通知を送信する。未設定・失敗時は例外を投げずステータス文字列を返す。"""
    url = (webhook_url if webhook_url is not None else os.environ.get("DISCORD_WEBHOOK_URL", "")).strip()
    if not url:
        return "skipped_unconfigured"

    content = f"**{title}**\n{message}" if title else message
    payload = {"content": content[:1950]}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if 200 <= int(status) < 300:
                return "sent"
            return f"error:http_{status}"
    except Exception as exc:
        logger.warning("Discord通知送信失敗（処理継続）: %s", exc)
        return f"error:{exc}"


def send_line(
    message: str,
    channel_access_token: Optional[str] = None,
    user_id: Optional[str] = None,
    notify_token: Optional[str] = None,
    notify_url: Optional[str] = None,
    title: Optional[str] = None,
    timeout: float = 10.0,
) -> str:
    """LINE Messaging API（優先）または互換Notifyエンドポイントへ通知送信する。"""
    text = f"[{title}]\n{message}" if title else message
    token = (
        channel_access_token
        if channel_access_token is not None
        else os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")
    ).strip()
    uid = (user_id if user_id is not None else os.environ.get("LINE_USER_ID", "")).strip()

    if token and uid:
        payload = {
            "to": uid,
            "messages": [{"type": "text", "text": text[:4900]}],
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            _LINE_PUSH_URL,
            data=data,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {token}",
                "User-Agent": _USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if 200 <= int(status) < 300:
                    return "sent"
                return f"error:http_{status}"
        except Exception as exc:
            logger.warning("LINE Messaging API通知送信失敗（処理継続）: %s", exc)
            return f"error:{exc}"

    n_tok = (notify_token if notify_token is not None else os.environ.get("LINE_NOTIFY_TOKEN", "")).strip()
    if n_tok:
        ep = (
            notify_url
            if notify_url is not None
            else os.environ.get("LINE_NOTIFY_URL", _DEFAULT_LINE_NOTIFY_URL)
        ).strip() or _DEFAULT_LINE_NOTIFY_URL
        form = urllib.parse.urlencode({"message": text[:990]}).encode("utf-8")
        req = urllib.request.Request(
            ep,
            data=form,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Authorization": f"Bearer {n_tok}",
                "User-Agent": _USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if 200 <= int(status) < 300:
                    return "sent"
                return f"error:http_{status}"
        except Exception as exc:
            logger.warning("LINE Notify互換送信失敗（処理継続）: %s", exc)
            return f"error:{exc}"

    return "skipped_unconfigured"


def notify_all(
    event_type: str,
    title: str,
    message: str,
    timeout: float = 10.0,
) -> dict[str, str]:
    """設定済みの Discord / LINE すべてへ非致命的に通知する。"""
    prefix_map = {
        "buy_detected": "[BUY検出]",
        "purchase_completed": "[完了]",
        "dry_run_completed": "[DRY_RUN完了]",
        "error": "[エラー]",
    }
    full_title = f"{prefix_map.get(event_type, '[通知]')} {title}".strip()
    return {
        "discord": send_discord(message=message, title=full_title, timeout=timeout),
        "line": send_line(message=message, title=full_title, timeout=timeout),
    }


def notify_buy_detected(
    target_date: str,
    orders_summary: list[str],
    total_budget_yen: int,
    dry_run: bool = True,
) -> dict[str, str]:
    """BUY対象検出時の通知を送る。"""
    mode = "DRY_RUN" if dry_run else "LIVE"
    lines = [
        f"対象日: {target_date} ({mode})",
        f"合計予定額: {total_budget_yen:,}円 / 件数: {len(orders_summary)}件",
        *orders_summary[:10],
    ]
    return notify_all("buy_detected", f"ジェミ予想3 BUY検出 ({target_date})", "\n".join(lines))


def notify_purchase_completed(
    target_date: str,
    total_budget_yen: int,
    order_count: int,
    screenshot_count: int = 0,
    dry_run: bool = True,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """購入完了（またはDRY_RUN完了）時の通知を送る。"""
    ev_type = "dry_run_completed" if dry_run else "purchase_completed"
    title = f"ジェミ予想3 {'DRY_RUN完了' if dry_run else '購入完了'} ({target_date})"
    lines = [
        f"対象日: {target_date}",
        f"件数: {order_count}件 / 合計金額: {total_budget_yen:,}円",
        f"保存スクリーンショット: {screenshot_count}枚",
    ]
    if extra:
        for k, v in extra.items():
            lines.append(f"{k}: {v}")
    return notify_all(ev_type, title, "\n".join(lines))


def notify_error(title: str, error_detail: str) -> dict[str, str]:
    """エラー・安全停止発生時の通知を送る。"""
    return notify_all("error", f"ジェミ予想3 {title}", error_detail[:1500])

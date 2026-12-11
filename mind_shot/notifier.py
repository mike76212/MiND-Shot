"""
Delivery — webhook (Make.com / n8n / Pipedream) or the direct Telegram Bot API,
plus the HTML alert formatting.

If ``WEBHOOK_URL`` is set it wins; otherwise a ``TG_TOKEN`` + ``TG_CHAT_ID`` pair
posts straight to Telegram. With neither, :func:`deliver` is a no-op (dry run).

Alerts are sized from ``ACCOUNT_USD`` / ``ALLOC_PCT`` / ``LEVERAGE`` so every
message shows the real dollar risk and reward for the configured account.
"""
from __future__ import annotations

import html
import json
import logging
import urllib.error
import urllib.request
from typing import Any, Dict, Tuple

from . import config
from .models import Side
from .strategies import STRATEGY_BY_ID, Strategy
from .trading import Trade

log = logging.getLogger("mind_shot.notifier")
_TIMEOUT = 15.0
_RULE = "━━━━━━━━━━━━━━━━━━━━━━━"


def deliver(payload: Dict[str, Any], fallback_text: str) -> bool:
    """Send ``payload`` to the configured channel. Never raises."""
    if config.WEBHOOK_URL:
        return _post_json(config.WEBHOOK_URL, payload)
    if config.TG_TOKEN and config.TG_CHAT_ID:
        url = f"https://api.telegram.org/bot{config.TG_TOKEN}/sendMessage"
        body = {
            "chat_id": config.TG_CHAT_ID,
            "text": fallback_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        return _post_json(url, body)
    log.debug("no webhook / telegram configured — dry-run alert only")
    return False


def _post_json(url: str, body: Dict[str, Any]) -> bool:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            resp.read()
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log.warning("alert delivery failed: %s", exc)
        return False


def _esc(value: object) -> str:
    return html.escape(str(value), quote=False)


def entry_alert(trade: Trade, strategy: Strategy, ml_conf: float, adx: float | None,
                breakeven: float) -> Tuple[Dict[str, Any], str]:
    """Build the webhook payload and the HTML entry alert.

    ``ml_conf`` is the calibrated probability this setup wins, ``adx`` the current
    ADX (None when unavailable) and ``breakeven`` the win rate this trade needs
    once fees + slippage are included.
    """
    lev = config.LEVERAGE
    alloc = config.ACCOUNT_USD * config.ALLOC_PCT
    margin = alloc / lev
    notional = margin * lev
    is_long = trade.side == Side.LONG
    dot = "🟢" if is_long else "🔴"
    side_word = "做多" if is_long else "做空"
    tf_word = "4小時" if trade.tf == "4h" else trade.tf

    sl_move = abs(trade.entry - trade.sl) / trade.entry * 100
    tp_move = abs(trade.tp - trade.entry) / trade.entry * 100
    usd_per_point = notional / trade.entry
    sl_usd = abs(trade.entry - trade.sl) * usd_per_point
    tp_usd = abs(trade.tp - trade.entry) * usd_per_point
    sl_acct = sl_usd / config.ACCOUNT_USD * 100 if config.ACCOUNT_USD else 0.0
    tp_acct = tp_usd / config.ACCOUNT_USD * 100 if config.ACCOUNT_USD else 0.0

    wr = f"🏆 <i>{strategy.backtest_win_rate:.0f}% 回測勝率</i>" if strategy.backtest_win_rate else ""
    adx_str = (f"   ·   📐 ADX <b>{adx:.0f}</b> （盤整區間 ✓）"
               if adx is not None and adx < 25 else "")
    edge_ok = trade.expectancy_pct > 0
    ev_str = (f"🧮 勝率預估 <b>{ml_conf * 100:.0f}%</b> vs <b>{breakeven * 100:.0f}%</b> 損益平衡 breakeven"
              f"   ·   {'有優勢 ✓' if edge_ok else '優勢偏弱 ⚠ — 可考慮跳過'}")
    anchor = "VWAP" if strategy.mean_price_key == "vwap" else "均值"
    tgt = (trade.tp if trade.exit_mode == "exit_at_mean"
           else f"{anchor} {trade.tp:.0f}")
    lines = [
        f"{dot} <b>{side_word}</b>   ·   <code>{_esc(trade.asset)}/USD</code>   ·   <b>{tf_word}</b>   ·   ⚡<code>{lev}×</code>",
        f"📌 <b>{_esc(strategy.name)}</b>   ·   {wr}",
        ev_str,
        f"🧠 ML信心 <b>{ml_conf * 100:.0f}%</b>{adx_str}",
        _RULE,
        f"📍 <b>入場價</b>    <code>{fmt(trade.entry)}</code>",
        f"🛡 <b>停損</b>     <code>{fmt(trade.sl)}</code>   <b>−{sl_move:.2f}%</b>   ·   −${sl_usd:.2f}",
        f"🎯 <b>停利</b>   <code>{fmt(trade.tp)}</code>   <b>+{tp_move:.2f}%</b>   ·   +${tp_usd:.2f}",
        f"💰 <b>倉位</b>   ${margin:.0f} 保證金 → ${notional:.0f} 名義價值  ({config.ALLOC_PCT:.0f}% · {lev}×)",
        f"📊 <b>若命中</b>   🎯 +${tp_usd:.2f} (+{tp_acct:.1f}%)    🛡 −${sl_usd:.2f} (−{sl_acct:.1f}%)",
        _RULE,
    ]
    if trade.exit_mode == "exit_at_mean":
        lines.append(f"🎯 <b>出場</b> 回到 {anchor} ≈ <code>{tgt}</code>  <i>（動態）</i>")
    else:
        lines.append(f"🚪 <b>出場</b> {anchor} ≈ <code>{tgt}</code>  <i>（動態）</i>")
    lines.append(
        f"📊 <b>風險</b> 🛡 −${sl_usd:.2f} (−{sl_acct:.1f}%) 若觸及停損 · 在 {anchor} 獲利了結")
    lines.append(_RULE)
    lines.append("⚠️ <i>僅供學習參考，非投資建議，請自行控管風險。</i>")
    text = "\n".join(lines)
    payload = {
        "text": text,
        "asset": trade.asset,
        "side": trade.side.value,
        "tf": trade.tf,
        "entry": trade.entry,
        "stop": trade.sl,
        "target": trade.tp,
        "leverage": lev,
        "margin_usd": round(margin, 2),
        "notional_usd": round(notional, 2),
        "tp_usd": round(tp_usd, 2),
        "sl_usd": round(sl_usd, 2),
        "win_probability": round(ml_conf, 4),
        "breakeven_win_rate": round(breakeven, 4),
        "strategy": strategy.id,
        "strategy_name": strategy.name,
    }
    return payload, text


def fmt(value: float) -> str:
    """Format a price with enough decimals for BTC / ETH / SOL."""
    if value >= 10_000:
        return f"{value:,.0f}"
    if value >= 1_000:
        return f"{value:,.2f}"
    return f"{value:,.4f}"


def event_alert(event: Dict[str, Any], trade: Trade, strategy: Strategy) -> Tuple[Dict[str, Any], str]:
    """Render a stop / take-profit / exit-at-mean event alert."""
    kind = event["kind"]                    # sl | tp | exit
    exit_price = event["exit_price"]
    pnl = event["pnl_usd"]
    emoji = {"sl": "🛑", "tp": "✅", "exit": "🚪"}.get(kind, "ℹ️")
    label = {"sl": "停損觸發", "tp": "停利觸發", "exit": "出場・回到均值"}.get(kind, kind.upper())
    is_long = trade.side == Side.LONG
    lev = config.LEVERAGE
    move = (exit_price - trade.entry) / trade.entry * (1 if is_long else -1)
    acct = move * lev * config.ALLOC_PCT * 100
    margin_pct = move * lev                                         # % on the margin at lev
    tf_word = "4小時" if trade.tf == "4h" else trade.tf
    money = f"+${pnl:.2f}" if pnl >= 0 else f"−${abs(pnl):.2f}"
    text = (
        f"{emoji} <b>{label}</b>   ·   <code>{_esc(trade.asset)}/USD</code>  <b>{tf_word}</b>\n"
        f"💰 <b>{money}</b>   ({acct:+.1f}% 帳戶  ·  {margin_pct:+.0f}% 保證金報酬 @{lev}×)\n"
        f"Exit {exit_price:.2f}  ·  Entry {trade.entry:.2f}\n"
    )
    payload = {
        "text": text,
        "event": kind,
        "asset": trade.asset,
        "side": trade.side.value,
        "tf": trade.tf,
        "entry": trade.entry,
        "exit": exit_price,
        "pnl_usd": round(pnl, 2),
        "pnl_pct_acct": round(acct, 2),
        "strategy": strategy.id,
    }
    return payload, text


def sample_alert() -> Tuple[Dict[str, Any], str]:
    """An example alert — used by ``--test-alert`` and by the docs."""
    fake = Trade(
        asset="BTC", side=Side.LONG, tf="4h",
        entry=95_000.0, sl=93_500.0, tp=97_250.0,
        r_multiple=1.5, expectancy_pct=0.9,
    )
    strategy = STRATEGY_BY_ID["vwap-rev-bracket"]
    payload, text = entry_alert(fake, strategy, ml_conf=0.74, adx=18.0, breakeven=0.52)
    banner = (
        "🧪 <b>測試訊息</b> — 這就是正式訊號的樣子。\n"
        "不是真實交易。正式訊號只會在 4 小時 K 線收盤、ADX&lt;25 時發出。\n"
        f"{_RULE}\n"
    )
    payload["text"] = banner + text
    return payload, banner + text

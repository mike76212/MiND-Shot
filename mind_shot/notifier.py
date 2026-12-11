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
        payload = {
            "chat_id": config.TG_CHAT_ID,
            "text": fallback_text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        return _post_json(url, payload)
    log.info("no webhook / telegram configured — dry-run alert only")
    return False


def _post_json(url: str, payload: Dict[str, Any]) -> bool:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            resp.read()
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        log.warning("alert delivery failed: %s", exc)
        return False


def _esc(value: object) -> str:
    return html.escape(str(value), quote=False)


def _sizing(trade: Trade, strategy: Strategy) -> Tuple[float, float, float, float]:
    """Compute the alert's (margin, notional) and (TP, SL) USD amounts."""
    alloc = config.ACCOUNT_USD * config.ALLOC_PCT
    margin = alloc / config.LEVERAGE
    notional = margin * config.LEVERAGE
    usd_per_point = notional / trade.entry
    tp_usd = abs(trade.target - trade.entry) * usd_per_point
    sl_usd = abs(trade.entry - trade.stop) * usd_per_point
    return margin, notional, tp_usd, sl_usd


def entry_alert(trade: Trade, strategy: Strategy) -> str:
    """Render the HTML entry alert, with the real money at stake."""
    margin, notional, tp_usd, sl_usd = _sizing(trade, strategy)
    is_long = trade.side == Side.LONG
    side_word = "做多" if is_long else "做空"
    tf_word = "4小時" if trade.tf == "4h" else trade.tf
    wr = strategy.backtest_win_rate or 0.0
    wr_pct = f"{wr:.0f}%"
    range_txt = "（盤整區間 ✓）" if strategy.range_confirmed else "not a range (range ✗)"
    edge_txt = (
        "有優勢 ✓"
        if trade.expectancy_pct > 0
        else "優勢偏弱 ⚠ — 可考慮跳過"
    )
    ml_conf = trade.ml_confidence or 0.0
    tp_acct = tp_usd / config.ACCOUNT_USD * 100 if config.ACCOUNT_USD else 0.0
    sl_acct = sl_usd / config.ACCOUNT_USD * 100 if config.ACCOUNT_USD else 0.0
    breakeven = (
        trade.breakeven_win_rate(trade.fee_pct, config.SLIPPAGE_PCT) * 100
    )
    anchor = "VWAP" if strategy.mean_price_key == "vwap" else "均值"
    if trade.exit_mode == "exit_at_mean":
        exit_line = f"🚪 <b>出場</b>     回到 {anchor} （動態）"
        risk_line = (
            f"📊 <b>風險</b>   🛡 −${sl_usd:.2f} (−{sl_acct:.1f}%) 若觸及停損  ·  在 {anchor} 獲利了結"
        )
    else:
        exit_line = f"🚪 <b>出場</b>     {anchor} {trade.exit_price or 0:.0f} （動態）"
        risk_line = (
            f"📊 <b>風險</b>   🛡 −${sl_usd:.2f} (−{sl_acct:.1f}%) if stopped  ·  {trade.exit_price or 0:.0f} profit taken"
        )
    if trade.target is not None:
        size_line = f"💰 <b>倉位</b>   ${margin:.0f} 保證金 → ${notional:.0f} 名義價值"
        if_hit_line = (
            f"🎯 <b>若命中</b>   ✅ +${tp_usd:.2f} (+{tp_acct:.1f}%)  ·  🛡 −${sl_usd:.2f} (−{sl_acct:.1f}%)"
        )
    else:
        size_line = f"💰 <b>倉位</b>   ${margin:.0f} 保證金 → ${notional:.0f} 名義價值"
        if_hit_line = (
            f"🎯 <b>若命中</b>   🛡 −${sl_usd:.2f} (−{sl_acct:.1f}%) if stopped"
        )
    lines = [
        f"🚨 <b>{side_word} {_esc(trade.asset)}/USD</b>   <b>{tf_word}</b>\n",
        f"📌 <b>{_esc(strategy.name)}</b>   ·   {wr_pct} 回測勝率  ·  {range_txt}\n",
        f"🧮 勝率預估 <b>{trade.win_probability*100:.0f}%</b> vs <b>{breakeven:.0f}%</b> 損益平衡 breakeven\n",
        f"🧠 ML信心 <b>{ml_conf*100:.0f}%</b>  ·  {edge_txt}\n",
        f"🎯 <b>入場價</b>   ${trade.entry:.2f}\n",
        f"🛑 <b>停損</b>   ${trade.stop:.2f}\n",
        f"🎯 <b>停利</b>   ${trade.target:.2f}  ·  {trade.r_multiple:.1f}R\n"
        if trade.target is not None
        else "",
        size_line,
        if_hit_line,
        exit_line,
        risk_line,
        _RULE,
        "ℹ️ 僅供學習參考，非投資建議，請自行控管風險。",
    ]
    return "\n".join(line for line in lines if line)


def event_alert(
    trade: Trade, strategy: Strategy, kind: str, exit_price: float, pnl: float
) -> str:
    """Render a stop / take-profit / exit-at-mean event alert."""
    is_long = trade.side == Side.LONG
    emoji = "🛑" if kind == "stop" else "✅" if kind == "tp" else "🚪"
    if kind == "stop":
        label = "停損觸發"
    elif kind == "tp":
        label = "停利觸發"
    else:
        label = "出場・回到均值"
    lev = config.LEVERAGE
    move = (exit_price - trade.entry) / trade.entry * (1 if is_long else -1)
    acct = move * lev * config.ALLOC_PCT * 100
    margin_pct = move * lev * 100
    tf_word = "4小時" if trade.tf == "4h" else trade.tf
    money = f"{pnl:+.2f}"
    if pnl >= 0:
        money = f"+${pnl:.2f}"
    else:
        money = f"−${abs(pnl):.2f}"
    text = (
        f"{emoji} <b>{label}</b>   ·   <code>{_esc(trade.asset)}/USD</code>  <b>{tf_word}</b>\n"
        f"💰 <b>{money}</b>   ({acct:+.1f}% 帳戶  ·  {margin_pct:+.0f}% 保證金報酬 @{lev}×)\n"
        f"Exit {exit_price:.2f}  ·  Entry {trade.entry:.2f}\n"
    )
    return text


def sample_alert() -> str:
    """An example alert — used by ``--test-alert`` and by the docs."""
    fake = Trade(
        asset="BTC",
        side=Side.LONG,
        tf="4h",
        entry=95_000.0,
        stop=93_500.0,
        target=97_250.0,
        r_multiple=1.5,
        expectancy_pct=0.9,
        win_probability=0.61,
        ml_confidence=0.74,
    )
    strategy = STRATEGY_BY_ID["vwap-rev-bracket"]
    text = entry_alert(fake, strategy)
    banner = (
        "🧪 <b>測試訊息</b>\n"
        "這就是正式訊號的樣子。\n"
        "不是真實交易。正式訊號只會在 4 小時 K 線收盤、ADX&lt;25 時發出。\n"
        f"{_RULE}\n"
    )
    return banner + text

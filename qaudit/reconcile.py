# -*- coding: utf-8 -*-
"""从逐日持仓快照重建「每日盈亏」，并与权益序列逐日对账。

输入只有两样：
    snapshots  每天每个持仓层的一行状态：code / layer / dir / qty / avg_price
    close      code × 日期 的收盘价面板

不需要成交流水、不需要引擎内部账本。重建出来的日盈亏累加起来，应该
与权益曲线（nav / 账本）逐日一致到浮点误差量级 —— 这就是「对账」。

边界口径（与实盘账本对齐的三条硬约定）：
  1. 换月日不贡献盈亏（dP 置 0），因为换月不是行情；
  2. 加仓日的增量手数按「当日成交均价」计盈亏，老仓按昨日收盘到今日收盘；
  3. 平均价在换月日会按新旧合约价差重定基，加仓时要还原，否则 add_px 算错。
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


def rebuild_daily_pnl(
    snaps: pd.DataFrame,
    close: pd.DataFrame,
    mult: Mapping[str, float],
    roll_ratio: Optional[Mapping[Tuple[str, str], float]] = None,
) -> pd.DataFrame:
    """把逐日快照 + 收盘价重建成逐日盈亏表。

    Args:
        snaps: 列 = date, code, layer, dir(1/-1), qty, avg_price。
               **每个交易日、每个持仓层一行**（平仓后当天起不再出现）。
        close: index=日期（升序 str），columns=code，values=收盘价。
        mult: code -> 合约乘数。
        roll_ratio: (code, date) -> 平均价重定基比例（换月日新旧合约价差），
                    可由 detect_roll_ratio_from_snapshots 推出，缺省视为无换月。

    Returns:
        DataFrame[date, code, layer, event, qty, pnl, notional, roll]
        event ∈ {open, hold, add, reduce, close}
    """
    cal = [str(d) for d in close.index]
    di = {d: i for i, d in enumerate(cal)}
    rr = roll_ratio or {}

    out = []
    for (code, layer), g in snaps.groupby(["code", "layer"]):
        px = close[code].to_numpy(dtype=float)
        m = float(mult[code])
        by = {}
        for rec in g.to_dict("records"):
            i = di.get(str(rec["date"]))
            if i is not None:
                by[i] = rec

        for i in range(len(cal)):
            prev = by.get(i - 1)
            cur = by.get(i)
            if prev is None and cur is None:
                continue
            roll = (code, cal[i]) in rr
            ratio = float(rr.get((code, cal[i]), 1.0))

            if prev is None:  # 当日开仓
                pnl = cur["dir"] * cur["qty"] * m * (px[i] - cur["avg_price"])
                out.append((cal[i], code, layer, "open", cur["qty"], pnl,
                            cur["qty"] * m * abs(cur["avg_price"]), roll))
            elif cur is None:  # 平仓
                dP = 0.0 if roll else px[i] - px[i - 1]
                pnl = prev["dir"] * prev["qty"] * m * dP
                out.append((cal[i], code, layer, "close", prev["qty"], pnl,
                            prev["qty"] * m * abs(px[i - 1]), roll))
            elif cur["dir"] != prev["dir"]:
                dP = 0.0 if roll else px[i] - px[i - 1]
                pnl = prev["dir"] * prev["qty"] * m * dP
                out.append((cal[i], code, layer, "close", prev["qty"], pnl,
                            prev["qty"] * m * abs(px[i - 1]), roll))
                pnl2 = cur["dir"] * cur["qty"] * m * (px[i] - cur["avg_price"])
                out.append((cal[i], code, layer, "open", cur["qty"], pnl2,
                            cur["qty"] * m * abs(cur["avg_price"]), roll))
            elif cur["qty"] > prev["qty"]:  # 加仓
                dq = cur["qty"] - prev["qty"]
                base = prev["avg_price"] * ratio
                add_px = (cur["qty"] * cur["avg_price"] - prev["qty"] * base) / dq
                dP = 0.0 if roll else px[i] - px[i - 1]
                pnl_old = prev["dir"] * prev["qty"] * m * dP
                pnl_add = cur["dir"] * dq * m * (px[i] - add_px)
                out.append((cal[i], code, layer, "hold", prev["qty"], pnl_old,
                            prev["qty"] * m * abs(px[i - 1]), roll))
                out.append((cal[i], code, layer, "add", dq, pnl_add,
                            dq * m * abs(add_px), roll))
            else:  # 同手数持有，或减仓
                dP = 0.0 if roll else px[i] - px[i - 1]
                # 约定：减仓按当日收盘成交 → 当日涨跌仍由昨仓承担
                base_qty = prev["qty"] if cur["qty"] < prev["qty"] else cur["qty"]
                pnl = cur["dir"] * base_qty * m * dP
                ev = "hold" if cur["qty"] == prev["qty"] else "reduce"
                out.append((cal[i], code, layer, ev, cur["qty"], pnl,
                            base_qty * m * abs(px[i - 1]), roll))

    cols = ["date", "code", "layer", "event", "qty", "pnl", "notional", "roll"]
    return pd.DataFrame(out, columns=cols).sort_values(["date", "code", "layer"]).reset_index(drop=True)


def detect_roll_ratio_from_snapshots(
    snaps: pd.DataFrame,
    *,
    min_dev: float = 0.003,
    tol: float = 0.002,
) -> Dict[Tuple[str, str], float]:
    """只凭快照反过来找换月日：手数/方向都没变、但平均价整体按同一比例跳了。

    同一品种的多层平均价会按同一个比例平移（都是同一对新旧合约），所以
    跨层取中位数，并要求各层偏离中位数不超过 tol，避免把真实加仓当成换月。
    """
    s = snaps.copy()
    s["date"] = s["date"].astype(str)
    acc: Dict[Tuple[str, str], list] = {}
    for (code, layer), g in s.groupby(["code", "layer"]):
        g = g.sort_values("date").reset_index(drop=True)
        for i in range(1, len(g)):
            p, c = g.loc[i - 1], g.loc[i]
            if p["qty"] != c["qty"] or p["dir"] != c["dir"] or not p["avg_price"]:
                continue
            gap = (pd.Timestamp(c["date"]) - pd.Timestamp(p["date"])).days
            if not (0 < gap <= 4):
                continue
            acc.setdefault((code, str(c["date"])), []).append(float(c["avg_price"]) / p["avg_price"])
    out = {}
    for key, rs in acc.items():
        med = float(np.median(rs))
        if abs(med - 1) > min_dev and max(abs(x - med) for x in rs) < tol:
            out[key] = med
    return out


def reconcile(
    rebuilt: pd.DataFrame,
    ledger_equity: pd.Series,
    initial_equity: Optional[float] = None,
) -> Dict[str, float]:
    """对账：把重建的日盈亏累加，与权益曲线比较。

    Args:
        rebuilt: rebuild_daily_pnl 的输出。
        ledger_equity: index=日期，values=每日权益（净值会自动按首日归一化）。
        initial_equity: 起点权益；缺省用 ledger 首日值。
    """
    daily = rebuilt.groupby("date")["pnl"].sum()
    led = ledger_equity.copy()
    led.index = led.index.astype(str)
    base = float(led.iloc[0]) if initial_equity is None else float(initial_equity)
    led = led * (base / float(led.iloc[0]))

    d = daily.reindex(led.index).fillna(0.0)
    eq = base + d.cumsum()
    diff = (eq - led).abs()
    denom = led.abs().clip(lower=1e-9)
    return {
        "max_abs_diff": float(diff.max()),
        "max_rel_diff": float((diff / denom).max()),
        "final_rel_diff": float(abs(eq.iloc[-1] - led.iloc[-1]) / abs(led.iloc[-1])),
        "n_days": int(len(led)),
    }

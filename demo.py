# -*- coding: utf-8 -*-
"""自测脚本：用合成数据把整条链路跑一遍（不需要任何真实行情）。

跑法：  python demo.py
它做四件事：
  1. 合成一个含 3 次换月的「主力连续」+ 分月合约面板；
  2. 对比「分月匹配（硬证据）」与「跳空阈值（兜底）」两种换月识别；
  3. 展示换月日收益置 0 对累计收益的影响；
  4. 从逐日持仓快照重建日盈亏，与另一条独立路径（成交流水 → 现金+市值）
     算出来的权益曲线逐日对账。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qaudit.roll import detect_rolls_naive, detect_rolls_precise, zero_on_roll
from qaudit.reconcile import (
    detect_roll_ratio_from_snapshots,
    rebuild_daily_pnl,
    reconcile,
)
from qaudit.attribution import attach_hold_days, layer_day_pnl, summarize

MULT = {"SYN": 10.0}

PREM = {"SYN2406": 1.000, "SYN2409": 1.030, "SYN2412": 1.007, "SYN2503": 1.060}
DOM_SWITCH = [(90, "SYN2406", "SYN2409"),
              (200, "SYN2409", "SYN2412"),
              (260, "SYN2412", "SYN2503")]


def synth_market(n: int = 320, seed: int = 7):
    """合成主力连续与分月合约。"""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=n)]
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0002, 0.008, n)
    base = 100.0 * np.cumprod(1.0 + r)

    big_day = 150
    base[big_day:] *= 0.92  # 一次真实大行情（非换月）

    months = pd.DataFrame({k: base * v for k, v in PREM.items()}, index=dates)

    dom = ["SYN2406"] * 90 + ["SYN2409"] * 110 + ["SYN2412"] * 60 + ["SYN2503"] * (n - 260)
    x0 = pd.Series([months.loc[d, c] for d, c in zip(dates, dom)], index=dates)

    roll_dates = [dates[i] for i, _, _ in DOM_SWITCH]
    rho = {dates[i]: PREM[new] / PREM[old] for i, old, new in DOM_SWITCH}
    return dates, x0, months, roll_dates, dates[big_day], rho


def synth_snapshots(dates, x0, rho, plan):
    """按计划合成逐日快照。plan: (layer, open_idx, add_idx, reduce_idx, close_idx, q1, q2)"""
    rows = []
    for (layer, i_open, i_add, i_red, i_close, q1, q2) in plan:
        avg = None
        qty = 0
        for i in range(i_open, i_close):  # 收盘平仓 → 平仓日不再有持仓行
            d = dates[i]
            px = float(x0.iloc[i])
            if avg is None:
                avg, qty = px, q1
            else:
                avg *= rho.get(d, 1.0)      # 换月：平均价随合约价差重定基
                if i == i_add:
                    avg = (qty * avg + q2 * px) / (qty + q2)
                    qty = q1 + q2
                elif i == i_red:
                    qty = q1
            rows.append((d, "SYN", layer, 1, qty, avg))
    return pd.DataFrame(rows, columns=["date", "code", "layer", "dir", "qty", "avg_price"])


def ledger_from_trades(trades, dates, close, mult, roll_dates):
    """独立路径：现金 + 持仓市值 记账（换月日按 0 盈亏调整现金）。"""
    by_day = {d: [] for d in dates}
    for d, q, px in trades:
        by_day[d].append((q, px))
    cash, pos, prev = 0.0, 0, None
    eq = {}
    for d in dates:
        px = float(close.loc[d])
        # 换月日：合约价差会让市值凭空跳一截，用现金抵销（= 当日盈亏置 0）
        if prev is not None and pos and d in roll_dates:
            cash -= pos * mult * (px - prev)
        for q, p in by_day[d]:
            cash -= q * mult * p
            pos += q
        eq[d] = cash + pos * px * mult
        prev = px
    return pd.Series(eq)


def main():
    dates, x0, months, roll_dates, big, rho = synth_market()
    print("合成市场: %d 天, 真换月 %s, 真实大行情 %s" % (len(dates), roll_dates, big))

    precise = detect_rolls_precise(x0, months)
    naive = detect_rolls_naive(x0, min_jump=0.05)
    print("\n[1] 分月匹配（硬证据）:", list(precise["date"]))
    print("    跳空>=5% 兜底   :", list(naive["date"]))
    true = set(roll_dates)
    print("    兜底法 误报=%s 漏报=%s" % (sorted(set(naive["date"]) - true), sorted(true - set(naive["date"]))))

    r = x0.pct_change().dropna()
    r_z = zero_on_roll(r, precise["date"])
    print("\n[2] 换月日收益置 0：累计 %.2f%% → %.2f%%" % (
        (np.prod(1 + r) - 1) * 100, (np.prod(1 + r_z) - 1) * 100))

    close = pd.DataFrame({"SYN": x0})
    close.index.name = "date"

    plan = [(1, 5, 20, 120, 130, 2, 2), (2, 30, 60, 250, 300, 1, 1)]
    snaps = synth_snapshots(dates, x0, rho, plan)

    rr = detect_roll_ratio_from_snapshots(snaps)
    print("\n[3] 从快照反推换月日:", sorted(k[1] for k in rr), "比例:",
          [round(v, 4) for _, v in sorted(rr.items(), key=lambda kv: kv[0][1])])

    rebuilt = rebuild_daily_pnl(snaps, close, MULT, rr)
    print("    重建事件行数 %d, 总盈亏 %.0f" % (len(rebuilt), rebuilt["pnl"].sum()))
    print(rebuilt.head(4).to_string(index=False))

    trades = []
    for (_layer, i_open, i_add, i_red, i_close, q1, q2) in plan:
        trades.append((dates[i_open], q1, float(x0.iloc[i_open])))
        trades.append((dates[i_add], q2, float(x0.iloc[i_add])))
        trades.append((dates[i_red], -q2, float(x0.iloc[i_red])))
        trades.append((dates[i_close], -q1, float(x0.iloc[i_close])))
    base = 1_000_000.0
    led = ledger_from_trades(trades, dates, x0, MULT["SYN"], set(roll_dates)) + base
    rec = reconcile(rebuilt, led, initial_equity=base)
    print("\n[4] 对账: max_abs_diff=%.6f  max_rel_diff=%.3e  final_rel=%.3e" % (
        rec["max_abs_diff"], rec["max_rel_diff"], rec["final_rel_diff"]))

    sh = attach_hold_days(snaps)
    ld = layer_day_pnl(sh, rebuilt, close)
    print("\n[5] 按层（layer）:")
    print(summarize(ld, "layer").round(1).to_string())
    print("\n    按持仓天数(第N个持有日):")
    print(summarize(ld, "hold_day").round(1).to_string())


if __name__ == "__main__":
    main()

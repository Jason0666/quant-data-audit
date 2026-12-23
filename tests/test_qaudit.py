# -*- coding: utf-8 -*-
"""单测：换月识别、置 0、快照重建与对账。"""
import numpy as np
import pandas as pd

import demo
from qaudit.attribution import attach_hold_days, layer_day_pnl, summarize
from qaudit.reconcile import (
    detect_roll_ratio_from_snapshots,
    rebuild_daily_pnl,
    reconcile,
)
from qaudit.roll import detect_rolls_naive, detect_rolls_precise, zero_on_roll


def _market():
    return demo.synth_market()


def test_precise_recovers_all_rolls():
    dates, x0, months, roll_dates, big, rho = _market()
    got = list(detect_rolls_precise(x0, months)["date"])
    assert got == roll_dates


def test_naive_has_false_positive_and_miss():
    dates, x0, months, roll_dates, big, rho = _market()
    got = set(detect_rolls_naive(x0, min_jump=0.05)["date"])
    assert big in got                     # 真实大行情被误判
    assert roll_dates[0] not in got       # 小幅换月被漏掉


def test_zero_on_roll_only_touches_roll_days():
    idx = pd.bdate_range("2024-01-01", periods=10).strftime("%Y-%m-%d")
    r = pd.Series(0.01, index=idx)
    out = zero_on_roll(r, [idx[3], idx[7]])
    assert out.loc[idx[3]] == 0 and out.loc[idx[7]] == 0
    assert (out.drop([idx[3], idx[7]]) == 0.01).all()


def test_roll_ratio_from_snapshots():
    dates, x0, months, roll_dates, big, rho = _market()
    snaps = demo.synth_snapshots(dates, x0, rho, [(1, 5, 20, 120, 310, 2, 2)])
    rr = detect_roll_ratio_from_snapshots(snaps)
    assert sorted(k[1] for k in rr) == roll_dates
    for d in roll_dates:
        assert abs(rr[("SYN", d)] - rho[d]) < 1e-9


def test_rebuild_reconciles_to_ledger():
    dates, x0, months, roll_dates, big, rho = _market()
    plan = [(1, 5, 20, 120, 130, 2, 2), (2, 30, 60, 250, 300, 1, 1)]
    snaps = demo.synth_snapshots(dates, x0, rho, plan)
    close = pd.DataFrame({"SYN": x0})
    close.index.name = "date"
    rebuilt = rebuild_daily_pnl(snaps, close, demo.MULT,
                                detect_roll_ratio_from_snapshots(snaps))
    trades = []
    for (_l, o, a, rd, c, q1, q2) in plan:
        trades += [(dates[o], q1, float(x0.iloc[o])),
                   (dates[a], q2, float(x0.iloc[a])),
                   (dates[rd], -q2, float(x0.iloc[rd])),
                   (dates[c], -q1, float(x0.iloc[c]))]
    base = 1_000_000.0
    led = demo.ledger_from_trades(trades, dates, x0, demo.MULT["SYN"], set(roll_dates)) + base
    rec = reconcile(rebuilt, led, initial_equity=base)
    assert rec["max_rel_diff"] < 1e-12
    assert rec["final_rel_diff"] < 1e-12


def test_add_price_recovered_from_weighted_average():
    """加仓日：快照只给加权均价，要用增量反推出当日成交价。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    close = pd.DataFrame({"X": [100.0, 100.0, 110.0]}, index=dates)
    snaps = pd.DataFrame([
        ("2024-01-02", "X", 1, 1, 2, 100.0),
        ("2024-01-03", "X", 1, 1, 3, 101.0),   # 加 1 手 @103 → 加权均价 101
        ("2024-01-04", "X", 1, 1, 3, 101.0),
    ], columns=["date", "code", "layer", "dir", "qty", "avg_price"])
    rb = rebuild_daily_pnl(snaps, close, {"X": 1.0})
    add = rb[rb.event == "add"].iloc[0]
    assert abs(add.pnl - (100.0 - 103.0)) < 1e-9       # 新仓 @103，当日收 100
    hold = rb[(rb.date == "2024-01-04") & (rb.event == "hold")].iloc[0]
    assert abs(hold.pnl - 3 * 10.0) < 1e-9             # 次日 3 手吃满 10 元


def test_hold_day_is_day_count_not_exit_date():
    snaps = pd.DataFrame([
        ("2024-01-02", "X", 1, 1, 1, 10.0),
        ("2024-01-03", "X", 1, 1, 1, 10.0),
        ("2024-01-04", "X", 1, 1, 1, 10.0),
    ], columns=["date", "code", "layer", "dir", "qty", "avg_price"])
    out = attach_hold_days(snaps)
    assert list(out.hold_day) == [1, 2, 3]


def test_attribution_share_sums_to_one():
    dates, x0, months, roll_dates, big, rho = _market()
    snaps = demo.synth_snapshots(dates, x0, rho, [(1, 5, 20, 120, 130, 2, 2),
                                                  (2, 30, 60, 250, 300, 1, 1)])
    close = pd.DataFrame({"SYN": x0})
    close.index.name = "date"
    rb = rebuild_daily_pnl(snaps, close, demo.MULT, detect_roll_ratio_from_snapshots(snaps))
    ld = layer_day_pnl(attach_hold_days(snaps), rb, close)
    s = summarize(ld, "layer")
    assert abs(s["pnl_share_pct"].sum() - 100.0) < 1e-9

# -*- coding: utf-8 -*-
"""把日度盈亏归到「层」和「持仓天数」上：钱是哪一层赚的、第几天赚的。

口径（与对账同一套日度盈亏，不一致就没有意义）：
  · 持仓天数 = 第 N 个持有日，**不是**出局/离场时间；
  · 层 = 同一品种同一波行情里的第 1/2/3 次建仓，由快照的 layer 标出；
  · 单层盈亏 = 当日品种盈亏 × 该层手数占当日该品种总手数的比例。
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd


def attach_hold_days(snaps: pd.DataFrame) -> pd.DataFrame:
    """给每行快照加 episode_id 与 hold_day（第 N 个持有日，从 1 起）。"""
    s = snaps.copy()
    s["date"] = s["date"].astype(str)
    s = s.sort_values(["code", "layer", "date"]).reset_index(drop=True)
    s["episode_id"] = -1
    eid = 0
    for _, g in s.groupby(["code", "layer"], sort=False):
        g = g.sort_values("date")
        prev = None
        for i, row in g.iterrows():
            new_ep = prev is None or row["dir"] != prev["dir"]
            if not new_ep:
                gap = (pd.Timestamp(row["date"]) - pd.Timestamp(prev["date"])).days
                new_ep = gap > 4
            if new_ep:
                eid += 1
                hold = 0
            hold += 1
            s.at[i, "episode_id"] = eid
            s.at[i, "hold_day"] = hold
            prev = row
    return s


def layer_day_pnl(
    snaps_with_hold: pd.DataFrame,
    rebuilt: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """把日度品种盈亏摊到「层」（按当日该品种各层手数占比）。"""
    s = snaps_with_hold.copy()
    s["date"] = s["date"].astype(str)
    s["qty_tot"] = s.groupby(["date", "code"])["qty"].transform("sum")
    s["share"] = s["qty"] / s["qty_tot"]

    day_code = rebuilt.groupby(["date", "code"])["pnl"].sum().rename("code_pnl").reset_index()
    cal = [str(d) for d in close.index]
    pos = {d: i for i, d in enumerate(cal)}
    # 第 t 日的盈亏由第 t-1 日持有的层承担
    s["trade_day"] = s["date"].map(lambda d: cal[pos[d] + 1] if d in pos and pos[d] + 1 < len(cal) else None)
    out = s.merge(day_code, left_on=["trade_day", "code"], right_on=["date", "code"],
                  how="left", suffixes=("", "_y"))
    out["pnl"] = out["code_pnl"].fillna(0.0) * out["share"]
    return out


def summarize(layer_day: pd.DataFrame, dim: str = "code", bins: Sequence[int] | None = None) -> pd.DataFrame:
    """按 dim 汇总：code / layer / hold_day。返回 days, pnl, pnl_share_pct。"""
    d = layer_day.copy()
    if dim == "hold_day":
        edges = list(bins or [0, 5, 10, 20, 40, 60, 90, 180, 10 ** 5])
        labels = [f"{edges[i] + 1}-{edges[i + 1]}" for i in range(len(edges) - 1)]
        d["_k"] = pd.cut(d["hold_day"], bins=edges, labels=labels)
        k = "_k"
    else:
        k = dim
    g = d.groupby(k, observed=False)["pnl"].agg(days="size", pnl="sum")
    g["pnl_share_pct"] = g["pnl"] / g["pnl"].sum() * 100
    return g

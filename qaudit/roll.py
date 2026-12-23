# -*- coding: utf-8 -*-
"""换月（roll）识别与换月日收益处理。

主线：期货「主力连续」合约在换月日把新旧合约价格直接接在一起，跳空被当成
当日涨跌。修它有三条路，本模块走的是第三条：

1. 价格后复权 —— 实测会把 15 年累计涨幅指数级放大，已弃用（见 README）；
2. 按跳空幅度判换月 —— 与真实大行情无法区分，精确率很低；
3. **标记 + 换月日收益率置 0**，或者用分月合约做**硬证据**匹配。

本模块提供：
    detect_rolls_precise   分月合约收盘价匹配（硬证据，低误报）
    detect_rolls_naive     跳空阈值法（兜底，高误报，仅在没有分月数据时用）
    zero_on_roll           把换月日的日收益置 0
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

PRICE_TOL = 1e-6


def _match_contract(x0_close: float, month_row: pd.Series, rtol: float = PRICE_TOL) -> Optional[str]:
    """找出收盘价与主力连续 X0 相同的那个分月合约代码。

    为什么能这么判：主力连续合约本来就是「当前主力合约的价格序列」，
    它当日收盘价必然等于当日某个分月合约的收盘价。这是硬证据，不依赖
    成交量形态或跳空幅度。
    """
    if not np.isfinite(x0_close):
        return None
    diffs = (month_row.astype(float) - x0_close).abs()
    diffs = diffs[diffs.notna()]
    if diffs.empty:
        return None
    code = diffs.idxmin()
    if diffs.min() <= max(rtol, abs(x0_close) * rtol):
        return str(code)
    return None


def detect_rolls_precise(x0_close: pd.Series, months: pd.DataFrame) -> pd.DataFrame:
    """用分月合约收盘价匹配识别换月日。

    Args:
        x0_close: index=日期（升序 str），values=主力连续收盘价。
        months: index=日期，columns=分月合约代码，values=收盘价（缺值为 NaN）。

    Returns:
        DataFrame(date, old_contract, new_contract, jump)
        jump = x0_close 在换月日的日收益率（= 新旧合约价差）。
        匹配不到分月合约的日期不参与比较（"判不了"  !=  "不是换月"）。
    """
    rows = []
    prev_code = None
    prev_date = None
    for date, px in x0_close.items():
        if date not in months.index:
            continue
        code = _match_contract(px, months.loc[date])
        if code is None:
            # 判不了：不推翻也不推进，留给下一天
            continue
        if prev_code is not None and code != prev_code:
            prev_px = x0_close.get(prev_date)
            jump = float(px / prev_px - 1.0) if prev_px else np.nan
            rows.append((str(date), prev_code, code, jump))
        prev_code, prev_date = code, date
    return pd.DataFrame(rows, columns=["date", "old_contract", "new_contract", "jump"])


def detect_rolls_naive(close: pd.Series, *, min_jump: float = 0.05) -> pd.DataFrame:
    """跳空阈值法：|日收益| >= min_jump 即判为换月。

    仅在没有分月数据时兜底。缺陷是结构性的：真实大行情（政策/供需冲击）
    与换月的跳空形态一样，无法用幅度区分。README 里有实测精确率。
    """
    r = close.pct_change()
    hit = r[r.abs() >= min_jump]
    return pd.DataFrame({
        "date": hit.index.astype(str),
        "jump": hit.values,
        "ret": hit.values,
    })


def zero_on_roll(returns: pd.Series, roll_dates: Iterable) -> pd.Series:
    """把换月日的日收益置 0，其余不动。

    为什么不用复权：置 0 没有累计效应 —— 误判的代价只是少算一天收益；
    复权会把一次误判放大成永久的水平位移。原始价格原样保留，用于算
    保证金 / 手数 / ATR（ATR 本来就是波动度量）。

    注意：只对「乘数连续作用于净值」的场景成立；不要拿置 0 后的收益去
    重建价格水平。
    """
    out = returns.copy()
    wanted = {str(d) for d in roll_dates}
    mask = out.index.astype(str).isin(wanted)
    out.loc[mask] = 0.0
    return out

"""
Step 1: 预计算 P3 网络中心度排名池，保存到中间文件
"""
from __future__ import annotations

import logging
import sys
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent.parent / "trend_system" / "src"
sys.path.insert(0, str(SRC))

from trend_system.data.arctic_db import get_arctic
from trend_system.config import TrendConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("precompute_p3_pools")

SECTOR_CODES: dict[int, str] = {
    880670: "光通信", 880703: "人形机器人", 880656: "CPO概念",
    880685: "液冷服务器", 881319: "半导体", 880669: "算力租赁",
    880607: "东数西算", 880964: "特高压", 880546: "卫星导航",
    880661: "6G概念", 880548: "商业航天", 880635: "先进封装",
    880672: "存储芯片", 880753: "绿色电力", 881268: "电网设备",
    880588: "MLCC概念", 880492: "被动元件", 880734: "工业气体",
    880547: "玻璃基板", 881071: "工业金属",
}
CORR_WINDOW = 60
MIN_OBS = int(CORR_WINDOW * 0.7)
TOP_RATIO = 0.20
BACKTEST_START = date(2026, 1, 5)
BACKTEST_END = date(2026, 6, 10)


def get_trade_dates() -> list[date]:
    cfg = TrendConfig.get_instance()
    ac = get_arctic(cfg)
    lib = ac["index_daily"]
    df = lib.read("sh000001").data
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= pd.Timestamp(BACKTEST_START)) &
            (df["date"] <= pd.Timestamp(BACKTEST_END))]
    dates = sorted(df["date"].dt.date.unique().tolist())
    logger.info("交易日: %d 天 (%s ~ %s)", len(dates), dates[0], dates[-1])
    return dates


def compute_p3_pools(ac, trade_dates: list[date]):
    snapshot_dates = trade_dates[::20]
    if trade_dates[-1] not in snapshot_dates:
        snapshot_dates.append(trade_dates[-1])
    logger.info("P3 快照日期: %d 个", len(snapshot_dates))

    lib_boards = ac["boards"]
    sb = lib_boards.read("stock_boards").data
    sector_stocks_raw: dict[int, list[str]] = {}
    for code in SECTOR_CODES:
        mask = sb["board_code"] == code
        stocks = sb.loc[mask, "symbol"].unique().tolist()
        if stocks:
            sector_stocks_raw[code] = stocks

    pools: dict[date, pd.DataFrame] = {}

    for snap_date in snapshot_dates:
        date_str = snap_date.isoformat()
        logger.info("计算 P3 快照 %s ...", date_str)

        lib = ac["daily_bfq"]
        syms = lib.list_symbols()
        all_ret_list = []
        for sym in syms:
            try:
                df = lib.read(sym).data
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date")
                if len(df) < CORR_WINDOW + 10:
                    continue
                df = df[df["date"] <= pd.Timestamp(date_str)].copy()
                if len(df) < CORR_WINDOW:
                    continue
                df["ret"] = df["close"].pct_change().fillna(0)
                s = df.set_index("date")["ret"].rename(sym)
                all_ret_list.append(s)
            except Exception:
                continue

        if not all_ret_list:
            pools[snap_date] = pd.DataFrame()
            continue

        all_ret = pd.concat(all_ret_list, axis=1)
        logger.info("  收益矩阵: %s", all_ret.shape)

        sector_returns: dict[int, pd.Series] = {}
        for code, stocks in sector_stocks_raw.items():
            available = [s for s in stocks if s in all_ret.columns]
            if len(available) < 5:
                continue
            sector_returns[code] = all_ret[available].mean(axis=1)

        sym_to_sectors: dict[str, set[int]] = {}
        for code, stocks in sector_stocks_raw.items():
            if code not in sector_returns:
                continue
            for s in stocks:
                if s in all_ret.columns:
                    sym_to_sectors.setdefault(s, set()).add(code)

        centrality: dict[str, float] = {}
        for sym in all_ret.columns:
            stock_series = all_ret[sym]
            if stock_series.isna().sum() > len(stock_series) * 0.3:
                continue
            owned = sym_to_sectors.get(sym)
            if not owned:
                centrality[sym] = 0.0
                continue
            corr_vals = []
            for code in owned:
                sec_ret = sector_returns.get(code)
                if sec_ret is None:
                    continue
                common = pd.concat(
                    [stock_series.rename("stk"), sec_ret.rename("sec")], axis=1
                ).dropna()
                if len(common) < MIN_OBS:
                    continue
                recent = common.iloc[-CORR_WINDOW:]
                c = recent["stk"].corr(recent["sec"])
                if not np.isnan(c):
                    corr_vals.append(c)
            centrality[sym] = np.mean(corr_vals) * len(corr_vals) if corr_vals else 0.0

        if not centrality:
            pools[snap_date] = pd.DataFrame()
            continue

        scores_df = pd.DataFrame(
            [(k, v) for k, v in centrality.items()],
            columns=["symbol", "centrality"],
        ).sort_values("centrality", ascending=False).reset_index(drop=True)

        cutoff = max(1, int(len(scores_df) * TOP_RATIO))
        top_df = scores_df.head(cutoff).copy()
        top_df["rank"] = range(1, len(top_df) + 1)
        top_df["snapshot_date"] = snap_date.isoformat()
        pools[snap_date] = top_df
        logger.info("  前20%%: %d 只, 中心度 [%.4f, %.4f]",
                    len(top_df), top_df["centrality"].min(), top_df["centrality"].max())

    return pools, snapshot_dates


def main():
    cfg = TrendConfig.get_instance()
    ac = get_arctic(cfg)
    trade_dates = get_trade_dates()
    pools, snap_dates = compute_p3_pools(ac, trade_dates)

    out = Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)

    # 保存快照日期
    import json
    with open(out / "p3_snapshot_dates.json", "w") as f:
        json.dumps([d.isoformat() for d in snap_dates])

    # 保存所有池为 CSV（加 snapshot_date 列）
    rows = []
    for snap_date, pdf in pools.items():
        if pdf.empty:
            continue
        pdf["snapshot_date"] = snap_date.isoformat()
        rows.append(pdf)
    if rows:
        all_pools = pd.concat(rows, ignore_index=True)
        all_pools.to_csv(out / "p3_pools_2026h1.csv", index=False)
        logger.info("已保存 %d 行池数据到 p3_pools_2026h1.csv", len(all_pools))
    print("P3_POOLS_DONE")


if __name__ == "__main__":
    main()

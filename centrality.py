"""P3 网络中心度计算 — 独立版

核心逻辑:
  1. 从 daily_bfq 加载全 A 股票日收益
  2. 计算 20 个板块的等权指数日收益
  3. 对每只股票，计算与其所属板块的 60 日滚动相关性均值 × 所属板块数
  4. 取前 20% 作为排名池

本模块不依赖 trend_system 任何模块。
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from p3_system.config import P3Config
from p3_system.data import (
    load_sector_constituents,
    load_stock_returns,
)

logger = logging.getLogger(__name__)


def compute_centrality_pool(
    cfg: P3Config,
    trade_date: date | None = None,
    output_path: str | None = None,
    top_ratio: float | None = None,
) -> pd.DataFrame:
    """计算中心度排名池并写入 CSV

    Args:
        cfg: P3Config
        trade_date: 计算截止日期（默认上一个交易日）
        output_path: 输出路径（默认 cfg.ranking_pool_path）
        top_ratio: 取排名前多少比例（默认 cfg.top_ratio）

    Returns:
        排名 DataFrame: symbol, centrality, rank, rank_pct, confidence, computed_date
    """
    if trade_date is None:
        trade_date = date.today() - timedelta(days=1)
    date_str = trade_date.isoformat()
    top_ratio = top_ratio or cfg.top_ratio

    logger.info("P3 中心度计算: 截止 %s", date_str)

    # Step 1: 加载数据
    stock_ret = load_stock_returns(cfg, date_str)
    sector_stocks = load_sector_constituents(cfg)

    # Step 2: 构建全市场收益矩阵
    ret_dfs: list[pd.Series] = []
    for sym, df in stock_ret.items():
        s = df.set_index("date")["ret"].rename(sym)
        ret_dfs.append(s)

    if not ret_dfs:
        logger.warning("P3 无股票收益数据")
        return pd.DataFrame()

    all_ret = pd.concat(ret_dfs, axis=1)
    logger.info("P3 收益矩阵: %s", all_ret.shape)

    # Step 3: 计算板块等权收益
    sector_returns: dict[int, pd.Series] = {}
    for code, stocks in sector_stocks.items():
        available = [s for s in stocks if s in all_ret.columns]
        if len(available) < 5:
            continue
        sector_returns[code] = all_ret[available].mean(axis=1)

    # Step 4: 反向映射: symbol → 所属板块集合
    symbol_to_sectors: dict[str, set[int]] = {}
    for code, stocks in sector_stocks.items():
        if code not in sector_returns:
            continue
        for sym in stocks:
            if sym in all_ret.columns:
                symbol_to_sectors.setdefault(sym, set()).add(code)

    # Step 5: 计算每只股票的中心度
    # 中心度 = mean(与所属板块的60日相关性) × 所属板块数
    centrality_scores: dict[str, float] = {}
    win = cfg.corr_window
    min_obs = cfg.min_obs

    for sym in all_ret.columns:
        stock_series = all_ret[sym]
        if stock_series.isna().sum() > len(stock_series) * 0.3:
            continue

        owned_codes = symbol_to_sectors.get(sym)
        if not owned_codes:
            centrality_scores[sym] = 0.0
            continue

        corr_values: list[float] = []
        for code in owned_codes:
            sec_ret = sector_returns.get(code)
            if sec_ret is None:
                continue
            common = pd.concat(
                [stock_series.rename("stock"), sec_ret.rename("sector")],
                axis=1,
            ).dropna()
            if len(common) < min_obs:
                continue
            recent = common.iloc[-win:]
            corr = recent["stock"].corr(recent["sector"])
            if not np.isnan(corr):
                corr_values.append(corr)

        centrality_scores[sym] = (
            np.mean(corr_values) * len(corr_values) if corr_values else 0.0
        )

    if not centrality_scores:
        logger.warning("P3 无可用的中心度评分")
        return pd.DataFrame()

    # Step 6: 排序 → 取前 top_ratio
    scores_df = pd.DataFrame(
        [(k, v) for k, v in centrality_scores.items()],
        columns=["symbol", "centrality"],
    )
    scores_df = scores_df.sort_values("centrality", ascending=False).reset_index(drop=True)
    scores_df["rank"] = range(1, len(scores_df) + 1)
    scores_df["rank_pct"] = scores_df["rank"] / len(scores_df)
    scores_df["confidence"] = 1.0 - scores_df["rank_pct"]

    cutoff = max(1, int(len(scores_df) * top_ratio))
    top_df = scores_df.head(cutoff).copy()
    top_df["computed_date"] = date_str

    # 写入 CSV
    out_path = output_path or cfg.ranking_pool_path
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    top_df.to_csv(out_path, index=False)
    logger.info(
        "P3 排名池: %d 只股票 → %s (前 %.0f%%)",
        len(top_df), out_path, top_ratio * 100,
    )

    return top_df


def load_centrality_scores(
    path: str | None = None,
) -> dict[str, float]:
    """读取中心度排名池，返回 {symbol: confidence} 字典

    Args:
        path: CSV 路径（默认 data/p3_ranking_pool.csv）

    Returns:
        symbol → 置信度 [0, 1] 的映射
    """
    path = path or "data/p3_ranking_pool.csv"
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        logger.warning("P3 排名池不存在: %s", path)
        return {}

    scores: dict[str, float] = {}
    for _, row in df.iterrows():
        scores[str(row["symbol"])] = float(row.get("confidence", 0.0))
    return scores


def get_p3_confidence(
    symbols: list[str],
    scores: dict[str, float] | None = None,
) -> dict[str, float]:
    """获取一批股票的 P3 中心度置信度

    Args:
        symbols: 股票代码列表
        scores: 可选，预加载的得分

    Returns:
        {symbol: confidence} — 不在池中的股票置信度=0.0
    """
    if scores is None:
        scores = load_centrality_scores()
    return {sym: scores.get(sym, 0.0) for sym in symbols}

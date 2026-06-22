"""P3 数据加载模块 — 只读 ArcticDB daily_bfq + boards"""
from __future__ import annotations

import logging
from datetime import date, datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from arcticdb import Arctic
from arcticdb.version_store.library import Library

from p3_system.config import P3Config

logger = logging.getLogger(__name__)


# ── ArcticDB 连接 ─────────────────────────────────────────


def get_arctic(cfg: P3Config) -> Arctic:
    """获取 ArcticDB 连接（单例 per process，lru_cache 自动处理）"""
    return Arctic(cfg.arcticdb_uri)


def get_library(uri: str, name: str) -> Library:
    """获取指定库的句柄"""
    ac = Arctic(uri)
    return ac.get_library(name)


@lru_cache(maxsize=1)
def get_arctic_cached(uri: str) -> Arctic:
    """缓存的 ArcticDB 连接"""
    return Arctic(uri)


# ── 交易日序列 ─────────────────────────────────────────


def load_trade_dates(
    cfg: P3Config,
    start: date | None = None,
    end: date | None = None,
) -> list[date]:
    """从 index_daily 加载交易日序列

    Args:
        cfg: P3Config
        start: 起始日期（默认 backtest_start）
        end: 截止日期（默认 backtest_end）

    Returns:
        交易日 date 列表，升序
    """
    start = start or cfg.backtest_start
    end = end or cfg.backtest_end

    lib = get_library(cfg.arcticdb_uri, "index_daily")
    df = lib.read("sh000001").data
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    dates = sorted(df["date"].dt.date.unique().tolist())
    return dates


# ── 股票日收益 ────────────────────────────────────────


def load_stock_returns(
    cfg: P3Config,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """从 daily_bfq 加载全 A 股票日收益

    Args:
        cfg: P3Config
        end_date: 截止日期 YYYY-MM-DD（可选）

    Returns:
        {symbol: DataFrame(date, ret)}
    """
    lib = get_library(cfg.arcticdb_uri, "daily_bfq")
    syms = lib.list_symbols()
    results: dict[str, pd.DataFrame] = {}

    for sym in syms:
        try:
            df = lib.read(sym).data
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date")
            if end_date:
                df = df[df["date"] <= pd.Timestamp(end_date)].copy()
            if len(df) < cfg.corr_window + 10:
                continue
            df["ret"] = df["close"].pct_change().fillna(0)
            results[sym] = df[["date", "ret"]].copy()
        except Exception:
            continue

    logger.info("P3 加载股票收益: %d 只", len(results))
    return results


# ── 板块成分股 ────────────────────────────────────────


def load_sector_constituents(
    cfg: P3Config,
) -> dict[int, list[str]]:
    """从 boards.stock_boards 获取板块成分股

    Args:
        cfg: P3Config

    Returns:
        {board_code: [symbol, ...]}
    """
    lib = get_library(cfg.arcticdb_uri, "boards")
    sb = lib.read("stock_boards").data
    sector_stocks: dict[int, list[str]] = {}
    for code in cfg.sector_codes:
        mask = sb["board_code"] == code
        stocks = sb.loc[mask, "symbol"].unique().tolist()
        if stocks:
            sector_stocks[code] = stocks
    return sector_stocks


# ── 个股价格查询 ─────────────────────────────────────


def load_price(
    cfg: P3Config,
    symbol: str,
    trade_date: date,
) -> float | None:
    """获取某只股票在特定交易日的收盘价

    Args:
        cfg: P3Config
        symbol: 股票代码
        trade_date: 交易日

    Returns:
        收盘价，查询失败返回 None
    """
    lib = get_library(cfg.arcticdb_uri, "daily_bfq")
    try:
        df = lib.read(symbol).data
        df["date"] = pd.to_datetime(df["date"])
        row = df[df["date"] == pd.Timestamp(trade_date)]
        if row.empty:
            return None
        return float(row["close"].iloc[0])
    except Exception:
        return None


# ── GARCH 条件波动率 ─────────────────────────────────────


# GARCH(1,1) 固定参数（来自上证指数 MLE 拟合，2026-06-21）
_GARCH_OMEGA: float = 0.03054319148826274
_GARCH_ALPHA: float = 0.08
_GARCH_BETA: float = 0.90

# LRU 缓存防止重复加载
_garch_vol_cache: dict[date, float] | None = None


def _compute_garch_vol_series(end_date: date) -> dict[date, float]:
    """一次性计算截至 end_date 的所有交易日条件波动率

    使用 GARCH(1,1) 对上证指数日收益率(百分比)做递归：
      sigma2(t) = omega + alpha * eps2(t-1) + beta * sigma2(t-1)

    返回 {date: 日波动率(小数)}，如 0.0098 表示 0.98%
    """
    uri = "lmdb:///home/hermes/quant_data"
    lib = get_library(uri, "index_daily")
    df = lib.read("sh000001").data
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # 收益率百分比
    rets = df["close"].pct_change().fillna(0).values * 100.0

    omega, alpha, beta = _GARCH_OMEGA, _GARCH_ALPHA, _GARCH_BETA
    init_var = float(np.var(rets, ddof=1))

    n = len(rets)
    sigma2 = init_var
    result: dict[date, float] = {}
    for i in range(n):
        if i > 0:
            sigma2 = omega + alpha * rets[i - 1] ** 2 + beta * sigma2
        cond_vol_pct = float(np.sqrt(max(sigma2, 1e-12)))  # 日波动率(百分比)
        cond_vol_dec = cond_vol_pct / 100.0  # 转小数
        d = df["date"].iloc[i].date()
        result[d] = cond_vol_dec

    return result


def get_garch_vol(trade_date: date) -> float:
    """获取指定交易日的 GARCH 条件波动率(小数形式)

    Args:
        trade_date: 交易日

    Returns:
        日波动率(小数)，如 0.0098 = 0.98%。首次调用会计算全序列。
    """
    global _garch_vol_cache
    if _garch_vol_cache is None:
        _garch_vol_cache = _compute_garch_vol_series(trade_date)

    # 如果当天不在缓存中（数据未到），用最近一天
    if trade_date in _garch_vol_cache:
        return _garch_vol_cache[trade_date]

    valid_dates = [d for d in sorted(_garch_vol_cache.keys()) if d <= trade_date]
    return _garch_vol_cache[valid_dates[-1]] if valid_dates else 0.01

"""P3 状态持久化 — ArcticDB p3_checkpoint 独立库

3 张表:
  - state_snapshot: 日维度 NAV/现金/持仓数
  - position_detail: 持仓明细
  - trade_log: 交易记录
  - checkpoint_marker: 写入完成标记
"""

from __future__ import annotations

import json
import logging
from datetime import date
from typing import Any

import pandas as pd
from arcticdb import Arctic

from p3_system.config import P3Config

logger = logging.getLogger(__name__)

# ── 库名 ────────────────────────────────────────────
CHECKPOINT_LIB = "p3_checkpoint"
STATE_TABLE = "state_snapshot"
POSITION_TABLE = "position_detail"
TRADE_LOG_TABLE = "trade_log"
MARKER_TABLE = "checkpoint_marker"


def _get_lib(cfg: P3Config):
    """获取或创建 p3_checkpoint 库"""
    ac = Arctic(cfg.arcticdb_uri)
    try:
        lib = ac.get_library(CHECKPOINT_LIB)
    except Exception:
        lib = ac.create_library(CHECKPOINT_LIB)
    return lib


# ── 状态数据结构 ─────────────────────────────────────


def make_state_row(
    trade_date: date,
    nav: float,
    cash: float,
    position_count: int,
) -> dict[str, Any]:
    return {
        "date": trade_date.isoformat(),
        "nav": round(nav, 6),
        "cash": round(cash, 6),
        "position_count": position_count,
    }


def make_position_row(
    trade_date: date,
    symbol: str,
    entry_date: date,
    entry_price: float,
    cost: float,
    current_price: float | None = None,
    pnl_pct: float | None = None,
) -> dict[str, Any]:
    return {
        "date": trade_date.isoformat(),
        "symbol": symbol,
        "entry_date": entry_date.isoformat(),
        "entry_price": round(entry_price, 4),
        "cost": round(cost, 6),
        "current_price": round(current_price, 4) if current_price is not None else None,
        "pnl_pct": round(pnl_pct, 4) if pnl_pct is not None else None,
    }


def make_trade_row(
    trade_date: date,
    symbol: str,
    action: str,       # "buy" | "sell"
    price: float,
    reason: str,
    pnl_pct: float = 0.0,
    hold_days: int = 0,
) -> dict[str, Any]:
    return {
        "date": trade_date.isoformat(),
        "symbol": symbol,
        "action": action,
        "price": round(price, 4),
        "reason": reason,
        "pnl_pct": round(pnl_pct, 4),
        "hold_days": hold_days,
    }


# ── 写入 ────────────────────────────────────────────


def _verify_checkpoint(
    lib: Library,
    date_str: str,
    expected_nav: float,
    expected_cash: float,
    expected_pos_count: int,
) -> None:
    """写入后校验：立即读取并对比关键字段

    Args:
        lib: ArcticDB 库
        date_str: 日期字符串 YYYY-MM-DD
        expected_nav: 期望 NAV
        expected_cash: 期望现金
        expected_pos_count: 期望持仓数

    Raises:
        RuntimeError: 校验失败时抛出，阻止标记完成
    """
    try:
        # 读取 state_snapshot
        snap_df = lib.read(STATE_TABLE).data
        snap_df["date"] = pd.to_datetime(snap_df["date"]).dt.date
        target = date.fromisoformat(date_str)
        row = snap_df[snap_df["date"] == target]
        if row.empty:
            raise RuntimeError(
                f"checkpoint 校验失败: {date_str} state_snapshot 不存在"
            )
        row = row.iloc[-1]

        nav_ok = abs(float(row["nav"]) - expected_nav) < 0.0001
        cash_ok = abs(float(row["cash"]) - expected_cash) < 0.0001
        pos_ok = int(row["position_count"]) == expected_pos_count

        if not (nav_ok and cash_ok and pos_ok):
            raise RuntimeError(
                f"checkpoint 校验失败: {date_str} "
                f"nav={float(row['nav']):.4f}(期望{expected_nav:.4f}) "
                f"cash={float(row['cash']):.4f}(期望{expected_cash:.4f}) "
                f"pos={int(row['position_count'])}(期望{expected_pos_count})"
            )
        logger.debug("checkpoint 校验通过: %s", date_str)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"checkpoint 校验异常: {date_str} {e}"
        ) from e


def save_state(
    cfg: P3Config,
    trade_date: date,
    nav: float,
    cash: float,
    positions: list[dict[str, Any]],
    trade_log_entries: list[dict[str, Any]],
) -> None:
    """保存每日状态

    Args:
        cfg: P3Config
        trade_date: 交易日
        nav: 净值
        cash: 现金
        positions: 持仓列表（每个元素是 make_position_row 的输出）
        trade_log_entries: 当日交易记录列表
    """
    lib = _get_lib(cfg)
    date_str = trade_date.isoformat()

    # 标记开始写入
    marker_df = pd.DataFrame(
        [{"date": date_str, "status": "writing"}],
    )
    lib.write(MARKER_TABLE, marker_df)

    # state_snapshot (append)
    state_row = make_state_row(trade_date, nav, cash, len(positions))
    try:
        existing = lib.read(STATE_TABLE).data
        new_df = pd.concat(
            [existing, pd.DataFrame([state_row])],
            ignore_index=True,
        )
    except Exception:
        new_df = pd.DataFrame([state_row])
    lib.write(STATE_TABLE, new_df)

    # position_detail (替换当日行，保留历史)
    try:
        existing_pos = lib.read(POSITION_TABLE).data
        # 去掉当日旧行
        existing_pos = existing_pos[existing_pos["date"] != date_str]
        if not positions:
            new_pos_df = existing_pos
        else:
            new_pos_df = pd.concat(
                [existing_pos, pd.DataFrame(positions)],
                ignore_index=True,
            )
    except Exception:
        new_pos_df = pd.DataFrame(positions) if positions else pd.DataFrame()

    if not new_pos_df.empty:
        lib.write(POSITION_TABLE, new_pos_df)
    elif not positions:
        # 空仓日也保留一条记录（不含持仓明细）
        pass

    # trade_log (append)
    if trade_log_entries:
        trade_df = pd.DataFrame(trade_log_entries)
        try:
            existing_trade = lib.read(TRADE_LOG_TABLE).data
            trade_df = pd.concat(
                [existing_trade, trade_df],
                ignore_index=True,
            )
        except Exception:
            pass
        lib.write(TRADE_LOG_TABLE, trade_df)

    # ── 写入后校验 ──
    _verify_checkpoint(lib, date_str, nav, cash, len(positions))

    # 标记完成
    marker_df = pd.DataFrame(
        [{"date": date_str, "status": "complete"}],
    )
    lib.write(MARKER_TABLE, marker_df)

    logger.info("P3 checkpoint 已保存: %s NAV=%.4f", date_str, nav)


# ── 读取 ────────────────────────────────────────────


def load_latest_state(
    cfg: P3Config,
) -> dict[str, Any] | None:
    """读取最新有效的 checkpoint 状态

    Returns:
        {
            "trade_date": date,
            "nav": float,
            "cash": float,
            "positions": {symbol: {...}},
        }
        无有效状态时返回 None
    """
    lib = _get_lib(cfg)

    # 读取 marker 确认最新完成的状态
    try:
        marker_df = lib.read(MARKER_TABLE).data
        complete = marker_df[marker_df["status"] == "complete"]
        if complete.empty:
            return None
        latest_row = complete.sort_values("date").iloc[-1]
        latest_date_str = str(latest_row["date"])
        latest_date = date.fromisoformat(latest_date_str)
    except Exception:
        return None

    # 读取 state_snapshot
    try:
        snap_df = lib.read(STATE_TABLE).data
        snap_df["date"] = pd.to_datetime(snap_df["date"]).dt.date
        snap = snap_df[snap_df["date"] == latest_date]
        if snap.empty:
            return None
        snap_row = snap.iloc[-1]
    except Exception:
        return None

    # 读取 position_detail
    positions: dict[str, dict[str, Any]] = {}
    try:
        pos_df = lib.read(POSITION_TABLE).data
        pos_df["date"] = pd.to_datetime(pos_df["date"]).dt.date
        today_pos = pos_df[pos_df["date"] == latest_date]
        for _, row in today_pos.iterrows():
            sym = str(row["symbol"])
            positions[sym] = {
                "entry_date": date.fromisoformat(str(row["entry_date"])) if isinstance(row["entry_date"], str) else row["entry_date"].date(),
                "entry_price": float(row["entry_price"]),
                "cost": float(row["cost"]),
            }
            if pd.notna(row.get("current_price")):
                positions[sym]["current_price"] = float(row["current_price"])
    except Exception:
        pass

    return {
        "trade_date": latest_date,
        "nav": float(snap_row["nav"]),
        "cash": float(snap_row["cash"]),
        "positions": positions,
    }


def load_full_nav(cfg: P3Config) -> pd.DataFrame:
    """读取全量 NAV 序列

    Returns:
        DataFrame(date, nav)
    """
    lib = _get_lib(cfg)
    try:
        df = lib.read(STATE_TABLE).data
        df["date"] = pd.to_datetime(df["date"])
        return df[["date", "nav"]].sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def load_trade_log(cfg: P3Config) -> pd.DataFrame:
    """读取全量交易记录

    Returns:
        DataFrame
    """
    lib = _get_lib(cfg)
    try:
        return lib.read(TRADE_LOG_TABLE).data
    except Exception:
        return pd.DataFrame()

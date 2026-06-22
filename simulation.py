"""P3 日频仿真引擎 — 独立版

每日 step():
  1. 更新持仓价格、算 PnL
  2. 卖出检查（P1/P6/P2/P5 依次）
  3. 如有空余仓位，从排名池最高分补仓
  4. MTM 估值 → NAV
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import pandas as pd

from p3_system.config import P3Config
from p3_system.data import load_price, load_trade_dates, get_garch_vol

logger = logging.getLogger(__name__)


class P3Simulator:
    """P3 独立仿真引擎

    用法:
        sim = P3Simulator(cfg)
        sim.load_state()                     # 从 checkpoint 恢复
        sim.run_day(trade_date)              # 单日 step
        nav = sim.run_full(trade_dates)      # 全周期回测
    """

    def __init__(self, cfg: P3Config):
        self.cfg = cfg

        # 持仓状态: {symbol: {entry_date, entry_price, cost}}
        self.positions: dict[str, dict[str, Any]] = {}

        self.nav: float = 1.0
        self.cash: float = 1.0
        self._current_date: date | None = None
        self._nav_history: list[dict[str, Any]] = []
        self._trade_log: list[dict[str, Any]] = []
        self._garch_vols: dict[date, float] = {}  # 预计算的GARCH条件波动率

    # ── 状态管理 ────────────────────────────────────

    def load_state(self, state: dict[str, Any] | None) -> None:
        """从 checkpoint 恢复状态"""
        if state is None:
            self.nav = 1.0
            self.cash = 1.0
            self.positions = {}
            return

        self.nav = state["nav"]
        self.cash = state["cash"]
        self.positions = {
            sym: {k: v for k, v in pos.items()}
            for sym, pos in state["positions"].items()
        }
        logger.info(
            "P3 状态恢复: NAV=%.4f cash=%.4f positions=%d",
            self.nav, self.cash, len(self.positions),
        )

    def get_save_state(self) -> dict[str, Any]:
        """获取当前状态（供 checkpoint 写入）"""
        return {
            "nav": self.nav,
            "cash": self.cash,
            "positions": self.positions,
        }

    def get_positions_for_save(self) -> list[dict[str, Any]]:
        """获取持仓明细（供 checkpoint 写入）"""
        rows = []
        for sym, pos in self.positions.items():
            rows.append({
                "date": self._current_date.isoformat() if self._current_date else "",
                "symbol": sym,
                "entry_date": pos["entry_date"].isoformat(),
                "entry_price": pos["entry_price"],
                "cost": pos["cost"],
                "current_price": pos.get("_current_price"),
                "pnl_pct": pos.get("_pnl_pct"),
            })
        return rows

    def get_trade_log_for_save(self) -> list[dict[str, Any]]:
        """获取当日交易记录"""
        return list(self._trade_log)

    # ── 排名池 ──────────────────────────────────────

    def get_pool_for_date(self, pool_df: pd.DataFrame, snapshot_dates: list[date], d: date) -> pd.DataFrame:
        """获取某交易日对应的 P3 池（取最近快照）

        Args:
            pool_df: 包含 rank 的完整池（已按 symbol 索引或未索引）
            snapshot_dates: 快照日期列表（升序）
            d: 当前交易日

        Returns:
            该日适用的排名池 DataFrame
        """
        valid = [sd for sd in snapshot_dates if sd <= d]
        if not valid:
            return pd.DataFrame()
        return pool_df if pool_df is not None else pd.DataFrame()

    # ── 单日 step ────────────────────────────────────

    def run_day(
        self,
        trade_date: date,
        pool: pd.DataFrame,
    ) -> None:
        """运行一个交易日

        Args:
            trade_date: 交易日
            pool: P3 中心度排名池（前 20%，含 symbol 和 centrality）
        """
        self._current_date = trade_date
        cfg = self.cfg

        # ── 1. 更新所有持仓价格 ──
        for sym, pos in self.positions.items():
            price = load_price(cfg, sym, trade_date)
            if price is not None and price > 0:
                pos["_current_price"] = price
                pos["_pnl_pct"] = (price - pos["entry_price"]) / pos["entry_price"]
                pos["_market_value"] = pos["cost"] * (price / pos["entry_price"])

        # ── 2. 卖出检查 ──
        exit_positions: list[tuple[str, str]] = []
        for sym, pos in list(self.positions.items()):
            pnl = pos.get("_pnl_pct")
            if pnl is None:
                continue
            hold_days = (trade_date - pos["entry_date"]).days

            # P1 止损 — 动态GARCH或固定值
            if cfg.use_garch_stop:
                garch_vol = self._garch_vols.get(trade_date, 0.01)
                dyn_stop = -(garch_vol * cfg.garch_stop_multiplier)
                p1_threshold = max(dyn_stop, cfg.garch_stop_hard_cap)
            else:
                p1_threshold = cfg.p1_stop_loss
            if pnl <= p1_threshold:
                exit_positions.append((sym, "P1止损"))
                continue
            # P6 止盈
            if pnl >= cfg.p6_take_profit:
                exit_positions.append((sym, "P6止盈"))
                continue
            # P2 持有期上限
            if hold_days >= cfg.p2_hold_days:
                exit_positions.append((sym, "P2持有期"))
                continue
            # P5 持有期硬上限
            if hold_days >= cfg.p5_hold_max:
                exit_positions.append((sym, "P5硬上限"))
                continue

        # 执行卖出
        for sym, reason in exit_positions:
            pos = self.positions.pop(sym)
            mv = pos.get("_market_value", pos["cost"])
            commission = mv * cfg.commission_bp
            stamp = mv * cfg.stamp_bp
            net_cash = mv - commission - stamp
            self.cash += net_cash
            self._trade_log.append({
                "date": trade_date.isoformat(),
                "symbol": sym, "action": "sell",
                "reason": reason, "price": pos.get("_current_price", 0),
                "pnl_pct": round(pos.get("_pnl_pct", 0) * 100, 2),
                "hold_days": (trade_date - pos["entry_date"]).days,
            })

        # ── 3. 买入检查 ──
        current_count = len(self.positions)
        if current_count < cfg.max_positions and not pool.empty:
            held = set(self.positions.keys())
            candidates = pool[~pool["symbol"].isin(held)]
            if not candidates.empty:
                slots = min(cfg.max_positions - current_count, len(candidates))
                to_buy = candidates.head(slots)

                for _, row in to_buy.iterrows():
                    sym = str(row["symbol"])
                    price = load_price(cfg, sym, trade_date)
                    if price is None or price <= 0:
                        continue

                    total_asset = self.total_asset
                    cost = total_asset * cfg.max_position_pct
                    commission = cost * cfg.commission_bp
                    total_cost = cost + commission

                    if total_cost > self.cash:
                        cost = self.cash * 0.99
                        commission = cost * cfg.commission_bp
                        total_cost = cost + commission
                        if total_cost <= 0:
                            break

                    self.cash -= total_cost
                    self.positions[sym] = {
                        "entry_date": trade_date,
                        "entry_price": price,
                        "cost": cost,
                        "_current_price": price,
                        "_pnl_pct": 0.0,
                        "_market_value": cost,
                    }
                    self._trade_log.append({
                        "date": trade_date.isoformat(),
                        "symbol": sym, "action": "buy",
                        "reason": "P3选股", "price": price,
                        "pnl_pct": 0.0, "hold_days": 0,
                    })

        # ── 4. MTM 估值 → NAV ──
        self.nav = self.total_asset

    # ── 全周期回测 ───────────────────────────────────

    def run_full(
        self,
        trade_dates: list[date],
        snapshot_pools: dict[date, pd.DataFrame],
        snapshot_dates: list[date],
    ) -> pd.DataFrame:
        """全周期回测（从实验代码迁移过来的完整回测逻辑）

        Args:
            trade_dates: 交易日列表
            snapshot_pools: {快照日期: 排名池 DataFrame}
            snapshot_dates: 快照日期列表

        Returns:
            NAV 序列 DataFrame
        """
        self._nav_history = []
        self._trade_log = []

        # 预计算 GARCH 条件波动率全序列
        if self.cfg.use_garch_stop:
            self._garch_vols = {d: get_garch_vol(d) for d in trade_dates}
            logger.info("GARCH 条件波动率已预计算: %d 个交易日", len(self._garch_vols))

        for idx, d in enumerate(trade_dates):
            self._current_date = d

            if idx == 0:
                self._nav_history.append({"date": d, "nav": 1.0})
                continue

            # 获取当日排名池
            pool = pd.DataFrame()
            valid_snap = [sd for sd in snapshot_dates if sd <= d]
            if valid_snap:
                nearest = valid_snap[-1]
                pool = snapshot_pools.get(nearest, pd.DataFrame())

            self.run_day(d, pool)
            self._nav_history.append({"date": d, "nav": round(self.nav, 6)})

        return pd.DataFrame(self._nav_history)

    # ── 属性 ─────────────────────────────────────────

    @property
    def total_asset(self) -> float:
        """当前总资产 = 现金 + 持仓市值"""
        pos_value = 0.0
        for sym, pos in self.positions.items():
            price = pos.get("_current_price")
            if price is not None and price > 0:
                pos_value += pos["cost"] * (price / pos["entry_price"])
        return self.cash + pos_value


def compute_metrics(nav_df: pd.DataFrame) -> dict:
    """计算绩效指标

    Args:
        nav_df: DataFrame(date, nav)

    Returns:
        指标字典
    """
    if len(nav_df) < 2:
        return {}

    nav_df = nav_df.copy()
    nav_df["daily_ret"] = nav_df["nav"].pct_change()

    total_ret = nav_df["nav"].iloc[-1] / nav_df["nav"].iloc[0] - 1
    daily_mean = nav_df["daily_ret"].mean()
    daily_std = nav_df["daily_ret"].std()
    sharpe = daily_mean / daily_std * (252 ** 0.5) if daily_std > 0 else 0.0

    cummax = nav_df["nav"].cummax()
    drawdown = nav_df["nav"] / cummax - 1
    max_dd = drawdown.min()

    win_rate = (nav_df["daily_ret"] > 0).mean()
    calmar = total_ret / abs(max_dd) if max_dd < 0 else 0

    return {
        "total_return": round(total_ret * 100, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd * 100, 2),
        "win_rate": round(win_rate * 100, 1),
        "calmar": round(calmar, 3),
        "daily_std": round(daily_std * 100, 2),
        "trading_days": len(nav_df) - 1,
    }

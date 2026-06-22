#!/usr/bin/env python3
"""P3 每日仿真引擎 — cron 收盘后运行

用法:
    python p3_system/run_daily.py                          # 自动运行到最新交易日
    python p3_system/run_daily.py --date 2026-06-18        # 指定日期
    python p3_system/run_daily.py --full                    # 全周期回测

流程:
  1. 从 checkpoint 恢复昨日状态
  2. 读最新排名池
  3. run_day() 执行：先卖→后买→估值
  4. 保存 checkpoint
"""

from __future__ import annotations

import logging
import sys
from datetime import date, datetime

sys.path.insert(0, "/home/hermes/p3_system")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("p3_daily")


def run_single_day(cfg, trade_date: date) -> None:
    """运行单个交易日"""
    from p3_system.checkpoint import load_latest_state, save_state
    from p3_system.data import load_trade_dates
    from p3_system.centrality import load_centrality_scores
    from p3_system.simulation import P3Simulator

    # 恢复状态
    state = load_latest_state(cfg)
    last_date = state["trade_date"] if state else None

    if last_date and last_date >= trade_date:
        logger.info("交易日 %s 已处理过，跳过", trade_date.isoformat())
        return

    # 读排名池
    pool_scores = load_centrality_scores(cfg.ranking_pool_path)
    if not pool_scores:
        logger.warning("P3 排名池不存在，跳过今日仿真")
        return

    pool_df = _scores_to_pool_df(pool_scores)

    # 仿真
    sim = P3Simulator(cfg)
    sim.load_state(state)
    sim.run_day(trade_date, pool_df)

    # 保存
    save_state(
        cfg,
        trade_date,
        sim.nav,
        sim.cash,
        sim.get_positions_for_save(),
        sim.get_trade_log_for_save(),
    )

    logger.info(
        "P3 仿真完成: %s NAV=%.4f positions=%d trades=%d",
        trade_date.isoformat(), sim.nav, len(sim.positions),
        len(sim._trade_log),
    )


def run_full_backtest(cfg) -> None:
    """全周期回测（验证用）"""
    from p3_system.centrality import compute_centrality_pool
    from p3_system.data import load_trade_dates
    from p3_system.simulation import P3Simulator, compute_metrics
    from p3_system.checkpoint import load_full_nav

    logger.info("═══ P3 全周期回测 ═══")

    # Step 1: 计算 P3 池快照
    trade_dates = load_trade_dates(cfg)
    snapshot_dates = trade_dates[::20]
    if trade_dates[-1] not in snapshot_dates:
        snapshot_dates.append(trade_dates[-1])

    import pandas as pd
    pools: dict[date, pd.DataFrame] = {}
    for snap_date in snapshot_dates:
        pool_df = compute_centrality_pool(cfg, trade_date=snap_date)
        pools[snap_date] = pool_df
        logger.info("  快照 %s: %d 只", snap_date.isoformat(), len(pool_df))

    # Step 2: 运行回测
    sim = P3Simulator(cfg)
    nav_df = sim.run_full(trade_dates, pools, snapshot_dates)

    # Step 3: 计算指标
    metrics = compute_metrics(nav_df)

    print(f"""
═══════════════════════════════════════════
  P3 全周期回测
  {cfg.backtest_start} ~ {cfg.backtest_end} ({metrics.get('trading_days', '?')}天)
═══════════════════════════════════════════
  总收益: {metrics.get('total_return', '?')}%
  夏普比: {metrics.get('sharpe', '?')}
  最大回撤: {metrics.get('max_drawdown', '?')}%
  日胜率: {metrics.get('win_rate', '?')}%
  卡尔玛: {metrics.get('calmar', '?')}
  日收益波动: {metrics.get('daily_std', '?')}%
══════════════════════════════════════════=
  交易记录: {len(sim._trade_log)} 笔
  BUY: {len([t for t in sim._trade_log if t['action']=='buy'])}
  SELL: {len([t for t in sim._trade_log if t['action']=='sell'])}
""")

    return nav_df, metrics


def _scores_to_pool_df(scores: dict[str, float]) -> "pd.DataFrame":
    """将 {symbol: confidence} 转为排名池 DataFrame"""
    import pandas as pd
    df = pd.DataFrame(
        [(k, v) for k, v in scores.items()],
        columns=["symbol", "centrality"],
    )
    df["centrality"] = df["centrality"].astype(float)
    df = df.sort_values("centrality", ascending=False).reset_index(drop=True)
    return df


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="P3 每日仿真引擎")
    parser.add_argument("--date", type=str, default=None, help="交易日 (YYYY-MM-DD)")
    parser.add_argument("--full", action="store_true", help="全周期回测模式")
    args = parser.parse_args()

    from p3_system.config import P3Config

    cfg = P3Config()

    if args.full:
        run_full_backtest(cfg)
        return

    # 确定交易日
    if args.date:
        trade_date = date.fromisoformat(args.date)
    else:
        today = date.today()
        # 默认取今天或最近交易日
        from p3_system.data import load_trade_dates
        all_dates = load_trade_dates(cfg)
        valid = [d for d in all_dates if d <= today]
        if not valid:
            logger.error("无有效的交易日（截止 %s）", today.isoformat())
            sys.exit(1)
        trade_date = valid[-1]

    run_single_day(cfg, trade_date)


if __name__ == "__main__":
    main()

"""P6 止盈阈值敏感性分析

对 P3 策略在 2026-01~2026-06 区间上，
分别测 P6=0.02/0.025/0.03/0.035/0.04/0.05 的表现。
"""
import logging
import os
import sys
from copy import deepcopy
from datetime import date

import pandas as pd

sys.path.insert(0, "/home/hermes")
os.chdir("/home/hermes/p3_system")
logging.basicConfig(level=logging.WARNING)

from p3_system.config import P3Config
from p3_system.data import load_trade_dates
from p3_system.simulation import P3Simulator, compute_metrics


def main():
    base_cfg = P3Config()
    start = date(2026, 1, 5)
    end = date(2026, 6, 10)

    # 加载排名池
    pool_df = pd.read_csv("data/p3_ranking_pool.csv")
    print(f"排名池: {len(pool_df)} 只股票")

    # 交易日历
    trade_dates = load_trade_dates(base_cfg, start=start, end=end)
    print(f"交易日: {len(trade_dates)} 天 ({trade_dates[0]} ~ {trade_dates[-1]})")

    # 单快照 — 池子在回测开始前已就绪
    snapshot_dates = [date(2025, 12, 31)]
    snapshot_pools = {date(2025, 12, 31): pool_df}

    thresholds = [0.02, 0.025, 0.03, 0.035, 0.04, 0.05]
    results = []

    for p6 in thresholds:
        cfg = deepcopy(base_cfg)
        cfg.p6_take_profit = p6

        sim = P3Simulator(cfg)
        nav_df = sim.run_full(trade_dates, snapshot_pools, snapshot_dates)
        metrics = compute_metrics(nav_df)

        trades_buy = len([t for t in sim._trade_log if t["action"] == "buy"])
        trades_sell = len([t for t in sim._trade_log if t["action"] == "sell"])
        p6_exits = len([t for t in sim._trade_log if t["reason"] == "P6止盈"])
        p1_exits = len([t for t in sim._trade_log if t["reason"] == "P1止损"])
        p2_exits = len([t for t in sim._trade_log if t["reason"] == "P2持有期"])
        exit_total = trades_sell
        p6_ratio = p6_exits / exit_total * 100 if exit_total else 0

        results.append(
            {
                "p6": p6,
                **metrics,
                "trades_buy": trades_buy,
                "trades_sell": trades_sell,
                "p6_exits": p6_exits,
                "p1_exits": p1_exits,
                "p2_exits": p2_exits,
                "p6_ratio": round(p6_ratio, 1),
            }
        )
        print(
            f"\nP6={p6:.1%}: 收益={metrics['total_return']}%  "
            f"夏普={metrics['sharpe']}  回撤={metrics['max_drawdown']}%  "
            f"交易={trades_buy}买/{exit_total}退(P6={p6_ratio:.0f}% P1={p1_exits} P2={p2_exits})"
        )

    print("\n\n=== P6 阈值敏感性分析汇总 ===")
    print(f"{'P6':>6} | {'总收益':>8} | {'夏普':>6} | {'回撤':>8} | {'胜率':>6} | {'Calmar':>7} | {'P6占比':>7} | {'买入':>4}")
    print("-" * 70)
    for r in results:
        print(
            f"{r['p6']:>.0%} | {r['total_return']:>7.2f}% | "
            f"{r['sharpe']:>6.3f} | {r['max_drawdown']:>7.2f}% | "
            f"{r['win_rate']:>5.1f}% | {r['calmar']:>7.3f} | "
            f"{r['p6_ratio']:>6.1f}% | {r['trades_buy']:>4}"
        )

    # 保存到文件
    summary = pd.DataFrame(results)
    summary.to_csv("docs/p6_sensitivity_results.csv", index=False)
    print("\n结果已保存: docs/p6_sensitivity_results.csv")


if __name__ == "__main__":
    main()

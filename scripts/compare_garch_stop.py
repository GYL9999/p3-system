"""
P3 固定止损 vs GARCH 动态止损对比回测

流程:
  1. 从缓存 CSV 加载 P3 池
  2. 用 P3Simulator 跑固定止损 (use_garch_stop=False)
  3. 用 P3Simulator 跑 GARCH 止损 (use_garch_stop=True)
  4. 对比 NAV 序列 + 指标
"""

import logging
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

# 路径
SRC = Path(__file__).resolve().parent.parent.parent / "trend_system" / "src"
sys.path.insert(0, str(SRC))
P3_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P3_ROOT.parent))  # 让 import p3_system 能找到

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_pools_from_csv(path: str) -> tuple[dict[date, pd.DataFrame], list[date]]:
    """从预计算 CSV 恢复 P3 池"""
    df = pd.read_csv(path)
    snapshot_dates = sorted(df["snapshot_date"].unique().tolist())
    sd = [date.fromisoformat(d) for d in snapshot_dates]
    pools: dict[date, pd.DataFrame] = {}
    for d in sd:
        chunk = df[df["snapshot_date"] == d.isoformat()].copy()
        chunk = chunk.drop(columns=["snapshot_date"])
        pools[d] = chunk
    logger.info("加载池: %d 个快照, %d 行", len(pools), len(df))
    return pools, sd


def run_backtest(use_garch: bool) -> tuple[pd.DataFrame, list[dict]]:
    """运行一次完整回测"""
    from p3_system.config import P3Config
    from p3_system.simulation import P3Simulator

    cfg = P3Config()
    cfg.use_garch_stop = use_garch

    # 交易日
    from p3_system.data import load_trade_dates
    trade_dates = load_trade_dates(cfg)
    logger.info("交易日: %d 天 (%s ~ %s)", len(trade_dates),
                trade_dates[0], trade_dates[-1])

    # 加载池
    pool_path = P3_ROOT / "data" / "p3_pools_2026h1.csv"
    pools, snap_dates = load_pools_from_csv(str(pool_path))

    # 跑回测
    sim = P3Simulator(cfg)
    nav_df = sim.run_full(trade_dates, pools, snap_dates)
    return nav_df, sim._trade_log


def compute_metrics(nav_df: pd.DataFrame) -> dict:
    """计算绩效指标"""
    if len(nav_df) < 2:
        return {}

    df = nav_df.copy()
    df["daily_ret"] = df["nav"].pct_change()

    total_ret = df["nav"].iloc[-1] / df["nav"].iloc[0] - 1
    daily_mean = df["daily_ret"].mean()
    daily_std = df["daily_ret"].std()
    sharpe = daily_mean / daily_std * (252 ** 0.5) if daily_std > 0 else 0.0

    cummax = df["nav"].cummax()
    drawdown = df["nav"] / cummax - 1
    max_dd = drawdown.min()

    win_rate = (df["daily_ret"] > 0).mean()
    calmar = total_ret / abs(max_dd) if max_dd < 0 else 0

    return {
        "total_return%": round(total_ret * 100, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown%": round(max_dd * 100, 2),
        "win_rate%": round(win_rate * 100, 1),
        "calmar": round(calmar, 3),
        "daily_std%": round(daily_std * 100, 2),
        "trading_days": len(df) - 1,
    }


def main():
    label_fixed = "固定止损 -7%"
    label_garch = "GARCH 动态止损"

    print("=" * 60)
    print(f"  {label_fixed}")
    print("=" * 60)
    t0 = datetime.now()
    nav_fixed, log_fixed = run_backtest(use_garch=False)
    t1 = datetime.now()
    print(f"  用时: {(t1 - t0).seconds}s\n")

    metrics_fixed = compute_metrics(nav_fixed)
    for k, v in metrics_fixed.items():
        print(f"    {k}: {v}")

    # P1 触发统计
    p1_fixed = sum(1 for r in log_fixed if r.get("reason") == "P1止损")
    total_trades_fixed = len([r for r in log_fixed if r.get("action") == "sell"])
    print(f"\n    P1止损次数: {p1_fixed} / 总卖出: {total_trades_fixed}")

    print()
    print("=" * 60)
    print(f"  {label_garch}")
    print("=" * 60)
    t0 = datetime.now()
    nav_garch, log_garch = run_backtest(use_garch=True)
    t1 = datetime.now()
    print(f"  用时: {(t1 - t0).seconds}s\n")

    metrics_garch = compute_metrics(nav_garch)
    for k, v in metrics_garch.items():
        print(f"    {k}: {v}")

    p1_garch = sum(1 for r in log_garch if r.get("reason") == "P1止损")
    total_trades_garch = len([r for r in log_garch if r.get("action") == "sell"])
    print(f"\n    P1止损次数: {p1_garch} / 总卖出: {total_trades_garch}")

    print()
    print("=" * 60)
    print("  对比汇总")
    print("=" * 60)
    print(f"{'指标':<20} {'固定-7%':<15} {'GARCH动态':<15} {'变化':<10}")
    print("-" * 60)
    for key in ["total_return%", "sharpe", "max_drawdown%", "win_rate%", "calmar", "daily_std%"]:
        v1 = metrics_fixed.get(key, "-")
        v2 = metrics_garch.get(key, "-")
        diff = ""
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            d = round(v2 - v1, 3)
            diff = f"{d:+}"
        print(f"{key:<20} {str(v1):<15} {str(v2):<15} {diff:<10}")

    print(f"{'P1止损次数':<20} {str(p1_fixed):<15} {str(p1_garch):<15} {str(p1_garch - p1_fixed):<10}")
    print(f"{'总卖出':<20} {str(total_trades_fixed):<15} {str(total_trades_garch):<15} {str(total_trades_garch - total_trades_fixed):<10}")

    # 保存结果
    out = Path(__file__).resolve().parent.parent / "docs" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    nav_fixed.to_csv(out / "p3_fixed_stop_2026h1.csv", index=False)
    nav_garch.to_csv(out / "p3_garch_stop_2026h1.csv", index=False)
    print(f"\n  NAV 序列已保存到 {out}")


if __name__ == "__main__":
    main()

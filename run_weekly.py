#!/usr/bin/env python3
"""P3 每周中心度排名池计算 — cron 周六 08:00 运行

计算截止到上周五的 60 日滚动中心度，产出 ranking pool CSV。
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta

# 确保能找到 p3_system/
sys.path.insert(0, "/home/hermes")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("p3_weekly")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="P3 每周中心度排名池计算")
    parser.add_argument(
        "--date", type=str, default=None,
        help="计算截止日期 (YYYY-MM-DD)，默认上周五",
    )
    args = parser.parse_args()

    # 确定截止日期
    if args.date:
        cutoff = date.fromisoformat(args.date)
    else:
        today = date.today()
        days_to_friday = (today.weekday() - 4) % 7
        cutoff = today - timedelta(days=days_to_friday)

    logger.info("P3 中心度排名池计算: 截止 %s", cutoff.isoformat())

    from p3_system.config import P3Config
    from p3_system.centrality import compute_centrality_pool

    cfg = P3Config()
    result = compute_centrality_pool(cfg, trade_date=cutoff)

    if result.empty:
        logger.error("P3 中心度计算失败: 无结果")
        sys.exit(1)

    logger.info(
        "P3 中心度排名池完成: %d 只股票 → %s",
        len(result), cfg.ranking_pool_path,
    )


if __name__ == "__main__":
    main()

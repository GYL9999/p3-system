"""P3 独立策略配置 — 零依赖 trend_system"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class P3Config:
    """P3 网络中心度独立策略配置"""

    # ── 候选池 ──
    # 20 个跟踪板块 (TDX int code → name)
    sector_codes: dict[int, str] = field(default_factory=lambda: {
        880670: "光通信", 880703: "人形机器人", 880656: "CPO概念",
        880685: "液冷服务器", 881319: "半导体", 880669: "算力租赁",
        880607: "东数西算", 880964: "特高压", 880546: "卫星导航",
        880661: "6G概念", 880548: "商业航天", 880635: "先进封装",
        880672: "存储芯片", 880753: "绿色电力", 881268: "电网设备",
        880588: "MLCC概念", 880492: "被动元件", 880734: "工业气体",
        880547: "玻璃基板", 881071: "工业金属",
    })
    corr_window: int = 60          # 滚动窗口
    min_obs: int = 42               # 最少观测数 (corr_window * 0.7)
    top_ratio: float = 0.20         # 取排名前 20%

    # ── 建仓 ──
    max_positions: int = 5          # 最多持仓数
    max_position_pct: float = 0.25  # 单只仓位上限

    # ── 退出 ──
    p1_stop_loss: float = -0.07     # P1 硬止损 (use_garch_stop=False 时用此值)
    p6_take_profit: float = 0.03    # P6 止盈
    p2_hold_days: int = 9           # P2 持有期上限 (CAU)
    p5_hold_max: int = 100          # P5 持有期硬上限

    # ── GARCH 动态止损 ──
    use_garch_stop: bool = False            # True=启用GARCH动态止损(当前低波市不适用)
    garch_stop_multiplier: float = 1.5      # GARCH日波动率乘数
    garch_stop_hard_cap: float = -0.07      # 硬上限（绝对值，负值）

    # ── 佣金 ──
    commission_bp: float = 0.0005   # 万分之5
    stamp_bp: float = 0.001         # 千分之1印花税(卖出)

    # ── ArcticDB ──
    arcticdb_uri: str = "lmdb:///home/hermes/quant_data"

    # ── 路径 ──
    ranking_pool_path: str = "data/p3_ranking_pool.csv"

    # ── 回测/仿真日期范围（仅用于一次性全周期回测） ──
    backtest_start: date = date(2026, 1, 5)
    backtest_end: date = date(2026, 6, 10)

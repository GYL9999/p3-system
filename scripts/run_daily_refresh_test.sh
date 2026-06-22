#!/bin/bash
cd /home/hermes/p3_system
/home/hermes/.hermes/hermes-agent/venv/bin/python3 -c "
import sys, os, logging, json, time
sys.path.insert(0, '/home/hermes')
os.chdir('/home/hermes/p3_system')
logging.basicConfig(level=logging.WARNING)

from datetime import date
from p3_system.config import P3Config
from p3_system.data import load_trade_dates
from p3_system.simulation import P3Simulator, compute_metrics
from p3_system.centrality import compute_centrality_pool
import pandas as pd

cfg = P3Config()
start = date(2026, 1, 5)
end = date(2026, 6, 10)
trade_dates = load_trade_dates(cfg, start=start, end=end)
print(f'交易日: {len(trade_dates)}', flush=True)

# 预计算每日池 — 每算5个存一次
t0 = time.time()
snapshot_pools = {}
for i, d in enumerate(trade_dates):
    pool = compute_centrality_pool(cfg, trade_date=d)
    snapshot_pools[d] = pool
    if i % 10 == 0:
        print(f'  {i+1}/{len(trade_dates)} {d} {len(pool)}只 {time.time()-t0:.0f}s', flush=True)

# 回测
t0 = time.time()
sim = P3Simulator(cfg)
nav_df = sim.run_full(trade_dates, snapshot_pools, trade_dates)
metrics = compute_metrics(nav_df)
bt_sec = time.time() - t0

buys = len([t for t in sim._trade_log if t['action']=='buy'])
sells = len([t for t in sim._trade_log if t['action']=='sell'])
p6 = len([t for t in sim._trade_log if t['reason']=='P6止盈'])
p1 = len([t for t in sim._trade_log if t['reason']=='P1止损'])
p2 = len([t for t in sim._trade_log if t['reason']=='P2持有期'])

result = {
    'total_return': metrics['total_return'],
    'sharpe': metrics['sharpe'],
    'max_drawdown': metrics['max_drawdown'],
    'win_rate': metrics['win_rate'],
    'calmar': metrics['calmar'],
    'buys': buys, 'sells': sells,
    'p6': p6, 'p1': p1, 'p2': p2
}
print('\n=== 每日刷新排名池 结果 ===')
print(json.dumps(result, indent=2))
print(f'\n回测耗时: {bt_sec:.0f}s')
print(f'\n对比:')
print(f'  每日刷新: {metrics["total_return"]}% / 夏普{metrics["sharpe"])')
print(f'  每5天:    82.66% / 夏普3.491')
print(f'  20天基线: 76.18% / 夏普3.333')
" > /tmp/p3_daily_result.txt 2>&1
cat /tmp/p3_daily_result.txt

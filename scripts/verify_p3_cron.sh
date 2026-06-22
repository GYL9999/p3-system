#!/bin/bash
# P3 首次自动运行验证 — 在交易日 17:35 后执行
# 用法: bash scripts/verify_p3_cron.sh [date_iso]

set -e

TODAY="${1:-$(date +%Y%m%d)}"
P3_DIR="/home/hermes/p3_system"
LOG_FILE="${P3_DIR}/logs/p3_daily_${TODAY}.log"
CHECKPOINT_SCRIPT="from p3_system.checkpoint import load_latest_state; from p3_system.config import P3Config; s=load_latest_state(P3Config()); print(f'date={s[\"trade_date\"]} nav={s[\"nav\"]:.4f} cash={s[\"cash\"]:.4f} pos={len(s[\"positions\"])}') if s else print('NO_STATE')"

echo "=== P3 ${TODAY} 运行验证 ==="

# 1. 检查日志文件
if [ -f "$LOG_FILE" ]; then
    ERROR_COUNT=$(grep -c "ERROR" "$LOG_FILE" 2>/dev/null || echo "0")
    echo "📋 日志: ${LOG_FILE}"
    echo "   ERROR数: ${ERROR_COUNT}"
    tail -3 "$LOG_FILE"
else
    echo "❌ 日志文件不存在: ${LOG_FILE}"
fi

# 2. 检查cron last_status
CRON_LIST=$(cd /home/hermes && python3 -c "
import json, os
try:
    with open(os.path.expanduser('~/.hermes/cron/jobs.json')) as f:
        jobs = json.load(f).get('jobs', {})
    for jid, j in jobs.items():
        if 'p3' in j.get('name', '').lower():
            print(f'{j[\"name\"]}: last_status={j.get(\"last_status\",\"?\")} last_run={j.get(\"last_run_at\",\"?\")}')
except Exception as e:
    print(f'ERROR: {e}')
" 2>/dev/null) || echo "⚠ cron列表查询失败"

if [ -n "$CRON_LIST" ]; then
    echo -e "\n📋 Cron状态:\n${CRON_LIST}"
fi

# 3. 检查checkpoint
CP_OUTPUT=$(cd /home/hermes && python3 -c "$CHECKPOINT_SCRIPT" 2>/dev/null) || CP_OUTPUT="⚠ checkpoint读取失败"
if echo "$CP_OUTPUT" | grep -q "nav="; then
    echo -e "\n✅ Checkpoint: ${CP_OUTPUT}"
    
    # 提取NAV并验证范围
    NAV=$(echo "$CP_OUTPUT" | grep -oP 'nav=\K[0-9.]+')
    if python3 -c "assert 0.9 < float('${NAV}') < 1.5, 'NAV range fail'" 2>/dev/null; then
        echo "   ✅ NAV在合理范围: ${NAV}"
    else
        echo "   ❌ NAV异常: ${NAV}"
    fi
else
    echo -e "\n❌ Checkpoint: ${CP_OUTPUT}"
fi

# 4. 检查排名池新鲜度
POOL_FILE="${P3_DIR}/data/p3_ranking_pool.csv"
if [ -f "$POOL_FILE" ]; then
    POOL_MTIME=$(stat -c %Y "$POOL_FILE")
    POOL_DATE=$(stat -c %y "$POOL_FILE" | cut -d' ' -f1)
    echo -e "\n📋 排名池: ${POOL_FILE} (更新于 ${POOL_DATE})"
    echo "   行数: $(wc -l < "$POOL_FILE" | xargs)"
else
    echo "   ⚠ 排名池文件不存在"
fi

echo -e "\n=== 验证完成 ==="

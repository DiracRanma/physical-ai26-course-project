# 三色積木 ±25° 自訂公開條件測試

原老師公開評估程式不修改。此新增獨立任務，非官方 leaderboard 成績。
綠橋、藍圓柱、紅三角各自獨立由 U(−25°, +25°) 抽取世界 Z 軸 yaw，相對於原始朝向，保留 roll/pitch。
沿用老師的 XY ±30 mm、中心距離至少 80 mm、照度 2500–8000、色溫 3000–6500 K、初始關節與三色同時入盒判定。
每組先抽角度，若投影碰撞外框間距不足 2 mm 則重抽；在 128 次角度抽樣仍無可行組合才重抽位置，最多 8 次。
reset 後核對並記錄實測 yaw、四元數、中心及光照；若超出角度或幾何限制，明確報錯而非記為模型失敗。

```bash
python scripts/rollout_yaw25.py --device=cuda --enable_cameras --headless \
  --seed=42 --policy_type=lerobot-act --policy_checkpoint_path=/path/to/pretrained_model \
  --policy_action_horizon=1 --num_envs=4 --eval_rounds=12 --episode_length_s=60 --step_hz=60
```

預設 12 回；可用 --eval_rounds=48。ACT checkpoint TE 0.01，每控制步推論，60 Hz，60 秒。
JSONL 保存實測三色 XYZ / wxyz / yaw offset 和光照。相同 seed 不單獨證明實際起點相同，模型比較需逐場配對；自動重置也可能消耗隨機序列。
完全保留原模型權重。原始教師評估使用 scripts/rollout.py；此版本用 scripts/rollout_yaw25.py。

此分支另附獨立的 scripts/rollout_yaw25_runner.py，保留正式測試使用的診斷功能，不覆寫 scripts/rollout.py。加上 --toy_blocks_diagnostics_dir=outputs/yaw25-diagnostics 可保存每回物體位置（0.25 秒取樣）及影像。相同 seed 仍要配對實測起點。

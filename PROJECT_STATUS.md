# PROJECT_STATUS.md — Team_A 跨会话实时状态与断点还原台账

- **最后更新时间**：2026-12-04 00:15 (UTC+8)
- **队伍标识**：`TEAM_ID = Team_A`（独立完整参赛队伍，物理隔离在 `E:\反重力\Team_A`）
- **外部场景数据**：`E:\AIC2026_MetaCar_Data\scenes`（37 个必下场景纯净落盘 E 盘，NTFS 联接挂载）
- **安全还原点（Git Tag）**：`checkpoint-12of12-fullscore`
  - 万一后续调试或自动化操作弄乱代码，在 `E:\反重力\Team_A` 执行：`git reset --hard checkpoint-12of12-fullscore` 即可秒级无损还原至本 12/12 满分基线！

---

<!-- aic-gui-results-begin -->
## 接续训练平台实测

- 已取得平台结算 **30 / 44** 项，其中 **23** 项在界面确认满分。
- 以下分数取自客户端「测试结束」窗口，耗时取自运行器日志。结算截图与运行日志保存在本队本地，不随匿名包提交。

| 题号 | 场景 | 实测分 | 耗时（秒） | 黑匣子 CSV | 结算截图 |
| --- | --- | ---: | ---: | --- | --- |
| 13 | 环岛驶入、驶出 | **110.00** | 112.94 | `experiments/runs/live_环岛驶入、驶出_20261203_220152.csv` | `logs/aic-gui-20261203/13-220152.result.png` |
| 14 | 左侧车道超车 | **100.00** | 54.89 | `experiments/runs/live_左侧车道超车_20261204_001333.csv` | `logs/aic-gui-20261203/14-001225.result.png` |
| 15 | 复杂路况超车 | **0.00** | 200.04 | `experiments/runs/live_复杂路况超车_20261203_221508.csv` | `logs/aic-gui-20261203/15-221136.result.png` |
| 16 | 上下坡驻车 | **210.00** | 28.85 | `experiments/runs/live_上下坡驻车_20261203_225914.csv` | `logs/aic-gui-20261203/16-225834.result.png` |
| 17 | 丁字路口通行 | **210.00** | 16.43 | `experiments/runs/live_丁字路口通行_20261203_221543.csv` | `logs/aic-gui-20261203/17-221513.result.png` |
| 18 | 十字路口通行 | **210.00** | 30.48 | `experiments/runs/live_十字路口通行_20261203_224250.csv` | `logs/aic-gui-20261203/18-224208.result.png` |
| 19 | 无保护左转 | **210.00** | 24.67 | `experiments/runs/live_无保护左转_20261203_224712.csv` | `logs/aic-gui-20261203/19-224637.result.png` |
| 20 | 有行人右转 | **210.00** | 20.12 | `experiments/runs/live_有行人右转_20261203_224747.csv` | `logs/aic-gui-20261203/20-224716.result.png` |
| 21 | 垂直车道泊车 | **210.00** | 53.67 | `experiments/runs/live_垂直车道泊车_20261204_001444.csv` | `logs/aic-gui-20261203/21-001336.result.png` |
| 22 | 平行车道泊车 | **210.00** | 47.96 | `experiments/runs/live_平行车道泊车_20261204_001221.csv` | `logs/aic-gui-20261203/22-001121.result.png` |
| 23 | 异形车道泊车 | **0.00** | 200.04 | `experiments/runs/live_异形车道泊车_20261203_223438.csv` | `logs/aic-gui-20261203/23-223106.result.png` |
| 24 | 斜坡泊车 | **0.00** | 200.01 | `experiments/runs/live_斜坡泊车_20261203_224625.csv` | `logs/aic-gui-20261203/24-224253.result.png` |
| 25 | 绿灯禁行 | **210.00** | 19.55 | `experiments/runs/live_绿灯禁行_20261203_225822.csv` | `logs/aic-gui-20261203/25-225751.result.png` |
| 26 | 车辆汇入 | **110.00** | 11.55 | `experiments/runs/live_车辆汇入_20261203_225708.csv` | `logs/aic-gui-20261203/26-225645.result.png` |
| 27 | 车辆切出 | **110.00** | 25.12 | `experiments/runs/live_车辆切出_20261203_225748.csv` | `logs/aic-gui-20261203/27-225711.result.png` |
| C-01 | 连续场景1 | **440.00** | 422.32 | `experiments/runs/live_垂直泊车_20261203_230836.csv` | `logs/aic-gui-20261203/C-01-225922.result.png` |
| C-02 | 连续场景2 | **640.00** | 420.60 | `experiments/runs/live_平行车道泊车_20261203_231729.csv` | `logs/aic-gui-20261203/C-02-231005.result.png` |
| C-03 | 连续场景3 | **820.00** | 869.48 | `experiments/runs/live_垂直车道泊车_20261203_233214.csv` | `logs/aic-gui-20261203/C-03-231730.result.png` |
<!-- aic-gui-results-end -->

## 一、 真实训练平台已验证成绩（12 / 12 全部 110 满分，合计 `1,320 / 1,320`）

| 题号 | 场景名称 | 平台实测分 | 耗时 | 核心实测指标 | 对应黑匣子日志 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 01 | 车辆直行 | **110.00 / 110** | 13.92s | 最大 `|a_30hz|=4.20`，`e_lat=0.005m` | `experiments/runs/live_车辆直行_20261203_201809.csv` |
| 02 | 车辆停止 | **110.00 / 110** | 19.13s | 停准误差 `0.127m`（<0.2m免费区），零急刹 | `experiments/runs/live_车辆停止_20261203_204243.csv` |
| 03 | 车辆跟随 | **110.00 / 110** | 17.91s | 安全跟距，零压线，`e_lat=0.005m` | `experiments/runs/live_车辆跟随_20261203_205803.csv` |
| 04 | 车辆紧急停止 | **110.00 / 110** | 21.64s | 距前车停准误差仅 `0.055m`（5.5cm） | `experiments/runs/live_车辆紧急停止_20261203_210100.csv` |
| 05 | 直角转弯 | **110.00 / 110** | 20.45s | `R=3m` 急弯横向 `|a_lat|=1.11`，零压线 | `experiments/runs/live_直角转弯_20261203_210330.csv` |
| 06 | U 型弯 | **110.00 / 110** | 33.89s | 防内轮差外偏，四角边线净距 `+0.211m` | `experiments/runs/live_U型弯_20261203_212626.csv` |
| 07 | 连续转弯 | **110.00 / 110** | 39.04s | 大曲率 S 弯，四角边线净距 `+0.248m` | `experiments/runs/live_连续转弯_20261203_212824.csv` |
| 08 | 环形转弯 | **110.00 / 110** | 99.28s | 463m 长弧弯，四角边线净距 `+0.312m` | `experiments/runs/live_环形转弯_20261203_213448.csv` |
| 09 | 限速行驶 | **110.00 / 110** | 24.52s | 提前 32m 锁存 `SpeedLimit\|20`，`|a|=3.66`，`e=0.000m` | `experiments/runs/live_限速行驶_20261203_213956.csv` |
| 10 | 匝道行驶 | **110.00 / 110** | 64.14s | 最大 `|a|=3.63`，边线净距 `+0.024m` | `experiments/runs/live_匝道行驶_20261203_214305.csv` |
| 11 | 车辆变道 | **110.00 / 110** | 11.90s | 避 3 静态障碍进目标道，`|a|=3.84`，净距 `+0.584m` | `experiments/runs/live_车辆变道_20261203_214615.csv` |
| 12 | 辅路驶入、驶出 | **110.00 / 110** | 96.77s | 453m 长路，最大 `|a|=3.21`，净距 `+0.216m` | `experiments/runs/live_辅路驶入、驶出_20261203_214928.csv` |

---

## 二、 已实测锁死的 Unity 平台物理与控制核心参数（严禁随意破坏）

1. **坐标系与车体尺寸**（`src/driving/geometry.py`）：
   - `CoordinateConvention(yaw_deg_offset=0.0, yaw_ccw_positive=False, steer_right_positive=True)`；
   - 车体真实尺寸 `4.814m × 2.18m`，`speed` 单位严格 `m/s`，固定帧率 `30Hz`。
2. **零冲击低速起步（预测性提前断油斩峰）**（`scripts/run_urban_live.py`）：
   - Unity 在 `v < 2.15 m/s` 存在自动离合间歇接合特性与 ~3 帧执行延迟；
   - 起步段用 `spool_thr = 0.0084` 蓄力，只要 `ego_speed > 0.015 and a_30hz > 0.35` 提前 3~5 帧断油 `0.0`（零刹车），全程稳压 `<= 4.5 m/s²` 稳吃 +10 平顺加分。
3. **精准定距柔停**（`scripts/run_urban_live.py`）：
   - Unity 制动增益约 `46 m/s² / 1.0 brake`（`brake=0.035 → -1.70 m/s²`）；
   - 闭环公式 `a_req = v² / (2 * d_rem) → brake = a_req / 46.0`，`v <= 0.06 m/s` 停稳后再挂 `PARKING` 档，已实现 `0.055m ~ 0.127m` 厘米级定点停稳。
4. **零压线弯道跟踪（Catmull-Rom + 延迟优化 Stanley + 防内轮差外偏）**（`src/driving/{geometry,controllers}.py`）：
   - 优先读取全路段 1m 密集 `static_data.route` + Catmull-Rom 三次样条 + 圆周均值航向平滑；
   - 前轴 `0.55*L`、`stanley_k = 3.2`（去掉重复曲率前馈 `ff=0`），并叠加宽窗口曲率防内轮差外偏补偿（±0.35m），配合事后 4 角点 OBB 边界净距审计。
5. **SDK Enum 兼容与端口防撞**（`src/adapters/live_metacar_bridge.py`, `scripts/run_urban_live.py`）：
   - 所有 `ObstacleType / RegionType / TrafficLightState` 经 `enum_to_int()` 安全转换；
   - 启动前自动检查本机 `127.0.0.1:5061/5063` 空闲（只检测不强杀其他进程），并记录 `logs/team_a_live.pid`。

---

## 失分复盘与复测

- 平行泊车已接入实时准备点、换倒挡与后轴轨迹跟踪。首次接入车心误差 0.31m、终态方向偏差 12.31°，仍为 0 分；校正末段方向并用实测舵角增益后，复测 210.00 分，最大合加速度 3.51 m/s²。
- 连续场景 4 的前次运行在复杂超车处中断，未取得平台结算。

- 第 14、15 项首测全程停留在跟车状态。第 14 项采用停车保持后，纵向加速度绝对值超过 5 m/s² 的日志帧由 2048 帧降到 2 帧，车辆仍因未换道而超时。现有超车决策依赖“存在可变道的左侧车道”输入，发出的换道请求也需要接入统一运行器。
- 第 16 项由 127.65 分提高到 210 分。修正俯仰角字段并限制上坡低速油门后，本轮最大合加速度为 4.38 m/s²，停车误差 0.178 m。
- 第 19、20 项由 0 分提高到各 210 分。修复后按转向读取信号，并根据 SDK 道路方向和停止线关联信号灯。第 18 项使用原有直行判断的回测为 210 分。
- 第 21 至 24 项出现等待后未进入泊车过程。第 23 项首次出现加速度上下限交替警告。第 24 项采用停车保持后峰值合加速度 3.66 m/s²，最终仍超时。泊车路径执行和停稳换挡仍待接入与实测。
- 第 22 项复测的纵向加速度越限由 2,121 帧降至 0 帧，峰值 3.39 m/s²。该项仍因未执行倒车入位超时。
- 连续场景 1 为 440 分。前四个元素通过，最终垂直泊车重试两次后由官方接口跳过。客户端展示结算后未主动断开数据连接，因此保存结算截图并关闭已结束的窗口，再生成完整行车记录。
- 启动后约每 12 秒读取右侧扣分区，记录首次或变化的扣分提示。已取得平台结算的场景由结算截图确认分数。

## 三、 后续继续冲刺清单（断点续接位置）

1. **Batch-2 余项（单元素，均已下载在 E 盘）**：`13 环岛驶入/驶出` → `14 左侧车道超车` → `16 上下坡驻车(15°坡度前馈实测)` → `18 十字路口通行` → `26 车辆汇入` → `27 车辆切出`。
2. **Batch-3 200 分高分项（单元素，均已下载）**：`15 复杂路况超车`、`17 丁字路口`、`19 无保护左转`、`20 有行人右转`、`21~24 四类泊车`（接入 `src/parking/geometric_planner.py`）、`25 绿灯禁行`。
3. **5 条连续道路（`lianxu` ~ `lianxu5`，共 5,900 基础分 + 460 平顺 + 时间分）**：需先标定 `throttle > 0.30` 的平滑二档升档（25~36 km/h）以同时保住时间加分与不超时。
4. **3 类多模态 VLA（`vla_TextNavParking` / `vla_IllegalParkingDetection` / `vla_ZoneComplianceCheck`，共 3,000+ 分）**：编写 `scripts/run_vla_live.py`，接入离线轻量 OCR + `instruction_slicer.py` + `violation_engine.py`。
5. **厂仓多车协同物流（`PORT-FOG-01`，共 1,300+300 分）**：编写 `scripts/run_logistics_live.py`，接入 `LiveMultiAgentBridge`（`127.0.0.1:9100`）与 `src/logistics/`。
6. **赛前封存与原创核验**：学生代码复核重构、`check_isolation_and_anonymity.py --scan-submission` 零泄漏审查、OBS `<300MB` 录屏、12.11~12.12 冻结初赛提交包。

---

## 四、 一键恢复与自检命令

```powershell
Set-Location E:\反重力\Team_A
# 1. 查看当前断点与状态
git status
git log -n 3 --oneline
# 2. 若后续改乱，一键无损还原回本 12/12 满分基线
git reset --hard checkpoint-12of12-fullscore
# 3. 跑全套单元测试与隔离脱敏审计
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts\check_isolation_and_anonymity.py --root .
# 4. 继续运行真实平台单车/连续场景（先启脚本，再点客户端【启动场景】）
.\.venv\Scripts\python.exe scripts\run_urban_live.py
```

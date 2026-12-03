# SDK_AUDIT.md — 仿真平台数据模型审计、字段权限与接口缺口报告

- **审计日期**：2026-12-03
- **当前输入状态**：已完整读取规则 PDF 附件五（P44–P48《智能驾驶仿真单车系统数据模型》），并检索核对了平台底层生态公开技术文档（`[公开生态参考]` YDL-Simulation / MetaCar Python 文档）；**本队工作区尚未放入正式赛题包与本轮官方 SDK 源码**。
- **合规原则**：在正式 SDK 包放入 `inputs/official/` 前，**严禁将公开文档中的函数名硬编码当作已验证正式提交入口**；所有适配层通过抽象 Adapter 隔离。

---

## 一、 附件五（P44–P48）单车系统数据模型逐项审计与工程陷阱

### 1.1 官方 PDF 原文拼写特异点（Adapter 层必须做双向兼容防御！）
1. **`CamaraInfo` 拼写注意（P46 4.2 传感器信息）**：
   - PDF 原文：`ego_rgb_cams: list[CamaraInfo]`、`v2x_cams: list[CamaraInfo]`（注意拼写为 `Camara` 而非 `Camera`）。
   - **防御措施**：Adapter 层通过属性名 `ego_rgb_cams` / `v2x_cams` 动态读取，不强依赖类名字符串；类型注解兼容两者。
2. **`PAPKING_SLOT = 30` 拼写注意（P46 5.1 障碍物类别）**：
   - PDF 原文枚举名写为 `PAPKING_SLOT`（值为 `30`），而非 `PARKING_SLOT`。
   - **防御措施**：判断停车位障碍物时优先核对整数枚举值 `int(obs.type) == 30` 或 `getattr(ObstacleType, "PAPKING_SLOT", getattr(ObstacleType, "PARKING_SLOT", 30))`，防止 `AttributeError` 导致场上崩溃！

### 1.2 核心字段物理量纲与最小闭环第一必测清单

| 数据类别 | 字段路径（依附件五） | PDF 标注类型/说明 | 潜在物理量纲风险（首日真实SDK接入必测！） | 缺失/异常处理策略 |
| :--- | :--- | :--- | :--- | :--- |
| **静态路网** | `route` (`list[Vector3]`), `road_lines` (`list[RoadInfo]`), `sub_scenes` (`list[SubSceneInfo]`) | 路线、道路拓扑（含 `predecessor`/`successor`/`lane_data`/`stop_line`）、子场景起终点 | 核实单元素/连续题是否部分遮蔽 `route` 或 `trajectory`；核实 `lane_data.path_point` 点间距（PDF注约 3–5m，Pure Pursuit 需插值加密至 `0.5m`）。 | 若 `trajectory` 被白名单屏蔽，自动降级由 `road_lines` 车道中心线构建拓扑搜索路径。 |
| **全局位姿** | `pose_gnss`: `pos_x/y/z`, `vel_x/y/z`, `ori_x/y/z` | `float`，`ori_*` 明确标注为**欧拉角（角度 deg）** | **高危必测**：① `ori_z` 0° 指向 `+X`(东) 还是 `+Y`(北)？② 左转时 `ori_z` 增大（逆时针右手系）还是减小（顺时针左手系）？③ `pos_x/y` 是车辆几何中心还是后轴中心？（注意 P6/P7 明确写“以中心点计”）。 | 编写 5 秒直行+微左打方向最小校准脚本，自动打印 `Δpos` 与 `Δori_z` 验证符号约定。 |
| **主车状态** | `data_main_vehicle`: `speed`, `gear`, `throttle`, `brake`, `steering`, `length`, `width`, `height` | `speed: float` | **高危必测**：`speed` 单位是 `m/s` 还是 `km/h`？（公开 MetaCar 惯例及规则扣分公式 `5*v (m/s)` 指向 `m/s`，但限速规则用 `60km/h`、`30km/h`、`15km/h`，必须用 `Δpos/Δt` 实测交叉校验 `speed` 单位！）。 | 在 Adapter 内部统一转换为国际标准单位（`m`, `m/s`, `rad`），严禁业务层混用 `km/h` 与 `m/s`。 |
| **视觉传感** | `sensor`: `ego_rgb_cams`, `v2x_cams` (`position`, `angle`, `fov`, `intrinsic_matrix`, `image_w/h`) | 相机内外参与分辨率 | 核实图像帧数据传递方式（BGR vs RGB、`numpy.ndarray` vs JPEG bytes）、帧率与主循环步长是否异步、多相机 ID 命名。 | 检查帧非空与时间戳新鲜度；掉帧时维持上一周期安全减速指令。 |
| **动态障碍** | `obstacle_entry_list`: `id`, `type`, `pos_x/y/z`, `vel_x/y/z` | 含行人(4)、小车(6)、卡车(18)、骑手(17)、车位(30)等 | **权限高危点**：遮挡路口或多模态题中，真值障碍物列表是否被白名单裁剪或仅提供视野内目标？障碍物长宽朝向字段在正式SDK中是否开放？ | 严格走 `WhitelistGuard`；若未给障碍物尺寸，按类别赋予保守安全包络圆/矩形（行人膨胀 `1.2m`，轿车 `4.8×2.0m`，卡车 `7.5×2.6m`）。 |
| **交通信号** | `traffic_light_state_lists`: `RED=1, GREEN=2, YELLOW=3` 及直/左/右 `state` 与 `remainder` | 分方向状态与倒计时 | 核实 `road_id` 与主车当前所在道路/进口道的绑定关系（切勿误读相交方向绿灯！）；核实正式题是否保留 `remainder`。 | 若 `remainder` 缺省，黄灯一律当作红灯提前平顺制动（`|a|<=4m/s²`）。 |
| **车辆控制** | `brake(0~1)`, `throttle(0~1)`, `steering(-1~1)`, `gear(0空/1前/2倒/3驻)` 及灯光 | 归一化控制量 | **高危必测**：① `steering = +1` 是向右打满还是向左打满？最大等效前轮转角 `δ_max` 是多少度？② 换挡（`DRIVE <-> REVERSE`）是否要求 `speed == 0` 且先踩刹车？③ 15°坡道驻车 `PARKING` 档 vs `brake=1.0` 的防溜效果。 | 换挡状态机强制 `speed < 0.05 m/s` 且 `brake >= 0.6` 保持 3 帧后再切档。 |

---

## 二、 公开底层生态参考 vs 本轮正式 SDK 待核验缺口

1. **`[公开生态参考]` 单车循环机制参考**（源自公开 `YDL-Simulation / metacar` 文档，仅作预研理解，不代表本轮最终签名）：
   - 公开单车接口通常通过 `SceneAPI` 建立连接、获取静态地图 `get_scene_static_data()`、在 `main_loop()` 中迭代接收 `(sim_car_msg, frames)` 并调用 `set_vehicle_control(vc)`，连续场景提供 `retry_level()` 与 `skip_level()`。
   - **必须核实**：本赛正式发布的 SDK 包名、连接参数（环境变量/端口）、以及正式评测镜像中入口脚本的标准启动签名。
2. **三大核心接口缺口（50页PDF未包含，必须从正式赛题包/SDK中获取）**：
   - **缺口 A — 逐题字段白名单配置文件**：PDF P3 说明“具体白名单见附件五开头，正式赛按题加载字段权限，随赛题包发布”，但 P44 附件五直接从 `1.数据模型概览` 开始，未附逐题白名单表。
   - **缺口 B — 附件三 VLA 多模态平台接口**：任务 JSON 文件路径/结构（楼宇坐标、车位矩形顶点、禁停区多边形、功能区边界）以及 OCR/语义三元组（时间/地点/行动）和违规车号集合的**提交 API 函数签名与 JSON Schema**。
   - **缺口 C — 附件四 厂仓物流多车协同 SDK 接口**：5 辆车状态并发读取与多车控制下发接口、信标验证码读取与 `A/B/C` 提交接口、动态路障扫描反馈与拓扑更新格式、目标观测提交与泊位精度等级查询接口、**中央路口 6m 互斥区通行权申请与释放 API**、D/E 泊位交付提交 API、以及 `tracks/港口测试赛道-本科组-进阶版.json` 赛道文件。

---

## 三、 裁判保留字段隔离设计（防违规硬约束）
- 依据 PDF P1、P3 及任务书第 6 节：**训练端可见的数据模型不等同于正式题允许读取的字段**。
- 本队在 `src/adapters/whitelist_guard.py` 中建立**显式白名单投影机制**：
  1. 任何原始仿真消息进入业务模块前，必须经过按题配置的 `AllowedFieldPolicy` 裁剪；
  2. 严禁使用 `obs.__dict__` 反射扫描隐藏真值、裁判评分器内部状态、未解锁的 D/E 精确坐标或隐藏违规答案；
  3. 对每个实际使用的字段在代码注释与本文档中登记：`来源 -> 许可依据 -> 用途 -> 缺失降级方案`。

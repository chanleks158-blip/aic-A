# AI_USAGE.md — 生成式 AI 工具合规使用真实记录

依据《AIC·智能驾驶感知与决策仿真专项赛竞赛规则及作品提交要求》第 2–3 页关于“按要求披露第三方代码、开源模型、数据和生成式工具使用情况及许可；参赛队独立完成核心算法，禁止代作”之规定，如实记录本队开发全过程中的 AI 工具辅助事项。

---

## 1. 使用边界声明
- **使用的辅助工具**：Google Antigravity 编程辅助工作区（仅在 `Team_A` 独立工作区内运行）。
- **严格禁止事项**：训练原型中的 AI 贡献见下表；正式作品的核心算法归属须由队员按实际设计和实现核对；未使用 AI 访问任何未公开裁判数据或其他参赛队代码；未利用披露替代学生原创义务。
- **合规辅助范围**：竞赛规则条款整理与页码索引、公开文档调研、工程目录初始化、离线评分公式核对脚本、字段白名单防越界包装器、匿名化合规检查脚本、单元测试框架与算法数学原理讨论。

---

## 2. 分阶段 AI 辅助明细记录

| 日期 | 辅助类别 | 具体输出文件/内容 | 核心算法是否由学生独立实现 | 审核人 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-03 | 规则梳理与冲刺规划 | 解析50页规则PDF与官网公开通知，生成 `docs/RULE_MATRIX.md`、`docs/TASK_COVERAGE.md`、`docs/SDK_AUDIT.md`、`docs/BLOCKERS.md`、`docs/MASTER_PLAN.md`、`docs/SUBMISSION_CHECKLIST.md`。 | 是（此阶段无核心比赛算法代写，核心模块均留为学生设计与实现接口） | 待队长复核 |
| 2026-12-03 | 非核心工程与测试脚手架 | 建立目录骨架、`configs/default_limits.yaml`、`src/adapters/` 数据结构与白名单守卫骨架、`evaluation/score_calculator.py` 离线规则计分复算器、`scripts/check_isolation_and_anonymity.py` 匿名检查脚本及 `tests/unit/` 离线测试。 | 是（非核心工程工具） | 待队长复核 |
| 2026-12-03 | 无 SDK 阶段四大模块离线原型基线（应用户请求提前搭建） | 在尚无官网账号与正式 SDK 阶段，搭建离线参考基线与 2D Mock 环境：`src/driving/{geometry,controllers}.py`、`src/planning/{road_graph,scenario_fsm}.py`、`src/parking/geometric_planner.py`、`src/perception/ocr_interface.py`、`src/multimodal/{instruction_slicer,violation_engine}.py`、`src/logistics/{topology,dynamic_window,coordinator}.py` 及 `tests/mock_sim/kinematic_env.py`、`tests/integration/test_all_four_modules_offline.py`。 | **待学生二次原创重构与标定**：上述代码为离线参考原型，接入真实 SDK 后须由本队参赛学生亲自消化推导、改写核心策略与参数标定，并独立通过原创性核验，**严禁未经理解与独立迭代直接提交**。 | 待队长复核 |
| 2026-12-03 | 官方手册解析与真实 SDK 适配桥 | 归档 `i-mylab.com` 8 份官方手册至 `inputs/official/`，在 `Team_A\.venv` 安装 `metacar==0.4.0` 与 `metacar-multiagent==0.1.2`，搭建非核心协议适配层 `src/adapters/live_metacar_bridge.py`、`live_multiagent_bridge.py` 及 5 秒坐标系标定工具 `scripts/calibrate_real_sdk.py`。 | 是（协议转换与标定工具；核心控制/规划/感知/物流算法仍须学生实测原创迭代） | 待队长复核 |
| 2026-12-03 | 训练界面操作与结果整理（OpenAI Codex） | 在训练列表中启动场景、核对结算画面，并整理截图、日志和实测分数。车辆由本队现有运行器控制。 | 本阶段仅操作训练界面及记录实测，未修改核心算法。 | 待队长复核 |
| 2026-12-03 | 港口 SDK 接口核对（OpenAI Codex） | 复用官方状态读取，修复路口占用者清空后继续保留旧授权的问题，并用离线测试覆盖授权释放。 | 既有调度策略由队员复核，本次仅修复 SDK 状态同步。 | 待队长复核 |

| 2026-12-04 | 训练原型联调与实测（OpenAI Codex） | 将既有泊车路径接入实机，按倒车记录调整末段转向；对接左侧车道拓扑和原换道模块；修复桌面尺寸恢复与结算识别。 | 本次代码和参数有 AI 实质贡献，正式参赛版本须由队员独立实现并核验。 | 待队员复核 |

| 2026-12-04 | 多模态与多车训练接口（OpenAI Codex） | 对接摄像头、离线 OCR、官方车辆观测和训练客户端监看。安装依赖与模型哈希见 THIRD_PARTY。 | AI 参与训练原型实现，实测和学生独立实现分别记录。 | 待团队复核 |

| 2026-12-04 | 训练巡检与导航联调（OpenAI Codex） | 补充训练中出现的时限表达，分开巡检车辆控制与任务交卷，依据任务区边界生成观察路径。 | AI 参与训练原型，正式参赛核心算法须由队员独立实现。 | 待团队复核 |

| 2026-12-04 | 港口巡检与连续场景训练复测（OpenAI Codex） | 依据公开道路后继关系连接车道，按巡检车可见对象安排扫描，增加重复碰撞中止与连续子场景切换回归测试。 | AI 实质参与训练原型；正式作品由队员独立设计、实现和核验。 | 待团队复核 |

| 2026-12-04 | 训练相机识别及港口局部避让（OpenAI Codex） | 在官方摄像头中识别地面车位线、禁停网纹与车身贴纸，并将官方静态物体尺寸用于通路余量和受阻恢复。 | 训练原型由 AI 实质参与，正式版本须由参赛队员独立完成。 | 待队员复核 |

| 2026-12-04 | 城市单项成绩核验与文本导航原句复核（OpenAI Codex） | 调整超车回归前的升档响应，复核平台与实际轨迹的差异，保留导航时间指令的原始行前缀。 | 均为训练原型，有 AI 实质贡献。 | 待队员复核 |

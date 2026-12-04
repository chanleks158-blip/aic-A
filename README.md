# Team_A — 第八届 AIC 智能驾驶感知与决策仿真专项赛（独立完整工程）

> **重要隔离提示**：当前项目已初始化于独立子目录 `E:\反重力\Team_A\`。在开展多轮开发前，请将编辑器工作区根目录直接锁定到本目录（或迁移至 `E:\AIC2026\Team_A\` 后单独打开），切勿以多项目共享父目录作为工作区。

## 1. 项目定位与技术路线
- **队伍标识**：`Team_A`（独立完整参赛队伍，覆盖全部适用赛题，冲击国赛一等奖）
- **核心架构路线**：**分层可解释架构** —— `任务状态机 + 几何路径跟踪（自适应前视 Pure Pursuit / Stanley 学生对比选型） + 纵向带前馈 PID 控制 + 独立安全护栏（Safety Guard） + 确定性多模态语义切片 + 事件驱动多车协同与官方互斥授权锁`。
- **冲奖优先级**：`真实SDK最小闭环 -> 四大板块100%覆盖 -> 消灭归零与超时 -> 消除大额压线/超速/碰撞扣分 -> 未见条件泛化 -> 合理争取平顺加分与时间附加分`。

## 2. 目录结构说明
```text
Team_A/
  README.md                 # 工程说明与快速运行指南（正式提交时生成匿名版至 submission/）
  PROJECT_STATUS.md         # 跨会话真实进度、阻塞与下一步交接台账
  TEAM_SCOPE.md             # 独立参赛边界、工作区隔离与原创合规宪章
  configs/
    default_limits.yaml     # 基于官方50页规则提炼的分模块安全运动学与评分阈值配置
  inputs/official/          # 存放官方规则PDF副本、正式SDK包与训练样题（只读参考）
  src/
    adapters/               # 平台SDK适配层与逐题字段白名单过滤器（防误读裁判保留字段）
    driving/                # 横纵向运动控制与道路行为（由本队学生设计实现核心控制律）
    planning/               # 拓扑图搜索、局部轨迹与变道/路口决策（学生原创核心）
    parking/                # 垂直/平行/异形/斜坡泊车规划与对位控制（学生原创核心）
    perception/             # 摄像头图像预处理、合法OCR与贴纸/车型识别（学生原创核心）
    multimodal/             # 指令原文无损切片、停车越界几何判定与合规上报（学生原创核心）
    logistics/              # 厂仓五车状态机、封路重规划、中央路口官方授权锁（学生原创核心）
    safety/                 # 独立安全检查器（限速、加速度<=5m/s²、停止线0-3m、防归零）
  evaluation/               # 离线评分复算器（严格对齐附件一至四公式与边界规则）
  scripts/                  # 环境隔离启动脚本、匿名提交包扫描与哈希校验工具
  tests/                    # 离线纯逻辑单元测试、集成回归测试
  docs/                     # 规则矩阵、全题覆盖表、SDK审计、冲刺总计划、48h行动表及合规台账
  submission/               # candidate/（内部候选包）与 frozen/（经学生确认冻结包）
  private/                  # 实名资格核验材料与本地私密配置（Git忽略，严禁入匿名包）
```

## 3. 独立环境初始化与离线测试命令（Windows PowerShell）
在不污染全局 Python 与缓存的前提下，于 `Team_A` 根目录执行：

```powershell
# 1. 进入本队根目录并设置进程级本地缓存路径
Set-Location -LiteralPath "E:\反重力\Team_A"
$env:TEMP = "$PWD\tmp"; $env:TMP = "$PWD\tmp"
$env:PIP_CACHE_DIR = "$PWD\cache\pip"; $env:HF_HOME = "$PWD\cache\hf"

# 2. 创建并激活本队专属虚拟环境（首次执行）
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 3. 运行不依赖真实SDK的离线评分复算、安全护栏、交付入口与匿名检查单元测试
python -m pytest tests -v

# 4. 运行统一实机入口（先启动等待官方 SDK 握手，再在元动力客户端点击【启动场景】）
python main.py                    # 自动覆盖 27 项城市单项 + 5 项连续道路 + 3 项 VLA 多模态
python main.py --mode logistics   # 多车协同（港口迷雾）

# 5. 一键生成干净匿名交付包（输出 submission/frozen/code/ 与 code_deliverable.zip）并做合规扫描
python scripts/build_deliverable.py
python scripts/check_isolation_and_anonymity.py --root . --scan-submission submission/frozen/code
```

## 4. 核心文档索引
- 全周期冲刺国一总计划与提交规范详解：[docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)
- 50页规则—程序需求—证据矩阵：[docs/RULE_MATRIX.md](docs/RULE_MATRIX.md)
- 全赛题（27+5+3+9项）得分与覆盖追踪表：[docs/TASK_COVERAGE.md](docs/TASK_COVERAGE.md)
- 单车数据模型审计与SDK缺口清单：[docs/SDK_AUDIT.md](docs/SDK_AUDIT.md)
- 分层候选架构、接口契约与学生原创任务单：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 集中阻塞与待向组委会澄清事项：[docs/BLOCKERS.md](docs/BLOCKERS.md)
- 匿名提交、录屏规范与复核材料检查单：[docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)
- 跨会话实时状态与未来48小时行动表：[PROJECT_STATUS.md](PROJECT_STATUS.md)

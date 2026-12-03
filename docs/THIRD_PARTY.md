# THIRD_PARTY.md — 第三方开源代码、模型与数据许可证登记表

依据规则 PDF 第 2–4 页及第 49 页要求，所有纳入项目的第三方依赖包、开源算法参考、预训练模型权重及许可证信息必须在此如实登记，并在匿名提交包中保留许可证要求的原始版权声明。

---

## 一、 Python 开源软件依赖库

| 名称 | 用途 | 许可证 (License) | 离线可用性 | 备注 |
| :--- | :--- | :--- | :---: | :--- |
| `numpy` | 基础矩阵与向量几何计算 | BSD-3-Clause | 是 | 标准科学计算库 |
| `scipy` | 样条曲线插值、KDTree 最近邻检索 | BSD-3-Clause | 是 | 辅助轨迹平滑与点查询 |
| `pydantic` | 配置与数据模型类型校验 | MIT | 是 | 非核心数据校验 |
| `PyYAML` | 读取 `configs/*.yaml` 配置文件 | MIT | 是 | 配置解析 |
| `opencv-python-headless` | 摄像头图像裁剪、色彩空间转换、形态学处理 | Apache-2.0 | 是 | Headless 版避免无GUI服务器报错 |
| `pytest` | 本地离线单元测试与回归验证 | MIT | 是 | 仅开发测试使用 |

---

## 二、 官方 SDK 与平台资源（待放入 `inputs/official/` 后登记精确版本号）

| 名称 | 版本 / SHA-256 | 来源 | 许可范围 |
| :--- | :--- | :--- | :--- |
| `metacar`（单车/连续/VLA 官方 Python SDK） | `0.4.0`（已安装至本队 `.venv`） | PyPI / `i-mylab.com` 官方发布 | 平台官方 SDK；正式提交前确认评测镜像是否预装 |
| `metacar-multiagent`（多车协同官方扩展包） | `0.1.2`（已安装至本队 `.venv`） | PyPI / `YDL-Simulation/metacar-multiagent` | 平台官方多车扩展 SDK；依赖 `metacar 0.4.0` |

---

## 三、训练环境文字识别依赖

本队训练环境安装 RapidOCR 1.4.4（Apache-2.0）与 ONNX Runtime 1.23.2（MIT）。使用 RapidOCR 发行包附带的原始模型，未微调。正式评测镜像兼容性与许可材料由队员提交前核对。以下大小及 SHA-256 来自本机安装包。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| ch_PP-OCRv4_det_infer.onnx | 4745517 | d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9 |
| ch_PP-OCRv4_rec_infer.onnx | 10857958 | 48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b |
| ch_ppocr_mobile_v2.0_cls_infer.onnx | 585532 | e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c |

本次新增依赖的软件包许可见本队虚拟环境对应 dist-info/METADATA 以及随包 LICENSE/COPYING 文件。

- onnxruntime 1.23.2，MIT License。
- Pillow 12.3.0，MIT-CMU。
- Shapely 2.1.2，BSD 3-Clause。
- coloredlogs 15.0.1，MIT。
- flatbuffers 25.12.19，Apache 2.0。
- humanfriendly 10.0，MIT。
- mpmath 1.3.0，BSD。
- protobuf 7.36.2，3-Clause BSD License。
- pyclipper 1.4.0，MIT。
- pyreadline3 3.5.6，BSD。
- six 1.17.0，MIT。
- sympy 1.14.0，BSD。
- tqdm 4.70.1，MPL-2.0 AND MIT。

本机使用 CPU 双线程识别一张 960×540 的结算截图用时 1.253 秒，读出“测试结束”和“总分：0.00”。该耗时仅供训练环境排程。

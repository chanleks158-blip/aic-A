"""轻量离线 OCR 可插拔适配层与纯 NumPy 车身颜色贴纸分类器。

说明：
- 在拿到真实平台图像与镜像白名单前，通过 BaseOCREngine 解耦视觉后端；
- 提供 RapidOCR ONNX 惰性包装器（Apache-2.0 许可证，CPU 毫秒级离线运行，拿到镜像确认后再安装）
  与 MockOCREngine（用于离线单元测试）；
- 附带基于纯 RGB->HSV 像素占比的车身贴纸颜色分类器，用于附件三功能区颜色限制规则。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class OCRDetection:
    text: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


class BaseOCREngine(ABC):
    """统一 OCR 引擎抽象接口。"""

    @abstractmethod
    def recognize(self, image: Any) -> List[OCRDetection]:
        raise NotImplementedError


class MockOCREngine(BaseOCREngine):
    """离线测试专用 Mock OCR，按预设映射或透传文本返回识别结果。"""

    def __init__(self, canned_results: Optional[Sequence[OCRDetection]] = None) -> None:
        self._canned = list(canned_results or [])

    def recognize(self, image: Any) -> List[OCRDetection]:
        if isinstance(image, str):
            return [OCRDetection(text=image, confidence=0.99)]
        return list(self._canned)


class RapidOCRLazyAdapter(BaseOCREngine):
    """RapidOCR (ONNXRuntime) 惰性适配器：仅在显式实例化时导入，避免未装包时阻断测试。"""

    def __init__(self) -> None:
        import os
        if os.name == "nt":
            import ctypes
            from pathlib import Path
            system_dlls = Path(os.environ["WINDIR"]) / "System32"
            self._runtime_dlls = [ctypes.WinDLL(str(system_dlls / name)) for name in (
                "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_atomic_wait.dll"
            )]
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "尚未安装 rapidocr_onnxruntime；请先确认官方评测镜像许可后再在本队 .venv 中安装。"
            ) from exc
        self._engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)

    def recognize_line(self, crop: Any) -> List[OCRDetection]:
        """已定位的单行标牌直接识字，避免在紧裁区域二次漏检。"""
        results, _ = self._engine(crop, use_det=False, use_cls=False, use_rec=True)
        height, width = crop.shape[:2]
        return [OCRDetection(text.strip(), float(score), (0, 0, width, height))
                for text, score in (results or [])]


    def recognize_sticker_candidate(self, crop, known_prefixes):
        """仅当字符概率仍支持同场已观察到的字母前缀时，恢复低清编号。"""
        import re
        import numpy as np
        if not known_prefixes:
            return None
        recognizer=self._engine.text_rec
        _,height,width=recognizer.rec_image_shape
        batch=recognizer.resize_norm_img(crop,max(width/height,crop.shape[1]/crop.shape[0]))
        predictions=recognizer.session(batch[np.newaxis].astype(np.float32))[0][0]
        alphabet=recognizer.postprocess_op.character
        indexes=np.argmax(predictions,axis=1)
        keep=np.flatnonzero((indexes!=0)&np.r_[True,indexes[1:]!=indexes[:-1]])
        chars=[alphabet[indexes[i]] for i in keep]
        if len(chars)<3 or "-" not in chars:
            return None
        middle=chars.index("-")
        tail="".join(chars[middle+1:])
        if not re.fullmatch(r"[0-9]{1,5}",tail) or not 1<=middle<=3:
            return None
        if min(float(predictions[i,indexes[i]]) for i in keep[middle:])<0.70:
            return None
        candidates=[]
        for prefix in known_prefixes:
            if len(prefix)!=middle:
                continue
            probabilities=[float(predictions[keep[j],recognizer.postprocess_op.dict[char]])
                           for j,char in enumerate(prefix)]
            if min(probabilities)<0.012:
                continue
            preference=sum(np.log(probabilities))
            candidates.append((preference,prefix+"-"+tail))
        candidates.sort(reverse=True)
        if not candidates or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<0.9):
            return None
        return candidates[0][1]

    def recognize(self, image: Any) -> List[OCRDetection]:
        raw_result, _ = self._engine(image)
        if not raw_result:
            return []
        out: List[OCRDetection] = []
        for item in raw_result:
            box, text, score = item[0], str(item[1]), float(item[2])
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            out.append(OCRDetection(text=text.strip(), confidence=score, bbox_xyxy=(min(xs), min(ys), max(xs), max(ys))))
        # 按从上到下、从左到右阅读顺序排序
        out.sort(key=lambda d: (round(d.bbox_xyxy[1] / 18.0), d.bbox_xyxy[0]))
        return out


def classify_sticker_color_rgb(rgb_pixels: Sequence[Tuple[int, int, int]]) -> str:
    """根据 ROI 区域像素 (R, G, B) 主导色相识别贴纸颜色标签（蓝色/红色/绿色/黄色/未知）。

    用于附件三第33页功能区合规审查（如“仅允许贴蓝色标识的车辆停放”）。
    无需第三方重依赖，接入真实相机后学生按仿真光照微调饱和度/色相边界即可。
    """
    if not rgb_pixels:
        return "未知"

    counts = {"红色": 0, "黄色": 0, "绿色": 0, "蓝色": 0}
    for r_i, g_i, b_i in rgb_pixels:
        r, g, b = r_i / 255.0, g_i / 255.0, b_i / 255.0
        cmax = max(r, g, b)
        cmin = min(r, g, b)
        delta = cmax - cmin
        if cmax < 0.2 or delta < 0.15:
            continue  # 跳过灰/黑/白背景像素
        sat = delta / cmax
        if sat < 0.30:
            continue

        if cmax == r:
            hue = 60.0 * (((g - b) / delta) % 6.0)
        elif cmax == g:
            hue = 60.0 * (((b - r) / delta) + 2.0)
        else:
            hue = 60.0 * (((r - g) / delta) + 4.0)

        if hue < 20.0 or hue >= 340.0:
            counts["红色"] += 1
        elif 35.0 <= hue < 75.0:
            counts["黄色"] += 1
        elif 85.0 <= hue < 165.0:
            counts["绿色"] += 1
        elif 190.0 <= hue < 260.0:
            counts["蓝色"] += 1

    best_color, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_color if best_cnt > 0 else "未知"

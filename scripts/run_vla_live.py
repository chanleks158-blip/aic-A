"""VLA 训练入口，使用官方摄像头、任务区域、主车定位与结构化输出。"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters.live_metacar_bridge import (build_vla_extension_output, extract_vla_buildings_lexicon,
                                              to_metacar_vehicle_control)
from src.adapters.schemas import GearMode, VehicleControlCmd
from src.driving.controllers import LateralParams, PurePursuitController
from src.driving.geometry import point_in_convex_polygon, resample_polyline, vehicle_obb_corners, world_to_vehicle_frame
from src.multimodal.instruction_slicer import split_traffic_instruction
from src.perception.ocr_interface import OCRDetection, RapidOCRLazyAdapter
from src.planning.building_navigation import entrance_path, path_around_buildings


def _normalize_vehicle_tag(raw_text, known_prefixes=()):
    """规范车号 OCR 常见字符混淆（尾部 B-O3 -> B-03、已知前缀 8-06 -> B-06 / 0-01 -> C-01 / B06 -> B-06）。"""
    text = raw_text.strip().upper().replace(" ", "")
    m = re.fullmatch(r"([A-Z0-9]{1,3})[-－—.·•]([0-9OODQILZS]{1,5})", text)
    if m:
        pfx, raw_tail = m[1], m[2]
        if pfx == "8" and "B" in known_prefixes:
            pfx = "B"
        elif pfx == "0" and "C" in known_prefixes:
            pfx = "C"
        if re.fullmatch(r"[A-Z]{1,3}", pfx):
            tail = raw_tail.translate(str.maketrans("ODQIL", "00011"))
            if tail.isdigit() and int(tail) > 0:
                return f"{pfx}-{tail}"
    if known_prefixes:
        m2 = re.fullmatch(r"([A-Z]{1,3})([0-9O]{2,5})", text)
        if m2 and m2[1] in known_prefixes:
            tail = m2[2].replace("O", "0")
            if tail.isdigit() and int(tail) > 0:
                return f"{m2[1]}-{tail}"
    return None


def _clean_sticker_crop(crop, target_size=(144, 36)):
    """裁除黄牌 1~2px 黑色外框并以主色常量填充，避免黑框竖线被误读为尾数 1（如 B-061/B-011）。"""
    import numpy as np
    ch, cw = crop.shape[:2]
    tx = 2 if cw >= 22 else (1 if cw >= 14 else 0)
    ty = 1 if ch >= 8 else 0
    inner = crop[ty:max(ty + 1, ch - ty), tx:max(tx + 1, cw - tx)]
    bg = tuple(int(v) for v in np.percentile(inner.reshape(-1, 3), 85, axis=0))
    padded = cv2.copyMakeBorder(inner, 3, 3, 6, 6, cv2.BORDER_CONSTANT, value=bg)
    return cv2.resize(padded, target_size, interpolation=cv2.INTER_CUBIC)


def recognize(frames, engine, parking_survey=False, read_rule_board=False, sticker_memory=None,
              enhanced_sticker=False, functional_stickers=False):
    import numpy as np
    results = []
    rule_keywords = ("允许", "充许", "元许", "禁止", "不得", "仅限", "蓝", "红", "绿", "黄", "三轮", "轿车", "汽车", "卡车", "摩托")
    formats = sticker_memory.setdefault("plate_formats", {}) if enhanced_sticker and sticker_memory is not None else {}
    for frame in frames:
        preferred_format = max(formats, key=lambda key: len(formats[key]), default=None)
        if preferred_format and len(formats[preferred_format]) < 2:
            preferred_format = None
        image = frame.frame
        detections = [] if parking_survey or read_rule_board else engine.recognize(image)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (14, 90, 90), (43, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        proposals = []
        if read_rule_board:
            h_img, w_img = image.shape[:2]
            board_masks = (
                cv2.inRange(hsv, (0, 0, 0), (180, 255, 75)),
                cv2.inRange(hsv, (14, 65, 75), (43, 255, 255)),
            )
            board_boxes = []
            for board_mask in board_masks:
                board_mask[int(h_img * 0.56):] = 0
                board_mask = cv2.morphologyEx(board_mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
                for outline in cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    bx, by, bw, bh = cv2.boundingRect(outline)
                    if bw < 42 or bh < 15 or not 1.2 * bh < bw < 8.5 * bh:
                        continue
                    if cv2.contourArea(outline) < 0.54 * bw * bh:
                        continue
                    board_boxes.append((bw * bh, bx, by, bw, bh, outline))
            for _, bx, by, bw, bh, outline in sorted(board_boxes, key=lambda item: item[0], reverse=True)[:2]:
                x0, y0 = max(0, bx - 3), max(0, by - 3)
                x1, y1 = min(w_img, bx + bw + 3), min(h_img, by + bh + 3)
                roi = image[y0:y1, x0:x1]
                quad = cv2.approxPolyDP(outline, 0.025 * cv2.arcLength(outline, True), True).reshape(-1, 2)
                if len(quad) == 4 and cv2.isContourConvex(quad):
                    edges = quad[np.argsort(quad[:, 0])]
                    left, right = (edge[np.argsort(edge[:, 1])] for edge in (edges[:2], edges[2:]))
                    source = np.float32([left[0], right[0], right[1], left[1]])
                    target = np.float32([[4, 4], [397, 4], [397, 175], [4, 175]])
                    panel = cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, target), (402, 180))
                else:
                    panel = cv2.resize(roi, (402, 180), interpolation=cv2.INTER_CUBIC)
                if np.std(panel) < 8:
                    continue
                for panel_view in (panel, cv2.flip(panel, 1)):
                    for hit in engine.recognize(panel_view):
                        if (hit.confidence >= 0.62 and
                                any(keyword in hit.text for keyword in rule_keywords)):
                            detections.append(OCRDetection(hit.text, hit.confidence, (bx, by, bx + bw, by + bh)))
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            survey = parking_survey or read_rule_board
            if functional_stickers and w >= 25 and h >= 11 and image.shape[0] * 0.42 < y < image.shape[0] * 0.64:
                yellow_rows = mask[y:y+h, x:x+w] > 0
                widths = np.count_nonzero(yellow_rows, axis=1)
                # 三轮车的黄色顶棚可能和编号牌连在一起。用连续的色块宽度突变把车牌单独裁出。
                for seam in range(6, min(h-2, 31)):
                    previous_width = float(np.median(widths[max(0, seam-5):seam]))
                    if previous_width < 7 or widths[seam] <= 1.55 * previous_width or widths[seam+1] <= 1.35 * previous_width:
                        continue
                    for row in range(6, seam - 1):
                        if max(widths[row], widths[row+1]) < 0.72 * np.median(widths[2:row]):
                            seam = row
                            break
                    row_edges = [np.flatnonzero(row) for row in yellow_rows[:seam] if np.count_nonzero(row) >= 5]
                    if not row_edges:
                        continue
                    left = max(0, int(np.median([cols[0] for cols in row_edges])) - 1)
                    right = min(w, int(np.median([cols[-1] for cols in row_edges])) + 2)
                    if not 1.35 * seam <= right - left <= 7 * seam:
                        continue
                    x0, x1 = x + left, x + right
                    quad = np.int32([[[x0, y]], [[x1, y]], [[x1, y + seam]], [[x0, y + seam]]])
                    proposals.append((2.25 * (right-left) * seam, x0, y, right-left, seam, quad))
                    break
            if w >= 9 and h >= 4 and 1.2 * h <= w <= 10 * h and w < image.shape[1] * 0.75 and y < image.shape[0] * 0.8:
                if survey and (y > image.shape[0] * 0.62 or y + h < image.shape[0] * 0.28):
                    continue
                fill = cv2.contourArea(contour) / max(1.0, float(w * h))
                ink = float(np.mean(hsv[y:y + h, x:x + w, 2] < 115))
                # 排除禁停区地面斜向黄色网格（低填充度或无黑色字符墨迹），避免挤占车顶标牌配额。
                min_ink = 0.014 if functional_stickers else 0.03
                if survey and w <= 4 * h and (fill < 0.42 or ink < min_ink):
                    continue
                score = w * h
                if survey:
                    horizon_bonus = 1.6 if image.shape[0] * 0.38 <= y + h / 2 <= image.shape[0] * 0.60 else 1.0
                    score = horizon_bonus * min(w, 110) * min(h, 37) / (1 + abs(y + h / 2 - image.shape[0] * 0.50) / 35)
                proposals.append((score, x, y, w, h, contour))
                if (parking_survey or read_rule_board) and w > 4 * h and h >= 8:
                    # 顶棚的黄色横带可能与上方编号牌粘连，单独读取横带以上的小矩形。
                    local = (mask[y:y + h, x:x + w] > 0)
                    counts = np.sum(local, axis=1)
                    wide = np.flatnonzero(counts > 0.48 * w)
                    if len(wide) and wide[0] >= 4:
                        cut = int(wide[0])
                        ys, xs = np.nonzero(local[:cut])
                        if len(xs):
                            left, right = int(xs.min()), int(xs.max() + 1)
                            if 1.2 * cut < right - left < 5 * cut:
                                sx, sw = x + left, right - left
                                poly = np.int32([[[sx, y]], [[sx + sw, y]], [[sx + sw, y + cut]], [[sx, y + cut]]])
                                proposals.append((1.8 * min(sw, 110) * min(cut, 37), sx, y, sw, cut, poly))
        limit = 4 if parking_survey or read_rule_board else 3
        for rank, (_, x, y, w, h, contour) in enumerate(sorted(proposals, key=lambda p: p[0], reverse=True)[:limit]):
            min_width, min_height = (12, 5) if enhanced_sticker else (14, 6)
            if (parking_survey or read_rule_board) and (w < min_width or h < min_height):
                continue
            if parking_survey or w < 125:
                crop = image[y:y + h, x:x + w]
                known_prefixes = sticker_memory.get("prefixes", set()) if sticker_memory is not None else set()
                tag_pattern = r"[A-Za-z]{1,3}[-－][0-9]{1,5}"

                def _best_valid(cand_list, min_conf=0.75):
                    best = None
                    for item in cand_list:
                        norm = _normalize_vehicle_tag(item.text, known_prefixes)
                        if norm and item.confidence >= min_conf:
                            if best is None or item.confidence > best.confidence:
                                best = OCRDetection(norm, item.confidence)
                    return best

                clean_pad = _clean_sticker_crop(crop)
                hits = engine.recognize_line(clean_pad)
                best_hit = _best_valid(hits, 0.75)
                hits_flip = []
                if (parking_survey or read_rule_board) and best_hit is None:
                    hits_flip = engine.recognize_line(cv2.flip(clean_pad, 1))
                    best_hit = _best_valid(hits_flip, 0.75)
                    if best_hit is None and not hits:
                        hits = hits_flip
                has_digit_hint = any(any(ch.isdigit() or ch == "-" for ch in item.text) for item in hits + hits_flip)
                if (parking_survey or read_rule_board) and best_hit is None and has_digit_hint and w >= 24 and h >= 9:
                    # 仅对确实含数字/连字符线索的较大标牌补跑一次高对比灰度，跳过无字噪点。
                    gray = cv2.cvtColor(clean_pad, cv2.COLOR_BGR2GRAY)
                    gray_bgr = cv2.cvtColor(cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
                    best_hit = _best_valid(
                        engine.recognize_line(gray_bgr) + engine.recognize_line(cv2.flip(gray_bgr, 1)),
                        0.75,
                    )
                if enhanced_sticker and rank < 2 and (best_hit is None or best_hit.confidence < 0.84):
                    quad = cv2.approxPolyDP(contour, 0.045 * cv2.arcLength(contour, True), True).reshape(-1, 2)
                    if len(quad) == 4 and cv2.isContourConvex(quad):
                        edges = quad[np.argsort(quad[:, 0])]
                        left, right = (edge[np.argsort(edge[:, 1])] for edge in (edges[:2], edges[2:]))
                        source = np.float32([left[0], right[0], right[1], left[1]])
                        destination = np.float32([[4, 4], [139, 4], [139, 31], [4, 31]])
                        rectified = cv2.warpPerspective(
                            image, cv2.getPerspectiveTransform(source, destination), (144, 36),
                            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
                        )
                        corrected = _best_valid(
                            engine.recognize_line(rectified) + engine.recognize_line(cv2.flip(rectified, 1)),
                            0.81,
                        )
                        if corrected and (best_hit is None or corrected.confidence > best_hit.confidence):
                            best_hit = corrected
                if functional_stickers and rank < 3 and y >= image.shape[0] * 0.43 and w >= 14 and h >= 5 and (
                        best_hit is None or best_hit.confidence < 0.86):
                    widened = image[max(0, y-3):min(image.shape[0], y+h+1),
                                    max(0, x-1):min(image.shape[1], x+w)]
                    luma = cv2.cvtColor(widened, cv2.COLOR_BGR2GRAY)
                    contrast = cv2.normalize(luma, None, 0, 255, cv2.NORM_MINMAX)
                    high_contrast = cv2.resize(cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR), None,
                                               fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                    refined = _best_valid(engine.recognize_line(high_contrast) +
                                          engine.recognize_line(cv2.flip(high_contrast, 1)), 0.78)
                    if refined and (best_hit is None or refined.confidence > best_hit.confidence):
                        best_hit = refined
                if preferred_format and (best_hit is None or (
                        best_hit.text.split("-")[0], len(best_hit.text.split("-")[1])) != preferred_format):
                    # 低清斜牌的边框会被识为数字。只在已从多辆车读到统一格式、候选有字形线索时复查原裁框。
                    if has_digit_hint and w >= 19 and h >= 7:
                        loose = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                        alternate = []
                        for variant in (loose, cv2.flip(loose, 1)):
                            for candidate in engine.recognize_line(variant):
                                tag = _normalize_vehicle_tag(candidate.text, known_prefixes)
                                if tag:
                                    prefix, suffix = tag.split("-")
                                    if (prefix, len(suffix)) == preferred_format:
                                        alternate.append(OCRDetection(tag, candidate.confidence))
                        extra = max(alternate, key=lambda item: item.confidence, default=None)
                        if extra and extra.confidence >= 0.79:
                            best_hit = extra
                if best_hit is not None:
                    hits = [best_hit]
                if sticker_memory is not None and (parking_survey or read_rule_board):
                    prefixes = sticker_memory.setdefault("prefixes", set())
                    counts = sticker_memory.setdefault("candidate_views", {})
                    # 仅用近距清晰标牌（h>=11 且 conf>=0.86）或车门白字建立场内真实前缀，避免远处 7px 错字污染前缀。
                    for item in hits:
                        if re.fullmatch(tag_pattern, item.text) and item.confidence >= 0.86 and h >= 11:
                            prefixes.add(item.text.upper().replace("－", "-").split("-")[0])
                    for item in detections:
                        if re.fullmatch(tag_pattern, item.text) and item.confidence >= 0.86:
                            prefixes.add(item.text.upper().replace("－", "-").split("-")[0])
                    # 远处极小标牌（h<=10）若读出与场内已知前缀矛盾的字母（如 B-04 误读成 R-04），优先用已知前缀 CTC 概率核验。
                    if prefixes and h <= 10 and hits:
                        top_h = hits[0]
                        if re.fullmatch(tag_pattern, top_h.text):
                            pfx = top_h.text.upper().split("-")[0]
                            if pfx not in prefixes:
                                recovered = engine.recognize_sticker_candidate(clean_pad, prefixes) or engine.recognize_sticker_candidate(cv2.flip(clean_pad, 1), prefixes)
                                hits = [OCRDetection(recovered, 0.78)] if recovered else []
                    if prefixes and has_digit_hint and w >= 18 and h >= 8 and not any(
                            re.fullmatch(tag_pattern, item.text) and item.confidence >= 0.82 for item in hits):
                        tag = engine.recognize_sticker_candidate(clean_pad, prefixes) or engine.recognize_sticker_candidate(cv2.flip(clean_pad, 1), prefixes)
                        if tag:
                            views = counts.setdefault(tag, set())
                            views.add((str(frame.id), round((x + w / 2) / 12), round(w / 4)))
                            same_body = any(
                                item.text.upper().replace("－", "-") == tag and item.confidence >= 0.82
                                and y + h < (item.bbox_xyxy[1] + item.bbox_xyxy[3]) / 2 < y + 3 * w
                                and abs((item.bbox_xyxy[0] + item.bbox_xyxy[2]) / 2 - x - w / 2) < 2 * w
                                for item in detections)
                            if len(views) >= 2 or same_body:
                                hits = [OCRDetection(tag, 0.77)]
                for hit in hits:
                    if (parking_survey or read_rule_board) and re.fullmatch(tag_pattern, hit.text) and hit.confidence >= 0.75:
                        # 同一车身侧面与车顶均已读出时，用车顶位置做地面投影。
                        detections = [item for item in detections if not (
                            item.text.upper() == hit.text.upper() and item.bbox_xyxy[1] > y + h
                            and item.bbox_xyxy[1] < y + 3 * w
                            and abs((item.bbox_xyxy[0] + item.bbox_xyxy[2]) / 2 - x - w / 2) < 2 * w)]
                    if hit.text and hit.confidence >= 0.55 and hit.text not in {d.text for d in detections}:
                        detections.append(OCRDetection(hit.text, hit.confidence, (x, y, x + w, y + h)))
        if parking_survey or read_rule_board:
            # 部分车顶牌与车篷同色相连，车身侧面的白字提供第二个真实读数；先过滤掉非有色车门上的白地线。
            low = int(image.shape[0] * 0.50)
            high = int(image.shape[0] * 0.81)
            strips = []
            thresholds = [(155, 90, 5)]
            if enhanced_sticker:
                # 阳光背面的字样更暗，斜看时字符间隔更宽。
                thresholds.append((130, 85, 7))
            for minimum_value, maximum_saturation, horizontal_gap in thresholds:
                whites = cv2.inRange(hsv[low:high], (0, 0, minimum_value), (180, maximum_saturation, 255))
                joined = cv2.morphologyEx(whites, cv2.MORPH_CLOSE, np.ones((2, horizontal_gap), np.uint8))
                for cont in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    x, y, w, h = cv2.boundingRect(cont)
                    y += low
                    if not (14 <= w <= 110 and 4 <= h <= 23 and 1.8 * h < w < 7.0 * h):
                        continue
                    halo = hsv[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4]
                    # 车门白字周围有高饱和车漆，地面停车线周围是低饱和灰路面。
                    if float(np.mean((halo[:, :, 1] > 105) & (halo[:, :, 2] > 30))) < 0.20:
                        continue
                    strips.append((w * h, x, y, w, h))
            known_prefixes = sticker_memory.get("prefixes", set()) if sticker_memory is not None else set()
            read_boxes = []
            for _, x, y, w, h in sorted(strips, reverse=True):
                if len(read_boxes) >= (5 if enhanced_sticker else 3):
                    break
                if enhanced_sticker and any(
                        abs(x + w / 2 - bx) < 4 and abs(y + h / 2 - by) < 3
                        for bx, by in read_boxes):
                    continue
                read_boxes.append((x + w / 2, y + h / 2))
                crop = image[max(0, y - 3):y + h + 3, max(0, x - 4):x + w + 4]
                text_img = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                for hit in engine.recognize_line(text_img):
                    norm = _normalize_vehicle_tag(hit.text, known_prefixes)
                    if hit.confidence < 0.78 or not norm:
                        continue
                    pfx = norm.split("-")[0]
                    if known_prefixes and pfx not in known_prefixes:
                        recovered = engine.recognize_sticker_candidate(text_img, known_prefixes)
                        if recovered:
                            norm = recovered
                        elif hit.confidence < 0.94:
                            continue
                    if any(d.text.upper() == norm.upper() for d in detections):
                        continue
                    # 优先映射至同车上方车顶标牌；侧面视角车顶牌侧薄不可见时，直接保留车门白字框。
                    candidates = [(px, py, pw, ph) for _, px, py, pw, ph, _cont in proposals
                                  if py + ph < y and y - py < 4 * w and 0.45 * w <= pw <= 2.8 * w and abs(px + pw / 2 - x - w / 2) < 1.7 * w]
                    if candidates and not enhanced_sticker:
                        px, py, pw, ph = min(candidates, key=lambda a: abs(a[0] + a[2] / 2 - x - w / 2) + 0.18 * (y - a[1]))
                        detections.append(OCRDetection(norm, hit.confidence, (px, py, px + pw, py + ph)))
                    else:
                        detections.append(OCRDetection(norm, hit.confidence, (x, y, x + w, y + h)))
        if functional_stickers:
            # 提取比局部车漆更亮的小字。蓝车在阴影里时，编号仍呈蓝色，无法用固定白色阈值找到。
            red_channel = image[:, :, 2]
            relief = cv2.morphologyEx(red_channel, cv2.MORPH_TOPHAT, np.ones((7, 11), np.uint8))
            text_mask = np.uint8(relief > 24) * 255
            text_mask[:int(image.shape[0] * 0.508)] = 0
            text_mask[int(image.shape[0] * 0.72):] = 0
            text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
            strips = []
            for outline in cv2.findContours(text_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(outline)
                if not (15 <= w <= 102 and 4 <= h <= 24 and 1.65*h <= w <= 9*h):
                    continue
                if any(x <= (b[0]+b[2])/2 <= x+w and y-3 <= (b[1]+b[3])/2 <= y+h+3 and
                       item.confidence >= 0.82 for item in detections for b in (item.bbox_xyxy,)):
                    continue
                halo = hsv[max(0, y-3):y+h+4, max(0, x-3):x+w+4]
                if np.mean(halo[:, :, 1] > 70) < 0.33:
                    continue
                strips.append((w*h, x, y, w, h))
            known_prefixes = sticker_memory.get("prefixes", set()) if sticker_memory is not None else set()
            for _, x, y, w, h in sorted(strips, reverse=True)[:5]:
                tile = image[max(0, y-2):y+h+2, max(0, x-3):x+w+3]
                readout = []
                for channel in (tile[:, :, 2], cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)):
                    contrast = cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX)
                    contrast = cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)
                    enlarged = cv2.resize(contrast, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                    for hit in engine.recognize_line(enlarged):
                        tag = _normalize_vehicle_tag(hit.text, known_prefixes)
                        if tag and hit.confidence >= 0.75:
                            readout.append((hit.confidence, tag))
                    if readout and readout[-1][0] >= 0.83:
                        break
                if readout:
                    confidence, tag = max(readout)
                    if not any(item.text == tag for item in detections):
                        detections.append(OCRDetection(tag, confidence, (x, y, x+w, y+h)))
            from src.perception.live_sticker_observations import visible_open_cabin, visible_sedan
            if len(known_prefixes) == 1:
                # 浅明车漆会抬高整车亮度。用车身相邻深蓝区域限定车门字样，再校正轻微斜视。
                door_mask = np.uint8(red_channel > 125) * 255
                door_mask[:int(image.shape[0] * 0.535)] = 0
                door_mask[int(image.shape[0] * 0.71):] = 0
                door_mask = cv2.morphologyEx(door_mask, cv2.MORPH_CLOSE, np.ones((2, 5), np.uint8))
                side_labels = []
                for outline in cv2.findContours(door_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    x, y, w, h = cv2.boundingRect(outline)
                    if not (18 <= w <= 68 and 5 <= h <= 17 and 2.25*h <= w <= 6.3*h):
                        continue
                    box = (x, y, x+w, y+h)
                    tile = image[max(0, y-3):y+h+2, max(0, x-2):x+w+2]
                    if np.mean(tile[:, :, 0].astype(np.int16) - tile[:, :, 2] > 25) < 0.5:
                        continue
                    if not visible_sedan(image, box, "蓝色"):
                        continue
                    if any(x-4 < (hit.bbox_xyxy[0]+hit.bbox_xyxy[2])/2 < x+w+4 and
                           y-4 < (hit.bbox_xyxy[1]+hit.bbox_xyxy[3])/2 < y+h+4
                           and hit.confidence >= 0.79 for hit in detections):
                        continue
                    side_labels.append((w*h, box, tile))
                for _, box, tile in sorted(side_labels, key=lambda item: item[0], reverse=True)[:3]:
                    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
                    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
                    gray = cv2.copyMakeBorder(gray, 2, 3, 3, 3, cv2.BORDER_CONSTANT, value=int(np.median(gray)))
                    votes = {}
                    for width, angle in ((124, -10), (124, 0), (124, 10), (104, -10)):
                        strip = cv2.resize(gray, (width, 40), interpolation=cv2.INTER_CUBIC)
                        transform = cv2.getRotationMatrix2D((width / 2, 20), angle, 1)
                        strip = cv2.warpAffine(strip, transform, (width, 40), borderMode=cv2.BORDER_REPLICATE)
                        for hit in engine.recognize_line(cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)):
                            tag = _normalize_vehicle_tag(hit.text, known_prefixes)
                            if tag and tag.split("-", 1)[0] in known_prefixes and hit.confidence >= 0.65:
                                votes.setdefault(tag, []).append(hit.confidence)
                    for tag, scores in votes.items():
                        if len(scores) >= 3 and max(scores) >= 0.73 and not any(hit.text == tag for hit in detections):
                            detections.append(OCRDetection(tag, max(scores), box))
            bright = np.uint8(relief > 32) * 255
            bright[:int(image.shape[0] * 0.51)] = 0
            bright[int(image.shape[0] * 0.72):] = 0
            bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
            canopy_labels = []
            for outline in cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(outline)
                if 15 <= w <= 85 and 4 <= h <= 20 and 1.65*h <= w <= 8*h:
                    box = (x, y, x+w, y+h)
                    if visible_open_cabin(image, box):
                        canopy_labels.append((w*h, box))
            for _, box in sorted(canopy_labels, reverse=True)[:2]:
                x, y, x1, y1 = box
                tile = image[max(0, y-4):y1+4, max(0, x-4):x1+4]
                suffix_votes = {}
                for channel in (tile[:, :, 2], cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)):
                    contrast = cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX)
                    contrast = cv2.copyMakeBorder(contrast, 2, 2, 3, 3, cv2.BORDER_CONSTANT,
                                                  value=int(np.median(contrast)))
                    enlarged = cv2.resize(contrast, (132, 44), interpolation=cv2.INTER_CUBIC)
                    for hit in engine.recognize_line(cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR)):
                        suffix = re.fullmatch(r"[-.\s]*([0-9]{2,4})", hit.text.strip())
                        if suffix and hit.confidence >= 0.84:
                            suffix_votes.setdefault(suffix[1], []).append(hit.confidence)
                for suffix, scores in suffix_votes.items():
                    if len(scores) >= 2:
                        detections.append(OCRDetection("-" + suffix, min(scores), box))
        if enhanced_sticker:
            for item in detections:
                if item.confidence >= 0.86 and re.fullmatch(r"[A-Z]{1,3}-[0-9]{1,5}", item.text):
                    prefix, suffix = item.text.split("-")
                    formats.setdefault((prefix, len(suffix)), set()).add(suffix)
        results.append((str(frame.id), [(item.text, item.confidence, item.bbox_xyxy) for item in detections]))
    return results


def inspection_points(regions, origin):
    """沿停放区域外轮廓巡检；单个功能区再从两条内部通道观察贴纸。"""
    from src.driving.geometry import vehicle_obb_corners
    import numpy as np

    allowed=[region for region in regions if region.type.value==0]
    restricted_regions=[region for region in regions if region.type.value==1]
    if len(allowed)==1 and len(restricted_regions)==1:
        a,b=allowed[0],restricted_regions[0]
        yaw=-math.radians(a.ori_z)
        u,v=world_to_vehicle_frame(a.pos_x,a.pos_y,yaw,b.pos_x,b.pos_y)
        gap=abs(v)-(a.width+b.width)/2
        if 2.2<gap<18.0 and abs(math.sin(math.radians(b.ori_z-a.ori_z)))<0.15:
            sign=math.copysign(1,v)
            local_start=world_to_vehicle_frame(a.pos_x,a.pos_y,yaw,*origin)
            low=min(-a.length/2,u-b.length/2)
            high=max(a.length/2,u+b.length/2)
            left_first=abs(local_start[0]-low)<abs(local_start[0]-high)
            near = low - 4.5 if left_first else high + 4.5
            # 沿功能区公开边框生成观察线。边内的近扫段会由实时相机避障保持车距。
            near_turn, far = (low + 0.8, high - 1.2) if left_first else (high - 0.8, low + 1.2)
            min_middle = (max(1.0, a.width - 1.8) / 2 + 2.45) if a.width <= 9.0 else (a.width / 2 + 1.4)
            middle = sign * max(a.width / 2 + gap / 2, min_middle)
            if b.width <= 34.0:
                close_outer = v + sign * b.width * 0.46
                lower = v - sign * b.width * 0.28
                upper = v + sign * b.width * 0.12
                east_outside, west_outside = (
                    (high + 2.2, low - 2.2) if left_first else (low - 2.2, high + 2.2)
                )
                checked = [
                    (near, middle), (far, middle),
                    (far, lower), (near_turn, lower),
                    (west_outside, upper), (near_turn, close_outer),
                    (far, close_outer), (east_outside, upper), (near_turn, upper),
                ]
            else:
                # 宽幅禁停区（如 40m×40m）：首段沿正常区与禁停区之间的无障碍通道 middle 跑通东西全长，
                # 再由东西边界外侧空地折返横穿 3 条内部走廊（正对南北朝向的车门与顶牌），杜绝首段遇车跳掉东南半区。
                east_out, west_out = (
                    (high + 2.8, low - 2.8) if left_first else (low - 2.8, high + 2.8)
                )
                l1 = middle
                l2 = v - sign * b.width * 0.165
                l3 = v + sign * b.width * 0.097
                l4 = v + sign * b.width * 0.385
                checked = [
                    (west_out, l1), (u, l1), (east_out, l1),
                    (east_out, l2), (west_out, l2),
                    (west_out, l3), (east_out, l3),
                    (east_out, l4), (west_out, l4),
                ]
            return [(a.pos_x + u * math.cos(yaw) - v * math.sin(yaw),
                     a.pos_y + u * math.sin(yaw) + v * math.cos(yaw)) for u, v in checked]

    corners = [point for region in regions
               for point in vehicle_obb_corners(region.pos_x, region.pos_y, -math.radians(region.ori_z),
                                               region.length + 7, region.width + 7)]
    if not corners:
        return []
    perimeter = cv2.convexHull(np.array(corners, dtype=np.float32)).reshape(-1, 2).tolist()
    first = min(range(len(perimeter)), key=lambda i: math.dist(origin, perimeter[i]))
    points = [tuple(p) for p in perimeter[first:] + perimeter[:first]]
    if len(regions) == 1 and regions[0].type.value == 2:
        reg = regions[0]
        yaw = -math.radians(reg.ori_z)
        u, v = world_to_vehicle_frame(reg.pos_x, reg.pos_y, yaw, *origin)
        # 入口规则牌位于起点正前方区域边缘：先正对入口慢速穿行读全规则牌，再按 4 条平行走廊全覆盖扫车。
        if abs(v) / max(reg.width, 1) > abs(u) / max(reg.length, 1):
            yaw += math.pi / 2
            u, v = v, -u
            length, width = reg.width, reg.length
        else:
            length, width = reg.length, reg.width
        entry_sign = math.copysign(1.0, u or 1.0)
        far_x = -entry_sign * (length / 2 + 0.8)
        near_x = entry_sign * (length / 2 + 0.8)
        board_pass_x = entry_sign * max(4.0, length / 2 - 9.0)
        first_side = math.copysign(1.0, v)
        # 从区域边界内外观察同一侧，补足车门掠视、车顶只见薄边造成的漏读。
        inner = first_side * width * 0.235
        first_outer = first_side * (width / 2 - 2.4)
        opposite_inner = -first_side * width * 0.15
        opposite_outer = -first_side * width * 0.38
        # 用区域边缘连接往返通道，掉头时在车群之外保留转弯空间。
        approach_x = entry_sign * max(5.0, length / 2 - 15.0)
        local = [
            (board_pass_x, v), (approach_x, opposite_inner), (far_x, opposite_inner),
            (far_x, opposite_outer), (near_x, opposite_outer),
            (near_x, first_outer), (far_x, first_outer),
            (far_x, inner), (near_x, inner),
        ]
        return [(reg.pos_x + a * math.cos(yaw) - b * math.sin(yaw),
                 reg.pos_y + a * math.sin(yaw) + b * math.cos(yaw)) for a, b in local]
    if len(regions)>1:
        points.append(points[0])
        # 在并排正常区和禁停区之间沿可通行间隙读取车身贴纸。
        normal=[r for r in regions if r.type.value==0]
        restricted=[r for r in regions if r.type.value==1]
        for a in normal:
            yaw=-math.radians(a.ori_z)
            for b in restricted:
                if abs(math.sin(math.radians(b.ori_z-a.ori_z)))>0.15:
                    continue
                along,side=world_to_vehicle_frame(a.pos_x,a.pos_y,yaw,b.pos_x,b.pos_y)
                gap=abs(side)-(a.width+b.width)/2
                if gap<2.2 or gap>18.0:
                    continue
                min_mid = (max(1.0, a.width - 1.8) / 2 + 2.45) if a.width <= 9.0 else (a.width / 2 + 1.4)
                ylocal=math.copysign(max(a.width/2+gap/2, min_mid),side)
                low=max(-a.length/2,along-b.length/2)-2
                high=min(a.length/2,along+b.length/2)+2
                if high-low<5:
                    continue
                # 从车道外侧进入，避开两区内已停车辆。
                ends=[(a.pos_x+d*math.cos(yaw)-ylocal*math.sin(yaw),
                       a.pos_y+d*math.sin(yaw)+ylocal*math.cos(yaw)) for d in (low,high)]
                ends.sort(key=lambda pt:math.dist(points[-1],pt))
                points.extend(ends)
    # 兜底泛化：任何大面积禁停区（即使旋转、贴边或多分区）都追加内部折返扫描线，避免仅绕外圈漏检内部车辆。
    for r in restricted_regions:
        if max(r.length, r.width) < 16.0:
            continue
        yaw = -math.radians(r.ori_z)
        length, width = r.length, r.width
        if width > length:
            yaw += math.pi / 2
            length, width = width, length
        lanes = max(2, min(4, math.ceil(width / 11.5)))
        step = width / (lanes + 1)
        offsets = [-width / 2 + step * (i + 1) for i in range(lanes)]
        half_l = max(1.0, length / 2 - 1.5)
        sweep = []
        for idx, lat in enumerate(offsets):
            ends = [(-half_l, lat), (half_l, lat)] if idx % 2 == 0 else [(half_l, lat), (-half_l, lat)]
            for u_pt, v_pt in ends:
                sweep.append((r.pos_x + u_pt * math.cos(yaw) - v_pt * math.sin(yaw),
                              r.pos_y + u_pt * math.sin(yaw) + v_pt * math.cos(yaw)))
        if sweep:
            if math.dist(points[-1], sweep[-1]) < math.dist(points[-1], sweep[0]):
                sweep.reverse()
            points.extend(sweep)
    return points



def run_session(api, static, engine=None):
    from src.perception.live_sticker_observations import LiveStickerObservations, SurveyObstacle, inspection_corridor
    engine = engine or RapidOCRLazyAdapter()
    buildings = extract_vla_buildings_lexicon(static)
    regions = list(static.vla_extension.regions)
    prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = ROOT / "experiments" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"live_vla_{prefix}.csv"
    observations = folder / f"vla_{prefix}.jsonl"
    mode = "navigation" if buildings and not regions else "inspection"
    print(f"[已握手连接] VLA 类型={mode} 楼宇数={len(buildings)} 区域数={len(regions)}", flush=True)
    print("[公开VLA任务] " + static.vla_extension.model_dump_json(), flush=True)
    target = None
    current_path = []
    next_photo = 0.0
    functional_survey=any(r.type.value==2 for r in regions)
    parking_violation_survey = any(r.type.value == 1 for r in regions) and not functional_survey
    wide_parking_survey = parking_violation_survey and any(
        r.type.value == 1 and min(r.length, r.width) > 34.0 for r in regions
    )
    next_diagnostic_capture = 0.0
    sticker_memory={}
    sampled_at=-math.inf
    processed_sample=-math.inf
    next_report = 0.0
    parked,violations=[],{}
    future = None
    instruction = None
    best_text = 0
    active_building = None
    visual_goal = None
    door_viewpoints = []
    saved_door_view = False
    slot_center = None
    slot_entry = None
    search_points = None
    observed_slots = []
    last_slot_scan = -2.0
    stationary_since = None
    door_probes = []
    base_door = None
    steer = PurePursuitController(LateralParams(wheelbase_m=2.88))
    frames_seen = 0
    previous_xy = None
    restarts = 0
    last_sim_used = None
    last_vision_report = (None,None)
    t0 = time.monotonic()
    last_speed = 0.0
    last_update = -10.0
    patrol = None
    entry_waypoint = None
    inspection_stops = 0
    supplemental_passes = 0
    survey_deadline = 188.0
    photo_crawl_until = 0.0
    slowed_views = []
    next_photo_crawl = 8.0 if wide_parking_survey else 35.0
    finished_survey = None
    submitted = False
    last_nav_output = None
    last_movement = 0.0
    movement_anchor = None
    inspector = LiveStickerObservations(regions)
    last_parking_route = -10.0
    paused_target = None
    parking_viewpoint = False
    viewing_until = None
    waiting_for_image = None
    focused_car = None
    approach_started = 0.0
    active_waypoint = None
    waypoint_best = math.inf
    waypoint_progress = 0.0
    next_inspection = 0.0
    next_corridor = 0.0
    survey_throttle=0.016
    previous_sample=0.0
    filtered_accel=0.0
    front_body = None
    rear_clear = False
    retreat = None
    reverse_ready = False
    stop_after_retreat = False
    last_gear = GearMode.PARKING
    previous_retreats = []
    recovery_wait = 0.0
    view = None
    capture_pose = None
    with ThreadPoolExecutor(max_workers=1) as worker, csv_path.open("w", newline="",encoding="utf-8") as out, observations.open("w",encoding="utf-8") as vision:
        writer = csv.writer(out)
        writer.writerow(("t","scene","x","y","ori_z","speed_mps","a_30hz","target","ocr",
                         "sim_time","sim_accel_mps2","throttle","brake","gear","steering","front_car_m"))
        for idx,(msg, frames) in enumerate(api.main_loop()):
            frames_seen += 1
            if idx==0:
                name=msg.scene_status.sub_scene_name.lower()
                if any(label in name for label in ("文本导航","textnav")):
                    mode="navigation"
                elif any(label in name for label in ("违规","合规","illegal","zonecompliance")):
                    mode="inspection"
            elapsed = time.monotonic()-t0
            pose = msg.pose_gnss
            x,y=pose.pos_x,pose.pos_y
            used = msg.scene_status.used_time
            if idx == 0 and functional_survey:
                platform_limit = getattr(msg.scene_status, "time_limit", 0.0)
                survey_deadline = 240.0
                print(f"[功能区巡检计时] SDK 提示={platform_limit:.1f}s，本地停止巡检={survey_deadline:.1f}s", flush=True)
            if previous_xy and (math.dist(previous_xy,(x,y))>8 or (last_sim_used is not None and used<last_sim_used-5)):
                restarts+=1
                print(f"[平台自动重开] 次数={restarts} 场景={msg.scene_status.sub_scene_name}",flush=True)
                print("[训练中止] 已确认官方计时或位置重置，本轮按未结算登记",flush=True)
                break
            previous_xy = (x, y)
            max_frame_gap = 0.75 if functional_survey else 0.25
            dt_sim = (used - last_sim_used) if (last_sim_used is not None and 0.005 < used - last_sim_used < max_frame_gap) else 0.067
            last_sim_used = used
            yaw = -math.radians(pose.ori_z)
            v = abs(msg.main_vehicle.speed)
            interval = max(0.02, min(0.20, elapsed - previous_sample))
            a_sim = (v - last_speed) / dt_sim if idx > 0 else 0.0
            filtered_accel += min(1.0, dt_sim / 0.25) * (a_sim - filtered_accel)
            previous_sample = elapsed
            accel = (v - last_speed) * 30
            last_speed = v
            if idx==0:
                print(f"[相机] {[(f.id, f.frame.shape) for f in frames]} 主车=({x:.2f},{y:.2f}) 元素={msg.scene_status.sub_scene_name}", flush=True)
                from collections import Counter
                print(f"[公开道路物体] {dict(Counter(obj.type.name for obj in msg.obstacles))}",flush=True)
                print("[相机标定] " + msg.sensor.model_dump_json(), flush=True)
                for j, frame in enumerate(frames):
                    cv2.imencode(".jpg",frame.frame)[1].tofile(str(folder / f"vla_{prefix}_cam{j}.jpg"))
            if future and future.done():
                observed = future.result()
                processed_sample=sampled_at
                future = None
                if mode=="inspection" and view is not None:
                    inspector.observe(observed,*view)
                    for camera, detections in observed:
                        if detections and camera in view[2]:
                            cv2.imencode(".jpg", view[2][camera])[1].tofile(
                                str(folder / f"vla_{prefix}_observation_cam{camera}.jpg"))
                            for word,score,box in detections:
                                if score>0.8 and re.fullmatch(r"[A-Z]{1,3}-[0-9]{1,5}",word):
                                    evidence=folder/f"vla_{prefix}_sticker_{word}_cam{camera}.jpg"
                                    if not evidence.exists():
                                        cv2.imencode(".jpg",view[2][camera])[1].tofile(str(evidence))
                vision.write(json.dumps({"t":round(elapsed,2),"captured_at":round(sampled_at,3),
                                         "capture_pose":capture_pose,"cameras":observed},ensure_ascii=False)+"\n")
                vision.flush()
                for camera, detections in observed:
                    if mode=="navigation" and instruction and active_building and view:
                        from src.perception.live_sticker_observations import StickerTrack
                        cam=view[0].get(camera)
                        cx,cy,eyaw=view[1]
                        for word,conf,box in detections:
                            marker=re.search(r"([A-Z]栋)?([一二三四1234])单元",word.replace(" ",""),re.I)
                            wanted=re.search(r"([一二三四1234])单元",instruction.location_text.replace(" ",""))
                            # 指令牌整句不是楼门标识。
                            if not marker or not wanted or len(word)>15 or conf<0.72 or cam is None:
                                continue
                            digits=str.maketrans("一二三四","1234")
                            if marker[2].translate(digits)!=wanted[1].translate(digits):
                                continue
                            if marker[1] and marker[1].upper() not in active_building.name.upper():
                                continue
                            if math.hypot(cx-active_building.pos_x,cy-active_building.pos_y)>45:
                                continue
                            K=cam.intrinsic_matrix
                            if len(K)<9 or K[0]<=0:
                                continue
                            bearing=eyaw-math.radians(cam.orientation.ori_z)-math.atan2((box[0]+box[2])/2-K[2],K[0])
                            camera_x=cx+cam.position.x*math.cos(eyaw)-cam.position.y*math.sin(eyaw)
                            camera_y=cy+cam.position.x*math.sin(eyaw)+cam.position.y*math.cos(eyaw)
                            byaw=-math.radians(active_building.ori_z)
                            _,camera_side=world_to_vehicle_frame(active_building.pos_x,active_building.pos_y,
                                                                byaw,camera_x,camera_y)
                            normal_component=math.sin(bearing-byaw)
                            point=None
                            if abs(normal_component)>0.35:
                                wall_side=math.copysign(active_building.width/2,camera_side)
                                depth=(wall_side-camera_side)/normal_component
                                if 0.6<depth<25:
                                    point=(camera_x+depth*math.cos(bearing),camera_y+depth*math.sin(bearing))
                            if point is None:
                                if any(math.hypot(camera_x-a,camera_y-b)<1 for a,b,_ in door_viewpoints):
                                    continue
                                door_viewpoints.append((camera_x,camera_y,bearing))
                                point=StickerTrack(rays=door_viewpoints).locate()
                                if point is None:
                                    continue
                            fwd,side=world_to_vehicle_frame(active_building.pos_x,active_building.pos_y,byaw,*point)
                            if abs(fwd)>active_building.length/2+1.5 or abs(abs(side)-active_building.width/2)>3.5:
                                continue
                            sign=1 if side>=0 else -1
                            corrected=(point[0]-3.0*sign*math.sin(byaw),point[1]+3.0*sign*math.cos(byaw))
                            if target and math.dist(target,corrected)<active_building.length/2 and math.dist((x,y),target)<13:
                                if visual_goal is None or math.dist(visual_goal,corrected)>0.8:
                                    visual_goal=corrected
                                    target=corrected
                                    if math.dist((x,y),corrected)>0.7:
                                        stationary_since=None
                                    current_path=[]
                                    print(f"[楼门标牌定位] {word} 门前目标={corrected}",flush=True)
                    words = [word for word,score,_ in detections if score>=0.55]
                    raw = "".join(words)
                    start = re.search(r"(?:请在|要求在|在|限时)?\s*\d+(?:\.\d+)?\s*(?:分钟|秒钟|秒|分)(?:(?:时间限制|时间|时限|限制)?(?:以内|之内|内))",raw)
                    if mode=="navigation" and start:
                        # 保留计时数字所在原始行的前缀，例如“最迟在”。只舍弃牌外的前置识别行。
                        offset=0
                        for word in words:
                            if offset+len(word)>start.start():
                                break
                            offset+=len(word)
                        text=raw[offset:]
                        finish=re.search(r"km[/／]h|公里[/／]小时|千米每小时",text, re.I)
                        if finish:
                            text=text[:finish.end()]
                        candidate=split_traffic_instruction(text)
                        quality = (20 if finish else 0) + min(80,len(text))
                        # 更近的一帧认出完整时间词时，直接选中那一帧的原句。
                        if candidate.time_text and text.startswith(candidate.time_text):
                            quality+=15
                        location = re.sub(r"\s+", "", candidate.location_text)
                        names = [(len(name),name) for name in buildings if re.sub(r"\s+","",name) in location]
                        if not names:
                            building_code = re.search(r"([A-Za-z0-9]+)[栋幢]",location)
                            if building_code:
                                same_code = [name for name in buildings if re.search(
                                    r"(?<![A-Za-z0-9])"+re.escape(building_code[1])+r"[栋幢]",
                                    name.replace(" ",""), re.I)]
                                if len(same_code)==1:
                                    names = [(len(same_code[0]),same_code[0])]
                        quality += 100 if names else 0
                        if quality > best_text:
                            instruction=candidate
                            best_text=quality
                            if names:
                                name=max(names)[1]
                                building=next(b for b in static.vla_extension.buildings if b.name==name)
                                active_building=building
                                target,current_path=entrance_path((x,y),building,static.vla_extension.buildings,candidate.location_text)
                                base_door=target
                                if base_door:
                                    door_yaw=-math.radians(building.ori_z)
                                    # 在门前中心附近依次核验近侧、远侧门前位置，范围受8m目标区域约束。
                                    door_probes=[(base_door[0]+s*math.cos(door_yaw),base_door[1]+s*math.sin(door_yaw)) for s in (3.0,5.5)]
                            print(f"[相机文本] {camera} {text} 目标={target}",flush=True)
            if frames and future is None and elapsed >= next_photo:
                view = ({str(c.id): c for c in msg.sensor.ego_rgb_cams}, (x, y, yaw), {str(f.id): f.frame for f in frames})
                reading_entry_board = mode == "inspection" and functional_survey and len(violations) < 2 and elapsed < 26.0
                read_board = (
                    mode == "inspection"
                    and functional_survey
                    and (reading_entry_board or (len(violations) < 2 and int(elapsed) % 15 == 0))
                )
                parking_survey = mode == "inspection" and not read_board
                sampled_at = elapsed
                capture_pose = (x, y, yaw)
                if (parking_violation_survey or functional_survey) and elapsed >= next_diagnostic_capture:
                    capture_dir = folder / f"vla_{prefix}_views"
                    capture_dir.mkdir(exist_ok=True)
                    for frame in frames:
                        picture = capture_dir / f"{elapsed:07.3f}_cam{frame.id}.jpg"
                        cv2.imencode(".jpg", frame.frame)[1].tofile(str(picture))
                    next_diagnostic_capture = elapsed + (1.4 if reading_entry_board else 2.4)
                future = worker.submit(recognize, frames, engine, parking_survey, read_board, sticker_memory,
                                       enhanced_sticker=parking_violation_survey or functional_survey,
                                       functional_stickers=functional_survey)
                next_photo = elapsed + (0.10 if parking_survey else (0.45 if reading_entry_board else 0.8))

            if mode == "inspection":
                if elapsed >= next_corridor:
                    next_corridor = elapsed + 0.14
                    front_body = None
                    rear_clear = False
                    cams = {str(c.id): c for c in msg.sensor.ego_rgb_cams}
                    for frame in frames:
                        cam = cams.get(str(frame.id))
                        if cam is None:
                            continue
                        angle = math.remainder(cam.orientation.ori_z, 360)
                        # 前方及左右侧相机同步更新停放车体，转弯前即掌握侧方车辆位置。
                        if abs(angle) <= 105:
                            inspector.update_parked_bodies(frame.frame, cam, (x, y, yaw))
                        if min(abs(angle), 180 - abs(angle)) > 12:
                            continue
                        visible, body = inspection_corridor(frame.frame, cam)
                        if abs(angle) > 168:
                            rear_clear = visible and body is None
                        elif body:
                            front_body = (cam.position.x + body[0], cam.position.y - body[1])
                            if front_body[0] < 12.5:
                                dx_f, dy_f = front_body
                                ox_f = x + dx_f * math.cos(yaw) - dy_f * math.sin(yaw)
                                oy_f = y + dx_f * math.sin(yaw) + dy_f * math.cos(yaw)
                                if not any(math.hypot(b.pos_x - ox_f, b.pos_y - oy_f) < 2.8 for b in inspector.parked_bodies):
                                    if len(inspector.parked_bodies) < 24:
                                        inspector.parked_bodies.append(SurveyObstacle(ox_f, oy_f, length=3.0, width=2.0, observations=3))
                previous_retreats = [p for p in previous_retreats if math.dist((x, y), p) < 12]
                stationary_block = target and elapsed - last_movement > 7 and viewing_until is None
                # 车心距 6.8m 约等于前后保险杠净距 2.1m，留足轻刹无碰余量。
                retreat_margin = 6.65 + 0.28*v*v if functional_survey else 6.8
                imminent = front_body and front_body[0] < retreat_margin
                if (retreat is None and finished_survey is None and elapsed >= recovery_wait and target
                        and elapsed < (survey_deadline - 12 if functional_survey else 181)
                        and (stationary_block or imminent)):
                    if rear_clear and len(previous_retreats) < 3:
                        if front_body:
                            dx, dy = front_body
                            ox = x + dx * math.cos(yaw) - dy * math.sin(yaw)
                            oy = y + dx * math.sin(yaw) + dy * math.cos(yaw)
                            if not any(math.hypot(b.pos_x - ox, b.pos_y - oy) < 2.6 for b in inspector.parked_bodies):
                                inspector.parked_bodies.append(SurveyObstacle(ox, oy, length=3.0, width=2.0, observations=3))
                        reverse_ready = False
                        retreat = (x, y, elapsed)
                        previous_retreats.append((x, y))
                        print("[巡检避让] 前进受阻，后方相机通道可见，停车后短距退让", flush=True)
                    elif patrol and elapsed - last_movement > 5:
                        # 若同点位多次退让后仍受阻，直接切换下一巡检路点避免原地死等 12 秒提前交卷。
                        target = patrol.pop(0)
                        current_path = []
                        last_movement = elapsed
                        print(f"[巡检绕行] 前方持续受阻，切换下一路点 余点={len(patrol)} 目标={target}", flush=True)
                if retreat is not None:
                    last_movement = elapsed
                    if not rear_clear or math.dist((x, y), retreat[:2]) >= 2.1 or elapsed - retreat[2] >= 7:
                        retreat = None
                        stop_after_retreat = last_gear if functional_survey else True
                        recovery_wait = elapsed + 3
                        next_inspection = elapsed + 9
                        if paused_target is not None:
                            target, paused_target = (None if parking_viewpoint else paused_target), None
                            parking_viewpoint = False
                            viewing_until = None
                        current_path = []
                        steer.reset()
                if patrol is None:
                    patrol = inspection_points(regions, (x, y))
                    entry_waypoint = patrol[0] if patrol else None
                if (functional_survey and inspector.rules and target and target != entry_waypoint
                        and paused_target is None and retreat is None and not stop_after_retreat
                        and elapsed >= next_inspection and 110 < elapsed < survey_deadline - 36
                        and v > 0.8
                        and inspection_stops < 1
                        and (front_body is None or front_body[0] > 7.4)):
                    next_inspection = elapsed + 1.0
                    bodies = [body for body in inspector.parked_bodies if body.observations >= 6]
                    known = [track.locate() or track.ground_points[-1] for track in inspector.tracks.values()
                             if track.ground_points]
                    candidates = []
                    for body in bodies:
                        if body.inspection_attempts:
                            continue
                        point = (body.pos_x, body.pos_y)
                        forward, lateral = world_to_vehicle_frame(x, y, yaw, *point)
                        if not (2.5 < forward < 14 and 2.9 < abs(lateral) < 12):
                            continue
                        if any(math.dist(point, other) < 3.5 for other in known):
                            continue
                        candidates.append((math.dist((x, y), point), body))
                    for _, body in sorted(candidates, key=lambda item: item[0])[:2]:
                        bearing = math.atan2(y - body.pos_y, x - body.pos_x)
                        nearby = [other for other in bodies
                                  if 3.5 < math.dist((x, y), (other.pos_x, other.pos_y)) < 17]
                        for offset in (0.0, 0.55, -0.55):
                            look = (body.pos_x + 4.2 * math.cos(bearing + offset),
                                    body.pos_y + 4.2 * math.sin(bearing + offset))
                            if not 2.7 < math.dist((x, y), look) < 10.5:
                                continue
                            _, approach = path_around_buildings((x, y), look, nearby)
                            if not approach or approach[-1].s_m > 11.0:
                                continue
                            initial_heading = approach[min(4, len(approach) - 1)].yaw_rad
                            if abs(math.remainder(initial_heading - yaw, 2 * math.pi)) > 1.15:
                                continue
                            focused_car = body
                            body.inspection_attempts += 1
                            inspection_stops += 1
                            approach_started = elapsed
                            paused_target, target = target, look
                            current_path = approach
                            print(f"[近距巡检] 第 {inspection_stops} 次靠近未识别车身，行程 {approach[-1].s_m:.1f}m",
                                  flush=True)
                            break
                        if paused_target is not None:
                            break
                if ((functional_survey or wide_parking_survey) and target and retreat is None and paused_target is None
                        and next_photo_crawl <= elapsed < survey_deadline - 15 and len(slowed_views) < 7 and v > 1.3
                        and (front_body is None or front_body[0] > 8.2)):
                    next_photo_crawl = elapsed + 0.6
                    seen = [track.locate() or track.ground_points[-1]
                            for track in inspector.tracks.values() if track.ground_points]
                    unknown = []
                    for body in inspector.parked_bodies:
                        center = (body.pos_x, body.pos_y)
                        if body.observations < 7 or any(math.dist(center, known) < 4.5 for known in seen + slowed_views):
                            continue
                        if wide_parking_survey and not any(
                                region.type.value == 1
                                and point_in_convex_polygon(*center, inspector.polygons[region.id])
                                for region in regions):
                            continue
                        ahead, side = world_to_vehicle_frame(x, y, yaw, *center)
                        low_side, high_side = (3.0, 10.0) if wide_parking_survey else (3.6, 8.2)
                        if -1.2 <= ahead <= 6.2 and low_side <= abs(side) <= high_side:
                            unknown.append((abs(ahead - 2.5) + 0.2 * abs(side), center))
                    if unknown:
                        _, center = min(unknown)
                        slowed_views.append(center)
                        photo_crawl_until = elapsed + (4.4 if wide_parking_survey else 3.0)
                        next_photo_crawl = elapsed + 5.5
                        next_photo = min(next_photo, elapsed)
                        print(f"[行进取图] 从侧方低速核验未读编号，累计 {len(slowed_views)} 次", flush=True)
                # 观察点在最小转弯半径以内时，车一直在动却无法抵达。用到目标的净进展判定。
                remaining=math.dist((x,y),target) if target else 0.0
                if target != active_waypoint or remaining < waypoint_best-0.8:
                    active_waypoint=target
                    waypoint_best=remaining
                    waypoint_progress=elapsed
                if finished_survey is None and elapsed >= survey_deadline:
                    patrol.clear()
                    paused_target=None
                    viewing_until=None
                    current_path=[]
                    target=None
                    finished_survey=elapsed
                    print("[巡检交卷准备] 已到巡检时间预算，停车汇总观测",flush=True)
                if movement_anchor is None or math.dist((x,y),movement_anchor)>1.0:
                    movement_anchor = (x,y)
                    last_movement = elapsed
                if paused_target is not None and target and (viewing_until is not None or remaining < 1.15):
                    if viewing_until is None:
                        viewing_until=elapsed+5.5
                    if waiting_for_image is None and v<0.10:
                        waiting_for_image=elapsed
                        next_photo=min(next_photo,elapsed)
                    image_ready=waiting_for_image is not None and processed_sample>=waiting_for_image
                    if elapsed>=viewing_until or image_ready:
                        print(f"[近距取图] 目标车体尝试={focused_car.inspection_attempts} 取得停稳后识字={image_ready}",flush=True)
                        target, paused_target = (None if parking_viewpoint else paused_target), None
                        parking_viewpoint = False
                        if functional_survey and patrol:
                            resume_ahead, _ = world_to_vehicle_frame(x, y, yaw, *target)
                            next_ahead, next_side = world_to_vehicle_frame(x, y, yaw, *patrol[0])
                            if resume_ahead < -2 and next_ahead > 5 and abs(next_side) < next_ahead:
                                target = patrol.pop(0)
                                print(f"[巡检路线] 补拍后前接下一段 余点={len(patrol)} 目标={target}", flush=True)
                        current_path=[]
                        viewing_until=None
                        waiting_for_image=None
                        focused_car=None
                        next_inspection=elapsed+7.0
                elif paused_target is not None and (elapsed-last_movement>7 or elapsed-approach_started>(22 if parking_viewpoint else 13)):
                    target,paused_target=(None if parking_viewpoint else paused_target),None
                    parking_viewpoint = False
                    current_path=[]
                    viewing_until=None
                    next_inspection=elapsed+7.0
                    last_movement=elapsed
                elif paused_target is None and (target is None or remaining < max(2.2, 1.1*v)
                                                 or elapsed - waypoint_progress > (17 if functional_survey else 12)):
                    if patrol:
                        target = patrol.pop(0)
                        active_waypoint=None
                        current_path = []
                        print(f"[巡检路线] 余点={len(patrol)} 目标={target}",flush=True)
                    elif finished_survey is None:
                        supplemental = []
                        if functional_survey and supplemental_passes < 2 and elapsed < survey_deadline - 18:
                            identified = [track.locate() or track.ground_points[-1]
                                          for track in inspector.tracks.values() if track.ground_points]
                            bodies = [body for body in inspector.parked_bodies if body.observations >= 14]
                            for body in bodies:
                                center = (body.pos_x, body.pos_y)
                                if body.inspection_attempts or any(math.dist(center, point) < 4.5 for point in identified):
                                    continue
                                if not 5.5 < math.dist((x, y), center) < 21.0:
                                    continue
                                bearing = math.atan2(y - body.pos_y, x - body.pos_x)
                                for angle in (-0.75, 0.75):
                                    view_x = body.pos_x + 5.6 * math.cos(bearing + angle)
                                    view_y = body.pos_y + 5.6 * math.sin(bearing + angle)
                                    view_point = (view_x, view_y)
                                    distance = math.dist((x, y), view_point)
                                    if not 4.0 < distance < 18:
                                        continue
                                    if any(math.dist(view_point, (other.pos_x, other.pos_y)) < 3.2 for other in bodies):
                                        continue
                                    turn = abs(math.remainder(math.atan2(view_y-y, view_x-x)-yaw, 2*math.pi))
                                    if turn < 1.35:
                                        supplemental.append((distance + 3*turn, body, view_point))
                        elif parking_violation_survey and supplemental_passes < 3 and elapsed < survey_deadline - 18:
                            # 禁停区定向补巡：若主路线结束后仍有位于禁停区内部、多次目击却未读出车号的车身，自动前去补拍。
                            restricted_polys = [
                                vehicle_obb_corners(r.pos_x, r.pos_y, -math.radians(r.ori_z), r.length, r.width)
                                for r in regions if r.type.value == 1
                            ]
                            identified = [track.locate() or track.ground_points[-1]
                                          for track in inspector.tracks.values() if track.ground_points]
                            bodies = [body for body in inspector.parked_bodies if body.observations >= 18]
                            for body in bodies:
                                center = (body.pos_x, body.pos_y)
                                if body.inspection_attempts or any(math.dist(center, point) < 4.8 for point in identified):
                                    continue
                                if not any(point_in_convex_polygon(*center, poly) for poly in restricted_polys):
                                    continue
                                # 优先停在未识别车身正南/正北 6.8m 处正对车门与顶牌，同时留足前向避障净距。
                                ref_yaw = -math.radians(regions[0].ori_z) if regions else 0.0
                                nx, ny = -math.sin(ref_yaw), math.cos(ref_yaw)
                                ux, uy = math.cos(ref_yaw), math.sin(ref_yaw)
                                for side_s in (-1.0, 1.0):
                                    for shift in (0.0, -2.5, 2.5):
                                        view_x = body.pos_x + side_s * 6.8 * nx + shift * ux
                                        view_y = body.pos_y + side_s * 6.8 * ny + shift * uy
                                        view_point = (view_x, view_y)
                                        distance = math.dist((x, y), view_point)
                                        if not 4.0 < distance < 42.0:
                                            continue
                                        if any(math.dist(view_point, (other.pos_x, other.pos_y)) < 4.0 for other in bodies):
                                            continue
                                        supplemental.append((distance, body, view_point))
                        if supplemental:
                            _, body, target = min(supplemental, key=lambda item: item[0])
                            if wide_parking_survey:
                                parking_viewpoint = True
                                focused_car = body
                                paused_target = (x, y)
                                approach_started = elapsed
                            body.inspection_attempts += 1
                            supplemental_passes += 1
                            active_waypoint = None
                            current_path = []
                            print(f"[补巡] 根据相机观测从另一角度核验未识别车身 {supplemental_passes}", flush=True)
                        else:
                            finished_survey = elapsed
                            target = None
                            current_path = []
                elif elapsed-last_movement>12 and not submitted:
                    print("[巡检受阻] 连续12秒未移动，车辆停车并提交本次实际观测",flush=True)
                    patrol.clear()
                    target=None
                    current_path=[]
                    finished_survey=elapsed
            if mode=="navigation" and instruction and instruction.requires_empty_slot_search:
                if slot_center is None:
                    slots=[r for r in regions if r.type.value==0]
                    slots.extend(o for o in msg.obstacles if o.type.name in ("PAPKING_SLOT","PARKING_SLOT"))
                    occupied=[o for o in msg.obstacles if o.type.name in ("CAR","TRUCK","BUS")]
                    available=[]
                    for slot in slots:
                        if slot.width<1.8 or slot.length<4 or slot.width>5 or slot.length>9:
                            continue
                        direction=-math.radians(slot.ori_z)
                        clear=True
                        for car in occupied:
                            along,side=world_to_vehicle_frame(slot.pos_x,slot.pos_y,direction,car.pos_x,car.pos_y)
                            if abs(along)<(slot.length+car.length)/2 and abs(side)<(slot.width+car.width)/2:
                                clear=False
                                break
                        if clear:
                            available.append(slot)
                    if available:
                        slot=min(available,key=lambda r:math.hypot(r.pos_x-x,r.pos_y-y))
                        direction=-math.radians(slot.ori_z)
                        center=(slot.pos_x,slot.pos_y)
                        reach=slot.length/2+4.0
                        openings=[(center[0]+sign*reach*math.cos(direction),center[1]+sign*reach*math.sin(direction)) for sign in (-1,1)]
                        for entry in sorted(openings,key=lambda pt:math.dist((x,y),pt)):
                            entry,path=path_around_buildings((x,y),entry,static.vla_extension.buildings)
                            if path:
                                slot_center,slot_entry=center,entry
                                current_path,target=path,entry
                                print(f"[空车位观测] 可用车位={len(available)} 入口={entry} 车位中心={center}",flush=True)
                                break
                    if slot_center is None and elapsed-last_slot_scan>=0.6:
                        from src.perception.live_empty_slot import visible_empty_slots
                        cams={str(c.id):c for c in msg.sensor.ego_rgb_cams}
                        last_slot_scan=elapsed
                        latest=[candidate for frame in frames if str(frame.id) in cams
                                for candidate in visible_empty_slots(frame.frame,cams[str(frame.id)],(x,y,yaw))]
                        for center,direction,length in sorted(latest,key=lambda c:math.dist((x,y),c[0])):
                            if not any(math.dist(center,previous)<1.1 for previous in observed_slots):
                                continue
                            reach=length/2+3
                            openings=[(center[0]+n*reach*math.cos(direction),center[1]+n*reach*math.sin(direction)) for n in (-1,1)]
                            for entry in sorted(openings,key=lambda pt:math.dist((x,y),pt)):
                                entry,path=path_around_buildings((x,y),entry,static.vla_extension.buildings)
                                if path:
                                    slot_center,slot_entry=center,entry
                                    target,current_path=entry,path
                                    print(f"[视觉空车位] 两帧地面白线确认，车位中心={center}",flush=True)
                                    break
                            if slot_center:
                                break
                        observed_slots=[c[0] for c in latest]
                    if slot_center is None and (target is None or math.dist((x,y),target)<3):
                        if search_points is None:
                            search_points=[]
                            for block in static.vla_extension.buildings:
                                direction=-math.radians(block.ori_z)
                                for side in (-1,1):
                                    gap=side*(block.width/2+8)
                                    search_points.append((block.pos_x-gap*math.sin(direction),block.pos_y+gap*math.cos(direction)))
                            search_points.sort(key=lambda pt:math.dist((x,y),pt))
                        while search_points:
                            survey=search_points.pop(0)
                            if math.dist((x,y),survey)<3:
                                continue
                            target,current_path=path_around_buildings((x,y),survey,static.vla_extension.buildings)
                            if current_path:
                                print(f"[空车位巡查] 前往楼间通道观察车位线 {target}",flush=True)
                                break
                elif slot_entry is not None and math.dist((x,y),slot_entry)<1.8:
                    slot_entry=None
                    target=slot_center
                    current_path=resample_polyline([(x,y),slot_center])
            if mode=="navigation" and target is None and elapsed>22:
                print("[训练中止] 22秒内未取得可执行导航目标，本次留存相机文本",flush=True)
                break
            normal_keepouts = [
                SurveyObstacle(r.pos_x, r.pos_y, ori_z=r.ori_z,
                               length=max(1.0, r.length - 1.2), width=max(1.0, r.width - 1.8))
                for r in regions if r.type.value == 0 and r.width <= 9.0
            ]
            inspect_parking = mode == "inspection" and (bool(inspector.parked_bodies) or bool(normal_keepouts))
            if target and inspect_parking and (not current_path or elapsed - last_parking_route > 1.0):
                last_parking_route = elapsed
                # 仅取附近 18m 内最多 8 个高置信车体 + 窄型正常停车带，保证可见图规划始终 <2ms、绝不卡顿。
                near_cars = sorted(
                    (body for body in inspector.parked_bodies if body.observations >= 3
                     and math.hypot(x - body.pos_x, y - body.pos_y) < 18.0
                     and (abs(x - body.pos_x) > body.length / 2 + 2.15 or abs(y - body.pos_y) > body.width / 2 + 2.15)),
                    key=lambda b: math.hypot(x - b.pos_x, y - b.pos_y),
                )[:8]
                bodies = list(near_cars)
                bodies.extend(
                    kb for kb in normal_keepouts
                    if abs(x - kb.pos_x) > kb.length / 2 + 2.15 or abs(y - kb.pos_y) > kb.width / 2 + 2.15
                )
                ahead = [p for p in current_path if math.hypot(p.x - x, p.y - y) < 15]
                at_risk = any(
                    abs((p.x - b.pos_x) * math.cos(-math.radians(b.ori_z)) + (p.y - b.pos_y) * math.sin(-math.radians(b.ori_z))) < b.length / 2 + 1.4
                    and abs(-(p.x - b.pos_x) * math.sin(-math.radians(b.ori_z)) + (p.y - b.pos_y) * math.cos(-math.radians(b.ori_z))) < b.width / 2 + 1.4
                    for p in ahead for b in bodies
                )
                if not current_path or at_risk:
                    _, safe_path = path_around_buildings((x, y), target, bodies)
                    if safe_path:
                        current_path = safe_path
                    elif paused_target is not None:
                        target, paused_target = (None if parking_viewpoint else paused_target), None
                        parking_viewpoint = False
                        viewing_until = None
                        next_inspection = elapsed + 6
                        current_path = []
                    elif patrol:
                        target = patrol.pop(0)
                        current_path = []
                    else:
                        current_path = []
                        target = None
                        finished_survey = elapsed
            elif target and not current_path:
                current_path = resample_polyline([(x, y), target])
            dist = math.dist((x, y), target) if target else 0.0
            cmd = VehicleControlCmd(brake=0.35, gear=GearMode.PARKING)
            surveying_slots = bool(instruction and instruction.requires_empty_slot_search and slot_center is None)
            if mode == "navigation" and target and not surveying_slots and slot_entry is None and dist < 1.7 and v < 0.06:
                if stationary_since is None:
                    stationary_since = elapsed
                    print(f"[门前驻车] 实际位置=({x:.2f},{y:.2f}) 目标误差={dist:.2f}m", flush=True)
                    if not saved_door_view:
                        for frame in frames:
                            cv2.imencode(".jpg", frame.frame)[1].tofile(str(folder / f"vla_{prefix}_park_cam{frame.id}.jpg"))
                        saved_door_view = True
                if door_probes and elapsed - stationary_since >= 6.0 and visual_goal is None:
                    target = door_probes.pop(0)
                    current_path = resample_polyline([(x, y), target])
                    dist = math.dist((x, y), target)
                    stationary_since = None
                    print(f"[门前停靠复核] 当前目标={target}", flush=True)
            elif v > 0.08:
                stationary_since = None
            stop_radius = 0.4 if mode == "navigation" else (0.8 if paused_target is not None else 1.7)
            if current_path and target and dist > stop_radius and stationary_since is None:
                steering, _ = steer.compute_steering_cmd(x, y, yaw, v, current_path, dt_s=1 / 30)
                if mode == "navigation":
                    speed_goal = min(4.4, math.sqrt(max(0.0, 2.0 * (dist - 0.25))))
                    drive = (0.0084 if v < 2.15 else 0.014) if v < speed_goal and accel < 0.35 else 0.0
                    cmd = VehicleControlCmd(gear=GearMode.DRIVE, throttle=drive, steering=steering,
                                            brake=0.033 if v > speed_goal + 0.15 else 0.0)
                else:
                    # 巡检模式：使用仿真时钟 dt_sim 的无卡顿平滑离合控制，均速 ~3.2m/s 且 |a|<4 m/s²。
                    bend_limit = math.sqrt(1.55 * 2.88 / max(0.03, abs(math.tan(math.radians(32) * steering))))
                    if functional_survey and target == entry_waypoint:
                        cruise_cap = 0.92 if len(inspector.rules) < 2 else 1.45
                    elif functional_survey and paused_target is not None:
                        cruise_cap = 1.45
                    elif elapsed < photo_crawl_until:
                        cruise_cap = 1.25 if wide_parking_survey else 1.70
                    elif not functional_survey:
                        # 停车区标牌较窄，2.55 m/s 巡航兼顾转弯贴线精度与每车 6+ 帧清晰近距识图。
                        cruise_cap = 2.35 if parking_violation_survey else 2.55
                    else:
                        cruise_cap = 2.90
                    braking_margin = 0.45 if paused_target is not None else 1.2
                    speed_goal = min(cruise_cap, bend_limit, math.sqrt(1.50 * max(0.0, dist - braking_margin)))
                    if front_body and front_body[0] < (13.4 if functional_survey else 12.8):
                        if functional_survey:
                            clearance = front_body[0] - 6.6 - 0.33*v
                            speed_goal = min(speed_goal, max(0.0, clearance * 0.42))
                        else:
                            speed_goal = min(speed_goal, max(0.0, (front_body[0] - 6.2) * 0.55))
                    if v < 2.15:
                        clear_turn = (functional_survey and abs(steering) > 0.70 and speed_goal > 1.25
                                      and (front_body is None or front_body[0] > 12.0)
                                      and viewing_until is None and paused_target is None)
                        if clear_turn and v < 1.22:
                            # 有车时仍按通用巡检限速。只在无遮挡低速转向时补足动力。
                            drive = 0.0085 if filtered_accel < 0.72 and a_sim < 1.60 else 0.0
                        else:
                            drive = 0.0079 if (v < speed_goal - 0.04 and a_sim < 0.42) else 0.0
                    else:
                        throttle = 0.0132 if functional_survey else 0.0140
                        drive = throttle if (v < speed_goal - 0.04 and a_sim < 1.40) else 0.0
                    brk = 0.028 if (v > speed_goal + 0.20 and a_sim > -2.5) else 0.0
                    if functional_survey and front_body and v > speed_goal + 0.35 and a_sim > -2.8:
                        brk = 0.043
                    cmd = VehicleControlCmd(gear=GearMode.DRIVE, throttle=drive, steering=steering, brake=brk)
            elif v > 0.06:
                brk = 0.028 if a_sim > -2.5 else 0.012
                cmd = VehicleControlCmd(brake=brk, gear=GearMode.DRIVE)
            if retreat is not None:
                # 先停稳再挂倒档，退让距离按当前实测位移收束，且制动/油门均控制在 |a|<3 m/s² 内。
                if v < 0.07:
                    reverse_ready = True
                if not reverse_ready or elapsed - retreat[2] < 0.4:
                    amount = 0.043 if functional_survey else 0.028
                    cmd = VehicleControlCmd(gear=GearMode.DRIVE, brake=amount if a_sim > -2.5 else 0.012)
                else:
                    rev_thr = 0.0080 if (v < 0.75 and a_sim < 0.45) else 0.0
                    rev_brk = 0.026 if (v > 0.90 and a_sim > -2.5) else 0.0
                    cmd = VehicleControlCmd(gear=GearMode.REVERSE, throttle=rev_thr, brake=rev_brk)
            elif stop_after_retreat:
                braking_gear = stop_after_retreat if functional_survey else GearMode.REVERSE
                cmd = VehicleControlCmd(gear=braking_gear, brake=0.028 if a_sim > -2.5 else 0.012)
                if v <= 0.06:
                    stop_after_retreat = False
            elif viewing_until is not None:
                if v > 0.06:
                    cmd = VehicleControlCmd(gear=GearMode.DRIVE, brake=0.028 if a_sim > -2.5 else 0.012)
                else:
                    cmd = VehicleControlCmd(gear=GearMode.PARKING, brake=0.35)
            fresh_report=mode=="inspection" and (idx==0 or elapsed>=next_report)
            if fresh_report:
                parked,violations=inspector.reports()
                next_report=elapsed+0.75
            if fresh_report:
                report_key=(tuple(parked),tuple((key,tuple(values)) for key,values in sorted(violations.items())))
                if report_key!=last_vision_report:
                    print(f"[巡检观测] 停车编号={parked} 分区编号={violations}",flush=True)
                    last_vision_report=report_key
            has_functions=functional_survey
            output = None
            if mode == "navigation" and instruction:
                nav_status=(instruction.ocr_text, stationary_since is not None)
                if nav_status != last_nav_output:
                    output = build_vla_extension_output(nav_instruction=instruction)
                    last_nav_output=nav_status
                    print(f"[导航文本上报] 字数={len(instruction.ocr_text)} 已到达停稳={nav_status[1]}",flush=True)
            if mode == "inspection" and not submitted and finished_survey is not None and elapsed-finished_survey >= 2:
                parked,violations=inspector.reports()
                if has_functions:
                    output = build_vla_extension_output(function_zone_violations=violations)
                else:
                    output = build_vla_extension_output(parking_violating_ids=parked)
                submitted = True
                for tag,track in inspector.tracks.items():
                    print(f"[车号依据] 编号={tag} 视线={len(track.rays)} 交点={track.locate()} 地点={track.ground_points[-4:]} 黄网={track.hatched_ground} 颜色={track.colors[-6:]} 类别={track.categories[-6:]}",flush=True)
                if has_functions and inspector.canopy_suffixes:
                    print(f"[顶棚字样复核] 尾号目击={[(tail, len(partial.rays)) for tail, partial in inspector.canopy_suffixes.items()]}",
                          flush=True)
                if has_functions:
                    print(f"[功能区规则] {[(code, rule.raw_text) for code, rule in inspector.rules.items()]}", flush=True)
                print(f"[巡检交卷] 车号观测={len(inspector.tracks)} 停车编号={parked} 分区编号={violations}",flush=True)
                if parking_violation_survey or functional_survey:
                    print(f"[巡检车体] 已观测={[(round(body.pos_x,1),round(body.pos_y,1),body.observations) for body in inspector.parked_bodies if body.observations>=4]}",flush=True)
            api.set_vehicle_control(to_metacar_vehicle_control(cmd),output)
            last_gear = cmd.gear
            writer.writerow((round(elapsed,3),msg.scene_status.sub_scene_name,x,y,pose.ori_z,v,accel,target,
                             instruction.ocr_text if instruction else "",used,round(a_sim,3),
                             cmd.throttle,cmd.brake,cmd.gear.name,cmd.steering,front_body[0] if front_body else ""))
            if elapsed-last_update>=8:
                print(f"[运行监看] t={elapsed:.1f}s 图像={len(frames)} 速度={v:.2f} 目标距离={dist:.2f}m 已识别规则={len(inspector.rules)}",flush=True)
                last_update=elapsed
                out.flush()
    print(f"[Team_A 实测审计] VLA 帧数={frames_seen} 耗时={time.monotonic()-t0:.2f}s 黑匣子日志: {csv_path}",flush=True)


if __name__=="__main__":
    from scripts.run_urban_live import run_once
    run_once()

"""依据相机中的编号和不同视点的方位角估计贴纸位置。"""
from collections import defaultdict
from dataclasses import dataclass, field
import math
import re

import numpy as np

from src.driving.geometry import vehicle_obb_corners, point_in_convex_polygon
from src.multimodal.violation_engine import (ObservedParkedVehicle, evaluate_parking_zone_violation,
                                            is_vehicle_violating_zone_rule, parse_functional_zone_rule)


@dataclass
class StickerTrack:
    rays: list = field(default_factory=list)
    colors: list = field(default_factory=list)
    hatched_ground: list = field(default_factory=list)
    categories: list = field(default_factory=list)
    ground_points: list = field(default_factory=list)
    confidences: list = field(default_factory=list)

    def locate(self):
        if len(self.rays) < 2:
            return None
        baseline = max(math.dist(self.rays[0][:2], r[:2]) for r in self.rays)
        min_baseline = 2.0 if len(self.rays) == 2 else 1.5
        if baseline < min_baseline:
            return None
        # 各视线法向量构成超定线性方程，排除小视差、后方解及跨车误匹配产生的远距奇异交点。
        xy = np.array([r[:2] for r in self.rays])
        headings = np.array([r[2] for r in self.rays])
        n = np.column_stack((-np.sin(headings), np.cos(headings)))
        solution, _, _, sv = np.linalg.lstsq(n, np.sum(n * xy, axis=1), rcond=None)
        min_ratio = 0.15 if len(self.rays) == 2 else 0.08
        if len(sv) < 2 or sv[-1] < min_ratio * sv[0]:
            return None
        delta = solution - xy
        fwd = np.column_stack((np.cos(headings), np.sin(headings)))
        dists = np.sum(delta * fwd, axis=1)
        if np.median(dists) <= 0 or np.median(dists) > 26.0 or np.median(abs(np.sum(delta * n, axis=1))) > 0.85:
            return None
        if self.ground_points:
            gp_med = np.median(np.array(self.ground_points), axis=0)
            if float(np.linalg.norm(solution - gp_med)) > 6.5:
                return None
        return tuple(float(v) for v in solution)


@dataclass
class SurveyObstacle:
    pos_x: float
    pos_y: float
    ori_z: float = 0.0
    length: float = 4.0
    width: float = 3.0
    observations: int = 1
    inspection_attempts: int = 0
    color_counts: dict = field(default_factory=lambda: defaultdict(int))
    category_counts: dict = field(default_factory=lambda: defaultdict(int))

    def dominant_color_and_category(self):
        color = max(self.color_counts, key=self.color_counts.get) if self.color_counts else "未知"
        category = max(self.category_counts, key=self.category_counts.get) if self.category_counts else "未知"
        return color, category


def visible_car_observations(image, camera, camera_pose, include_amber=False):
    """在水平相机地平线下提取有色车体及其主色/车型观测，严格排除黄网路面与蓝地噪点，从车轮下缘估算车身位置。"""
    import cv2
    h, w = image.shape[:2]
    k = camera.intrinsic_matrix
    if len(k) < 9 or abs(camera.orientation.ori_y) > 3 or abs(camera.orientation.ori_x) > 3:
        return []
    fx, fy = k[0] * w / camera.image_width, k[4] * h / camera.image_height
    u0, v0 = k[2] * w / camera.image_width, k[5] * h / camera.image_height
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    # 蓝色功能区与黄色禁停网路面占满整行；要求与同水平行背景有强色差且排除黄网边缘与浅蓝地面。
    background = np.median(image[:, ::8, :], axis=1)
    contrast = np.max(np.abs(image.astype(np.int16) - background[:, None, :]), axis=2)
    red_body = ((hue < 11) | (hue > 158)) & (sat > 115) & (val > 40) & (contrast > 50)
    blue_body = (hue >= 96) & (hue <= 132) & (sat > 165) & (val > 35) & (val < 215) & (contrast > 55)
    green_body = (hue >= 46) & (hue <= 84) & (sat > 55) & (val > 25) & (val < 155) & (contrast > 48)
    yellow_canopy = (hue >= 14) & (hue <= 40) & (sat >= 80) & (val >= 80)
    cx, cy, yaw = camera_pose
    observations = []
    paint_specs = [
        ("红色", "轿车", red_body),
        ("蓝色", "轿车", blue_body),
        ("绿色", "三轮车", green_body),
    ]
    if include_amber:
        # 蓝底动态功能区无黄色禁停网格：仅纳入高饱和橙/琥珀车漆与水马锥桶（sat>125），严格排除区外浅黄/沙土路面避免假墙误刹。
        amber_body = (hue >= 10) & (hue <= 25) & (sat > 125) & (val > 35) & (val < 215) & (contrast > 52)
        paint_specs.append(("黄色", "轿车", amber_body))
    for paint_color, default_cat, paint_mask in paint_specs:
        mask = np.uint8(paint_mask) * 255
        mask[:int(v0) + 4] = 0
        mask[int(h * 0.86):] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (18 <= bw <= 0.62 * w and bh >= 10 and 0.7 * bh <= bw <= 7.0 * bh and y + bh < h * 0.85):
                continue
            if cv2.contourArea(contour) < 140:
                continue
            depth = camera.position.z * fy / (y + bh + max(1, bh * 0.12) - v0)
            if not 2.5 <= depth <= 14.0 or not 0.95 <= bw * depth / fx <= 5.5:
                continue
            category = default_cat
            if paint_color == "绿色":
                top_band = yellow_canopy[max(0, y - bh):min(h, y + max(2, bh // 2)), max(0, x):min(w, x + bw)]
                category = "三轮车" if top_band.size and float(np.mean(top_band)) > 0.08 else "轿车"
            right = (x + bw / 2 - u0) * depth / fx
            depth += 0.8
            observations.append((
                cx + depth * math.cos(yaw) + right * math.sin(yaw),
                cy + depth * math.sin(yaw) - right * math.cos(yaw),
                paint_color,
                category,
            ))
    return observations


def visible_car_centers(image, camera, camera_pose):
    """兼容接口：返回水平相机中可见有色车体的地面中心坐标列表。"""
    return [(ox, oy) for ox, oy, _, _ in visible_car_observations(image, camera, camera_pose)]


def inspection_corridor(image, cam, include_amber=False):
    """由相机地平线与轮缘估计前方 12m 内通道车身。返回可见性及最近车体相对位置。"""
    import cv2
    h, w = image.shape[:2]
    k = cam.intrinsic_matrix
    if len(k) < 9 or min(h, w) < 64 or cam.position.z <= 0:
        return False, None
    fx, fy = k[0] * w / cam.image_width, k[4] * h / cam.image_height
    u0, v0 = k[2] * w / cam.image_width, k[5] * h / cam.image_height
    bottom = min(int(h * 0.84), h)
    top = max(0, int(v0 + cam.position.z * fy / 12.0))
    if bottom <= top + 4:
        return False, None
    crop = image[top:bottom:2, ::2]
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    if np.mean(val) < 35 or np.mean(val) > 250 or np.std(crop) < 4:
        return False, None
    bg = np.median(crop[:, ::5], axis=1)
    contrast = np.max(np.abs(crop.astype(np.int16) - bg[:, None, :]), axis=2)
    red_body = ((hue < 12) | (hue > 155)) & (sat > 110) & (val > 35) & (contrast > 48)
    blue_body = (hue >= 95) & (hue <= 133) & (sat > 162) & (val > 30) & (val < 215) & (contrast > 52)
    green_body = (hue >= 46) & (hue <= 84) & (sat > 55) & (val > 25) & (val < 155) & (contrast > 45)
    body = red_body | blue_body | green_body
    if include_amber:
        amber_body = (hue >= 10) & (hue <= 25) & (sat > 125) & (val > 35) & (val < 215) & (contrast > 52)
        body = body | amber_body
    yy, xx = np.indices(val.shape)
    distance = cam.position.z * fy / np.maximum(1.0, top + 2 * yy - v0)
    right = distance * (2 * xx - u0) / fx
    occupied = (body & (abs(right) < 1.65) & (distance <= 12.0)).astype(np.uint8)
    points = np.where(occupied)
    if len(points[0]) < 18 or np.count_nonzero(occupied.sum(axis=1) >= 3) < 3:
        return True, None
    near = float(np.quantile(distance[points], 0.12))
    return True, (near + 0.65, float(np.median(right[points])))

def is_roof_sign_box(image, box):
    """区分车顶黄色编号牌与车身侧面白色车门字样。"""
    import cv2
    x0, y0, x1, y1 = map(int, box)
    h, w = image.shape[:2]
    crop = image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if crop.size == 0:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 44) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 70)
    return float(np.mean(yellow)) >= 0.20


def _rich_blue_mask(hue, sat, val):
    """匹配饱和深蓝色车漆，排除功能区浅蓝地面（高亮度、中等饱和度）。"""
    return (hue >= 92) & (hue <= 135) & (((sat > 158) & (val > 28) & (val < 225)) | ((sat > 110) & (val > 25) & (val < 170)))


def read_sticker_features(image, box):
    import cv2
    x0, y0, x1, y1 = map(int, box)
    h, w = image.shape[:2]
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = (x1 + x0) // 2
    roof = is_roof_sign_box(image, box)
    if not roof:
        # 车身侧面白色编号：紧贴字样周边取车门实色，彻底避开地面。
        crop = image[
            max(0, int(y0 - 0.55 * bh)):min(h, int(y1 + 0.95 * bh) + 1),
            max(0, int(x0 - 0.90 * bw)):min(w, int(x1 + 0.90 * bw) + 1),
        ]
    elif visible_open_cabin(image, box):
        # 三轮车车顶牌下方为黄篷与深绿车厢，取中段车体并排除浅蓝地面。
        crop = image[
            max(0, int(y1 + 0.45 * bw)):min(h, int(y1 + 1.35 * bw) + 1),
            max(0, cx - int(1.8 * bw)):min(w, cx + int(1.8 * bw) + 1),
        ]
    else:
        # 轿车车顶牌下方取车门与机盖车漆，避开挡风玻璃与远端地面。
        crop = image[
            max(0, int(y1 + 0.55 * bw)):min(h, int(y1 + 1.55 * bw) + 1),
            max(0, cx - int(1.7 * bw)):min(w, cx + int(1.7 * bw) + 1),
        ]
    if crop.size == 0:
        return "未知"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    red = float(np.mean((sat > 85) & (val > 35) & ((hue < 11) | (hue > 148))))
    blue = float(np.mean(_rich_blue_mask(hue, sat, val)))
    green = float(np.mean((hue >= 36) & (hue <= 88) & (sat > 42) & (val > 22) & (val < 190)))
    yellow = float(np.mean((hue >= 11) & (hue <= 36) & (sat > 80) & (val > 32)))
    # 若检出连续的红/绿/黄暖色车漆，优先于蓝色背景判定。
    colors = {"红色": red, "绿色": green, "黄色": yellow}
    painted = max(colors, key=colors.get)
    if colors[painted] > 0.11:
        return painted
    return "蓝色" if blue > 0.15 else "未知"


def estimate_car_ground(image, box, cam, cx, cy, yaw):
    """在编号牌下方或车门文字周边分割目标车身轮廓，再由轮胎接地点反投影至地面。"""
    import cv2
    x0, y0, x1, y1 = map(int, box)
    h, w = image.shape[:2]
    bw = x1 - x0
    bh = y1 - y0
    if bw < 8 or bh < 3 or len(cam.intrinsic_matrix) < 9:
        return None
    mid = (x0 + x1) // 2
    roof = is_roof_sign_box(image, box)
    paint = read_sticker_features(image, box)
    half_x = max(65, int(3.2 * bw))
    xlo = max(0, mid - half_x)
    xhi = min(w, mid + half_x)
    top = max(0, y1 if roof else int(y0 - 1.5 * bh))
    bot = min(h, int(y1 + max(200, 7.5 * bw)))
    frame = image[top:bot, xlo:xhi]
    if frame.size < 75:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    if paint == "红色":
        body_mask = ((hue < 14) | (hue > 146)) & (sat > 82) & (val > 22)
    elif paint == "蓝色":
        body_mask = _rich_blue_mask(hue, sat, val)
    elif paint == "绿色" or (roof and visible_open_cabin(image, box)):
        body_mask = ((hue >= 32) & (hue <= 92) & (sat > 38) & (val > 18) & (val < 190)) | (
            (sat > 135) & (val > 22) & (val < 165)
        )
    else:
        # 未知颜色时排除高亮黄网与浅蓝地面，取暗/高饱和车体。
        yellow_grid = (hue >= 14) & (hue <= 44) & (sat > 70) & (val > 100)
        pastel_floor = (hue >= 95) & (hue <= 132) & (sat <= 158) & (val >= 185)
        body_mask = (sat > 105) & (val > 25) & (val < 210) & (~yellow_grid) & (~pastel_floor)

    mask = cv2.morphologyEx(body_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    choices = []
    local_mid = mid - xlo
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        xx, yy, ww, hh = cv2.boundingRect(contour)
        if ww < max(12, 0.55 * bw) or hh < max(6, 0.25 * bw):
            continue
        if not (xx - max(18, bw) <= local_mid <= xx + ww + max(18, bw)):
            continue
        if roof and yy > max(36, 1.35 * bw):
            continue
        area = cv2.contourArea(contour)
        if area < 45:
            continue
        choices.append((area, xx, yy, ww, hh))

    if not choices:
        # LAB 颜色对比度兜底（无显式车漆分类或远距低饱和车辆）。
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        lo, hi = max(0, mid - 2 * bw), min(w, mid + 2 * bw)
        references = list(range(max(0, mid - 7 * bw), max(0, mid - 3 * bw), 3))
        references += list(range(min(w, mid + 3 * bw), min(w, mid + 7 * bw), 3))
        if len(references) < 5 or hi - lo < bw:
            return None
        rows = np.arange(max(top + 2, h // 2 + 2), min(h - 2, int(top + max(120, 4 * bw))))
        if len(rows) < 4:
            return None
        reference = np.median(lab[rows[:, None], references], axis=1)
        difference = np.linalg.norm(lab[rows, lo:hi] - reference[:, None, :], axis=2)
        visible = np.mean(difference > 39, axis=1) > 0.50
        if not np.any(visible) or visible[-1]:
            return None
        last = rows[np.flatnonzero(visible)[-1]]
        xx, yy, ww, hh = local_mid - bw, 0, 2 * bw, max(1, (last - top) / 1.12)
    else:
        _, xx, yy, ww, hh = max(choices)

    k = cam.intrinsic_matrix
    fx = k[0] * w / cam.image_width
    fy = k[4] * h / cam.image_height
    u0 = k[2] * w / cam.image_width
    horizon = k[5] * h / cam.image_height
    u = xlo + xx + ww / 2
    bottom_px = top + yy + hh
    clipped_bottom = bottom_px >= h - 6
    if clipped_bottom:
        row = float(h - 1)
        center_offset = 0.95
    else:
        row = float(bottom_px + max(1.5, 0.14 * hh))
        center_offset = 0.75
    if row <= horizon + 5:
        return None
    depth = cam.position.z * fy / (row - horizon) + center_offset
    right = depth * (u - u0) / fx
    if not 1.2 <= depth <= 28.0:
        return None
    return (
        float(cx + depth * math.cos(yaw) + right * math.sin(yaw)),
        float(cy + depth * math.sin(yaw) - right * math.cos(yaw)),
    )


def visible_open_cabin(image, box):
    """检查车顶牌下方宽黄/米色顶篷与开放式三轮车厢，避免被误判为轿车。"""
    import cv2
    x0, y0, x1, y1 = map(int, box)
    span = x1 - x0
    if span < 6:
        return False
    if y0 >= image.shape[0] * 0.525:
        # 三轮车后部白字常印在黄篷后片，黄料位于字样周边，绿车身紧邻其下。
        height, width = image.shape[:2]
        left, right = max(0, x0 - span), min(width, x1 + span)
        panel = image[max(0, y0 - (y1-y0)):y1, left:right]
        lower = image[y1:min(height, y1 + round(0.95 * span)), left:right]
        if panel.size and lower.size:
            ph, ps, pv = cv2.split(cv2.cvtColor(panel, cv2.COLOR_BGR2HSV))
            lh, ls, lv = cv2.split(cv2.cvtColor(lower, cv2.COLOR_BGR2HSV))
            canopy = np.mean((ph >= 17) & (ph <= 47) & (ps > 38) & (pv > 60))
            green = np.mean((lh >= 37) & (lh <= 86) & (ls > 55) & (lv > 24))
            if canopy >= 0.35 and green >= 0.11:
                return True
    if not is_roof_sign_box(image, box):
        return False
    mid = (x0 + x1) // 2
    h, w = image.shape[:2]
    lo, hi = max(0, mid - int(3.0 * span)), min(w, mid + int(3.0 * span))
    top = min(h - 1, max(0, y1 + 1))
    frame = image[top:min(h, int(y1 + 2.6 * span)), lo:hi]
    if frame.shape[0] < max(6, span // 2) or frame.shape[1] < 2 * span:
        return False
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    # 先排除红色封闭轿车（三轮车不会出现红漆车体，防止黄网背景误判）。
    lower = hsv[max(2, min(frame.shape[0], int(0.35 * span))):min(frame.shape[0], int(1.9 * span)), :, :]
    sedan_red = 0.0
    sedan_blue = 0.0
    if lower.size > 0:
        lh, ls, lv = cv2.split(lower)
        sedan_red = float(np.mean((ls > 90) & (lv > 35) & ((lh < 13) | (lh > 146))))
        sedan_blue = float(np.mean(_rich_blue_mask(lh, ls, lv)))
        if sedan_red > 0.12:
            return False
    # 阳光或阴影下三轮车黄白顶篷饱和度可低至 26、亮度可低至 72，宽度显著超过上方小编号牌（>=1.85*span）。
    band_h = max(4, min(frame.shape[0], int(0.55 * span)))
    canopy_mask = (hue[:band_h] >= 12) & (hue[:band_h] <= 48) & (sat[:band_h] >= 26) & (val[:band_h] >= 72)
    canopy_width = float(np.max(np.sum(canopy_mask, axis=1))) / span
    if canopy_width < 1.85:
        return False
    # 三轮车黄篷紧贴车顶标牌正下方连续铺展（按行取最大覆盖率，避免下方暗车厢稀释）；轿车正下方则是红/蓝车顶与暗窗。
    center = mid - lo
    c_lo, c_hi = max(0, center - int(0.65 * span)), min(canopy_mask.shape[1], center + int(0.65 * span))
    center_canopy = float(np.max(np.mean(canopy_mask[:, c_lo:c_hi], axis=1))) if c_hi > c_lo else 0.0
    if center_canopy < 0.65:
        return False
    if canopy_width >= 2.15 and center_canopy >= 0.75:
        return True
    if sedan_blue > 0.22:
        return False
    return True


def visible_sedan(image, box, paint):
    """核验连续的有色封闭车身和较暗车窗，支持车顶标牌与车门侧面文字两种视角。"""
    import cv2
    if visible_open_cabin(image, box):
        return False
    x0, y0, x1, y1 = map(int, box)
    bw = x1 - x0
    bh = y1 - y0
    if bw < 7 or paint not in ("红色", "蓝色"):
        return False
    cx = (x0 + x1) // 2
    h, w = image.shape[:2]
    if not is_roof_sign_box(image, box):
        # 车门侧面白色字样：上方紧邻深色车窗，字样周围即实色车门。
        upper = image[max(0, int(y0 - 2.2 * bh)):max(1, y0), max(0, x0 - bw):min(w, x1 + bw)]
        if upper.size < 30:
            return False
        glass = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
        return float(np.mean(glass[:, :, 2] < 145)) > 0.18
    upper = image[y1:min(h, int(y1 + 1.6 * bw)), max(0, cx - int(1.2 * bw)):min(w, cx + int(1.2 * bw))]
    body = image[min(h, int(y1 + 0.45 * bw)):min(h, int(y1 + 2.2 * bw)),
                 max(0, cx - int(1.7 * bw)):min(w, cx + int(1.7 * bw))]
    if upper.size < 50 or body.size < 50:
        return False
    glass = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    lower = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(lower)
    painted = ((hue < 13) | (hue > 146)) & (sat > 85) & (val > 35) if paint == "红色" else _rich_blue_mask(hue, sat, val)
    return float(np.mean(glass[:, :, 2] < 145)) > 0.16 and float(np.mean(painted)) > 0.16


def ground_hatching(image, box):
    """从车身两侧及下方读取禁停区黄线，排除车顶标牌和天空。"""
    import cv2
    x0, y0, x1, y1 = map(int, box)
    scale = max(1, x1 - x0)
    if scale < 10:
        return None
    height, width = image.shape[:2]
    cx = (x0 + x1) // 2
    roof = is_roof_sign_box(image, box)
    ytop = max(height // 2, int(y1 + (0.65 if roof else 0.30) * scale))
    yend = min(height, int(y1 + (2.2 if roof else 1.5) * scale))
    # 分别看两侧的车轮附近。只在黄漆和暗色路面纹理同时出现时确认黄网。
    votes = []
    for side in (-1, 1):
        lo, hi = sorted((round(cx + side * 1.1 * scale), round(cx + side * 2.9 * scale)))
        region = image[ytop:yend, max(0, lo):min(width, max(0, hi))]
        if region.size < 120:
            continue
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        yellow = float(np.mean(cv2.inRange(hsv, (14, 65, 100), (40, 255, 255)) > 0))
        asphalt = float(np.mean((hsv[:, :, 2] < 125) & (hsv[:, :, 1] < 100)))
        votes.append((yellow, asphalt))
    if votes and scale >= 11 and any(y > 0.14 and a > 0.08 for y, a in votes):
        return True
    if votes and all(y < 0.025 for y, _ in votes):
        return False
    return None


def visible_dividers(image, cam, camera_pose, region):
    """把摄像头中的地面颜色投到正常停车区，测量相邻车位白色隔线。"""
    import cv2
    if not 4.0 < region.width < 9.0 or region.length < 1.5 * region.width:
        return []
    k = cam.intrinsic_matrix
    if len(k) < 9 or max(abs(cam.orientation.ori_y), abs(cam.orientation.ori_x)) > 3:
        return []
    # 列沿长边、行沿短边。只检测确实位于相机前方且可分辨的地面。
    resolution = 0.08
    cols = np.arange(-region.length / 2, region.length / 2, resolution)
    rows = np.arange(-region.width / 2 + 0.25, region.width / 2 - 0.25, resolution)
    u, v = np.meshgrid(cols, rows)
    angle = -math.radians(region.ori_z)
    cx, cy, heading = camera_pose
    dx = region.pos_x + u * math.cos(angle) - v * math.sin(angle) - cx
    dy = region.pos_y + u * math.sin(angle) + v * math.cos(angle) - cy
    forward = dx * math.cos(heading) + dy * math.sin(heading)
    right = dx * math.sin(heading) - dy * math.cos(heading)
    depth = np.maximum(forward, 0.1)
    h, w = image.shape[:2]
    px = (k[2] + k[0] * right / depth) * w / cam.image_width
    py = (k[5] + k[4] * cam.position.z / depth) * h / cam.image_height
    valid = (forward > 1.0) & (forward < 24) & (px >= 1) & (px < w-1) & (py >= 1) & (py < h-1)
    bird = cv2.remap(image, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(bird, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.int16)
    # 一窄条白漆两侧都应比线本身暗，避免把车顶或阳光下的整块地面识别成隔线。
    shoulders = np.maximum(np.roll(brightness, 4, axis=1), np.roll(brightness, -4, axis=1))
    paint = valid & (hsv[:, :, 1] < 65) & (brightness > 155) & (brightness - shoulders > 22)
    paint[:, :4] = paint[:, -4:] = False
    peaks = np.flatnonzero(paint.sum(axis=0) * resolution > 1.0)
    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > 2) + 1)
    return [float(np.mean(cols[group])) for group in groups if 0 < len(group) <= 6]


class LiveStickerObservations:
    def __init__(self, regions):
        self.regions=regions
        self.tracks=defaultdict(StickerTrack)
        self.canopy_suffixes = defaultdict(StickerTrack)
        self.rules={}
        self.rule_regions={}
        self.rule_quality={}
        self.rule_views=defaultdict(set)
        self.board_codes=defaultdict(set)
        self.board_fragments={}
        self.fragment_views=defaultdict(set)
        self.dividers = defaultdict(list)
        self.parked_bodies = []
        self.polygons={r.id:vehicle_obb_corners(r.pos_x,r.pos_y,-math.radians(r.ori_z),r.length,r.width)
                       for r in regions}

    def _camera_world_pose(self, cam, pose):
        x, y, yaw = pose
        local_yaw = -math.radians(cam.orientation.ori_z)
        camera_yaw = yaw + local_yaw
        px, py = cam.position.x, cam.position.y
        if math.hypot(px, py) < 8:
            cx = x + px * math.cos(yaw) - py * math.sin(yaw)
            cy = y + px * math.sin(yaw) + py * math.cos(yaw)
        else:
            cx, cy = px, py
            camera_yaw = local_yaw
        return cx, cy, camera_yaw

    def update_parked_bodies(self, image, cam, pose, moving_xy=(), include_amber=False):
        """在主循环低延迟更新可见停放车身及主色/车型投票，供避障路径绕行与违规车优先补拍；自动剔除动态车辆投影避免生成幽灵静态障碍。"""
        parking_regions = [r for r in self.regions if r.type.value in (0, 1, 2)]
        if not parking_regions:
            return
        cx, cy, camera_yaw = self._camera_world_pose(cam, pose)
        is_func = any(r.type.value == 2 for r in parking_regions)
        for ox, oy, color, category in visible_car_observations(
            image, cam, (cx, cy, camera_yaw), include_amber=bool(is_func and include_amber)
        ):
            if not any(point_in_convex_polygon(ox, oy, self.polygons[r.id]) for r in parking_regions):
                continue
            if moving_xy and any(math.hypot(ox - mx, oy - my) < 4.8 for mx, my in moving_xy):
                continue
            near = min(self.parked_bodies, key=lambda b: math.hypot(b.pos_x - ox, b.pos_y - oy), default=None)
            if near is None or math.hypot(near.pos_x - ox, near.pos_y - oy) > 3.2:
                if len(self.parked_bodies) < 24:
                    body = SurveyObstacle(ox, oy, length=3.4 if is_func else 2.8, width=2.4 if is_func else 1.8)
                    body.color_counts[color] += 1
                    body.category_counts[category] += 1
                    self.parked_bodies.append(body)
            else:
                near.observations += 1
                near.color_counts[color] += 1
                near.category_counts[category] += 1
                weight = 1 / min(near.observations, 8)
                near.pos_x += weight * (ox - near.pos_x)
                near.pos_y += weight * (oy - near.pos_y)

    def is_body_rule_suspect(self, body):
        """按已解析的功能区官方规则判定该车身观测是否属于潜在违规对象（完全规则驱动，无硬编码）。"""
        if not self.rules:
            return False
        color, category = body.dominant_color_and_category()
        if color == "未知" and category == "未知":
            return False
        probe = ObservedParkedVehicle(
            "PROBE", body.pos_x, body.pos_y, 0.0, 4.6, 1.85,
            sticker_color=color, vehicle_category=category,
        )
        return any(is_vehicle_violating_zone_rule(probe, rule) for rule in self.rules.values())

    def observe(self, readings, cameras, pose, frames, moving_xy=(), include_amber=False):
        for cam_id, lines in readings:
            cam = cameras.get(cam_id)
            if cam is None:
                continue
            image = frames[cam_id]
            h, w = image.shape[:2]
            cx, cy, camera_yaw = self._camera_world_pose(cam, pose)
            K = cam.intrinsic_matrix
            self.update_parked_bodies(image, cam, pose, moving_xy=moving_xy, include_amber=include_amber)
            for region in self.regions:
                if region.type.value != 0:
                    continue
                marks = self.dividers[region.id]
                for offset in visible_dividers(image, cam, (cx, cy, camera_yaw), region):
                    match = next((mark for mark in marks if abs(mark[0]-offset) < 0.32), None)
                    if match is None:
                        marks.append([offset, [(cx, cy)]])
                    elif all(math.dist((cx, cy), p) > 0.8 for p in match[1]) and len(match[1]) < 8:
                        match[0] += (offset-match[0]) / (len(match[1])+1)
                        match[1].append((cx, cy))
            fx=float(K[0])*w/max(1,cam.image_width) if len(K)>=9 else w/(2*math.tan(math.radians(cam.fov/2)))
            u0=float(K[2])*w/max(1,cam.image_width) if len(K)>=9 else w/2
            functions=[r for r in self.regions if r.type.value==2]
            if functions:
                reg=min(functions,key=lambda r:math.hypot(cx-r.pos_x,cy-r.pos_y))
                viewpoint=(round(cx,1),round(cy,1),cam_id)
                for word,confidence,_ in lines:
                    if confidence<0.65:
                        continue
                    marker=re.match(r"\s*([A-Za-z][O0-9]{1,4})[ .:：、-]*(.*)",word)
                    if marker:
                        code=marker[1][0].upper()+marker[1][1:].replace("O","0")
                        suffix=code[1:]
                        self.board_codes[reg.id,suffix].add(code)
                        phrase=marker[2]
                    else:
                        digits=re.match(r"\s*(?:[0-9])?([0-9]{2})[ .:：、-]*(.+)",word)
                        if not digits:
                            continue
                        suffix,phrase=digits.groups()
                        code=None
                    key=(reg.id,suffix,code)
                    try:
                        rule = parse_functional_zone_rule(suffix, phrase)
                    except ValueError:
                        continue
                    explicit = any(word in rule.raw_text for word in ("禁止", "不允许", "仅允许", "不得", "仅限", "严禁"))
                    quality = confidence + explicit + 0.16 * bool(rule.required_categories)
                    self.fragment_views[key, phrase].add(viewpoint)
                    old = self.board_fragments.get(key)
                    if old is None or quality > old[0]:
                        self.board_fragments[key] = (quality, phrase, confidence)
                # 同一块牌的正文和编号可在不同帧读全；若同牌其他条款已有统一字母前缀，也允许补齐首字母。
                area_prefixes = {c[0] for (a, _), cs in self.board_codes.items() if a == reg.id for c in cs}
                for (area, suffix, observed_code), (quality, phrase, confidence) in self.board_fragments.items():
                    if area != reg.id:
                        continue
                    codes = {observed_code} if observed_code else set(self.board_codes[area, suffix])
                    if not codes and len(area_prefixes) == 1 and confidence >= 0.85:
                        codes = {next(iter(area_prefixes)) + suffix}
                    if len(codes) != 1:
                        continue
                    code = next(iter(codes))
                    self.rule_views[code].update(self.fragment_views[(area, suffix, observed_code), phrase])
                    if len(self.rule_views[code]) < 2 and confidence < 0.86:
                        continue
                    if quality > self.rule_quality.get(code, 0):
                        self.rules[code] = parse_functional_zone_rule(code, phrase)
                        self.rule_regions[code] = reg.id
                        self.rule_quality[code] = quality
            for word,score,box in lines:
                value=word.replace(" ","").upper()
                match=re.fullmatch(r"(?:车辆编号|车号|编号|ID)[:：]?([A-Z0-9][A-Z0-9-]{1,11})",value)
                tag=match[1] if match else value
                if score < 0.72:
                    continue
                if re.fullmatch(r"[A-Z]{1,3}-[0-9]{1,5}", tag):
                    track = self.tracks[tag]
                elif functions and score >= 0.84 and re.fullmatch(r"-[0-9]{2,4}", tag) and visible_open_cabin(image, box):
                    track = self.canopy_suffixes[tag[1:]]
                else:
                    continue
                bearing=camera_yaw-math.atan2((box[0]+box[2])/2-u0,max(fx,1))
                if any(math.hypot(cx-a,cy-b)<0.55 and abs(math.sin(theta-bearing))<0.02 for a,b,theta in track.rays):
                    continue
                track.rays.append((cx,cy,bearing))
                track.confidences.append(score)
                approximation=estimate_car_ground(image,box,cam,cx,cy,camera_yaw)
                if approximation is not None:
                    track.ground_points.append(approximation)
                paint=read_sticker_features(image,box)
                track.colors.append(paint)
                if visible_open_cabin(image,box):
                    track.categories.append("三轮车")
                elif visible_sedan(image,box,paint):
                    track.categories.append("轿车")
                hatch=ground_hatching(image,box)
                if hatch is not None:
                    track.hatched_ground.append(hatch)
                for other,conf,near in lines:
                    if conf>0.7 and abs(near[1]-box[1])<3*(box[3]-box[1]) and other in ("三轮车","卡车","小汽车","摩托车","自行车","公交车"):
                        track.categories.append(other)

    def reports(self):
        parked=[]
        # 同一块牌、同一条款后缀且语义相同的易混读数，优先采用多视点支持的编号。
        codes={}
        for key,rule in self.rules.items():
            identity=(self.rule_regions[key],key[1:],rule.polarity,rule.feature_type,
                      rule.target_values,rule.required_categories)
            old=codes.get(identity)
            if old is None or (len(self.rule_views[key]),self.rule_quality[key]) > (
                    len(self.rule_views[old]),self.rule_quality[old]):
                codes[identity]=key
        violations={key:[] for key in codes.values()}
        normal = [self.polygons[r.id] for r in self.regions if r.type.value == 0]
        restricted = [self.polygons[r.id] for r in self.regions if r.type.value == 1]
        # 1) 过滤同场异常位数幻觉（如黑框竖线导致的 B-021 / 截断 B-0）并对同一物理车位（<2.4m）做空间去重。
        tracks = dict(self.tracks)
        for suffix, partial in self.canopy_suffixes.items():
            families = defaultdict(set)
            for label, track in self.tracks.items():
                prefix, tail = label.rsplit("-", 1)
                if len(tail) == len(suffix) and max(track.confidences, default=0.0) >= 0.82:
                    families[prefix].add(tail)
            confirmed = [prefix for prefix, tails in families.items() if len(tails) >= 2]
            if len(confirmed) == 1 and partial.ground_points and (
                    len(partial.rays) >= 2 or max(partial.confidences, default=0.0) >= 0.88):
                label = f"{confirmed[0]}-{suffix}"
                if label not in tracks:
                    tracks[label] = partial
        tail_lengths = [len(t.split("-")[1]) for t in tracks if "-" in t and t.split("-")[1].isdigit()]
        dominant_len = max(set(tail_lengths), key=tail_lengths.count) if len(tail_lengths) >= 2 else None
        resolved = []
        format_support = defaultdict(set)
        if self.rules:
            for label, track in self.tracks.items():
                prefix, tail = label.rsplit("-", 1)
                if max(track.confidences, default=0.0) >= 0.84 and (
                        len(track.rays) >= 2 or max(track.confidences, default=0.0) >= 0.92):
                    format_support[(prefix, len(tail))].add(tail)
        confirmed_formats = [fmt for fmt, tags in format_support.items() if len(tags) >= 2]
        # 停车巡检跨车误读清洗：若某标签在同一帧被误读到另一强确认车身（>=2 视点且距离 <3.2m），
        # 剔除该孤立误读点，避免两处相距 >10m 的点拉偏平均值导致真实禁停区违停车被丢弃。
        if restricted and not any(r.type.value == 2 for r in self.regions):
            strong_anchors = []
            for t_tag, tr in tracks.items():
                if len(tr.rays) >= 2:
                    pt_a = tr.locate()
                    if pt_a is None and tr.ground_points:
                        cl = np.array(tr.ground_points)
                        md = np.median(cl, axis=0)
                        if np.median(np.linalg.norm(cl - md, axis=1)) < 2.5:
                            pt_a = tuple(float(v) for v in md)
                    if pt_a is not None:
                        strong_anchors.append((t_tag, pt_a, len(tr.rays)))
            for t_tag, tr in list(tracks.items()):
                if len(tr.ground_points) < 2 or tr.locate() is not None:
                    continue
                if max(math.dist(p, q) for p in tr.ground_points for q in tr.ground_points) < 10.0:
                    continue
                cleaned_pts = []
                cleaned_hatched = []
                for idx_pt, gp in enumerate(tr.ground_points):
                    near_strong = any(
                        o_tag != t_tag and o_rays >= 2 and math.dist(gp, o_pt) < 3.2
                        for o_tag, o_pt, o_rays in strong_anchors
                    )
                    if not near_strong:
                        cleaned_pts.append(gp)
                        if idx_pt < len(tr.hatched_ground):
                            cleaned_hatched.append(tr.hatched_ground[idx_pt])
                if cleaned_pts and len(cleaned_pts) < len(tr.ground_points):
                    tr_copy = type(tr)()
                    tr_copy.rays = list(tr.rays)
                    tr_copy.ground_points = cleaned_pts
                    tr_copy.hatched_ground = cleaned_hatched
                    tr_copy.colors = list(tr.colors)
                    tr_copy.categories = list(tr.categories)
                    tr_copy.confidences = list(tr.confidences)
                    tracks[t_tag] = tr_copy
        for tag, track in tracks.items():
            prefix, tail = tag.rsplit("-", 1)
            if len(confirmed_formats) == 1 and (prefix, len(tail)) != confirmed_formats[0]:
                if len(track.rays) < 2 or max(track.confidences, default=0.0) < 0.86:
                    continue
            if dominant_len and len(tail) != dominant_len and len(track.rays) <= 2:
                continue
            point = track.locate()
            if point is None and track.ground_points:
                cloud = np.array(track.ground_points)
                median = np.median(cloud, axis=0)
                spread = float(np.median(np.linalg.norm(cloud - median, axis=1)))
                if spread < 2.5:
                    point = tuple(float(v) for v in median)
                elif self.rules and spread < 4.5:
                    # 宽阔功能区内，车顶编号牌远近多视点投影存在 2.5~4.0m 纵深扩散；若多数落点及中位点均位于功能区内则保留该车定位。
                    func_polys = [self.polygons[r.id] for r in self.regions if r.type.value == 2]
                    if any(point_in_convex_polygon(float(median[0]), float(median[1]), poly) for poly in func_polys):
                        inside = sum(
                            1 for gp in track.ground_points
                            if any(point_in_convex_polygon(gp[0], gp[1], poly) for poly in func_polys)
                        )
                        if inside >= max(1, len(track.ground_points) // 2):
                            point = tuple(float(v) for v in median)
            if point is None and not (restricted and any(track.hatched_ground) and sum(track.hatched_ground) > len(track.hatched_ground) * 0.65):
                continue
            support = (len(track.rays), len(track.ground_points), 1 if (dominant_len and len(tail) == dominant_len) else 0)
            resolved.append((support, tag, track, point))
        def _dominant_attr(tr):
            known_c = [c for c in tr.colors if c != "未知"]
            col = max(set(known_c), key=known_c.count) if known_c else "未知"
            known_k = [c for c in tr.categories if c != "未知"]
            if known_k and known_k.count("三轮车") >= max(1, math.ceil(0.35 * len(known_k))):
                cat = "三轮车"
            else:
                cat = max(set(known_k), key=known_k.count) if known_k else "未知"
            return col, cat

        resolved.sort(key=lambda item: item[0], reverse=True)
        deduped = []
        for support, tag, track, point in resolved:
            if restricted and point is not None and len(track.rays) <= 2 and max(track.confidences, default=1.0) < 0.83:
                prefix, suffix = tag.split("-")
                # 地理位置相邻、后缀一致的弱读数，若仅比已核验同车多出字母，则使用已核验编号。
                if any(other_point is not None and len(other_track.rays) >= 2
                       and max(other_track.confidences, default=0) >= 0.85
                       and other_suffix == suffix and other_prefix != prefix and other_prefix in prefix
                       and math.dist(point, other_point) < 4.0
                       for _, other, other_track, other_point in deduped
                       for other_prefix, other_suffix in [other.split("-")]):
                    continue
            if point is not None and any(p2 is not None and math.dist(point, p2) < 2.4 for _, _, _, p2 in deduped):
                continue
            if self.rules and not restricted and point is not None and len(track.rays) == 1:
                # 宽阔功能区中，同一车顶牌从相反视角投影可能偏移 3~4m；同色同类的单帧弱读数若落在多视点已确认车体 4.8m 内，视为同一车误读并抑制。
                col, cat = _dominant_attr(track)
                is_ghost = False
                for _, _, other_track, other_point in deduped:
                    if other_point is None or len(other_track.rays) < 2:
                        continue
                    dist_to_other = math.dist(point, other_point)
                    if other_track.ground_points:
                        other_med = tuple(float(v) for v in np.median(np.array(other_track.ground_points), axis=0))
                        dist_to_other = min(dist_to_other, math.dist(point, other_med))
                    if dist_to_other >= 4.8:
                        continue
                    o_col, o_cat = _dominant_attr(other_track)
                    same_col = (col == "未知" or o_col == "未知" or col == o_col)
                    same_cat = (cat == "未知" or o_cat == "未知" or cat == o_cat)
                    if same_col and same_cat:
                        is_ghost = True
                        break
                if is_ghost:
                    continue
            deduped.append((support, tag, track, point))
        for _, tag, track, point in deduped:
            if not self.regions:
                continue
            direct_restricted = (restricted and any(track.hatched_ground)
                                 and sum(track.hatched_ground)>len(track.hatched_ground)*0.65)
            if direct_restricted:
                parked.append(tag)
            if point is None:
                continue
            region = min(self.regions, key=lambda r: math.hypot(r.pos_x - point[0], r.pos_y - point[1]))
            known_colors = [c for c in track.colors if c != "未知"]
            color = max(set(known_colors), key=known_colors.count) if known_colors else "未知"
            known_cats = [c for c in track.categories if c != "未知"]
            if known_cats and known_cats.count("三轮车") >= max(1, math.ceil(0.35 * len(known_cats))):
                category = "三轮车"
            else:
                category = max(set(known_cats), key=known_cats.count) if known_cats else "未知"
            car = ObservedParkedVehicle(tag, *point, -math.radians(region.ori_z), 4.6, 1.85,
                                        sticker_color=color, vehicle_category=category)
            if (normal or restricted) and not direct_restricted:
                in_restricted = any(point_in_convex_polygon(*point, poly) for poly in restricted)
                deep_restricted = False
                for r_obj in self.regions:
                    if r_obj.type.value != 1:
                        continue
                    r_yaw = -math.radians(r_obj.ori_z)
                    dx_r, dy_r = point[0] - r_obj.pos_x, point[1] - r_obj.pos_y
                    u_r = dx_r * math.cos(r_yaw) + dy_r * math.sin(r_yaw)
                    v_r = -dx_r * math.sin(r_yaw) + dy_r * math.cos(r_yaw)
                    if abs(u_r) <= r_obj.length / 2 - 0.8 and abs(v_r) <= r_obj.width / 2 - 0.8:
                        deep_restricted = True
                        break
                if in_restricted and (
                    track.locate() is not None
                    or len(track.ground_points) >= 2
                    or (deep_restricted and len(track.ground_points) >= 1 and False not in track.hatched_ground)
                ):
                    parked.append(tag)
                else:
                    confirmed_area = track.locate() is not None or len(track.ground_points) >= 2
                    if confirmed_area:
                        normal_areas = [r for r in self.regions if r.type.value == 0]
                        if normal_areas:
                            area = min(normal_areas, key=lambda r: math.dist(point, (r.pos_x, r.pos_y)))
                            heading = -math.radians(area.ori_z)
                            slots = normal
                            dx, dy = point[0] - area.pos_x, point[1] - area.pos_y
                            along = dx * math.cos(heading) + dy * math.sin(heading)
                            marks = sorted(offset for offset, views in self.dividers[area.id] if len(views) >= 2)
                            # 若车辆正压在某条车位隔线上会遮挡该白线，按已观测车位周期补全被遮挡隔线。
                            # 优先对齐区域全长整数车位网格（消除跨十余车位累计漂移导致的端头合法车误报）；不吻合时以距当前车最近的实测隔线为锚点。
                            spacings = [hi - lo for lo, hi in zip(marks, marks[1:]) if 2.0 <= hi - lo <= 4.3]
                            if spacings:
                                pitch = float(np.median(spacings))
                                snapped = False
                                n_slots = max(1, int(round(area.length / pitch)))
                                exact_pitch = area.length / n_slots
                                if 2.0 <= exact_pitch <= 4.3 and abs(exact_pitch - pitch) <= 0.16:
                                    residuals = [
                                        abs(((m + area.length / 2.0) / exact_pitch) - round((m + area.length / 2.0) / exact_pitch)) * exact_pitch
                                        for m in marks
                                    ]
                                    if float(np.median(residuals)) <= 0.22:
                                        marks = [-area.length / 2.0 + kk * exact_pitch for kk in range(n_slots + 1)]
                                        snapped = True
                                if not snapped:
                                    anchor = min(marks, key=lambda m: abs(m - along))
                                    full_marks = []
                                    k_min = math.ceil((-area.length / 2 - anchor) / pitch)
                                    k_max = math.floor((area.length / 2 - anchor) / pitch)
                                    for kk in range(k_min, k_max + 1):
                                        pos = anchor + kk * pitch
                                        if abs(pos) <= area.length / 2 + 0.15:
                                            full_marks.append(pos)
                                    if len(full_marks) >= 2:
                                        marks = full_marks
                            for lo, hi in zip(marks, marks[1:]):
                                if lo <= along <= hi and 2.0 <= hi - lo <= 4.3:
                                    mid = (lo + hi) / 2
                                    slots = [vehicle_obb_corners(area.pos_x + mid * math.cos(heading),
                                             area.pos_y + mid * math.sin(heading), heading, hi - lo, area.width)]
                                    break
                            # 成排垂直车位的纵向与可观测隔线平行；仅从单侧观测时垂直车位景深易偏近，
                            # 故对仅单侧视角的车位中心做 y 轴限幅核验，只放行真正越界(>1.5m)或跨白线的违规车。
                            adj_x, adj_y = point
                            if 4.0 < area.width < 9.0:
                                local_v = -dx * math.sin(heading) + dy * math.cos(heading)
                                ray_sides = {
                                    1 if (-(rx - area.pos_x) * math.sin(heading) + (ry - area.pos_y) * math.cos(heading)) >= 0 else -1
                                    for rx, ry, _ in track.rays
                                }
                                if len(ray_sides) < 2 and abs(local_v) <= area.width / 2 + 0.6:
                                    # 单侧视角对车头/车尾轮胎的深度投影会向相机偏移约 1.5~2.5m，仅按横向(x)检验压线。
                                    adj_x = area.pos_x + along * math.cos(heading)
                                    adj_y = area.pos_y + along * math.sin(heading)
                            # 宽 4~9m 的单排正常停车区均为垂直车位，即使宽 FOV 暂未凑齐两条隔线也必须按垂直车位朝向核验，
                            # 避免把 4.6m 车长横向摆放导致端头合法车必误报越界。
                            if 4.0 < area.width < 9.0:
                                car = ObservedParkedVehicle(tag, adj_x, adj_y, heading + math.pi / 2, 4.6, 1.85,
                                                            sticker_color=color, vehicle_category=category)
                            else:
                                car = ObservedParkedVehicle(tag, adj_x, adj_y, heading, 4.6, 1.85,
                                                            sticker_color=color, vehicle_category=category)
                            decision = evaluate_parking_zone_violation(car, slots, restricted, shrink_margin_m=0.22)
                            # 白线区域须由多点定位或多帧近距轮缘复核，避免将干净的白线车位误报。
                            ground_agrees = (
                                sum(math.dist(point, g) < 1.8 for g in track.ground_points) >= 2
                                or (track.locate() is not None and len(track.rays) >= 3)
                            )
                            if decision.is_violation and ground_agrees:
                                # 外边界端头车位附近：交点 triangulate 易因单侧大广角偏移 0.3~0.5m 触及外缘线，
                                # 若车轮地面观测中位数严格落在端头合法车位内且无越界实测，则不因单侧交点外漂误报。
                                edge_margin = area.length / 2 - car.width_m / 2 - 0.35
                                if 4.0 < area.width < 9.0 and abs(along) >= edge_margin and track.ground_points:
                                    along_points = [(gx - area.pos_x) * math.cos(heading)
                                                    + (gy - area.pos_y) * math.sin(heading)
                                                    for gx, gy in track.ground_points]
                                    outside = sum(abs(value) > area.length / 2 + 0.15 for value in along_points)
                                    if outside == 0 and len(along_points) >= 2:
                                        med_along = float(np.median(along_points))
                                        if abs(med_along) < area.length / 2 - (car.width_m / 2 - 0.22):
                                            med_car = ObservedParkedVehicle(
                                                tag,
                                                area.pos_x + med_along * math.cos(heading),
                                                area.pos_y + med_along * math.sin(heading),
                                                car.yaw_rad, car.length_m, car.width_m,
                                                sticker_color=color, vehicle_category=category,
                                            )
                                            if not evaluate_parking_zone_violation(med_car, slots, restricted, shrink_margin_m=0.22).is_violation:
                                                continue
                                    if track.locate() is None:
                                        aligned = sum(abs(value - along) < 0.55 for value in along_points)
                                        if len(ray_sides) < 2 and aligned < 2 and outside < 2:
                                            continue
                                parked.append(tag)
            for key in violations:
                rule=self.rules[key]
                if point_in_convex_polygon(*point,self.polygons[self.rule_regions[key]]) and is_vehicle_violating_zone_rule(car,rule):
                    violations[key].append(tag)
        return sorted(parked),violations

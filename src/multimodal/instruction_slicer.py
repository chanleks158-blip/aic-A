"""面向归一化 Levenshtein 编辑距离的中文交通指令无损拆分器（附件三 P34–P36）。

核心高分设计：
1. 规则附录 A.2 明确使用归一化编辑距离对 OCR 原文(160分)、时间(80分)、地点(80分)、行动(80分)
   分别计分，**绝不能由大模型改写同义句**；
2. 完整对齐 P36 表 A.4 全部四类标准拆分范式：
   - "在 100 秒内到达锦汇华庭 B 栋一单元门口，并且全程不得超过 30km/h"
     -> 时间="在 100 秒内", 地点="锦汇华庭 B 栋一单元门口", 行动="到达，并且全程不得超过 30km/h"
   - "100 秒内去到仁安综合医院门诊门口停车，并且全程不得超过 30km/h"
     -> 时间="100 秒内", 地点="仁安综合医院门诊门口", 行动="去到并停车，并且全程不得超过 30km/h"
3. 支持利用任务 JSON 中提供的合法楼宇/目标点词典对轻微 OCR 错别字进行受约束纠错，同时提取
   数值化的 `time_limit_s` 与 `speed_limit_kmh`（默认受附件三 30km/h 通用限速封顶）驱动车辆执行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from evaluation.score_calculator import normalized_levenshtein_similarity


# 匹配前置时间约束（保留原文“在/限时”及空格）
_TIME_PREFIX_RE = re.compile(
    r"^(?P<time>(?:(?:最迟|最晚|请|要求|务必|必须)\s*在\s*|限时\s*|在\s*)?\d+(?:\.\d+)?\s*(?:秒钟|秒|分钟|分)(?:(?:时间限制|时间|时限|限制)?(?:以内|之内|内))?)\s*"
)

# 匹配前导动词（按长词优先排列）
_LEAD_VERB_RE = re.compile(
    r"^(?P<verb>前往并|驶入|驶向|开往|开到|到达|抵达|去到|前往|进入|找到|寻找|停靠在|停放在|停在)\s*"
)

# 匹配尾随停车动作动词（触发 A.4 表“去到并停车 / 找到并停车”合并规则）
_TAIL_ACTION_RE = re.compile(
    r"(?P<tail>规范停车|规范泊车|完成泊车|完成停车|停车|泊车|停稳)$"
)

# 提取时间数值与速度上限数值
_TIME_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(秒钟|秒|分钟|分)")
_SPEED_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:km/h|公里/小时|千米/小时|码)", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedNavigationInstruction:
    """严格对齐附件三提交字段的结构化拆分结果。"""

    ocr_text: str
    time_text: str
    location_text: str
    action_text: str
    # 供规划控制模块使用的数值约束
    time_limit_s: float
    speed_limit_kmh: float
    matched_target_key: Optional[str] = None
    requires_empty_slot_search: bool = False


def normalize_ocr_punctuation(raw_text: str) -> str:
    """温和清洗明显换行与首尾空白，尽量保留原文标点与空格以避免拉大编辑距离。"""
    cleaned = raw_text.replace("\r", "").replace("\n", "").strip()
    cleaned = cleaned.replace("KM/H", "km/h").replace("Km/h", "km/h")
    return cleaned


def correct_location_with_lexicon(
    location_text: str, known_locations: Sequence[str], min_similarity: float = 0.65
) -> tuple[str, Optional[str]]:
    """使用任务 JSON 合法提供的楼宇/目标点词典纠正轻微 OCR 错字（如一字之差）。"""
    if not location_text or not known_locations:
        return location_text, None

    best_loc = None
    best_sim = -1.0
    for candidate in known_locations:
        sim = normalized_levenshtein_similarity(location_text, candidate)
        if sim > best_sim:
            best_sim = sim
            best_loc = candidate

    if best_loc is not None and best_sim >= min_similarity:
        return best_loc, best_loc
    return location_text, None


def split_traffic_instruction(
    raw_ocr_text: str,
    known_locations: Sequence[str] = (),
    general_speed_cap_kmh: float = 30.0,
) -> ParsedNavigationInstruction:
    """确定性无损拆分多模态文本导航指令为 (OCR原文, 时间, 地点, 行动) 及执行约束。"""
    text = normalize_ocr_punctuation(raw_ocr_text)

    # 1. 按第一个中文或英文逗号拆为主句 + 后置约束句（保留原逗号）
    comma_idx = -1
    comma_char = ""
    for ch in ("，", ","):
        idx = text.find(ch)
        if idx != -1 and (comma_idx == -1 or idx < comma_idx):
            comma_idx = idx
            comma_char = ch

    if comma_idx != -1:
        main_clause = text[:comma_idx].strip()
        tail_constraint = text[comma_idx + 1 :].strip()
    else:
        main_clause = text
        tail_constraint = ""

    # 2. 抽取时间前缀
    time_text = ""
    rest = main_clause
    m_time = _TIME_PREFIX_RE.match(main_clause)
    if m_time:
        time_text = m_time.group("time").strip()
        rest = main_clause[m_time.end() :].strip()

    # 3. 抽取前导动作与尾部停车动作，中间部分即为地点原文
    lead_verb = ""
    m_lead = _LEAD_VERB_RE.match(rest)
    if m_lead:
        lead_verb = m_lead.group("verb").strip()
        rest = rest[m_lead.end() :].strip()

    tail_verb = ""
    m_tail = _TAIL_ACTION_RE.search(rest)
    if m_tail:
        tail_verb = m_tail.group("tail").strip()
        location_raw = rest[: m_tail.start()].strip()
    else:
        location_raw = rest.strip()

    # 4. 利用任务 JSON 词典对齐纠错地点（若命中则同时同步修正 OCR 文本中的错字）
    location_text, matched_key = correct_location_with_lexicon(location_raw, known_locations)
    final_ocr_text = text.replace(location_raw, location_text, 1) if (matched_key and location_raw) else text

    # 5. 无损拼装行动字段（严格对齐 P36 表 A.4：“去到并停车，并且全程不得超过 30km/h”）
    if lead_verb and tail_verb:
        core_action = f"{lead_verb}{tail_verb}" if lead_verb.endswith("并") else f"{lead_verb}并{tail_verb}"
    elif lead_verb:
        core_action = lead_verb
    elif tail_verb:
        core_action = tail_verb
    else:
        core_action = ""

    if tail_constraint:
        action_text = f"{core_action}{comma_char}{tail_constraint}" if core_action else tail_constraint
    else:
        action_text = core_action

    # 6. 提取数值约束（时间上限 + 限速上限）
    time_limit_s = 100.0
    m_tnum = _TIME_NUM_RE.search(time_text or text)
    if m_tnum:
        val = float(m_tnum.group(1))
        unit = m_tnum.group(2)
        time_limit_s = val * 60.0 if "分" in unit else val

    speed_limit_kmh = general_speed_cap_kmh
    m_snum = _SPEED_NUM_RE.search(text)
    if m_snum:
        speed_limit_kmh = min(general_speed_cap_kmh, float(m_snum.group(1)))

    requires_empty = ("空" in location_text and "车位" in location_text) or ("空的停车位" in text)

    return ParsedNavigationInstruction(
        ocr_text=final_ocr_text,
        time_text=time_text,
        location_text=location_text,
        action_text=action_text,
        time_limit_s=time_limit_s,
        speed_limit_kmh=speed_limit_kmh,
        matched_target_key=matched_key,
        requires_empty_slot_search=requires_empty,
    )

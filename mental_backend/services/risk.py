from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from ..schemas import MentalRiskDetail, RiskTone
from ..storage import decode_json_list
from .behavior import BehaviorRisk


# 通道权重：待校准初值。模型通道给出抑郁类别概率 p ∈ [0, 1]，
# 行为通道给出归一化行为风险 b ∈ [0, 1]，融合为凸组合 r = w·p + (1−w)·b。
# 在获得真实标注数据前，w 无法从数据证明，取 0.6 作为初值并做敏感性说明。
MODEL_CHANNEL_WEIGHT = 0.6
BEHAVIOR_CHANNEL_WEIGHT = 0.4

# 风险等级分档锚定 GDS-15 老年抑郁量表（Sheikh & Yesavage, 1986）四档分界
# 4/8/11（满分 15），按比例映射到百分制：27/53/73。
LEVEL_LOW_MAX = 27
LEVEL_MEDIUM_MAX = 53
LEVEL_HIGH_MAX = 73


def _level(score: int) -> tuple[str, RiskTone]:
    if score >= LEVEL_HIGH_MAX:
        return "高", "red"
    if score >= LEVEL_MEDIUM_MAX:
        return "偏高", "orange"
    if score >= LEVEL_LOW_MAX:
        return "中等", "amber"
    return "较低", "green"


def _stage(score: int) -> str:
    if score >= LEVEL_HIGH_MAX:
        return "重点干预"
    if score >= LEVEL_MEDIUM_MAX:
        return "连续关注"
    if score >= LEVEL_LOW_MAX:
        return "趋势观察"
    return "日常观察"


def _actions(score: int, behavior: BehaviorRisk) -> list[str]:
    actions = ["持续观察 7 天心理状态趋势"]
    if score >= LEVEL_LOW_MAX:
        actions.insert(0, "建议家属主动电话问候，确认睡眠、食欲和情绪变化")
    if score >= LEVEL_MEDIUM_MAX:
        actions.append("建议社区人员或家属安排一次面对面探访")
        actions.append("如老人近期持续少言、回避互动或生活节律紊乱，建议联系专业心理服务")
    if score >= LEVEL_HIGH_MAX:
        actions.append("若出现自伤表述、明显绝望言语或异常行为，应立即联系急救或专业危机干预资源")
    if behavior.confidence == "insufficient_history":
        actions.append("继续采集至少 7 天行为数据，建立老人个人基线")
    return actions


@dataclass
class BuiltRisk:
    score: int
    level: str
    tone: RiskTone
    stage: str
    brief: str
    reason: str
    features: list[str]
    actions: list[str]
    behavior_score: float | None


class MentalRiskBuilder:
    def build(
        self,
        model_probability: float | None,
        model_label: bool | None,
        behavior: BehaviorRisk,
        video_warnings: list[str],
    ) -> BuiltRisk:
        # 凸组合融合：仅对可用通道加权，权重在可用通道上重新归一化。
        # 某通道缺失时不再按 0 分计入（旧实现会把无模型结果的分数静默压在行为通道上限以下）。
        channels: list[tuple[float, float]] = []
        if model_probability is not None:
            channels.append((MODEL_CHANNEL_WEIGHT, model_probability))
        if behavior.score is not None:
            channels.append((BEHAVIOR_CHANNEL_WEIGHT, behavior.score))
        weight_sum = sum(weight for weight, _ in channels)
        fused = sum(weight * value for weight, value in channels) / weight_sum if weight_sum else 0.0
        score = min(100, int(round(fused * 100)))
        level, tone = _level(score)
        stage = _stage(score)

        features: list[str] = []
        if model_probability is not None:
            features.append(f"视频多模态模型抑郁类别概率为 {model_probability:.1%}")
            if model_label:
                features.append("视频非语言线索提示抑郁风险升高")
        else:
            features.append("当前无可用视频模型结果")

        features.extend(signal.description for signal in behavior.signals if signal.description)
        features.extend(f"视频质量提示：{warning}" for warning in video_warnings)

        if score >= LEVEL_MEDIUM_MAX:
            brief = "近期视频非语言特征或长期行为变化提示心理健康风险升高。"
        elif score >= LEVEL_LOW_MAX:
            brief = "心理状态处于中等关注水平，建议结合近期交流和活动变化继续观察。"
        else:
            brief = "当前未发现明显心理健康风险升高信号。"

        reason = (
            "系统综合视频非语言线索、活动范围、通话/互动频次、睡眠节律和响应延迟等指标，"
            "与老人个人历史基线进行比较后生成心理健康风险筛查结果。"
        )

        return BuiltRisk(
            score=score,
            level=level,
            tone=tone,
            stage=stage,
            brief=brief,
            reason=reason,
            features=features[:8],
            actions=_actions(score, behavior),
            behavior_score=behavior.score,
        )

    def trend(self, previous_score: int | None, current_score: int) -> str:
        if previous_score is None:
            return "首次评估"
        delta = current_score - previous_score
        sign = "+" if delta >= 0 else ""
        return f"{sign}{delta}%"


def row_to_detail(row: sqlite3.Row, trend: str | None = None) -> MentalRiskDetail:
    return MentalRiskDetail(
        score=int(row["score"]),
        level=row["level"],
        trend=trend or row["trend"],
        tone=row["tone"],
        stage=row["stage"],
        brief=row["brief"],
        reason=row["reason"],
        features=decode_json_list(row, "features_json"),
        actions=decode_json_list(row, "actions_json"),
        updatedAt=row["event_time"],
    )

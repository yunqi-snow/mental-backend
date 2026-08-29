from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from statistics import mean, median


@dataclass
class BehaviorSignal:
    name: str
    description: str
    score: float
    z: float


@dataclass
class BehaviorRisk:
    # 行为通道归一化输出 b ∈ [0, 1]；历史样本不足时为 None，表示该通道缺失，
    # 由融合层做权重归一化，而不是把缺失当作 0 分压低总分。
    score: float | None
    confidence: str
    signals: list[BehaviorSignal] = field(default_factory=list)


# 指标定义：(列名, 信号名, 展示名, 权重, 风险方向)
# 风险方向 -1 表示"指标下降为风险"（活动、社交等保护性指标），+1 表示"指标上升为风险"。
# 权重为待校准初值，排序参考被动感知抑郁研究（Saeb et al., JMIR 2015, DOI:10.2196/jmir.4273），
# 权重和归一化为 1，后续应按真实标注数据重新标定。
INDICATORS = [
    ("activity_minutes", "activity_drop", "日活动时长", 0.18, -1.0),
    ("room_transition_count", "mobility_drop", "房间转换频次", 0.14, -1.0),
    ("contact_count", "contact_drop", "主动/被动联系频次", 0.16, -1.0),
    ("call_duration_minutes", "call_duration_drop", "通话总时长", 0.14, -1.0),
    ("outside_room_minutes", "outside_activity_drop", "户外或离家活动时长", 0.12, -1.0),
    ("sleep_fragmentation", "sleep_fragmentation_increase", "夜间睡眠碎片化", 0.14, 1.0),
    ("response_latency_seconds", "response_latency_increase", "消息/呼叫响应延迟", 0.12, 1.0),
]

# logistic 压缩参数：稳健偏离 z = LOGISTIC_CENTER（约 2 个稳健标准差）时单项风险值为 0.5。
LOGISTIC_CENTER = 2.0
LOGISTIC_SCALE = 0.5


def _values(rows: list[sqlite3.Row], column: str) -> list[float]:
    out = []
    for row in rows:
        value = row[column]
        if value is not None and not math.isnan(float(value)):
            out.append(float(value))
    return out


def _robust_z(recent: list[float], baseline: list[float], direction: float) -> float | None:
    """MAD 稳健 z 分数：0.6745 × (近期均值 − 基线中位数) / MAD，再按指标极性换算到风险方向。

    相比固定比例阈值（如下降 15%），稳健 z 分数以"偏离个人基线几个稳健标准差"度量异常，
    对离群值不敏感，且在统计上可解释。MAD 为 0 时说明基线几乎无波动，无法可靠度量偏离。
    """
    if len(recent) < 2 or len(baseline) < 5:
        return None
    base_median = median(baseline)
    mad = median([abs(value - base_median) for value in baseline])
    if mad <= 0:
        return None
    return direction * 0.6745 * (mean(recent) - base_median) / mad


def _squash(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-(z - LOGISTIC_CENTER) / LOGISTIC_SCALE))


class BehaviorRiskAnalyzer:
    """Compare recent living-behavior observations with each elder's own baseline.

    数学模型：对每项指标计算 MAD 稳健 z 分数（近 3 日均值 vs 至多 21 日基线中位数），
    按指标极性统一到风险方向后经 logistic 压缩到 [0, 1]，再按归一化权重加权合成
    行为通道输出 b ∈ [0, 1]。只对有足够基线数据的指标加权，权重在可用指标上重新归一化。
    """

    def analyze(self, rows: list[sqlite3.Row]) -> BehaviorRisk:
        ordered = list(reversed(rows))
        if len(ordered) < 8:
            return BehaviorRisk(
                score=None,
                confidence="insufficient_history",
                signals=[
                    BehaviorSignal(
                        name="history",
                        description="历史行为样本不足，当前以视频模型结果为主",
                        score=0.0,
                        z=0.0,
                    )
                ],
            )

        recent = ordered[-3:]
        baseline = ordered[:-3][-21:]
        signals: list[BehaviorSignal] = []
        weighted: list[tuple[float, float]] = []

        for column, name, label, weight, direction in INDICATORS:
            z = _robust_z(_values(recent, column), _values(baseline, column), direction)
            if z is None:
                continue
            value = _squash(z)
            weighted.append((weight, value))
            if z > 1.0:
                trend_text = "低于" if direction < 0 else "高于"
                signals.append(
                    BehaviorSignal(
                        name=name,
                        description=f"{label}明显{trend_text}个人基线（稳健偏离 {abs(z):.1f} 个标准差）",
                        score=value,
                        z=z,
                    )
                )

        weight_sum = sum(weight for weight, _ in weighted)
        total = sum(weight * value for weight, value in weighted) / weight_sum if weight_sum else 0.0
        confidence = "high" if len(ordered) >= 21 else "medium"
        if not signals:
            signals.append(BehaviorSignal(name="stable", description="近期行为指标未明显偏离个人基线", score=0.0, z=0.0))
        return BehaviorRisk(score=total, confidence=confidence, signals=signals)

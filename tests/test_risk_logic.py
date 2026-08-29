import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mental_backend.services.behavior import BehaviorRiskAnalyzer
from mental_backend.services.risk import MentalRiskBuilder


class Row(dict):
    def __getitem__(self, key):
        return self.get(key)


def _varying_baseline(days: int) -> list[Row]:
    # 带自然波动的基线：MAD 稳健 z 需要基线存在波动才能度量偏离。
    return [
        Row(
            activity_minutes=200 + i * 5,
            room_transition_count=26 + i,
            contact_count=3 + (i % 3),
            call_duration_minutes=15 + i,
            sleep_fragmentation=2 + (i % 2),
            response_latency_seconds=42 + i * 2,
            outside_room_minutes=40 + i,
        )
        for i in range(days)
    ]


def _risky_recent(days: int = 3) -> list[Row]:
    return [
        Row(
            activity_minutes=60,
            room_transition_count=8,
            contact_count=1,
            call_duration_minutes=2,
            sleep_fragmentation=6,
            response_latency_seconds=150,
            outside_room_minutes=5,
        )
        for _ in range(days)
    ]


def test_behavior_drop_raises_score():
    result = BehaviorRiskAnalyzer().analyze(list(reversed(_varying_baseline(12) + _risky_recent())))
    assert result.score is not None
    assert result.score > 0.6
    assert any(signal.name == "activity_drop" for signal in result.signals)


def test_behavior_stable_baseline_stays_low():
    typical = [
        Row(
            activity_minutes=225 + i * 3,
            room_transition_count=30 + i,
            contact_count=3,
            call_duration_minutes=19 + i,
            sleep_fragmentation=2,
            response_latency_seconds=48 + i * 2,
            outside_room_minutes=45 + i,
        )
        for i in range(3)
    ]
    rows = _varying_baseline(12) + typical
    result = BehaviorRiskAnalyzer().analyze(list(reversed(rows)))
    assert result.score is not None
    assert result.score < 0.3
    assert result.signals[0].name == "stable"


def test_fusion_renormalizes_missing_behavior_channel():
    empty_behavior = BehaviorRiskAnalyzer().analyze([])
    assert empty_behavior.score is None
    built = MentalRiskBuilder().build(0.81, True, empty_behavior, [])
    assert built.score == 81
    assert built.level == "高"


def test_risk_builder_uses_model_and_behavior():
    behavior = BehaviorRiskAnalyzer().analyze(list(reversed(_varying_baseline(10) + _risky_recent())))
    built = MentalRiskBuilder().build(0.74, True, behavior, [])
    assert built.score >= 60
    assert built.level in {"偏高", "高"}
    assert built.features
    assert built.actions


if __name__ == "__main__":
    test_behavior_drop_raises_score()
    test_behavior_stable_baseline_stays_low()
    test_fusion_renormalizes_missing_behavior_channel()
    test_risk_builder_uses_model_and_behavior()
    print("risk logic tests passed")

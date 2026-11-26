"""按辖区判定超期概率能否采信。

本区校准样本不足时允许借用全市校准，但必须在本区留出结案上验证：
借来的概率若比校准前的原始分数误差更大，或根本没有本区留出结案，
则该辖区工单一律标记为待核。留出结案不参加任何训练或校准，避免标签泄漏。
"""

from dataclasses import dataclass, replace

from .classifier import assess, calibrate_buckets, fit, logit, sigmoid
from .contracts import RiskNote

TRUSTED = "采信"
PENDING = "待核"

LOCAL = "本区"
BORROWED = "全市借用"

REASON_LOCAL = "本区校准采信"
REASON_BORROWED = "全市校准在本区留出上误差不劣于校准前"
REASON_NO_HOLDOUT = "本区校准不足且无本区留出结案，借用概率无法核验"
REASON_BORROWED_WORSE = "全市校准在本区留出结案上的平均平方误差高于校准前"
REASON_OUT_OF_DOMAIN = "工单超出训练范围"


@dataclass(frozen=True, slots=True)
class DistrictTrust:
    district: str
    source: str
    trusted: bool
    reason: str
    calibration_count: int
    holdout_count: int
    holdout_brier: float | None
    raw_brier: float | None
    local_brier: float | None


def _brier(rows, score_of):
    if not rows:
        return None
    return sum((score_of(row) - row.outcome) ** 2 for row in rows) / len(rows)


def district_partition(samples):
    """把每个辖区的校准样本按结案时点切成校准段与留出段。

    留出规则：校准样本充足（不少于 low_count）时保留最后一单作为留出；
    不足时保留至多一半作为留出，其余仍用于本区校准尝试。
    训练历史 samples.history 不参与切分，始终只用于拟合。
    """
    grouped = {}
    for row in samples.calibration:
        grouped.setdefault(row.zone, []).append(row)
    partition = {}
    for district, rows in grouped.items():
        ordered = tuple(sorted(rows, key=lambda row: (row.settled, row.key)))
        if len(ordered) >= 2:
            partition[district] = (ordered[:-1], (ordered[-1],))
        else:
            partition[district] = (ordered, ())
    return partition


def _recalibrate(model, rows):
    """在不重训模型的前提下替换校准桶，返回新模型。"""
    return replace(model, buckets=calibrate_buckets(model, rows))


def build_district_trust(samples, policy):
    """逐辖区决定校准来源与采信状态，返回辖区证据与可复用的评分模型。"""
    base = fit(samples, policy, uncalibrated=True)
    raw_of = lambda row: sigmoid(logit(base, row.values))
    calibrated_of = lambda model: (lambda row: assess(model, row).probability)
    partition = district_partition(samples)
    city_model = _recalibrate(base, samples.calibration)
    trust = {}
    models = {}
    for district, (local_rows, holdout) in sorted(partition.items()):
        raw_brier = _brier(holdout, raw_of)
        if len(local_rows) >= policy.low_count:
            local_model = _recalibrate(base, local_rows)
            local_brier = _brier(holdout, calibrated_of(local_model))
            models[district] = local_model
            trust[district] = DistrictTrust(
                district, LOCAL, True, REASON_LOCAL,
                len(local_rows), len(holdout), local_brier, raw_brier, local_brier,
            )
            continue
        holdout_brier = _brier(holdout, calibrated_of(city_model))
        if not holdout:
            models[district] = city_model
            trust[district] = DistrictTrust(
                district, BORROWED, False, REASON_NO_HOLDOUT,
                len(local_rows), 0, None, None, None,
            )
        elif holdout_brier > raw_brier:
            models[district] = city_model
            trust[district] = DistrictTrust(
                district, BORROWED, False, REASON_BORROWED_WORSE,
                len(local_rows), len(holdout), holdout_brier, raw_brier, None,
            )
        else:
            models[district] = city_model
            trust[district] = DistrictTrust(
                district, BORROWED, True, REASON_BORROWED,
                len(local_rows), len(holdout), holdout_brier, raw_brier, None,
            )
    return base, trust, models


def trusted_assess(trust, model, record):
    """按辖区采信门裁定单个工单的 RiskNote。"""
    note = assess(model, record)
    rule = trust.get(record.zone)
    if note.label == "超出已知工单范围":
        return replace(note, trusted=False, reliability=PENDING,
                       trust_reason=REASON_OUT_OF_DOMAIN,
                       calibration_source=rule.source if rule else BORROWED)
    if rule is None:
        return replace(note, trusted=False, reliability=PENDING,
                       trust_reason=REASON_NO_HOLDOUT, calibration_source=BORROWED)
    return replace(note, trusted=rule.trusted,
                   reliability=TRUSTED if rule.trusted else PENDING,
                   trust_reason=rule.reason, calibration_source=rule.source)

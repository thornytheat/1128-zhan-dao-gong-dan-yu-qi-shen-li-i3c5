import pytest

from permitdesk.deadline_classifier.contracts import ModelPolicy
from permitdesk.deadline_classifier.trust_gate import (
    BORROWED,
    LOCAL,
    PENDING,
    TRUSTED,
    REASON_BORROWED_WORSE,
    REASON_LOCAL,
    REASON_NO_HOLDOUT,
    REASON_OUT_OF_DOMAIN,
    build_district_trust,
    district_partition,
    trusted_assess,
)
from permitdesk.review_features.contracts import EncodedSamples, ReviewVector

POLICY = ModelPolicy('trust-1', .04, 80, .2, .35, .65, 5., 3)


def vector_row(index, zone, truth, settled=None, far=False):
    value = 9. if far else index % 9 / 9
    return ReviewVector(f'{zone}-{index:02}', zone,
                        (value, .5, .4, .1, .3, .3, float(truth)),
                        truth, index * 10, settled if settled is not None else index * 10 + 8)


def history(rows=80):
    # 训练历史覆盖两个辖区并同时含正负例。
    data = [vector_row(i, '西区' if i % 2 else '东区', i % 9 >= 4) for i in range(rows)]
    return tuple(data)


def test_partition_keeps_latest_closed_case_as_holdout():
    samples = EncodedSamples(
        history(),
        (
            vector_row(1, '东区', True, settled=100),
            vector_row(2, '东区', False, settled=200),
            vector_row(3, '东区', True, settled=300),
            vector_row(4, '西区', False, settled=150),
        ),
        (),
    )
    partition = district_partition(samples)
    local, holdout = partition['东区']
    assert [row.key for row in local] == ['东区-01', '东区-02']
    assert [row.key for row in holdout] == ['东区-03']
    local_west, holdout_west = partition['西区']
    assert len(local_west) == 1 and holdout_west == ()


def test_sufficient_local_calibration_is_trusted_without_borrowing():
    calibration = tuple(vector_row(i, '东区', i % 2 == 0, settled=900 + i) for i in range(4))
    samples = EncodedSamples(history(), calibration, ())
    _, trust, models = build_district_trust(samples, POLICY)
    ruling = trust['东区']
    assert ruling.trusted and ruling.source == LOCAL and ruling.reason == REASON_LOCAL
    assert ruling.calibration_count == 3 and ruling.holdout_count == 1
    assert ruling.holdout_brier is not None and ruling.raw_brier is not None
    note = trusted_assess(trust, models['东区'], vector_row(5, '东区', True))
    assert note.trusted and note.reliability == TRUSTED and note.calibration_source == LOCAL


def test_sparse_district_borrows_citywide_when_holdout_validates_it():
    # 东区只有 1 条校准（低于 low_count=3），且无留出 → 直接待核。
    east_only = (vector_row(0, '东区', True, settled=900),)
    west = tuple(vector_row(i, '西区', i % 2 == 0, settled=900 + i) for i in range(6))
    samples = EncodedSamples(history(), (*east_only, *west), ())
    _, trust, models = build_district_trust(samples, POLICY)
    ruling = trust['东区']
    assert not ruling.trusted and ruling.source == BORROWED
    assert ruling.reason == REASON_NO_HOLDOUT and ruling.holdout_count == 0
    note = trusted_assess(trust, models['东区'], vector_row(2, '东区', False))
    assert not note.trusted and note.reliability == PENDING


def _imbalanced_history():
    # 正例稀少的历史：模型对中等 x 的正例信心不足，raw 概率偏低。
    rows = []
    for i in range(40):
        x = (i * 7) % 40 / 40
        rows.append(ReviewVector(f'H{i:02}', '西区' if i % 2 else '东区',
                                 (x, .5, .4, .2, .3, .3, 0.), x > 0.85, i, 20 + i))
    return tuple(rows)


def _mid_positive_holdout():
    # 中等特征值的正例留出：raw 偏低，校准方向决定 MSE 升降。
    return ReviewVector('东区-H', '东区', (0.55, .5, .4, .2, .3, .3, 0.), True, 32, 42)


def test_borrowed_probability_worse_than_raw_on_holdout_is_pending():
    east_cal = (
        ReviewVector('东区-0', '东区', (0.2, .5, .4, .2, .3, .3, 0.), False, 30, 40),
        ReviewVector('东区-1', '东区', (0.25, .5, .4, .2, .3, .3, 0.), False, 31, 41),
    )
    # 全市校准池在留出工单所在桶以负例为主，把借用概率压得比 raw 还低。
    city_neg = tuple(
        ReviewVector(f'南区-N{k}', '南区', (0.5 + 0.01 * k, .5, .4, .2, .3, .3, 0.),
                     False, 50 + k, 60 + k)
        for k in range(8)
    )
    samples = EncodedSamples(_imbalanced_history(), (*east_cal, _mid_positive_holdout(), *city_neg), ())
    _, trust, models = build_district_trust(samples, POLICY)
    ruling = trust['东区']
    assert ruling.source == BORROWED and not ruling.trusted
    assert ruling.reason == REASON_BORROWED_WORSE
    assert ruling.holdout_brier > ruling.raw_brier
    note = trusted_assess(trust, models['东区'], vector_row(4, '东区', True))
    assert not note.trusted and note.reliability == PENDING


def test_borrowed_probability_accepted_when_not_worse_than_raw():
    east_cal = (
        ReviewVector('东区-0', '东区', (0.2, .5, .4, .2, .3, .3, 0.), False, 30, 40),
        ReviewVector('东区-1', '东区', (0.25, .5, .4, .2, .3, .3, 0.), False, 31, 41),
    )
    # 全市校准池以正例为主，把中等 x 的概率向上修正，对正例留出更准。
    city_pos = tuple(
        ReviewVector(f'西区-P{k}', '西区', (0.5 + 0.01 * k, .5, .4, .2, .3, .3, 0.),
                     True, 50 + k, 60 + k)
        for k in range(8)
    )
    samples = EncodedSamples(_imbalanced_history(), (*east_cal, _mid_positive_holdout(), *city_pos), ())
    _, trust, models = build_district_trust(samples, POLICY)
    ruling = trust['东区']
    assert ruling.source == BORROWED and ruling.trusted
    assert ruling.holdout_brier <= ruling.raw_brier
    note = trusted_assess(trust, models['东区'], vector_row(3, '东区', False))
    assert note.trusted and note.reliability == TRUSTED


def test_out_of_domain_case_is_pending_even_when_district_trusted():
    calibration = tuple(vector_row(i, '东区', i % 2 == 0, settled=900 + i) for i in range(4))
    samples = EncodedSamples(history(), calibration, ())
    _, trust, models = build_district_trust(samples, POLICY)
    assert trust['东区'].trusted
    note = trusted_assess(trust, models['东区'], vector_row(1, '东区', True, far=True))
    assert not note.trusted and note.reliability == PENDING
    assert note.trust_reason == REASON_OUT_OF_DOMAIN
    assert note.label == '超出已知工单范围'


def test_unknown_district_without_any_calibration_is_pending():
    from permitdesk.deadline_classifier.classifier import fit
    samples = EncodedSamples(history(), (vector_row(0, '东区', True, settled=900),), ())
    _, trust, _ = build_district_trust(samples, POLICY)
    note = trusted_assess(trust, fit(samples, POLICY, uncalibrated=True),
                          vector_row(1, '南区', False))
    assert not note.trusted and note.reliability == PENDING


def test_holdout_rows_never_enter_calibration_buckets():
    calibration = tuple(vector_row(i, '东区', i % 2 == 0, settled=900 + i) for i in range(4))
    samples = EncodedSamples(history(), calibration, ())
    base, trust, models = build_district_trust(samples, POLICY)
    local, holdout = district_partition(samples)['东区']
    support = sum(n for _, _, n in models['东区'].buckets)
    assert support == len(local)
    assert holdout[0].key not in {row.key for row in local}
    # 基础模型保持未校准，校准前基线不混入任何校准桶信息。
    assert base.buckets == ()


def test_service_marks_unknown_district_pending_and_exposes_ruling_records():
    from permitdesk.deadline_classifier.service import classify_cases, trust_records

    calibration = tuple(vector_row(i, '东区', i % 2 == 0, settled=900 + i) for i in range(4))
    observations = EncodedSamples(history(), calibration, ())
    current = {
        '已知': vector_row(1, '东区', True),
        '陌生': vector_row(2, '南区', False),
    }
    definition = dict(key='svc', ridge=.04, maximum_iterations=80, learning_rate=.2,
                      cut_low=.35, cut_high=.65, reject=5., low_count=3)
    _, trust, predictions = classify_cases(observations, current, definition)
    assert predictions['已知'].trusted
    assert not predictions['陌生'].trusted and predictions['陌生'].reliability == PENDING
    rulings = {row['district']: row for row in trust_records(trust)}
    assert rulings['东区']['trusted'] and '南区' not in rulings

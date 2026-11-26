from dataclasses import asdict
from .classifier import assess
from .contracts import ModelPolicy
from .forward_validation import walk_forward
from .trust_gate import build_district_trust, trusted_assess


def classify_cases(observations,current,definitions):
    policy=ModelPolicy.parse(definitions)
    base,trust,models=build_district_trust(observations,policy)
    predictions={key:trusted_assess(trust,models.get(row.zone,base),row)
                 for key,row in current.items()}
    return base,trust,predictions


def trust_records(trust):
    return [asdict(rule) for rule in trust.values()]


def explain(model,predictions,trust=()):
    shapes=[{"end":bound,"calibrated":round(p,4),"support":n} for bound,p,n in model.buckets]
    rulings=trust_records(trust)
    results=[dict(asdict(value),permit=key) for key,value in sorted(predictions.items())]
    return shapes+rulings+results

from collections import Counter

from .schemas import LabelRecord
from .storage import rows


def read_labels(path, decisions):
    wanted = {d.decision_id for d in decisions}
    labels = {}
    for row in rows(path):
        if row["decision_id"] not in wanted:
            continue
        label = LabelRecord.model_validate(row)
        if label.decision_id in labels:
            raise ValueError("duplicate_label")
        labels[label.decision_id] = label.selected_order_id
    if labels.keys() != wanted:
        raise ValueError("label_alignment")
    if any(labels[d.decision_id] not in d.candidate_ids for d in decisions):
        raise ValueError("label_outside_candidates")
    return labels


def evaluate(agent, decisions, bundles, labels):
    counts = Counter()
    top1 = top3 = changed = corrected = regressed = 0
    reciprocal = 0.0
    n = len(decisions)
    if not n:
        raise ValueError("empty_decisions")
    for d, bundle in zip(decisions, bundles, strict=True):
        if (
            bundle.decision_id != d.decision_id
            or bundle.candidate_ids != d.candidate_ids
        ):
            raise ValueError("alignment")
        result = agent.decide(d, bundle)
        target = labels[d.decision_id]
        rank = result.ranked_order_ids.index(target) + 1
        counts[result.termination] += 1
        top1 += rank == 1
        top3 += rank <= 3
        reciprocal += 1 / rank
        changed += result.selected_order_id != result.fusion_top
        corrected += rank == 1 and result.fusion_top != target
        regressed += rank > 1 and result.fusion_top == target
    return dict(
        source="agent_run",
        mode=agent.mode,
        n=n,
        acc1=top1 / n,
        acc3=top3 / n,
        mrr=reciprocal / n,
        terminations=dict(counts),
        changed=changed,
        corrected=corrected,
        regressed=regressed,
        delta_acc1=(corrected - regressed) / n,
    )

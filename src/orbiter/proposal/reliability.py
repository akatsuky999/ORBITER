from collections import defaultdict

from ..disagreement import stable_tie_key


def context(d):
    return (
        d.city,
        len(d.candidates) // 5,
        d.decision_time.hour // 6,
        any(c.deadline_remaining_s < 0 for c in d.candidates),
    )


class Reliability:
    def __init__(self):
        self.global_counts = defaultdict(lambda: [0, 0])
        self.local_counts = defaultdict(lambda: [0, 0])

    def update(self, decision, proposer, scores):
        best = min(
            zip(decision.candidate_ids, scores, strict=True),
            key=lambda pair: (
                -pair[1],
                stable_tie_key(decision.decision_id, proposer, pair[0]),
            ),
        )[0]
        for bins in (
            self.global_counts[proposer],
            self.local_counts[proposer, context(decision)],
        ):
            bins[0] += int(best == decision.selected_order_id)
            bins[1] += 1

    def estimate(self, name, decision):
        h, n = self.global_counts[name]
        if not n:
            return 0.5
        correct, total = self.local_counts[name, context(decision)]
        prior = (h - correct + 1) / (n - total + 2)
        return (correct + 10 * prior) / (total + 10)

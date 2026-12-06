"""Skip fragments already excluded by the formula mask in the original CPU runs."""
import numpy as np
import torch


def enable(model):
    add_logits = model.add_logits
    score_candidates = model.candidate_add.forward
    formulas = np.asarray(model.cat.formulas)
    remaining = None

    def logits(inputs, prefixes, context, *args, **kwargs):
        nonlocal remaining
        if not all(row.get("formula_counts") is not None for row in inputs):
            return add_logits(inputs, prefixes, context, *args, **kwargs)
        remaining = np.stack([
            np.asarray(row["formula_counts"]) - (formulas[list(prefix)].sum(axis=0) if prefix else 0)
            for row, prefix in zip(inputs, prefixes)
        ])
        try:
            return add_logits(inputs, prefixes, context, *args, **kwargs)
        finally:
            remaining = None

    def forward(bank, evidence, queries, selected, valid, global_condition):
        if remaining is None or len(queries) == 1:
            return score_candidates(bank, evidence, queries, selected, valid, global_condition)
        scores = queries.new_zeros((len(queries), len(bank)))
        groups = {}
        for i, counts in enumerate(remaining):
            legal = np.flatnonzero((formulas <= counts).all(axis=1))
            if len(legal):
                groups.setdefault(legal.tobytes(), []).append(i)
        for key, indices in groups.items():
            fragments = torch.from_numpy(np.frombuffer(key, dtype=np.intp).copy())
            rows = torch.tensor(indices)
            local_evidence = evidence[:, fragments] if len(evidence) == 1 else evidence[rows][:, fragments]
            values = score_candidates(bank[fragments], local_evidence, queries[rows],
                                      selected[rows], valid[rows], global_condition[rows])
            scores[rows[:, None], fragments[None, :]] = values
        return scores

    model.add_logits = logits
    model.candidate_add.forward = forward

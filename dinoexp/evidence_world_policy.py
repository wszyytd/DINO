"""Score public suffixes, absorbing each imagined branch at its first task terminal."""

import numpy as np
import torch

from .dispersed_evidence import frozen_decisions, shortlist
from .dispersed_policy import GOOD, BAD, SHRINK
from .evidence_world_model import pack, read
from .online_stopping_rules import ABSENT


def utility_accounts(
    scores, gaps, near, beliefs, gate, threshold, task, initial_live, initial_entropy
):
    """Return terminal mask and GOOD, BAD, PENDING, progress for each joint state."""
    n = scores.shape[1]
    cand, absent = beliefs[:, :n], beliefs[:, -1]
    live = shortlist(scores, gaps, threshold, near)
    pred = frozen_decisions(scores.astype(np.float32), gaps, gate)
    confirm, reject = pred >= 0, pred == ABSENT
    terminal = confirm | reject
    good, bad, pending = np.zeros((3, len(scores)))
    good[confirm] = cand[confirm, pred[confirm]]
    good[reject] = absent[reject]
    bad[terminal] = 1 - good[terminal]
    if task == "A":
        small = ~terminal & (live.sum(1) <= 2)
        mass = (cand * live).sum(1)
        good[small] = mass[small]
        bad[small] = (cand * ~live).sum(1)[small]
        pending[small] = absent[small]
        terminal |= small
        shrink = (live.sum(1) < initial_live.sum()) & (~live | initial_live).all(1)
        progress = shrink * mass
    elif task == "B":
        entropy = -(beliefs * np.log(beliefs.clip(1e-12))).sum(1)
        progress = (initial_entropy - entropy) / np.log(n + 1)
    else:
        raise ValueError(task)
    return terminal, good, bad, pending, np.where(terminal, 0.0, progress)


def branch_utility(packed, belief, gate, threshold, task, live, entropy):
    _, scores, gaps = read(packed)
    n = len(live)
    terminal, good, bad, _, progress = utility_accounts(
        scores[:, :n].numpy(),
        gaps[:, :n].numpy(),
        packed.near[:, :n].numpy(),
        belief(packed).numpy(),
        gate,
        threshold,
        task,
        live,
        entropy,
    )
    return terminal, good - 2 * bad + 0.25 * progress


@torch.inference_mode()
def suffix_values(model, belief, state, first, last, two, gate, threshold, task):
    # Roll out each distinct first action once, including its explicit no-write branch.
    initial = pack([state])
    _, scores, gaps = read(initial)
    n = len(state.cars)
    live = shortlist(
        scores[0, :n].numpy(), gaps[0, :n].numpy(), threshold, initial.near[0, :n].numpy()
    )
    prior = belief(initial)[0].numpy()
    entropy = -(prior * np.log(prior.clip(1e-12))).sum()
    actions, inv = np.unique(first, return_inverse=True)
    root = initial.take(torch.zeros(len(actions), dtype=torch.long))
    after, weights = model.step(root, torch.from_numpy(actions))
    stop, value = branch_utility(after, belief, gate, threshold, task, live, entropy)
    w = weights.numpy()
    m = w.shape[1]
    value, stop = value.reshape(w.shape), stop.reshape(w.shape)
    result = (w * value).sum(1)[inv]
    # For two-step routes preserve terminal first branches, expand every live parent.
    for start in range(0, len(two), 64):
        routes = start + np.flatnonzero(two[start : start + 64])
        if not len(routes):
            continue
        parents = inv[routes]
        ii, jj = np.nonzero(~stop[parents])
        if not len(ii):
            continue
        parent = parents[ii]
        nxt, child = model.step(after.take(parent * m + jj), torch.from_numpy(last[routes[ii]]))
        _, child_value = branch_utility(nxt, belief, gate, threshold, task, live, entropy)
        continuation = (child.numpy() * child_value.reshape(child.shape)).sum(1)
        # Replace the first-step utility only for the expanded parents.
        np.add.at(result, routes[ii], w[parent, jj] * (continuation - value[parent, jj]))
    return result


@torch.inference_mode()
def direct_values(head, state, first, last, two, *, reward_shrink=True):
    root = pack([state])
    values = []
    for start in range(0, len(two), 256):
        part = slice(start, start + 256)
        a, b, pair = (torch.as_tensor(z[part]) for z in (first, last, two))
        rows = root.take(torch.zeros(len(a), dtype=torch.long))
        p = head(rows, a, b, pair).softmax(-1).numpy()
        utility = p[:, GOOD] - 2 * p[:, BAD]
        if reward_shrink:
            utility += 0.25 * p[:, SHRINK]
        values.append(utility)
    return np.concatenate(values)

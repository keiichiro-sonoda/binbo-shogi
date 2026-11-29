"""Stateless per-update schedules: checkpoint's update cursor is the state.

Update numbers are 1..planned. Warmup ends at base LR. The last scheduled update reaches lr*min_frac;
a one-update run uses that final value.
"""
import math


def learning_rate(schedule, update, planned, base, warmup=0, decay_frac=0.1, min_frac=0.01):
    if planned == 1:
        return base * min_frac
    if warmup and update <= warmup:
        return base * update / warmup
    if schedule == 'wsd':
        decay = max(1, math.ceil(planned * decay_frac))
        start = max(warmup, planned-decay)
    elif schedule == 'cosine-updates':
        start = max(1, warmup)
    else:
        raise ValueError(schedule)
    progress = min(1.0, max(0.0, (update-start) / max(1, planned-start)))
    frac = (0.5 * (1 + math.cos(math.pi*progress)) if schedule == 'cosine-updates'
            else 1-progress)
    return base * (min_frac + (1-min_frac)*frac)

"""Per-pass token summaries for the two independently gated core updates."""
import torch
from torch.nn import functional as F


HIST_BINS = 100
METRICS = 8


def empty_gate_stats(device, sources):
    return torch.zeros(2, sources, METRICS + HIST_BINS, dtype=torch.float64, device=device)


def measure_gates(observations, candidates, domains, sources):
    stats = empty_gate_stats(domains.device, sources)
    for index, ((base, gate), candidate) in enumerate(zip(observations, candidates, strict=True)):
        delta = candidate - base
        result = torch.lerp(base, candidate, gate[:, None])
        denominator = base.norm(dim=-1).clamp_min(1e-8)
        columns = torch.stack((torch.ones_like(gate), gate, gate.square(),
                               delta.norm(dim=-1) / denominator,
                               (result - base).norm(dim=-1) / denominator,
                               F.cosine_similarity(base, result, dim=-1),
                               (gate < 0.05).float(), (gate > 0.95).float()), dim=1)
        stats[index, :, :METRICS].index_add_(0, domains, columns.to(stats.dtype))
        bins = (gate * HIST_BINS).long().clamp(0, HIST_BINS - 1)
        histogram = torch.zeros(sources * HIST_BINS, device=bins.device, dtype=stats.dtype)
        histogram.index_add_(0, domains * HIST_BINS + bins, torch.ones_like(gate, dtype=stats.dtype))
        stats[index, :, METRICS:] = histogram.view(sources, HIST_BINS)
    return stats


def summarize_gates(stats, sources):
    def summarize(row):
        count, total, squared, raw, written, cosine, low, high, *hist = row
        if not count:
            return None
        mean = total / count

        def percentile(p):
            seen = 0
            for i, value in enumerate(hist):
                seen += value
                if seen >= count * p:
                    return (i + 0.5) / HIST_BINS
            return 1.0

        return dict(sampled_positions=int(count), mean=mean,
                    std=max(0, squared / count - mean ** 2) ** 0.5,
                    p10=percentile(0.10), p50=percentile(0.50), p90=percentile(0.90),
                    saturation_below_005=low / count, saturation_above_095=high / count,
                    relative_core_delta=raw / count, relative_written_delta=written / count,
                    cosine_similarity=cosine / count, histogram=[int(x) for x in hist])

    totals = stats.sum(dim=1).tolist()
    groups = stats.tolist()
    return {
        f"pass_{i + 1}": {**summarize(total),
                          "by_source": dict(zip(sources, (summarize(x) for x in groups[i])))}
        for i, total in enumerate(totals) if total[0]
    }

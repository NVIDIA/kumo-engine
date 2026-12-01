# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analyze planned baseline/candidate receipts without dropping failed attempts."""

import argparse
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from receipts import digest, read, save

from io_utils import fsutil

# Two-sided 95% Student-t quantiles; use df30 conservatively beyond 31 pairs.
T95 = (12.706204736, 4.302652730, 3.182446305, 2.776445105,
       2.570581836, 2.446911851, 2.364624252, 2.306004135,
       2.262157163, 2.228138852, 2.200985160, 2.178812830,
       2.160368656, 2.144786688, 2.131449546, 2.119905299,
       2.109815578, 2.100922040, 2.093024054, 2.085963447,
       2.079613845, 2.073873068, 2.068657610, 2.063898562,
       2.059538553, 2.055529439, 2.051830516, 2.048407142,
       2.045229642, 2.042272456)


@dataclass(frozen=True)
class Pair:
    pair: int
    baseline_seconds: float
    candidate_seconds: float


def paired_interval(pairs: tuple[Pair, ...]) -> dict:
    """Return geometric paired duration ratios and a Student-t interval."""
    if len(pairs) < 2:
        raise ValueError('At least two complete pairs are required')
    if len({pair.pair for pair in pairs}) != len(pairs):
        raise ValueError('Duplicate pair identities')
    values = []
    for pair in pairs:
        for value in (pair.baseline_seconds, pair.candidate_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Elapsed times must be positive and finite')
        values.append(math.log(pair.candidate_seconds / pair.baseline_seconds))
    center = statistics.mean(values)
    half = T95[min(len(pairs) - 1, 30) - 1] * statistics.stdev(values) / math.sqrt(len(pairs))
    low, high = math.exp(center - half), math.exp(center + half)
    ratio = math.exp(center)
    return dict(pairs=[asdict(pair) for pair in pairs],
                baseline_mean_seconds=statistics.mean(pair.baseline_seconds for pair in pairs),
                candidate_mean_seconds=statistics.mean(pair.candidate_seconds for pair in pairs),
                geometric_candidate_baseline=ratio, ratio_95_ci=[low, high],
                geometric_duration_reduction_percent=100 * (1 - ratio),
                duration_reduction_95_ci_percent=[100 * (1 - high), 100 * (1 - low)],
                method='Two-sided 95% Student-t interval on paired log time ratios; '
                       'df=n-1; conservative df30 quantile for n>31; no outlier exclusion')


def validate_pair(baseline: dict, candidate: dict) -> None:
    """Require completed full work and matching explicitly recorded identities."""
    for receipt in (baseline, candidate):
        if receipt.get('status') != 'completed' or receipt.get('exact_checkpoint_reload') is not True:
            raise ValueError('Trial did not complete with exact checkpoint reload')
        if not receipt.get('identities') or not receipt.get('completed_work'):
            raise ValueError('Missing identity or completed-work evidence')
        if receipt.get('full_work') is not True:
            raise ValueError('Partial trial cannot enter full-work analysis')
        if not isinstance(receipt.get('quality'), dict) or not receipt['quality']:
            raise ValueError('Missing quality observations')
        elapsed = receipt.get('primary_seconds', 0)
        if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError('Invalid primary elapsed time')
    for field in ('identities', 'completed_work', 'timing_contract'):
        if not baseline.get(field) or baseline[field] != candidate.get(field):
            raise ValueError(f'Paired {field} differs or is missing')


def analyze(plan_path: Path) -> dict:
    """Read every planned slot; invalid pairs remain visible beside valid pairs."""
    plan = read(plan_path)
    attempts, pairs = [], []
    seen = set()
    for entry in plan['pairs']:
        identity = entry['pair']
        if not isinstance(identity, int) or identity <= 0 or identity in seen:
            raise ValueError('Plan requires unique positive integer pair IDs')
        seen.add(identity)
        attempt = dict(pair=identity, receipts={}, problems=[])
        records = {}
        for variant in ('baseline', 'candidate'):
            path = Path(entry[variant])
            if not path.is_absolute():
                path = plan_path.parent / path
            item = dict(path=str(path))
            attempt['receipts'][variant] = item
            if not fsutil.exists(str(path)):
                attempt['problems'].append(f'{variant}: missing receipt')
                continue
            item['sha256'] = digest(path)
            try:
                records[variant] = read(path)
                item['status'] = records[variant].get('status')
                item['quality'] = records[variant].get('quality')
                exit_path = path.parent / 'exit.json'
                if not fsutil.exists(str(exit_path)):
                    attempt['problems'].append(f'{variant}: missing process exit record')
                    continue
                process = read(exit_path)
                item['exit_sha256'] = digest(exit_path)
                if process.get('status') != 'completed' or process.get('returncode') != 0:
                    attempt['problems'].append(f'{variant}: unsuccessful process exit')
            except (ValueError, TypeError) as error:
                attempt['problems'].append(f'{variant}: {error}')
        if len(records) == 2 and not attempt['problems']:
            try:
                validate_pair(records['baseline'], records['candidate'])
                pairs.append(Pair(identity, records['baseline']['primary_seconds'],
                                  records['candidate']['primary_seconds']))
            except (ValueError, TypeError) as error:
                attempt['problems'].append(str(error))
        attempts.append(attempt)
    if not attempts:
        raise ValueError('Plan must contain at least one pair')
    return dict(plan_sha256=digest(plan_path), planned_pairs=len(attempts),
                complete_pairs=len(pairs), complete_cohort=len(pairs) == len(attempts),
                attempts=attempts,
                statistics=paired_interval(tuple(pairs)) if len(pairs) >= 2 else None,
                limitations='Intervals describe complete comparable pairs only. Missing or failed '
                            'pairs remain in attempts; an incomplete cohort is descriptive. '
                            'Serial same-host trials may not be independent. Timing does not '
                            'establish quality equivalence or generalize across workloads.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    save(args.output, analyze(args.plan))


if __name__ == '__main__':
    main()

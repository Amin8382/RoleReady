"""Paired structural outcomes on the frozen scenario/seed schedule."""
from collections import Counter, defaultdict
from statistics import mean, quantiles


def summarize(cases):
    arms = defaultdict(dict)
    errors = defaultdict(Counter)
    distributions = {}
    for item in cases:
        arm, case = item["arm"], item["case"]
        key = (case["scenario_id"], case["seed"])
        if key in arms[arm]:
            raise ValueError("Duplicate scenario/seed")
        arms[arm][key] = item["metrics"]
        if item.get("error"):
            errors[arm][item["error"].removeprefix("Question generation rejected after 2 attempts: ")] += 1
    for arm, values in arms.items():
        times = [m["pipeline_latency_ms"]/1000 for m in values.values()]
        cuts = quantiles(times, n=100, method="inclusive")
        distributions[arm] = dict(min_s=min(times), p25_s=cuts[24], p75_s=cuts[74],
                                  p95_s=cuts[94], max_s=max(times),
                                  total_retries=sum(m["retries"] for m in values.values()))
    pairs = {}
    for left,right in [("E03","E01"),("E04","E02"),("E02","E01"),("E04","E03")]:
        if arms[left].keys() != arms[right].keys():
            raise ValueError("Unpaired cells")
        shifts = defaultdict(list)
        for key,m in arms[left].items():
            shifts[key[0]].append(m["structural_pass"] - arms[right][key]["structural_pass"])
        deltas = {s:mean(v) for s,v in shifts.items()}
        pairs[left+"-"+right] = dict(scenarios=len(deltas),higher=sum(x>0 for x in deltas.values()),
                 equal=sum(x==0 for x in deltas.values()),lower=sum(x<0 for x in deltas.values()),
                 difference_pp=100*mean(deltas.values()),per_scenario=deltas)
    return dict(pairs=pairs, errors=errors, distributions=distributions)

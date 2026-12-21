"""rank@k, bootstrap CIs and MCES@1 from a result pickle (FLARE protocol).

python scripts/evaluate.py <result.pkl> --ci --mces
"""
import argparse
import inspect
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

_MCES = None


def _mces_fn():
    try:
        from myopic_mces import MCES
    except ImportError:
        from myopic_mces.myopic_mces import MCES
    import pulp

    solver = pulp.listSolvers(onlyAvailable=True)[0]
    kw = dict(threshold=15, always_stronger_bound=True, solver=solver,
              solver_options=dict(msg=0))
    needs_ind = "ind" in inspect.signature(MCES).parameters
    return lambda a, b: (MCES(0, a, b, **kw) if needs_ind else MCES(a, b, **kw))[1]


def _one(pair):
    global _MCES
    if _MCES is None:
        _MCES = _mces_fn()
    return pair, _MCES(*pair)


def mces_top1(result, n_proc):
    targets = [np.array(c)[np.array(l, dtype=bool)][0] for c, l in zip(result["candidates"], result["labels"])]
    tops = [c[int(np.argmax(s))] for c, s in zip(result["candidates"], result["scores"])]
    pairs = list(zip(targets, tops))
    uniq = list(dict.fromkeys(pairs))
    print(f"MCES for {len(uniq)} unique pairs ({n_proc} processes)")
    with Pool(n_proc) as pool:
        done = dict(tqdm(pool.imap(_one, uniq), total=len(uniq)))
    return np.array([done[p] for p in pairs], dtype=float)


def ci(values, level, n, seed):
    from scipy.stats import bootstrap

    r = bootstrap((np.asarray(values),), np.mean, confidence_level=level,
                  n_resamples=n, random_state=seed).confidence_interval
    return f"{r.low:.2f}-{r.high:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_file", type=Path)
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--ci", action="store_true")
    ap.add_argument("--mces", action="store_true")
    ap.add_argument("--confidence_level", type=float, default=0.999)
    ap.add_argument("--n_resamples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mces_processes", type=int, default=8)
    a = ap.parse_args()

    with open(a.result_file, "rb") as f:
        res = pickle.load(f)
    ranks = res["rank"]
    lines = [f"n={len(ranks)}"]
    for k in a.ks:
        lines.append(f"rank@{k}: {(ranks <= k).mean():.6f}")
    mces = None
    if a.mces:
        mces = mces_top1(res, a.mces_processes)
        lines.append(f"mces: {mces.mean():.6f}")
    if a.ci:
        tag = f"{a.confidence_level * 100:g}%_ci"
        for k in a.ks:
            v = (ranks <= k).to_numpy(dtype=float) * 100
            lines.append(f"rank@{k}_{tag}_percent: {ci(v, a.confidence_level, a.n_resamples, a.seed)}")
        if mces is not None:
            lines.append(f"mces_{tag}: {ci(mces, a.confidence_level, a.n_resamples, a.seed)}")
    out = a.result_file.with_name(a.result_file.stem + "_rank_at_k.txt")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

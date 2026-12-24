"""Classification experiment: aggregate the 120 run files in classification/results (h = 0.25, 1, 2) and classification/results_h05 (h = 0.5) into out/classification_agg.json
(cell means, seed standard deviations, negative-batch shares) and the seed-paired split-minus-EM differences with
t-intervals (4 degrees of freedom) into out/classification_paired.json."""
import glob, json, collections, statistics as st, numpy as np
rows = [json.load(open(f)) for f in sorted(glob.glob("classification/results/*.json")) + sorted(glob.glob("classification/results_h05/*.json"))]
g = collections.defaultdict(list)
for r in rows: g[(r["model"], r["solver"], r["h"])].append(r)
agg = {}
for k in sorted(g):
    R = g[k]; acc = [r["test_acc"] for r in R]
    neg = [r["train_batches_with_negative_state"]/r["train_batches"] for r in R]
    agg["|".join(map(str, k))] = dict(n=len(R), div=sum(r["diverged"] for r in R), acc=st.mean(acc), sd=st.pstdev(acc),
        ref=st.mean(r["reference_acc"] for r in R), loss=st.mean(r["log"][-1]["train_loss"] for r in R),
        neg=sum(r["train_batches_with_negative_state"] for r in R)/sum(r["train_batches"] for r in R), neg_seed=neg, neg_sd=float(np.std(neg)),
        sec=st.mean(r["seconds"] for r in R), min_acc=min(acc), torch=sorted({r["torch"] for r in R}))
    a = agg["|".join(map(str, k))]
    print(f"{k}: n={a['n']} div={a['div']} acc={a['acc']:.4f}±{a['sd']:.4f} loss={a['loss']:.3f} neg={a['neg']:.3f} seeds={[round(x,3) for x in neg]} min={a['min_acc']:.3f} {a['torch']}")
json.dump(agg, open("out/classification_agg.json", "w"), indent=1)
R = {(r["model"], r["solver"], r["h"], r["seed"]): r["test_acc"] for r in rows}
out = {}
for m in ("lnsde", "gsde", "lsde"):
    for h in (0.25, 0.5, 1.0, 2.0):
        diff = np.array([R[(m, "split", h, s)] - R[(m, "em", h, s)] for s in range(5)])
        mean = diff.mean(); se = diff.std(ddof=1)/np.sqrt(5); t = 2.776
        out[f"{m}|{h}"] = dict(mean=float(mean), sd=float(diff.std(ddof=1)), ci_lo=float(mean-t*se), ci_hi=float(mean+t*se), diffs=diff.tolist())
        print(f"paired {m} h={h}: {mean:+.4f} [{mean-t*se:+.4f}, {mean+t*se:+.4f}]")
out["max_abs_mean"] = max(abs(v["mean"]) for k, v in out.items() if "|" in k)
print("max |mean diff|", out["max_abs_mean"])
# LSDE-type control: with additive noise and the same explicit drift step, the split update equals the Euler-Maruyama update
byk = {(r["model"], r["solver"], r["h"], r["seed"]): r for r in rows}
pairs = [(byk[("lsde", "em", h, s)], byk[("lsde", "split", h, s)]) for h in (0.25, 0.5, 1.0, 2.0) for s in range(5)]
out["lsde_runs_identical"] = all(a["log"] == b["log"] and a["test_acc"] == b["test_acc"] and a["test_loss"] == b["test_loss"] for a, b in pairs)
out["lsde_pairs"] = len(pairs)
print("LSDE split runs identical to EM runs (every epoch log and test value):", out["lsde_runs_identical"], f"({len(pairs)} pairs)")
json.dump(out, open("out/classification_paired.json", "w"), indent=1)

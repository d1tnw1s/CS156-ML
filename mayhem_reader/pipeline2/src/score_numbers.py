"""Extra scores for the number reader: a label free format check and the reject option."""
from __future__ import annotations
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
import p2math as M

FORMAT = {"kda": re.compile(r"^\d{1,3}/\d{1,3}/\d{1,3}$"), "gold": re.compile(r"^\d{1,3}(,\d{3})?$")}

def main(res: Path):
    R = pd.read_csv(res / "number_predictions.csv", keep_default_na=False)
    R["exact"] = R.exact.astype(str) == "True"
    R["format_ok"] = [bool(FORMAT[f].match(p)) for f, p in zip(R.field, R.pred)]
    out = []
    for (m, s), d in R.groupby(["model", "split"]):
        wrong = ~d.exact
        out.append(dict(model=m, split=s, n=len(d), wrong=int(wrong.sum()),
                        wrong_caught_by_format=int((wrong & ~d.format_ok).sum()),
                        right_but_flagged=int((~wrong & ~d.format_ok).sum()),
                        exact_after_flagging=d[d.format_ok].exact.mean(), kept=d.format_ok.mean()))
    F = pd.DataFrame(out); F.to_csv(res / "number_format_check.csv", index=False)
    # exact match with 95% intervals from a bootstrap over whole photos
    ci = []
    for (m, s, f), d in R[R.split == "photo"].groupby(["model", "split", "field"]):
        bs = M.photo_bootstrap(d.exact.to_numpy(), d.photo.to_numpy(), B=2000, seed=3)
        ci.append(dict(model=m, field=f, n=len(d), exact=d.exact.mean(), lo=np.percentile(bs, 2.5),
                       hi=np.percentile(bs, 97.5), cer=d.cer.mean()))
    CI = pd.DataFrame(ci); CI.to_csv(res / "number_metrics_ci.csv", index=False)
    print(CI.round(4).to_string(index=False))
    print(F.round(4).to_string())
    p = R[(R.split == "photo") & (R.model == "crnn photo")]
    print("\nper photo exact match, crnn photo:", p.groupby("photo").exact.mean().describe().round(3).to_dict())
    print("\nall crnn photo mistakes:\n", p[~p.exact][["crop_file", "truth", "pred", "format_ok"]].to_string())
    c = R[(R.split == "photo") & (R.model == "crnn clean")]
    print("\ncrnn clean, worst photos:", c.groupby("photo").exact.mean().sort_values().head(5).round(2).to_dict())

if __name__ == "__main__":
    main(Path(sys.argv[1]))

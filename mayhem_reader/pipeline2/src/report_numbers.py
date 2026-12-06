"""Write report/numbers.tex and the table bodies, straight from results/.

Every number in the report comes from here, so rerunning the pipeline updates the report.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

def p(x, d=1):
    return f"{100 * x:.{d}f}\\%"

def main(root: Path):
    R = root / "results"; out = root / "report"; out.mkdir(exist_ok=True)
    m = {}
    def put(k, v): m[k] = v

    # data
    al = pd.read_csv(root / "data/aligned/alignment.csv")
    put("nPhotos", len(al)); put("inliersMedian", f"{al.inliers.median():.0f}"); put("inliersMin", al.inliers.min())
    put("ownGameWins", int((al.best_game == al.game_id).sum()))
    put("marginMin", f"{(al.best_inliers / al.runner_up_inliers).min():.1f}")
    tc = pd.read_csv(root / "data/labels/team_checks.csv")
    put("teamKdaOk", int(tc.kda_ok.sum())); put("teamGoldOk", int(tc.gold_ok.sum())); put("teamLines", len(tc))
    cl = pd.read_csv(root / "data/labels/clean_labels.csv")
    put("cleanIcons", len(cl)); put("cleanFilled", int((cl.is_empty == 0).sum())); put("pOneUnsure", int((cl.p1_ratio > 0.8).sum()))
    refs = pd.read_csv(root / "data/refs_drawn/references.csv")
    put("nClasses", f"{len(refs):,}")
    for s in ("champion", "spell", "item", "augment"):
        put(f"cls{s.capitalize()}", int((refs.slot_type == s).sum()))
    man = pd.read_csv(root / "data/refs/manifest.csv"); meta = json.load(open(root / "data/refs/meta.json"))
    put("refsAugment", int((man.kind == "augment").sum())); put("ddVersion", meta["ddragon_version"])
    put("refsDate", meta["downloaded_at"][:10])
    pc = pd.read_csv(root / "data/labels/photo_crops.csv")
    put("photoIcon", f"{(pc.kind == 'icon').sum():,}")

    # icons
    S = pd.read_csv(R / "analysis/icon_metrics.csv")
    key = {"pipeline1": "POne", "pixels": "Pix", "frozen": "Frozen", "last block": "Last", "full": "Full", "combined": "Comb"}
    for mod, k in key.items():
        for slot, sk in (("all", ""), ("champion", "Champ"), ("spell", "Spell"), ("item", "Item"), ("augment", "Aug")):
            for split, pk in (("test", ""), ("val", "Val"), ("clean", "Clean")):
                r = S[(S.model == mod) & (S.slot == slot) & (S.split == split)]
                if len(r):
                    put(f"acc{k}{sk}{pk}", p(r.acc.iat[0]))
                    if split == "test" and slot == "all":
                        put(f"ci{k}", f"{100 * r.lo.iat[0]:.1f} to {100 * r.hi.iat[0]:.1f}")
    D = pd.read_csv(R / "analysis/icon_differences.csv")
    for r in D.itertuples():
        k = f"diff{key[r.model]}{key[r.minus]}"
        put(k, f"{100 * r.diff:+.1f}"); put(k + "CI", f"{100 * r.lo:+.1f} to {100 * r.hi:+.1f}")
    sm = json.load(open(R / "analysis/summary.json"))
    put("icc", f"{sm['design']['icc_full']:.3f}"); put("deff", f"{sm['design']['design_effect_full']:.1f}")
    put("effN", f"{11200 / sm['design']['design_effect_full']:.0f}")
    T = sm["tiers"]; put("tierN", f"{T['n']:,}")
    tk = {"pipeline1": "POne", "pixels": "Pix", "frozen": "Frozen", "last block": "Last", "full": "Full", "combined": "Comb",
          "logistic, 6 colors": "Log", "RBF SVC, 6 colors": "SVC"}
    for mod, k in tk.items():
        put(f"tier{k}", p(T["models"][mod]["tier_acc"]))
        if "picture_right_tier_wrong" in T["models"][mod]:
            put(f"tierSwap{k}", T["models"][mod]["picture_right_tier_wrong"])
    put("pcaFrozenTier", p(sm["pca"]["frozen"]["tier_1nn_acc_50pcs"])); put("pcaFullTier", p(sm["pca"]["full"]["tier_1nn_acc_50pcs"]))
    put("pcaFrozenVar", p(sm["pca"]["frozen"]["var_pc1"] + sm["pca"]["frozen"]["var_pc2"], 0))
    nc = sm["nonconvex"]["loss_along_line"]
    put("lossEnd", f"{nc['0']:.3f}"); put("lossMid", f"{nc['0.5']:.3f}"); put("lossQuarter", f"{nc['0.25']:.3f}")
    q = sm["quality"]
    for mod, k in key.items():
        put(f"rho{k}", f"{q[mod]['spearman_vs_warp_corr']:.2f}"); put(f"worst{k}", p(q[mod]["worst_photo"], 0))
        put(f"median{k}", p(q[mod]["median_photo"], 0))
    Rj = pd.read_csv(R / "analysis/icon_reject.csv")
    for thr, tk_ in ((0.7, "Seven"), (0.9, "Nine")):
        r = Rj[(Rj.model == "combined") & (Rj.threshold == thr)].iloc[0]
        put(f"keep{tk_}", p(r.kept)); put(f"keepAcc{tk_}", p(r.acc_kept))
    cb = json.load(open(R / "icons/combine.json"))
    put("kappaFit", f"{cb['kappa_pixels']:.1f}"); put("tempFit", f"{cb['temperature_resnet']:.2f}"); put("bayesW", f"{cb['equivalent_w']:.2f}")
    G = pd.read_csv(R / "icons/combine_grid.csv")
    best = G.loc[G.val.idxmax()]; put("gridW", f"{best.w:g}"); put("gridVal", p(best.val)); put("gridTest", p(best.test))
    Cc = pd.read_csv(R / "icons/combine_calibration.csv")
    g = lambda split, mod, c: Cc[(Cc.split == split) & (Cc.model == mod)][c].iat[0]
    put("eceRaw", f"{g('test', 'ResNet raw', 'ece'):.3f}"); put("eceScaled", f"{g('test', 'ResNet T-scaled', 'ece'):.3f}")
    put("eceComb", f"{g('test', 'combined', 'ece'):.3f}"); put("eceVmf", f"{g('test', 'pixels (vMF)', 'ece'):.3f}")
    put("nllComb", f"{g('test', 'combined', 'nll'):.3f}"); put("nllScaled", f"{g('test', 'ResNet T-scaled', 'nll'):.3f}")
    put("nllVmf", f"{g('test', 'pixels (vMF)', 'nll'):.3f}")
    P = pd.read_csv(R / "icons/icon_predictions.csv"); t = P[P.split == "test"]
    filled = t[~t.label.str.endswith(":empty")]
    put("accCombFilled", p((filled.combined == filled.label).mean()))
    aug = t[t.slot_type == "augment"]
    err = aug[aug.combined != aug.label]
    put("augErr", len(err)); put("augErrEmpty", int(err.label.str.endswith(":empty").sum()))
    put("augErrPicture", int(((~err.label.str.endswith(":empty")) & (err.combined.str.split("|").str[0] != err.label.str.split("|").str[0])).sum()))
    p1p = pd.read_csv(R / "p1_photos/p1_photo_predictions.csv")
    tp = t.merge(p1p.rename(columns={"pipeline1": "p1"}), on="crop_file")
    e = tp[tp.p1 != tp.label]
    put("pOneErr", f"{len(e):,}")
    put("pOneEmptyAsFilled", int((e.label.str.endswith(":empty") & ~e.p1.str.endswith(":empty")).sum()))
    TC = json.load(open(R / "analysis/tier_confusion.json"))["pipeline1"]
    put("pOneToSilver", int(TC["silver"]["gold"] + TC["silver"]["prismatic"]))
    log = (R / "icons/train_log.txt").read_text().splitlines()
    put("trainImages", f"{int(log[0].split(' classes, ')[1].split(' ')[0]):,}")
    lb = [l for l in log if l.startswith("last block: training")][0].split()
    put("lastParams", f"{int(lb[3].replace(',', '')) / 1e6:.1f}"); put("allParams", f"{int(lb[5].replace(',', '')) / 1e6:.1f}")
    # how close the drawn references are to the clean crops they stand for
    from PIL import Image
    import numpy as np
    Rf = refs.set_index("label"); cs = []
    for r in cl[(cl.slot_type == "augment") & (cl.is_empty == 0)].itertuples():
        a = np.asarray(Image.open(root / "data/crops" / r.crop_file).convert("RGB"), np.float32).ravel()
        b = np.asarray(Image.open(root / "data/refs_drawn" / Rf.loc[r.label, "file"]).convert("RGB"), np.float32).ravel()
        cs.append(np.corrcoef(a, b)[0, 1])
    put("augRefCorr", f"{np.median(cs):.3f}")

    # numbers
    N = pd.read_csv(R / "numbers/number_metrics_ci.csv")
    nk = {"tesseract": "Tess", "crnn clean": "CrnnClean", "crnn photo": "CrnnPhoto"}
    for r in N.itertuples():
        k = f"{nk[r.model]}{'Kda' if r.field == 'kda' else 'Gold'}"
        put("ex" + k, p(r.exact)); put("ci" + k, f"{100 * r.lo:.1f} to {100 * r.hi:.1f}"); put("cer" + k, p(r.cer, 2))
    F = pd.read_csv(R / "numbers/number_format_check.csv")
    f = F[(F.model == "crnn photo") & (F.split == "photo")].iloc[0]
    put("crnnWrong", int(f.wrong)); put("crnnCaught", int(f.wrong_caught_by_format)); put("crnnKept", p(f.kept, 2))
    f = F[(F.model == "crnn clean") & (F.split == "photo")].iloc[0]
    put("crnnCleanWrong", int(f.wrong)); put("crnnCleanCaught", int(f.wrong_caught_by_format))
    f = F[(F.model == "tesseract") & (F.split == "photo")].iloc[0]
    put("tessWrong", int(f.wrong))
    NP = pd.read_csv(R / "numbers/number_predictions.csv", keep_default_na=False)
    NP["ok"] = NP.exact.astype(str) == "True"
    wp = NP[(NP.model == "crnn clean") & (NP.split == "photo")].groupby("photo").ok.mean()
    put("worstPhotoCrnnClean", p(wp.min(), 0)); put("worstPhotoName", wp.idxmin().replace("_", " "))
    wp2 = NP[(NP.model == "crnn photo") & (NP.split == "photo")].groupby("photo").ok.mean()
    put("worstPhotoCrnnPhotoSame", p(wp2[wp.idxmin()], 0)); put("worstPhotoCrnnPhoto", p(wp2.min(), 0))

    # math
    mc = json.load(open(R / "math/math_checks.json"))
    put("ctcP", f"{mc['ctc_toy']['p_forward']:.3f}"); put("ctcLoss", f"{mc['ctc_toy']['loss']:.3f}")
    put("ctcTorch", f"{max(mc['ctc_vs_torch']['max_loss_diff'], mc['ctc_vs_torch']['max_grad_diff']):.0e}".replace("e-", "\\times 10^{-") + "}")
    h = mc["homography"]
    put("homDis", f"{max(r['max_disagreement_px'] for r in h):.1f}"); put("homRatioA", f"{h[0]['inlier_ratio']:.2f}")
    put("homDrawsA", f"{h[0]['draws_needed_99']:.0f}"); put("homRatioB", f"{h[1]['inlier_ratio']:.2f}"); put("homDrawsB", f"{h[1]['draws_needed_99']:.0f}")
    put("homInlA", h[0]["inliers_mine"]); put("homInlCvA", h[0]["inliers_opencv"])
    pw = pd.DataFrame(mc["power"])
    g2 = lambda orr, n, c: pw[(pw.odds_ratio == orr) & (pw.n == n)][c].iat[0]
    put("powTwoForty", p(g2(2.0, 40, "sim_1_feature"), 0)); put("powTwoFortyNoise", p(g2(2.0, 40, "sim_with_10_noise"), 0))
    put("powOneFiveForty", p(g2(1.5, 40, "sim_1_feature"), 0)); put("powOneFiveTwoHundred", p(g2(1.5, 200, "sim_1_feature"), 0))
    put("powTwoHundredForm", p(g2(2.0, 100, "formula"), 0))

    with open(out / "numbers.tex", "w") as fh:
        fh.write("% written by src/report_numbers.py from results/, do not edit by hand\n")
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # table bodies
    models = ["pipeline1", "pixels", "frozen", "last block", "full", "combined"]
    names = ["Pipeline 1 as is", "Pixels vs drawn refs", "Frozen ResNet18 + logistic", "Fine tune last block",
             "Fine tune all layers", "Combined (Bayes)"]
    rows = []
    for mod, nm in zip(models, names):
        cells = [S[(S.model == mod) & (S.slot == s) & (S.split == "test")].acc.iat[0] for s in ("champion", "spell", "item", "augment", "all")]
        r = S[(S.model == mod) & (S.slot == "all") & (S.split == "test")].iloc[0]
        cl_ = S[(S.model == mod) & (S.slot == "all") & (S.split == "clean")]
        clean = f"{100 * cl_.acc.iat[0]:.1f}" if len(cl_) else "100\\textsuperscript{a}"
        rows.append(f"{nm} & {clean} & " + " & ".join(f"{100 * c:.1f}" for c in cells[:4]) +
                    f" & \\textbf{{{100 * cells[4]:.1f}}} ({100 * r.lo:.1f} to {100 * r.hi:.1f}) \\\\")
    tables = {"tableIconsRows": "\n".join(rows)}
    rows = []
    for mod, nm in zip(["tesseract", "crnn clean", "crnn photo"], ["Tesseract 5 (off the shelf)", "CRNN, synthetic + clean", "CRNN, plus real photos"]):
        def cell(f):
            r = N[(N.model == mod) & (N.field == f)].iloc[0]
            return f"{100 * r.exact:.1f} ({100 * r.lo:.1f} to {100 * r.hi:.1f}) & {100 * r.cer:.2f}"
        rows.append(f"{nm} & {cell('kda')} & {cell('gold')} \\\\")
    tables["tableNumbersRows"] = "\n".join(rows)
    rows = []
    for mod in ("pixels (vMF)", "ResNet raw", "ResNet T-scaled", "combined"):
        rows.append(f"{mod.replace('T-scaled', 'temperature scaled').replace('(vMF)', 'as vMF')} & {100 * g('val', mod, 'acc'):.1f} & {100 * g('test', mod, 'acc'):.1f} & {g('test', mod, 'nll'):.3f} & {g('test', mod, 'ece'):.3f} \\\\")
    tables["tableCalibrationRows"] = "\n".join(rows)
    with open(out / "numbers.tex", "a") as fh:   # table bodies as macros, so tabular sees plain rows
        for k, v in tables.items():
            fh.write(f"\\newcommand{{\\{k}}}{{%\n{v}}}\n")
    print(f"wrote {len(m)} numbers and {len(tables)} tables to {out / 'numbers.tex'}")

if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""D5 Evaluation: fixed test stores, time-aware split, leakage-safe refits, cost of errors, uncertainty and error analysis."""
import json, io, contextlib, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, LeaveOneOut, cross_val_predict
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
                             brier_score_loss, mean_absolute_error)
warnings.filterwarnings("ignore")
with contextlib.redirect_stdout(io.StringIO()):
    import all_modelling_v2 as m
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAVY, TEAL, ORANGE, GREY = "#1F3A5F", "#2A9D8F", "#E76F51", "#9AA5B1"
R = {}

monthly, stores_df, locs, store = m.monthly, m.stores, m.locs, m.store.copy()
sm = m.sm.merge(monthly[["store_id", "month", "estimated_operating_profit_inr"]], on=["store_id", "month"]).reset_index(drop=True)
sm["city"] = sm.store_id.map(store.set_index("store_id")["city"])
FEATS, FMT, LOCF = m.CLASS_FEATURES, m.FMT, m.LOC_FEATURES
NORENT = [f for f in FEATS if f != "monthly_rent_estimate_inr"]

# ------------------------------------------------------------ 1. fixed split (decided once, seed recorded)
SEED = 7
rng = np.random.default_rng(SEED)
test_ids = []
for c, g in store.groupby("city"):
    test_ids += list(rng.choice(sorted(g.store_id), 2, replace=False))
test_ids = sorted(test_ids)
sm["is_test"] = sm.store_id.isin(test_ids)
dev, test = sm[~sm.is_test].reset_index(drop=True), sm[sm.is_test].reset_index(drop=True)
R["split"] = {"test_stores": test_ids, "n_dev_stores": int(dev.store_id.nunique()), "n_test_stores": int(test.store_id.nunique()),
              "dev_rows": len(dev), "test_rows": len(test), "dev_rate": float(dev.profitable_flag.mean()), "test_rate": float(test.profitable_flag.mean()),
              "test_by_city": test.groupby("city").store_id.nunique().to_dict()}

# ------------------------------------------------------------ 2. model definitions (fit on train, predict test)
def p_base_a(tr, te): return np.full(len(te), tr.profitable_flag.mean())
def p_base_b(tr, te):
    rate = {c: tr.loc[tr[c] == 1, "profitable_flag"].mean() for c in FMT}
    return te[FMT].apply(lambda r: rate[[c for c in FMT if r[c] == 1][0]], axis=1).values
def logit(feats):
    def f(tr, te): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[feats], tr.profitable_flag).predict_proba(te[feats])[:, 1]
    return f
def p_forest(tr, te): return RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42).fit(tr[FEATS], tr.profitable_flag).predict_proba(te[FEATS])[:, 1]
MODELS = {"Baseline A: overall rate": p_base_a, "Baseline B: rate by format": p_base_b, "Logistic regression": logit(FEATS),
          "Logistic regression, no rent estimate": logit(NORENT), "Random forest (depth 4)": p_forest}

# ------------------------------------------------------------ 3. validation on the development stores only (model selection)
folds = list(GroupKFold(n_splits=5).split(dev, groups=dev.store_id))
dev_oof = {}
for name, fn in MODELS.items():
    p = np.zeros(len(dev))
    for tr, te in folds: p[te] = fn(dev.iloc[tr], dev.iloc[te])
    dev_oof[name] = p
R["dev_cv"] = {k: {"pr_auc": float(average_precision_score(dev.profitable_flag, p)), "roc_auc": float(roc_auc_score(dev.profitable_flag, p)) if len(set(p)) > 1 else 0.5}
               for k, p in dev_oof.items()}
chosen = max([k for k in MODELS if "Baseline" not in k and "no rent" not in k], key=lambda k: R["dev_cv"][k]["pr_auc"])
R["chosen"] = chosen

# ------------------------------------------------------------ 4. cost of errors
prof = monthly.estimated_operating_profit_inr
avg_gain = float(prof[prof > 0].mean()); avg_loss = float(-prof[prof <= 0].mean())
R["data_costs"] = {"avg_profit_profitable_month": avg_gain, "avg_loss_unprofitable_month": avg_loss, "ratio_fp_to_fn": avg_loss / avg_gain}
# cost of an error, in units where a missed profitable month (false negative) costs 1
scen = {"Equal cost (FP 1 : FN 1)": (1.0, 1.0), "False alarm costs 2x (FP 2 : FN 1)": (2.0, 1.0), "False alarm costs 3x (FP 3 : FN 1)": (3.0, 1.0),
        "Missed site costs 2x (FP 1 : FN 2)": (1.0, 2.0), "Data-based (FP %.2f : FN 1)" % (avg_loss / avg_gain): (avg_loss / avg_gain, 1.0)}
ths = np.linspace(0.05, 0.95, 91)
def cost(y, p, thr, cfp, cfn):
    pred = p >= thr; fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum(); return (cfp * fp + cfn * fn) / len(y)
yd = dev.profitable_flag.values
best_thr = {}
curves = {}
for s, (cfp, cfn) in scen.items():
    cv = np.array([cost(yd, dev_oof[chosen], t, cfp, cfn) for t in ths]); curves[s] = cv
    best_thr[s] = float(ths[cv.argmin()])
R["thresholds"] = best_thr

# ------------------------------------------------------------ 5. final test (used once)
yt = test.profitable_flag.values
test_p = {k: fn(dev, test) for k, fn in MODELS.items()}
def metrics(y, p, thr=0.5):
    pr = (p >= thr).astype(int)
    return {"precision": float(precision_score(y, pr, zero_division=0)), "recall": float(recall_score(y, pr)), "f1": float(f1_score(y, pr)),
            "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)) if len(set(p)) > 1 else 0.5, "brier": float(brier_score_loss(y, p))}
R["test"] = {k: metrics(yt, p) for k, p in test_p.items()}
# bootstrap over test stores
trows = test.groupby("store_id").indices; tids = np.array(list(trows)); rb = np.random.default_rng(11)
boots = [np.concatenate([trows[s] for s in rb.choice(tids, len(tids), replace=True)]) for _ in range(1000)]
R["test_ci"] = {}
for k, p in test_p.items():
    v = [average_precision_score(yt[i], p[i]) for i in boots if 0 < yt[i].sum() < len(i)]
    R["test_ci"][k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
d = [average_precision_score(yt[i], test_p[chosen][i]) - average_precision_score(yt[i], test_p["Baseline B: rate by format"][i]) for i in boots if 0 < yt[i].sum() < len(i)]
R["test_gain_vs_B"] = {"mean": float(np.mean(d)), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "share_positive": float(np.mean(np.array(d) > 0))}
rc = []; pc = []
for i in boots:
    pr = (test_p[chosen][i] >= .5).astype(int)
    if yt[i].sum() > 0 and pr.sum() > 0: rc.append(recall_score(yt[i], pr)); pc.append(precision_score(yt[i], pr))
R["test_recall_ci"] = [float(np.percentile(rc, 2.5)), float(np.percentile(rc, 97.5))]; R["test_precision_ci"] = [float(np.percentile(pc, 2.5)), float(np.percentile(pc, 97.5))]

# cost on the test set at thresholds chosen on development data
R["test_cost"] = {}
for s, (cfp, cfn) in scen.items():
    thr = best_thr[s]
    R["test_cost"][s] = {"threshold": thr, "model": float(cost(yt, test_p[chosen], thr, cfp, cfn)),
        "baseline_B": float(cost(yt, test_p["Baseline B: rate by format"], 0.5 if True else thr, cfp, cfn)),
        "approve_all": float(cost(yt, np.ones(len(yt)), 0.5, cfp, cfn)), "reject_all": float(cost(yt, np.zeros(len(yt)), 0.5, cfp, cfn))}

# ------------------------------------------------------------ 6. time-aware checks
early_dev, late_dev = dev[dev.month <= 8], dev[dev.month >= 11]
early_all = sm[(sm.month <= 8) & (~sm.is_test)]; late_test = test[test.month >= 11]
ta = {}
for label, tr, te in [("Later months, same stores (train months 1-8, test months 11-12, development stores)", early_dev, late_dev),
                      ("Later months and new stores (train development stores months 1-8, test stores months 11-12)", early_all, late_test)]:
    ta[label] = {"rows_test": len(te), "rate_test": float(te.profitable_flag.mean())}
    for k in ["Baseline B: rate by format", chosen]:
        p = MODELS[k](tr, te); ta[label][k] = metrics(te.profitable_flag.values, p)
R["time_aware"] = ta
mon_rate = sm.groupby("month").profitable_flag.mean(); R["monthly_profit_rate"] = {int(k): float(v) for k, v in mon_rate.items()}

# ------------------------------------------------------------ 7. revenue model on test stores (leakage-safe: everything fitted on development stores)
sdev = store[~store.store_id.isin(test_ids)].reset_index(drop=True); stest = store[store.store_id.isin(test_ids)].reset_index(drop=True)
Xd, yd_log = sdev[LOCF], np.log(sdev.revenue)
rev = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xd, yd_log)
loo_d = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), Xd, yd_log, cv=LeaveOneOut()); loo_sd_d = float(np.std(yd_log - loo_d))
pred_t = rev.predict(stest[LOCF]); yt_log = np.log(stest.revenue)
def r2(a, b): return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())
ff = LinearRegression().fit(sdev[["daily_footfall_estimate"]], yd_log).predict(stest[["daily_footfall_estimate"]])
mean_base = np.full(len(stest), yd_log.mean())
mape = lambda p: float(np.mean(np.abs(np.exp(p) - stest.revenue) / stest.revenue))
R["revenue_test"] = {"ridge": {"r2": r2(yt_log, pred_t), "mape": mape(pred_t)}, "footfall_only": {"r2": r2(yt_log, ff), "mape": mape(ff)},
                     "mean_baseline": {"r2": r2(yt_log, mean_base), "mape": mape(mean_base)}, "loo_sd_dev": loo_sd_d, "n": len(stest)}
rb2 = np.random.default_rng(5); ii = np.arange(len(stest))
R["revenue_test"]["ridge"]["r2_ci"] = [float(np.percentile([r2(yt_log.values[j], pred_t[j]) for j in (rb2.choice(ii, len(ii)) for _ in range(1000))], q)) for q in (2.5, 97.5)]
R["revenue_test"]["ridge"]["mape_ci"] = [float(np.percentile([np.mean(np.abs(np.exp(pred_t[j]) - stest.revenue.values[j]) / stest.revenue.values[j]) for j in (rb2.choice(ii, len(ii)) for _ in range(1000))], q)) for q in (2.5, 97.5)]

# parameters fitted on development store-months only
mdev = monthly[~monthly.store_id.isin(test_ids)]
cogs_d = float((mdev.estimated_cogs_inr / mdev.monthly_revenue_inr).mean()); shr_d = float((mdev.shrinkage_cost_inr / mdev.monthly_revenue_inr).mean())
lab_d, utl_d = float(mdev.monthly_labor_cost_inr.median()), float(mdev.monthly_utilities_inr.median())
ratio = mdev.monthly_revenue_inr / mdev.groupby("store_id").monthly_revenue_inr.transform("mean")
season_d = ratio.groupby(mdev.month).mean(); season_d = (season_d / season_d.mean()).reindex(range(1, 13)).values
noise_d = float(np.log(ratio / season_d[mdev.month.values - 1]).std())
peer_d = sdev.groupby("city").revenue.median().to_dict()

# simulation interval coverage: do actual test store-months fall inside the simulated band?
rs = np.random.default_rng(21); cover = {"80": [], "90": []}; bias = []
for _, r in stest.iterrows():
    base = 0.75 * np.exp(rev.predict(pd.DataFrame([r[LOCF]]))[0]) + 0.25 * peer_d[r["city"]]
    act = monthly[monthly.store_id == r.store_id].sort_values("month")
    for _, a in act.iterrows():
        draws = base * np.exp(rs.normal(0, loo_sd_d, 4000)) * season_d[int(a.month) - 1] * np.exp(rs.normal(0, noise_d, 4000) - noise_d ** 2 / 2)
        lo10, hi90, lo5, hi95 = np.percentile(draws, [10, 90, 5, 95])
        cover["80"].append(lo10 <= a.monthly_revenue_inr <= hi90); cover["90"].append(lo5 <= a.monthly_revenue_inr <= hi95); bias.append(a.monthly_revenue_inr / np.median(draws) - 1)
R["sim_coverage"] = {"p10_p90": float(np.mean(cover["80"])), "p05_p95": float(np.mean(cover["90"])), "median_bias": float(np.median(bias)), "n": len(bias)}

# simulation profit backtest on test stores: leakage-safe vs full-data parameters
def profit_backtest(pred_rev, cogs, shr, lab, utl):
    act = monthly.groupby("store_id").agg(actual=("estimated_operating_profit_inr", "mean"), rent=("monthly_rent_inr", "mean")).reset_index()
    b = stest[["store_id"]].merge(act, on="store_id"); b["pred"] = pred_rev * (1 - cogs - shr) - b.rent - lab - utl
    return {"spearman": float(b[["pred", "actual"]].corr(method="spearman").iloc[0, 1]), "sign": float(((b.pred > 0) == (b.actual > 0)).mean()),
            "mae": float((b.pred - b.actual).abs().mean())}, b
bt_safe, btdf = profit_backtest(np.exp(pred_t), cogs_d, shr_d, lab_d, utl_d)
full_rev = np.exp(make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(store[LOCF], np.log(store.revenue)).predict(stest[LOCF]))
bt_leak, _ = profit_backtest(full_rev, m.costs["cogs_share"], m.costs["shrink_share"], m.costs["labour"], m.costs["utilities"])
R["profit_backtest_test"] = {"leakage_safe": bt_safe, "full_data_parameters": bt_leak}

# ------------------------------------------------------------ 8. error analysis on honest predictions for all 720 store-months
sm["prob"] = np.nan
sm.loc[~sm.is_test, "prob"] = dev_oof[chosen] if False else np.nan
dev_idx = sm.index[~sm.is_test]; sm.loc[dev_idx, "prob"] = dev_oof[chosen]; sm.loc[sm.is_test, "prob"] = test_p[chosen]
sm["pred"] = (sm.prob >= .5).astype(int); sm["err"] = sm.pred != sm.profitable_flag
sm["fp"] = (sm.pred == 1) & (sm.profitable_flag == 0); sm["fn"] = (sm.pred == 0) & (sm.profitable_flag == 1)
fmt_of = stores_df.set_index("store_id")["store_format"]; sm["format"] = sm.store_id.map(fmt_of)
size_of = stores_df.set_index("store_id")["store_size_sqft"]; sm["size_band"] = pd.qcut(sm.store_id.map(size_of), 3, labels=["small", "medium", "large"])
def grp(col): return sm.groupby(col).agg(rows=("err", "size"), error_rate=("err", "mean"), fp=("fp", "sum"), fn=("fn", "sum"), share_profitable=("profitable_flag", "mean")).round(3).reset_index().to_dict("records")
R["errors"] = {"overall_error_rate": float(sm.err.mean()), "fp": int(sm.fp.sum()), "fn": int(sm.fn.sum()), "by_city": grp("city"), "by_format": grp("format"), "by_size": grp("size_band")}
se = sm.groupby("store_id").agg(error_rate=("err", "mean"), share=("profitable_flag", "mean"), city=("city", "first"), format=("format", "first")).sort_values("error_rate", ascending=False)
R["errors"]["worst_stores"] = se.head(5).round(3).reset_index().to_dict("records")
R["errors"]["stores_over_30pct_error"] = int((se.error_rate > 0.30).sum())
# error vs closeness to break-even
sm["abs_profit"] = sm.estimated_operating_profit_inr.abs()
sm["near_break_even"] = sm.abs_profit < sm.abs_profit.quantile(0.25)
R["errors"]["error_rate_near_break_even"] = float(sm[sm.near_break_even].err.mean()); R["errors"]["error_rate_far"] = float(sm[~sm.near_break_even].err.mean())
rr = (stest.assign(pred=np.exp(pred_t))); rr["pct_err"] = (rr.pred - rr.revenue) / rr.revenue
R["errors"]["revenue_test_stores"] = rr[["store_id", "city", "revenue", "pred", "pct_err"]].round(3).to_dict("records")

# ------------------------------------------------------------ charts
# C1 split schematic
fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off")
ax.add_patch(plt.Rectangle((0, 0.55), 0.8, 0.3, color=NAVY)); ax.text(0.4, 0.70, f"Development stores ({R['split']['n_dev_stores']}): train + validate\n5-fold split by store, used to choose the model and threshold", ha="center", va="center", color="white", fontsize=8.5)
ax.add_patch(plt.Rectangle((0.82, 0.55), 0.18, 0.3, color=ORANGE)); ax.text(0.91, 0.70, f"Test stores ({R['split']['n_test_stores']})\nused once", ha="center", va="center", color="white", fontsize=8.5)
ax.add_patch(plt.Rectangle((0, 0.1), 0.53, 0.3, color=TEAL)); ax.text(0.265, 0.25, "Months 1-8: train", ha="center", va="center", color="white", fontsize=8.5)
ax.add_patch(plt.Rectangle((0.53, 0.1), 0.13, 0.3, color=GREY)); ax.text(0.595, 0.25, "Months 9-10\n(gap)", ha="center", va="center", color="white", fontsize=8)
ax.add_patch(plt.Rectangle((0.66, 0.1), 0.34, 0.3, color=ORANGE)); ax.text(0.83, 0.25, "Months 11-12: test", ha="center", va="center", color="white", fontsize=8.5)
ax.text(0.0, 0.93, "Split by store (who is held out)", fontsize=9, weight="bold", color=NAVY); ax.text(0.0, 0.47, "Forward in time (when), within 2024", fontsize=9, weight="bold", color=NAVY)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); plt.tight_layout(); plt.savefig("d1_split_design.png", dpi=170); plt.close()
# C2 cost curves
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2))
for (s, cv), col in zip(curves.items(), [NAVY, TEAL, ORANGE, "#8E6C8A", GREY]):
    ax[0].plot(ths, cv, label=s, color=col); ax[0].plot(best_thr[s], cv.min(), "o", color=col)
ax[0].set_xlabel("Approval threshold (approve a site if predicted chance of profit is above this)"); ax[0].set_ylabel("Average cost per store-month (FN = 1)"); ax[0].set_title("Expected cost on development folds"); ax[0].legend(fontsize=6.5)
labels = ["Model", "Baseline B", "Approve all", "Reject all"]; w = 0.2
for j, (s, d_) in enumerate(R["test_cost"].items()):
    ax[1].bar(np.arange(4) + j * w - 0.4, [d_["model"], d_["baseline_B"], d_["approve_all"], d_["reject_all"]], w, color=[NAVY, TEAL, ORANGE, "#8E6C8A", GREY][j])
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labels); ax[1].set_ylabel("Average cost per store-month"); ax[1].set_title("Cost on the test stores (thresholds fixed beforehand)")
plt.tight_layout(); plt.savefig("d2_cost_of_errors.png", dpi=170); plt.close()
# C3 test PR-AUC with CIs
fig, ax = plt.subplots(figsize=(6.6, 2.9)); names = list(R["test"]); pts = [R["test"][k]["pr_auc"] for k in names]
err = [[R["test"][k]["pr_auc"] - R["test_ci"][k][0] for k in names], [R["test_ci"][k][1] - R["test"][k]["pr_auc"] for k in names]]
ax.barh(names, pts, xerr=err, color=[GREY, GREY, NAVY, TEAL, "#8E6C8A"], capsize=3); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
ax.axvline(R["split"]["test_rate"], color="k", ls=":", lw=1); ax.set_xlabel("PR-AUC on the 12 test stores (95% interval from resampling stores; dotted = share profitable)"); ax.set_title("Final test result against baselines")
plt.tight_layout(); plt.savefig("d3_test_pr_auc.png", dpi=170); plt.close()
# C4 time-aware
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3)); kk = list(ta); 
ax[0].bar(range(len(kk)), [ta[k]["Baseline B: rate by format"]["pr_auc"] for k in kk], 0.35, label="Baseline B", color=GREY)
ax[0].bar(np.arange(len(kk)) + 0.35, [ta[k][chosen]["pr_auc"] for k in kk], 0.35, label=chosen, color=NAVY)
ax[0].set_xticks(np.arange(len(kk)) + 0.175); ax[0].set_xticklabels(["Later months,\nsame stores", "Later months,\nnew stores"]); ax[0].set_ylabel("PR-AUC"); ax[0].set_ylim(0, 1.05); ax[0].legend(fontsize=7); ax[0].set_title("Forward-in-time check")
ax[1].plot(list(R["monthly_profit_rate"]), [R["monthly_profit_rate"][k] for k in R["monthly_profit_rate"]], "o-", color=TEAL); ax[1].set_ylim(0, 1); ax[1].set_xlabel("Month"); ax[1].set_ylabel("Share of stores profitable"); ax[1].set_title("Profitability by month (seasonal pattern)")
plt.tight_layout(); plt.savefig("d4_time_aware.png", dpi=170); plt.close()
# C5 error analysis
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for a_, key, t_ in zip(ax, ["by_city", "by_format", "by_size"], ["City", "Store format", "Store size"]):
    dfp = pd.DataFrame(R["errors"][key]); a_.bar(dfp.iloc[:, 0].astype(str), dfp.error_rate, color=NAVY); a_.axhline(R["errors"]["overall_error_rate"], color=ORANGE, ls="--", lw=1)
    a_.set_title(f"Error rate by {t_.lower()}"); a_.set_ylim(0, 0.4); plt.setp(a_.get_xticklabels(), rotation=30, ha="right", fontsize=7)
plt.tight_layout(); plt.savefig("d5_error_analysis.png", dpi=170); plt.close()
# C6 revenue and simulation on test stores
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
ax[0].scatter(stest.revenue / 1e6, np.exp(pred_t) / 1e6, color=NAVY); lim = [0, max(stest.revenue.max(), np.exp(pred_t).max()) / 1e6 * 1.1]; ax[0].plot(lim, lim, color=GREY, lw=1)
ax[0].set_xlabel("Actual monthly revenue (INR million)"); ax[0].set_ylabel("Predicted"); ax[0].set_title(f"Revenue on 12 test stores (R2 {R['revenue_test']['ridge']['r2']:.2f})")
ax[1].bar(["Nominal 80%", "Observed", "Nominal 90%", "Observed "], [0.8, R["sim_coverage"]["p10_p90"], 0.9, R["sim_coverage"]["p05_p95"]], color=[GREY, TEAL, GREY, TEAL]); ax[1].set_ylim(0, 1.05)
ax[1].set_title("Do simulated bands contain the actual months?"); ax[1].set_ylabel("Share of test store-months inside the band")
plt.tight_layout(); plt.savefig("d6_revenue_and_bands.png", dpi=170); plt.close()

json.dump(R, open("d5_results.json", "w"), indent=1, default=str)
print(json.dumps({k: R[k] for k in ["split", "chosen", "dev_cv", "data_costs", "thresholds", "test", "test_ci", "test_gain_vs_B", "test_recall_ci", "test_precision_ci"]}, indent=1)[:5500])

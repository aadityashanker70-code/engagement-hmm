"""Does the inferred engagement state predict who withdraws?

Train on the 2013 cohorts, test on the 2014 cohorts (a later year the
model has never seen). Compare three early-warning signals built from
weeks 0-7 only:
  1. baseline : total activity (mean log clicks)
  2. hmm      : share of weeks spent in the disengaged state, plus the
                state in the most recent week
  3. combined : both
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import model as hmm

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
STATE_NAMES = ["disengaged", "drifting", "engaged"]


def student_table(decoded: pd.DataFrame) -> pd.DataFrame:
    last_week = decoded.week.max()
    g = decoded.groupby(["code_presentation", "id_student"])
    return pd.DataFrame({
        "mean_log_clicks": g.log_clicks.mean(),
        "share_disengaged": g.state.apply(lambda s: (s == 0).mean()),
        "last_state_disengaged": g.apply(
            lambda d: int(d.loc[d.week == last_week, "state"].iloc[0] == 0)),
        "withdrew": g.withdrew.first(),
    }).reset_index()


def main():
    df = pd.read_csv(ROOT / "data" / "weekly_BBB.csv")
    train = df[df.code_presentation.str.startswith("2013")]
    test = df[df.code_presentation.str.startswith("2014")]

    model = hmm.fit(train)
    tr = student_table(hmm.decode(model, train))
    te = student_table(hmm.decode(model, test))

    signals = {
        "baseline (activity level)": ["mean_log_clicks"],
        "HMM states": ["share_disengaged", "last_state_disengaged"],
        "combined": ["mean_log_clicks", "share_disengaged", "last_state_disengaged"],
    }
    rows = []
    for name, cols in signals.items():
        clf = LogisticRegression().fit(tr[cols], tr.withdrew)
        auc = roc_auc_score(te.withdrew, clf.predict_proba(te[cols])[:, 1])
        rows.append((name, round(auc, 3)))
    results = pd.DataFrame(rows, columns=["signal", "test AUC (2014 cohorts)"])

    # --- write a plain-text summary -------------------------------------
    means = pd.DataFrame(model.means_, columns=hmm.FEATURES, index=STATE_NAMES)
    means["clicks/week (approx)"] = np.expm1(means.log_clicks).round(0)
    trans = pd.DataFrame(model.transmat_, index=STATE_NAMES, columns=STATE_NAMES)
    rate = te.groupby("last_state_disengaged").withdrew.mean()
    with open(RES / "summary.txt", "w") as f:
        f.write(f"Train students: {len(tr)}  Test students: {len(te)}\n")
        f.write(f"Withdrawal rate (test): {te.withdrew.mean():.1%}\n\n")
        f.write("State means (what each hidden state looks like):\n")
        f.write(means.round(2).to_string() + "\n\n")
        f.write("Week-to-week transition probabilities (row -> column):\n")
        f.write(trans.round(2).to_string() + "\n\n")
        f.write("Withdrawal rate in test set by state in week 7:\n")
        f.write(f"  not disengaged: {rate.get(0, float('nan')):.1%}\n")
        f.write(f"  disengaged:     {rate.get(1, float('nan')):.1%}\n\n")
        f.write(results.to_string(index=False) + "\n")
    print(open(RES / "summary.txt").read())

    # --- figures ---------------------------------------------------------
    dec = hmm.decode(model, test)
    share = (dec.assign(dis=dec.state == 0)
                .groupby(["week", "withdrew"]).dis.mean().unstack())
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(share.index, share[0], marker="o", label="did not withdraw")
    ax.plot(share.index, share[1], marker="o", label="later withdrew")
    ax.set_xlabel("course week")
    ax.set_ylabel("share in 'disengaged' state")
    ax.set_title("Inferred disengagement, 2014 cohorts (unseen)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "disengagement_by_outcome.png", dpi=150)

    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(model.transmat_, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), STATE_NAMES, rotation=30)
    ax.set_yticks(range(3), STATE_NAMES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{model.transmat_[i, j]:.2f}", ha="center", va="center",
                    color="white" if model.transmat_[i, j] > 0.5 else "black")
    ax.set_xlabel("next week")
    ax.set_ylabel("this week")
    ax.set_title("Transition probabilities")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RES / "transitions.png", dpi=150)


if __name__ == "__main__":
    main()

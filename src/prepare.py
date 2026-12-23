"""Turn raw OULAD click logs into weekly activity sequences per student.

For one course module we build, for every student and every week:
  - log_clicks   : log(1 + total clicks that week)
  - active_days  : number of distinct days with any activity (0-7)
  - log_resources: log(1 + number of distinct learning resources touched)

We keep only the first N_WEEKS weeks, because the question is
"can we spot disengagement early, while there is still time to help?".
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = Path(__file__).resolve().parents[1] / "data"
MODULE = "BBB"
N_WEEKS = 8  # weeks 0-7 of the course


def load_clicks(module: str) -> pd.DataFrame:
    """Read studentVle.csv (450 MB) in chunks, keeping one module."""
    parts = []
    for chunk in pd.read_csv(RAW / "studentVle.csv", chunksize=2_000_000):
        parts.append(chunk[chunk.code_module == module])
    return pd.concat(parts, ignore_index=True)


def weekly_features(clicks: pd.DataFrame) -> pd.DataFrame:
    clicks = clicks[(clicks.date >= 0) & (clicks.date < N_WEEKS * 7)].copy()
    clicks["week"] = clicks.date // 7
    keys = ["code_presentation", "id_student", "week"]
    weekly = clicks.groupby(keys).agg(
        clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
        resources=("id_site", "nunique"),
    )
    return weekly.reset_index()


def build(module: str = MODULE) -> pd.DataFrame:
    info = pd.read_csv(RAW / "studentInfo.csv")
    reg = pd.read_csv(RAW / "studentRegistration.csv")
    students = info[info.code_module == module].merge(
        reg, on=["code_module", "code_presentation", "id_student"])

    # Students who had already left before the end of our window can't be
    # "predicted"; dropping them avoids an easy, misleading result.
    # Missing dates are stored as "?" in the raw file.
    unreg = pd.to_numeric(students.date_unregistration, errors="coerce")
    left_early = unreg < N_WEEKS * 7
    students = students[~left_early]

    weekly = weekly_features(load_clicks(module))

    # Every student gets every week, with zeros for weeks with no activity.
    grid = pd.MultiIndex.from_product(
        [students.set_index(["code_presentation", "id_student"]).index.unique(), range(N_WEEKS)])
    grid = pd.DataFrame([(p, s, w) for (p, s), w in grid],
                        columns=["code_presentation", "id_student", "week"])
    df = grid.merge(weekly, how="left").fillna(0)
    df["log_clicks"] = np.log1p(df.clicks)
    df["log_resources"] = np.log1p(df.resources)
    df = df.merge(students[["code_presentation", "id_student", "final_result"]])
    df["withdrew"] = (df.final_result == "Withdrawn").astype(int)
    return df.sort_values(["code_presentation", "id_student", "week"])


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT / f"weekly_{MODULE}.csv", index=False)
    per = df.groupby("code_presentation").id_student.nunique()
    print(f"Saved {len(df)} student-weeks; students per cohort:\n{per}")

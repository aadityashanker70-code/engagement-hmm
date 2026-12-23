"""Fit a hidden Markov model of weekly engagement.

Idea: we can't see "engagement" directly, only what students do.
An HMM assumes each week a student is in one of K hidden states
(e.g. engaged / drifting / disengaged). Each state produces a typical
pattern of activity, and students move between states week to week
with learnable probabilities.
"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

FEATURES = ["log_clicks", "active_days", "log_resources"]
N_STATES = 3


def to_sequences(df: pd.DataFrame):
    """hmmlearn wants one long array plus the length of each sequence."""
    df = df.sort_values(["code_presentation", "id_student", "week"])
    X = df[FEATURES].to_numpy(dtype=float)
    lengths = df.groupby(["code_presentation", "id_student"], sort=False).size().to_numpy()
    return X, lengths


def fit(df: pd.DataFrame, n_states: int = N_STATES, seed: int = 0) -> GaussianHMM:
    X, lengths = to_sequences(df)
    best = None
    # EM can get stuck in a poor local optimum, so try several starts.
    for s in range(5):
        m = GaussianHMM(n_components=n_states, covariance_type="diag",
                        n_iter=200, random_state=seed + s)
        m.fit(X, lengths)
        score = m.score(X, lengths)
        if best is None or score > best[0]:
            best = (score, m)
    return relabel(best[1])


def relabel(model: GaussianHMM) -> GaussianHMM:
    """Order states from least to most active so state 0 = 'disengaged'."""
    order = np.argsort(model.means_[:, 0])
    model.startprob_ = model.startprob_[order]
    model.transmat_ = model.transmat_[np.ix_(order, order)]
    model.means_ = model.means_[order]
    model.covars_ = np.array([np.diag(c) for c in model.covars_[order]])
    return model


def decode(model: GaussianHMM, df: pd.DataFrame) -> pd.DataFrame:
    """Most likely hidden state for every student-week (Viterbi)."""
    X, lengths = to_sequences(df)
    states = model.predict(X, lengths)
    out = df.sort_values(["code_presentation", "id_student", "week"]).copy()
    out["state"] = states
    return out

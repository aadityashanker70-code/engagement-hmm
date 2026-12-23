# engagement-hmm

Can we tell from click logs alone when a learner is drifting away? This small project models weekly learner engagement as a hidden state using a hidden Markov model (HMM). It then tests whether those inferred states give an earlier or better warning of withdrawal than a plain activity count.

It's the first step of my PhD proposal on adaptive gamification. I build and test the engagement model on public data before any of my own data depends on it.

## Data

[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset), Kuzilek, Hlosta & Zdrahal (2017), *Scientific Data* 4:170171, CC-BY 4.0.

I use one module (BBB, a social sciences course) and its four cohorts. The **2013 cohorts (3,257 students) are for fitting**. The **2014 cohorts (2,999 students) are held out as a test set** from a later year. For each student I use only **weeks 0–7** of the course, because an early warning is only useful while there's still time to help. Students who had already unregistered before week 8 are removed, since "predicting" them would be trivial.

Each student-week is described by:

| feature | meaning |
|---|---|
| `log_clicks` | log(1 + total clicks in the virtual learning environment) |
| `active_days` | days that week with any activity (0–7) |
| `log_resources` | log(1 + distinct learning resources opened) |

## Method

- **Model:** a Gaussian HMM with 3 hidden states (`hmmlearn`), fitted on the 2013 cohorts with 5 random restarts.
- **Labelling:** states are ordered by activity and named *disengaged*, *drifting* and *engaged*.
- **Decoding:** each student's most likely state sequence is found with the Viterbi algorithm.
- **Prediction test:** a logistic regression is trained on 2013 to predict withdrawal from three alternative signals, then scored on 2014 (ROC AUC):
  1. **baseline:** mean weekly activity
  2. **HMM:** share of weeks in the disengaged state, plus whether week 7 was disengaged
  3. **combined:** both

## Results

**The states are clear and persistent.**

| state | ~clicks/week | active days/week |
|---|---|---|
| disengaged | 0 | 0 |
| drifting | 10 | 1.5 |
| engaged | 60 | 4.0 |

Engaged students stay engaged the next week 72% of the time. Disengaged students stay disengaged 58% of the time and come back to *engaged* only 10% of the time. So drifting is the state where intervention would matter most.

![transitions](results/transitions.png)

**Students who later withdraw separate from the rest at week 3.** That's when their share in the disengaged state jumps from about 28% to about 39%, and the gap stays open.

![disengagement](results/disengagement_by_outcome.png)

**But the states predict withdrawal no better than a simple activity count.** On the unseen 2014 cohorts:

| signal | test AUC |
|---|---|
| baseline (activity level) | 0.589 |
| HMM states | 0.587 |
| combined | 0.592 |

All three sit around 0.59, where 0.5 is chance. Students who were disengaged in week 7 withdrew more often (14.6% vs 9.5%), but click logs from the first eight weeks carry only a weak signal about who will leave.

## What this means for the PhD

This is the result that motivates the project. An HMM gives an interpretable picture of *how* students move between states. But behaviour logs alone can't tell an overloaded learner from a bored one, or a quiet but committed learner from one who's leaving. The next steps in my proposal address that directly:

1. **Add inputs to the model.** An input–output HMM, where the system's own actions (hints, rewards, nudges) change transition probabilities.
2. **Validate the states against the person.** Check inferred states against eye movements, pupil size and learners' own moment-to-moment reports.
3. **Test timing in a field trial.** A yoked-control design separates well-timed adaptation from simply giving more rewards.

## Limitations

- **Coverage:** one module, one university, weeks 0–7 only. Withdrawal also depends on things logs don't capture: work, family, health, finances.
- **States:** the three-state model was chosen for interpretability, not by model selection.
- **Leakage:** students who left before week 8 are excluded, so the task is harder (and more honest) than many published early-warning results.

## How to run

```bash
pip install -r requirements.txt
# download OULAD and unzip the CSV files into data/raw/
python src/prepare.py     # builds data/weekly_BBB.csv
cd src && python evaluate.py   # fits the HMM, writes results/
```

Fitting takes about a minute on a laptop.

## About

Aaditya Shankar Majumder. Assistant Professor of UX Design & Research, Amity University; MSc User Experience Engineering, Goldsmiths, University of London. Written in Python with the help of an AI coding assistant. I can explain and modify every part of it.

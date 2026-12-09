# train_model.py
# Trains the role model used by the server.
#
# Question: from a player's stats at an event, what kind of player do they look like?
#   Duelist  = entry fragger (Jett, Raze, Reyna...)
#   Sentinel = anchor / site holder (Killjoy, Cypher, Chamber...)
#   Utility  = Initiator or Controller (Sova, Omen, Viper...)
#
# Why 3 groups and not the game's 4 roles: a first model with all 4 roles (step 2 below) got 69.6%
# and mixed up Initiators and Controllers almost half the time. Their stats are too similar to split,
# so they are grouped as "Utility". The 4-role results are kept in metrics.json to show this.
#
# Run once from the repo folder:  python train_model.py
# Saves server/model/role_model.joblib and server/model/metrics.json

import json
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROLES = ["Duelist", "Initiator", "Controller", "Sentinel"]
GROUPS = ["Duelist", "Sentinel", "Utility"]
GROUP_OF = {"Duelist": "Duelist", "Sentinel": "Sentinel", "Initiator": "Utility", "Controller": "Utility"}

# The 9 stats used by the model. They are the same columns a vlr.gg player page shows.
FEATURES = ["Average Combat Score", "Kills:Deaths", "KAST %", "Average Damage Per Round",
            "Kills Per Round", "Assists Per Round", "First Kills Per Round",
            "First Deaths Per Round", "Headshot %"]

MIN_ROUNDS = 100      # stats from fewer rounds are too noisy
CLEAR_SHARE = 70      # a player "clearly" belongs to a group if 70%+ of their rounds were on it
TEST_YEARS = [2025, 2026]


def new_forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)


#  1. data
df = pd.read_csv("data/players_all.csv")
df = df.dropna(subset=["Player", "Main Role"])
df["First Kills Per Round"] = df["First Kills"] / df["Rounds Played"]
df["First Deaths Per Round"] = df["First Deaths"] / df["Rounds Played"]
df = df[df["Rounds Played"] >= MIN_ROUNDS]
df = df.dropna(subset=FEATURES)   # mostly rows with no KAST % in the source
print("rows with 100+ rounds and all 9 stats:", len(df))

# group shares: Utility = Initiator % + Controller %
df["Utility %"] = df["Initiator %"] + df["Controller %"]
shares = df[["Duelist %", "Sentinel %", "Utility %"]]
df["Group"] = shares.idxmax(axis=1).str.replace(" %", "")
df["Group Share"] = shares.max(axis=1)

is_test = df["year"].isin(TEST_YEARS)


#2. first model: the game's 4 roles (kept for comparison)
train4 = df[~is_test & (df["Role Share"] >= CLEAR_SHARE)]
test4 = df[is_test & (df["Role Share"] >= CLEAR_SHARE)]
forest4 = new_forest().fit(train4[FEATURES], train4["Main Role"])
pred4 = forest4.predict(test4[FEATURES])
four_roles = {
    "accuracy": round(accuracy_score(test4["Main Role"], pred4), 3),
    "baseline_accuracy": round(float((test4["Main Role"] == train4["Main Role"].mode()[0]).mean()), 3),
    "test_rows": int(len(test4)),
    "confusion_matrix": confusion_matrix(test4["Main Role"], pred4, labels=ROLES).tolist(),
}
print(f"\nfirst model, 4 roles: accuracy {four_roles['accuracy']}, baseline {four_roles['baseline_accuracy']}")
print(pd.DataFrame(four_roles["confusion_matrix"], index=ROLES, columns=ROLES))


# 3. final question: 3 groups
# Split by time: learn from 2021-2024, test on 2025-2026 (a newer meta the model has not seen)
df["Clear"] = df["Group Share"] >= CLEAR_SHARE
train = df[~is_test & df["Clear"]]
test_all = df[is_test]
test = test_all[test_all["Clear"]]
test_flex = test_all[~test_all["Clear"]]
print("\ntrain:", len(train), " test (clear group):", len(test), " test (flex players):", len(test_flex))

most_common = train["Group"].mode()[0]
baseline_acc = (test["Group"] == most_common).mean()

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
logreg.fit(train[FEATURES], train["Group"])
logreg_acc = accuracy_score(test["Group"], logreg.predict(test[FEATURES]))

forest = new_forest().fit(train[FEATURES], train["Group"])
pred = forest.predict(test[FEATURES])
proba = pd.DataFrame(forest.predict_proba(test[FEATURES]), columns=forest.classes_, index=test.index)[GROUPS]
forest_acc = accuracy_score(test["Group"], pred)

print(f"\nbaseline ({most_common}): {baseline_acc:.3f}")
print(f"logistic regression:  {logreg_acc:.3f}")
print(f"random forest:        {forest_acc:.3f}")
print(classification_report(test["Group"], pred, labels=GROUPS))

# 95% interval for the accuracy (bootstrap: resample the test set 1000 times)
rng = np.random.default_rng(42)
correct = (pred == test["Group"]).to_numpy()
boot = [rng.choice(correct, len(correct)).mean() for _ in range(1000)]
acc_low, acc_high = np.percentile(boot, [2.5, 97.5])
print(f"accuracy 95% interval: {acc_low:.3f} - {acc_high:.3f}")

# Accuracy on players the model never saw during training
seen = set(train["Player"])
new_players = ~test["Player"].isin(seen)
new_acc = (pred[new_players.to_numpy()] == test.loc[new_players, "Group"]).mean()
print(f"players never seen in training: {new_players.sum()} rows, accuracy {new_acc:.3f}")


# 4. how sure is the model?
top_prob = proba.max(axis=1)

# Calibration: when the model says 60-70%, is it right about 60-70% of the time?
bins = [0.33, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
cal = pd.DataFrame({"conf": top_prob, "correct": correct})
cal["bin"] = pd.cut(cal["conf"], bins, include_lowest=True)
calibration = cal.groupby("bin", observed=True).agg(confidence=("conf", "mean"), accuracy=("correct", "mean"),
                                                    count=("correct", "size")).reset_index()
calibration["bin"] = calibration["bin"].astype(str)
print("\ncalibration\n", calibration.round(3))

# Flex players (no group over 70%): the model should be less sure about them
flex_top = forest.predict_proba(test_flex[FEATURES]).max(axis=1)
print(f"\naverage top probability, clear players: {top_prob.mean():.3f}, flex players: {flex_top.mean():.3f}")

# Which stats matter most (how much accuracy drops when a stat is shuffled)
imp = permutation_importance(forest, test[FEATURES], test["Group"], n_repeats=10, random_state=42)
importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
print("\nimportance\n", importance.round(3))

# Average stats of each group (helps explain what the model learned)
group_means = train.groupby("Group")[FEATURES].mean().loc[GROUPS]

# Confident mistakes: the "where it fails" examples
wrong = test[pred != test["Group"]].copy()
wrong["Predicted"] = pred[pred != test["Group"]]
wrong["Confidence"] = top_prob[pred != test["Group"]]
wrong = wrong.sort_values("Confidence", ascending=False)
mistakes = wrong[["year", "Tournament", "Player", "Teams", "Main Role", "Group", "Predicted", "Confidence"]].head(15)
print("\nmost confident mistakes\n", mistakes.to_string())


# 5. final model for the app
# Same settings, now trained on every year so it knows the latest meta.
everything = df[df["Clear"]]
final_model = new_forest().fit(everything[FEATURES], everything["Group"])

# Pro reference list for "most similar players": international events, one row per player and year
intl = df[df["International"]].copy()
for f in FEATURES:
    intl[f + "_w"] = intl[f] * intl["Rounds Played"]
pros = intl.groupby(["Player", "year"]).agg(
    Team=("Teams", "last"), Rounds=("Rounds Played", "sum"),
    Role=("Main Role", lambda s: s.mode()[0]),
    **{f + "_w": (f + "_w", "sum") for f in FEATURES}).reset_index()
for f in FEATURES:
    pros[f] = pros[f + "_w"] / pros["Rounds"]
pros = pros[pros["Rounds"] >= MIN_ROUNDS][["Player", "year", "Team", "Rounds", "Role"] + FEATURES]
scaler = StandardScaler().fit(everything[FEATURES])
print("\npro reference rows:", len(pros))

joblib.dump({"model": final_model, "features": FEATURES, "groups": GROUPS, "group_of": GROUP_OF,
             "scaler": scaler, "pros": pros.reset_index(drop=True),
             "sklearn_version": sklearn.__version__},
            "server/model/role_model.joblib", compress=3)

metrics = {
    "train_years": "2021-2024", "test_years": "2025-2026",
    "train_rows": int(len(train)), "test_rows": int(len(test)), "flex_rows": int(len(test_flex)),
    "min_rounds": MIN_ROUNDS, "clear_share": CLEAR_SHARE,
    "baseline_accuracy": round(float(baseline_acc), 3), "baseline_group": most_common,
    "logreg_accuracy": round(float(logreg_acc), 3),
    "forest_accuracy": round(float(forest_acc), 3),
    "forest_accuracy_95": [round(float(acc_low), 3), round(float(acc_high), 3)],
    "macro_f1": round(float(f1_score(test["Group"], pred, average="macro")), 3),
    "new_player_rows": int(new_players.sum()), "new_player_accuracy": round(float(new_acc), 3),
    "confusion_matrix": confusion_matrix(test["Group"], pred, labels=GROUPS).tolist(),
    "report": classification_report(test["Group"], pred, labels=GROUPS, output_dict=True),
    "calibration": calibration.round(3).to_dict(orient="records"),
    "avg_confidence_clear": round(float(top_prob.mean()), 3),
    "avg_confidence_flex": round(float(flex_top.mean()), 3),
    "importance": importance.round(4).to_dict(),
    "group_means": group_means.round(3).to_dict(orient="index"),
    "mistakes": mistakes.assign(Confidence=mistakes["Confidence"].round(3)).to_dict(orient="records"),
    "four_roles": four_roles,
}
with open("server/model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("saved server/model/role_model.joblib and server/model/metrics.json")

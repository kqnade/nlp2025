import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

# ---------------------------------------------------------------
# アヤメをRandom Forestで分類する (層化K分割交差検証)
# ---------------------------------------------------------------

# アヤメのCSVデータを読み込む
df = pd.read_csv("iris.csv")

# 先頭行のヘッダを利用してデータ(x)を特徴量とラベル(y)に分割
x = df[["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]]
y = df["Label"]

# 学習機にRFCを指定
model = RandomForestClassifier()

# 層化K分割交差検証(5分割)で正解率を求める
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

# 評価指標の指定（macro平均で多クラス対応）
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, average="macro"),
    "recall": make_scorer(recall_score, average="macro"),
    "f1": make_scorer(f1_score, average="macro"),
}

# cross_validate を実行
scores = cross_validate(model, x, y, cv=skf, scoring=scoring)

print("結果を表示")
print(f"正解率(accuracy): {[float(round(v, 3)) for v in scores['test_accuracy']]}")
print(f"適合率(precision): {[float(round(v, 3)) for v in scores['test_precision']]}")
print(f"再現率(recall): {[float(round(v, 3)) for v in scores['test_recall']]}")
print(f"F1値(f1-score): {[float(round(v, 3)) for v in scores['test_f1']]}")
print("")
print("結果の平均を表示")
print(f"正解率(accuracy): {scores['test_accuracy'].mean():.3f}")
print(f"適合率(precision): {scores['test_precision'].mean():.3f}")
print(f"再現率(recall): {scores['test_recall'].mean():.3f}")
print(f"F1値(f1-score): {scores['test_f1'].mean():.3f}")

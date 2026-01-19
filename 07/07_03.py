import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

# ---------------------------------------------------------------
# 07-03 アヤメをSVMで分類する (学習用75%, テスト用25%)
# ---------------------------------------------------------------

# アヤメのCSVデータを読み込む
df = pd.read_csv("iris.csv")

# 先頭行のヘッダを利用してデータ(x)を特徴量とラベル(y)に分割
x = df[["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]]
y = df["Label"]

# データを学習用(75%)とテスト用(25%)に分ける
# shuffle = True はデータをシャッフルして抽出
# stratify = y はクラスのバランス保持して抽出
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, shuffle=True, stratify=y
)

# 学習機にSVMを指定
model = SVC(gamma="auto")
# fitコマンドで学習を実行
model.fit(x_train, y_train)

# predictコマンドでテストデータの予測を実行
y_pred = model.predict(x_test)

# 正解率を求める
ac_score = accuracy_score(y_test, y_pred)
print("正解率：", ac_score)

# 適合率、再現率、F値
report = classification_report(y_test, y_pred, digits=4)
print(report)

# 順列重要度を計算
result = permutation_importance(model, x, y, n_repeats=10, random_state=42)

# 各特徴量の重要度
importance_df = pd.DataFrame(
    {"Feature": x.columns, "Importance": result.importances_mean}
)

# 重要度の表示
print(importance_df.sort_values(by="Importance", ascending=False))

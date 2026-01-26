import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

# ---------------------------------------------------------------
# 08-03 生き残りをSVMで分類する (特徴量エンジニアリング)
# ---------------------------------------------------------------

df = pd.read_csv("titanic.csv")

# 特徴量に"Gender"を新しく追加する
df2 = df[["Pclass", "Age", "SibSp", "Parch", "Fare", "Gender", "Survived"]]

# "Gender"は数値ではないのでワンホットベクトル化する
df2 = pd.get_dummies(df2, columns=["Gender"], drop_first=True)

# 特徴量とターゲットを分ける
x = df2.drop("Survived", axis=1)
y = df2["Survived"]

# データを学習用(80%)とテスト用(20%)に分ける
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, shuffle=True, stratify=y
)

# データを標準化する
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 学習機にSVMを指定
model = SVC(kernel="rbf")
# fitコマンドで学習を実行
model.fit(x_train_scaled, y_train)

# predictコマンドでテストデータの予測を実行
y_pred = model.predict(x_test_scaled)

# 正解率を求める
ac_score = accuracy_score(y_test, y_pred)
print(f"正解率：{round(ac_score, 3)}")

# Permutation Importanceで特徴量重要度を調べる
perm_importance = permutation_importance(
    model, x_test_scaled, y_test, n_repeats=10, random_state=42
)

# 各特徴量の重要度
importance_df = pd.DataFrame(
    {"Feature": x.columns, "Importance": perm_importance.importances_mean}
)

# 重要度の表示
print(importance_df.sort_values(by="Importance", ascending=False))

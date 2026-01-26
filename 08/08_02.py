import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------
# 08-02 生き残りをDecision Treeで分類する (特徴量エンジニアリング)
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

# 学習機にDTCを指定
model = DecisionTreeClassifier(max_depth=6, random_state=0, class_weight="balanced")
# fitコマンドで学習を実行
model.fit(x_train, y_train)

# predictコマンドでテストデータの予測を実行
y_pred = model.predict(x_test)

# 正解率を求める
ac_score = accuracy_score(y_test, y_pred)
print(f"正解率：{round(ac_score, 3)}")

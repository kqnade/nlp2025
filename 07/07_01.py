import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
import pickle

# ---------------------------------------------------------------
# 07-01 アヤメをDecision Treeで分類する (学習用75%, テスト用25%)
# ---------------------------------------------------------------

# アヤメのCSVデータを読み込む
df = pd.read_csv("iris.csv")

# 先頭行のヘッダを利用してデータ(x)を特徴量とラベル(y)に分割
x = df[["SepalLength", "SepalWidth", "PetalLength", "PetalWidth"]]
y = df["Label"]
# print(x)

# データを学習用(75%)とテスト用(25%)に分ける
# shuffle = True はデータをシャッフルして抽出
# stratify = y はクラスのバランス保持して抽出
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, shuffle=True, stratify=y
)

# 学習機にDTCを指定
model = DecisionTreeClassifier()
# fitコマンドで学習を実行
model.fit(x_train, y_train)

# 必要ならば学習済みモデルをpkl形式で保存
# with open('model.pkl', 'wb') as f:
# pickle.dump(model, f)
# 必要ならば学習済みモデルを読み込む
# with open('model.pkl', 'rb') as f:
# model = pickle.load(f)

# predictコマンドでテストデータの予測を実行
y_pred = model.predict(x_test)

# 正解率を求める
ac_score = accuracy_score(y_test, y_pred)
print("正解率：", ac_score)

# 適合率、再現率、F値
report = classification_report(y_test, y_pred, digits=4)
print(report)

# 特徴量の重要度
print(x.columns.tolist())
print(model.feature_importances_)

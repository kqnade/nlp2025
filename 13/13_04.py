# -------------------------------------------------------
# 13-01 モジュールと関数の設定
# -------------------------------------------------------

import MeCab
import pandas as pd
from tabulate import tabulate
from sklearn.feature_extraction.text import CountVectorizer
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


def my_tokenizer(text):
    tagger = MeCab.Tagger("-r /etc/mecabrc -d /var/lib/mecab/dic/ipadic-utf8")
    tagger.parse("")
    text = text.lower()  # アルファベット小文字化
    node = tagger.parseToNode(text)
    result = []
    while node:
        features = node.feature.split(",")
        if features[0] != "BOS/EOS":
            if features[0] not in ["助詞", "助動詞", "記号"]:
                if features[6] != "*":
                    token = features[6]
                else:
                    token = node.surface
                result.append(token)
        node = node.next
    return result


# -------------------------------------------------------
# 13-04 BoWによる文章のクラス予測精度　(SVM: test_data.csv)
# -------------------------------------------------------

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

train_data = pd.read_csv("./train_data.csv")
train_texts = train_data["text"]  # text行をリスト化
train_label = train_data["label"]  # label行のリスト化

vectorizer = CountVectorizer(tokenizer=my_tokenizer, token_pattern=None)
train_bow = vectorizer.fit_transform(train_texts)  # BoWを計算

model = SVC(gamma="auto")  # 学習機をSVM
model.fit(train_bow, train_label)  # 学習させる

test_data = pd.read_csv("./test_data.csv")  # テストデータ読み込み
test_text = test_data["text"]
test_label = test_data["label"]

test_bow = vectorizer.transform(test_text)  # テストデータのBoWを計算
predict_label = model.predict(test_bow)

# 正答率を求める
ac_score = accuracy_score(test_label, predict_label)
print("正答率：", ac_score)  # 39.4%程度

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
# 13-06 TF-IDFによる文章のクラス予測精度 (特徴量結合 Ver.)
# -------------------------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

train_data = pd.read_csv("./train_data.csv")
train_text = train_data["text"]  # 学習テキスト
train_label = train_data["label"]  # 学習ラベル

# 1-gram, 2-gram, 3-gram の結合で特徴ベクトル化
vectorizer = TfidfVectorizer(
    tokenizer=my_tokenizer, ngram_range=(1, 3), token_pattern=None
)
train_tfidf = vectorizer.fit_transform(train_text)  # Tfidfを計算
model = SVC(gamma="auto")
model.fit(train_tfidf, train_label)  # 学習させる

test_data = pd.read_csv("./test_data.csv")  # テストデータ読み込み
test_text = test_data["text"]  # テストテキスト
test_label = test_data["label"]  # テストラベル

test_tfidf = vectorizer.transform(test_text)  # テストテキストのTfidfを計算
predict_label = model.predict(test_tfidf)

# 正答率を求める
ac_score = accuracy_score(test_label, predict_label)
print("正答率：", ac_score)  # 56.4%程度

# feature_names = vectorizer.get_feature_names_out() #ボキャブラリ
# print(feature_names)
# print(len(feature_names))

import MeCab
from sklearn.feature_extraction.text import CountVectorizer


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
# 単語n-gramを作る関数
# -------------------------------------------------------


def generate_word_ngrams(tokens, n):
    ngram_lst = []
    for i in range(len(tokens) - n + 1):
        ngram = " ".join(tokens[i : i + n])
        ngram_lst.append(ngram)
    return ngram_lst


# -------------------------------------------------------
# 12-03 各文章の単語n-gramを導出
# -------------------------------------------------------
documents = [
    "好物はリンゴとミカンとメロンだ",
    "リンゴもミカンもレモンより高価で人気が高い",
    "ミカンは冷凍ミカンが冷たくて美味だ",
]

for text in documents:
    token_lst = my_tokenizer(text)
    ngram_lst = generate_word_ngrams(token_lst, 3)
    print(text)
    print(ngram_lst)
    print()

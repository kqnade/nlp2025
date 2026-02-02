import MeCab
import pandas as pd
import json
import warnings
import re
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack

warnings.filterwarnings("ignore", category=UserWarning)


class TextPreprocessor:
    STOPWORDS = {
        "する",
        "なる",
        "いる",
        "ある",
        "れる",
        "られる",
        "せる",
        "させる",
        "くれる",
        "もらう",
        "てる",
        "でる",
        "いく",
        "くる",
        "しまう",
        "おく",
        "みる",
        "ください",
        "ます",
        "です",
        "だ",
        "である",
        "こと",
        "もの",
        "ため",
        "よう",
        "そう",
        "やつ",
    }
    _normalization_dict = None

    @classmethod
    def load_normalization_dict(cls, dict_path="./normalization_dict.json"):
        if cls._normalization_dict is None:
            try:
                with open(dict_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                cls._normalization_dict = {}
                for category, mappings in data.items():
                    cls._normalization_dict.update(mappings)

                print(
                    f"名寄せ辞書を読み込みました: {len(cls._normalization_dict)}エントリ"
                )
            except FileNotFoundError:
                print(f"警告: 名寄せ辞書が見つかりません: {dict_path}")
                cls._normalization_dict = {}
            except Exception as e:
                print(f"警告: 名寄せ辞書の読み込みエラー: {e}")
                cls._normalization_dict = {}

        return cls._normalization_dict

    @staticmethod
    def normalize_text(text):
        if not text:
            return ""

        norm_dict = TextPreprocessor.load_normalization_dict()
        text = unicodedata.normalize("NFKC", text)
        text = text.lower()
        sorted_keys = sorted(norm_dict.keys(), key=len, reverse=True)
        for old_expr in sorted_keys:
            new_expr = norm_dict[old_expr]
            text = re.sub(re.escape(old_expr), new_expr, text, flags=re.IGNORECASE)
        text = re.sub(r"[!！]{2,}", "!", text)
        text = re.sub(r"[?？]{2,}", "?", text)
        text = re.sub(r"[~〜～]{2,}", "〜", text)
        text = re.sub(r"[.．。]{2,}", "。", text)
        text = re.sub(r"[ー〜～−]", "ー", text)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        text = re.sub(r"\([\^><TT_-]+[_◡◠△▽]+[\^><TT_-]*\)", "", text)
        text = re.sub(r"[\(（][笑泣汗涙爆ww]+[\)）]", "", text)
        text = re.sub(r"[wｗ]{3,}", "ww", text)
        text = re.sub(r"https?://[\w/:%#\$&\?\(\)~\.=\+\-]+", "", text)
        text = re.sub(r"[\w\-._]+@[\w\-._]+\.[A-Za-z]+", "", text)
        text = re.sub(r"[★☆♪♫♬◆◇■□●○▲△▼▽※◎]+", "", text)
        return text.strip()

    @staticmethod
    def is_stopword(word):
        return word in TextPreprocessor.STOPWORDS or len(word) <= 1


class MeCabTokenizer:
    _tagger = None

    @classmethod
    def get_tagger(cls):
        if cls._tagger is None:
            try:
                cls._tagger = MeCab.Tagger(
                    "-r /etc/mecabrc -d /var/lib/mecab/dic/ipadic-utf8"
                )
            except:
                cls._tagger = MeCab.Tagger()
            cls._tagger.parse("")
        return cls._tagger

    @classmethod
    def tokenize(cls, text, use_stopwords=False, use_preprocessing=True):
        if use_preprocessing:
            text = TextPreprocessor.normalize_text(text)

        tagger = cls.get_tagger()
        node = tagger.parseToNode(text)
        result = []

        while node:
            features = node.feature.split(",")
            if features[0] != "BOS/EOS":
                pos = features[0]  # 品詞

                # 助詞、助動詞、記号を除外（元のフィルタリングを維持）
                if pos not in ["助詞", "助動詞", "記号"]:
                    # 基本形を優先、なければ表層形を使用
                    if len(features) > 6 and features[6] != "*":
                        token = features[6]
                    else:
                        token = node.surface

                    # ストップワードフィルタリング（オプション）
                    if use_stopwords and TextPreprocessor.is_stopword(token):
                        node = node.next
                        continue

                    # 空トークンを除外
                    if token and token.strip():
                        result.append(token)

            node = node.next

        return result


class ImprovedChatbot:
    def __init__(
        self,
        train_data_path="./train_data.csv",
        reply_data_path="./replies.csv",
        use_ensemble=True,
        verbose=True,
    ):
        """
        train_data_path: 学習データのパス
        reply_data_path: 返答データのパス
        use_ensemble: アンサンブル学習を使用するか
        verbose: 詳細情報を表示するか
        """
        self.verbose = verbose
        self.use_ensemble = use_ensemble
        self._load_data(train_data_path, reply_data_path)
        self._initialize_vectorizers()
        self._train_model()

    def _load_data(self, train_data_path, reply_data_path):
        """データを読み込む"""
        try:
            train_data = pd.read_csv(train_data_path)
            self.train_text = train_data["text"]
            self.train_label = train_data["label"]

            self.reply_data = pd.read_csv(reply_data_path, encoding="utf-8-sig")

            if self.verbose:
                print(f"学習データ: {len(self.train_text)}件")
                print(f"クラス数: {self.train_label.nunique()}クラス")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"データファイルが見つかりません: {e}")
        except Exception as e:
            raise Exception(f"データ読み込みエラー: {e}")

    def _initialize_vectorizers(self):
        """特徴量抽出器を初期化（最適化済みパラメータ）"""
        # 最適パラメータ: max_df=0.85で精度77.66%達成
        self.word_vectorizer = TfidfVectorizer(
            tokenizer=lambda x: MeCabTokenizer.tokenize(
                x, use_stopwords=False, use_preprocessing=True
            ),
            ngram_range=(1, 3),
            token_pattern=None,
            min_df=1,
            max_df=0.85,  # 最適化: 0.90 -> 0.85
            sublinear_tf=True,
            use_idf=True,
            smooth_idf=True,
            norm="l2",
        )

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 5),
            min_df=1,
            max_df=0.85,  # 最適化: 0.90 -> 0.85
            sublinear_tf=True,
            use_idf=True,
            smooth_idf=True,
            norm="l2",
            preprocessor=TextPreprocessor.normalize_text,
        )

    def _extract_features(self, texts, fit=False):
        """特徴量を抽出"""
        if fit:
            word_features = self.word_vectorizer.fit_transform(texts)
            char_features = self.char_vectorizer.fit_transform(texts)
        else:
            word_features = self.word_vectorizer.transform(texts)
            char_features = self.char_vectorizer.transform(texts)

        combined_features = hstack([word_features, char_features])
        return combined_features

    def _train_model(self):
        """モデルを学習"""
        if self.verbose:
            print("\n特徴量抽出中...")

        # 特徴量抽出
        train_features = self._extract_features(self.train_text, fit=True)

        if self.verbose:
            print(
                f"単語特徴量: {self.word_vectorizer.transform(self.train_text).shape[1]}"
            )
            print(
                f"文字特徴量: {self.char_vectorizer.transform(self.train_text).shape[1]}"
            )
            print(f"合計特徴量: {train_features.shape[1]}")
            print("\nモデル学習中...")

        if self.use_ensemble:
            self.model = VotingClassifier(
                estimators=[
                    (
                        "svc_rbf",
                        SVC(
                            C=75.0,
                            kernel="rbf",
                            gamma="scale",
                            probability=True,
                            class_weight="balanced",
                            cache_size=1000,
                            decision_function_shape="ovr",
                        ),
                    ),
                    (
                        "svc_linear",
                        SVC(
                            C=30.0,
                            kernel="linear",
                            probability=True,
                            class_weight="balanced",
                            cache_size=1000,
                        ),
                    ),
                    (
                        "logistic",
                        LogisticRegression(
                            C=75.0,
                            max_iter=3000,
                            class_weight="balanced",
                            solver="saga",
                            penalty="l2",
                        ),
                    ),
                    (
                        "rf",
                        RandomForestClassifier(
                            n_estimators=400,
                            max_depth=30,
                            min_samples_split=3,
                            min_samples_leaf=1,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ],
                voting="soft",
                n_jobs=-1,
            )
        else:
            self.model = SVC(
                C=75.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                cache_size=1000,
            )

        self.model.fit(train_features, self.train_label)

        if self.verbose:
            print("学習完了")

    def predict(self, input_text):
        if not input_text or not input_text.strip():
            return None, 0.0

        try:
            # 特徴量抽出
            features = self._extract_features([input_text], fit=False)

            # 予測
            predict_label = self.model.predict(features)[0]

            # 信頼度の計算
            if hasattr(self.model, "predict_proba"):
                predict_proba = self.model.predict_proba(features)[0]
                confidence = predict_proba.max()
            else:
                confidence = 1.0

            return predict_label, confidence

        except Exception as e:
            if self.verbose:
                print(f"予測エラー: {e}")
            return None, 0.0

    def get_reply(self, input_text, confidence_threshold=0.25):
        """
        Args:
            input_text: 入力テキスト
            confidence_threshold: 信頼度の閾値

        Returns:
            返答テキスト
        """
        predict_label, confidence = self.predict(input_text)
        if predict_label is None or confidence < confidence_threshold:
            return f"すみません、よくわかりませんでした（信頼度: {confidence:.2%}）"

        try:
            answer = self.reply_data[self.reply_data["label"] == predict_label][
                "answer"
            ].values[0]
            return answer
        except (IndexError, KeyError):
            return (
                f"すみません、ラベル{predict_label}に対応する返答が見つかりませんでした"
            )

    def evaluate(self, test_data_path="./test_data.csv", show_report=False):
        """
        Args:
            test_data_path: テストデータのパス
            show_report: 詳細レポートを表示するか

        Returns:
            正答率
        """
        try:
            test_data = pd.read_csv(test_data_path)
            test_text = test_data["text"]
            test_label = test_data["label"]

            # 特徴量抽出
            test_features = self._extract_features(test_text, fit=False)

            # 予測
            predict_label = self.model.predict(test_features)

            # 正答率を計算
            ac_score = accuracy_score(test_label, predict_label)

            if self.verbose:
                print(f"\n{'=' * 50}")
                print(f"テストデータでの正答率: {ac_score:.2%}")
                print(f"{'=' * 50}")

            if show_report:
                print("\n詳細レポート:")
                print(classification_report(test_label, predict_label, zero_division=0))

            return ac_score

        except FileNotFoundError:
            if self.verbose:
                print(f"テストデータが見つかりません: {test_data_path}")
            return None
        except Exception as e:
            if self.verbose:
                print(f"評価エラー: {e}")
            return None

    def interactive_mode(self):
        """対話モード"""
        print("\n" + "=" * 50)
        print("チャットボット対話モード (終了: 'quit' または 'exit')")
        print("=" * 50 + "\n")

        while True:
            try:
                user_input = input("あなた: ").strip()

                if user_input.lower() in ["quit", "exit", "終了"]:
                    print("チャットボットを終了します")
                    break

                if not user_input:
                    continue

                label, confidence = self.predict(user_input)
                reply = self.get_reply(user_input)

                print(f"ボット: {reply}")
                if self.verbose:
                    print(f"     (ラベル: {label}, 信頼度: {confidence:.2%})\n")
                else:
                    print()

            except KeyboardInterrupt:
                print("\n\nチャットボットを終了します")
                break
            except Exception as e:
                print(f"エラー: {e}\n")


if __name__ == "__main__":
    print("改善版チャットボットを起動中...\n")

    # アンサンブルモデル（前処理強化版）
    print("=== アンサンブルモデル（前処理+名寄せ辞書） ===")
    bot_ensemble = ImprovedChatbot(use_ensemble=True, verbose=True)
    bot_ensemble.evaluate(show_report=False)

    # 使用例
    print("\n\n=== 使用例 ===")
    test_inputs = [
        "名前を教えてよ",
        "好きな食べ物は？",
        "元気ですか？",
        "こんにちは",
        "ありがとう",
        "こんにちわ",  # 名寄せテスト
        "らーめん好き？",  # 名寄せテスト
        "おはようございます",  # 名寄せテスト
    ]

    for text in test_inputs:
        label, confidence = bot_ensemble.predict(text)
        reply = bot_ensemble.get_reply(text)
        print(f"入力: {text}")
        print(f"返答: {reply}")
        print(f"ラベル: {label}, 信頼度: {confidence:.2%}\n")

    # 対話モード (コメントを外して使用)
    # bot_ensemble.interactive_mode()

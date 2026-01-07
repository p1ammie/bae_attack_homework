import os
os.environ["TFHUB_CACHE_DIR"] = r"C:\Users\86152\.cache\tensorflow_hub"

import pandas as pd
import joblib
import textattack
import numpy as np
from textattack.attack_recipes import BAEGarg2019
from textattack.models.wrappers import ModelWrapper
from textattack.constraints.grammaticality import PartOfSpeech
from sklearn.utils import resample

# 1. SVM + TF-IDF Wrapper
class SVMTfidfWrapper(ModelWrapper):
    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer

    def __call__(self, text_list):
        X = self.vectorizer.transform(text_list)
        scores = self.model.decision_function(X)

        if scores.ndim == 1:
            scores = np.vstack([-scores, scores]).T

        return scores

# 2. 加载模型
svm = joblib.load("svm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

model_wrapper = SVMTfidfWrapper(svm, vectorizer)

# 3. 修复 POS 约束 IndexError

class SafePOSConstraint(PartOfSpeech):
    def _check_constraint(self, transformed_text, reference_text):
        try:
            return super()._check_constraint(transformed_text, reference_text)
        except IndexError:
            return True

attack = BAEGarg2019.build(model_wrapper)
attack.constraints = [
    c if not isinstance(c, PartOfSpeech) else SafePOSConstraint()
    for c in attack.constraints
]


# 4. 加载测试集

test_df = pd.read_csv("通话数据互动策略结果/测试集结果.csv")

texts = test_df["specific_dialogue_content"].astype(str)
labels = (
    test_df["is_fraud"]
    .astype(str)
    .str.strip()
    .str.upper()
    .map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})
)

valid_mask = labels.notna()
texts = texts[valid_mask].tolist()
labels = labels[valid_mask].astype(int).tolist()

test_df = test_df.loc[valid_mask].reset_index(drop=True)


SAMPLE_SIZE = 1000

texts_sampled, labels_sampled, df_sampled = resample(
    texts,
    labels,
    test_df,
    n_samples=SAMPLE_SIZE,
    random_state=42
)

print(f"开始对 {SAMPLE_SIZE} 条样本进行 BAE 攻击")


# 6. 执行 BAE 攻击

adv_texts = []

for i, (text, label) in enumerate(zip(texts_sampled, labels_sampled)):
    attacked = textattack.shared.AttackedText(text)
    result = attack.attack(attacked, label)

    adv_texts.append(
        result.perturbed_text() if result.perturbed_text() else text
    )

    if (i + 1) % 10 == 0:
        print(f"已完成 {i + 1}/{SAMPLE_SIZE}")


# 7. 在对抗样本上重新评估

X_orig = vectorizer.transform(texts_sampled)
X_adv = vectorizer.transform(adv_texts)

y_true = np.array(labels_sampled)
y_pred_orig = svm.predict(X_orig)
y_pred_adv = svm.predict(X_adv)

orig_acc = (y_pred_orig == y_true).mean()
adv_acc = (y_pred_adv == y_true).mean()

attack_success = (y_pred_orig == y_true) & (y_pred_adv != y_true)
asr = attack_success.mean()

print("\n===== 对抗攻击评估结果 =====")
print(f"Original Accuracy (sampled): {orig_acc:.4f}")
print(f"Adversarial Accuracy:        {adv_acc:.4f}")
print(f"Attack Success Rate (ASR):   {asr:.4f}")


# 8. 保存对抗样本

adv_df = df_sampled.copy()
adv_df["specific_dialogue_content"] = adv_texts

adv_df.to_csv(
    "bae_adversarial_test_sampled.csv",
    index=False,
    encoding="utf-8-sig"
)

print("对抗样本已保存：bae_adversarial_test_sampled.csv")

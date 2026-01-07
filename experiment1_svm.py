import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
import joblib

# =========================
# 1. 数据加载
# =========================
def load_dataset(path):
    df = pd.read_csv(path)

    # 文本
    texts = df["specific_dialogue_content"].astype(str).tolist()

    label_series = (
        df["is_fraud"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    label_map = {
        "TRUE": 1,
        "FALSE": 0,
        "1": 1,
        "0": 0
    }

    labels = label_series.map(label_map)

    #删除非法标签行
    valid_mask = labels.notna()
    texts = list(pd.Series(texts)[valid_mask])
    labels = labels[valid_mask].astype(int).tolist()

    df = df.loc[valid_mask].reset_index(drop=True)

    return texts, labels, df


# =========================
# 2. 指标计算（严格按作业要求）
# =========================
def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)

    fraud_mask = (y_true == 1)
    nonfraud_mask = (y_true == 0)

    accuracy_fraud = (
        accuracy_score(y_true[fraud_mask], y_pred[fraud_mask])
        if fraud_mask.sum() > 0 else 0.0
    )

    accuracy_nonfraud = (
        accuracy_score(y_true[nonfraud_mask], y_pred[nonfraud_mask])
        if nonfraud_mask.sum() > 0 else 0.0
    )

    return accuracy, accuracy_fraud, accuracy_nonfraud


# =========================
# 3. 实验一主流程（SVM）
# =========================
def run_experiment():
    train_path = "通话数据互动策略结果/训练集结果.csv"
    test_path = "通话数据互动策略结果/测试集结果.csv"

    # ---- load data ----
    X_train, y_train, _ = load_dataset(train_path)
    X_test, y_test, test_df = load_dataset(test_path)

    # ---- TF-IDF ----
    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=3
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # ---- SVM ----
    svm = LinearSVC(C=1.0)
    svm.fit(X_train_vec, y_train)

    joblib.dump(svm, "svm_model.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

    # ---- predict ----
    y_pred = svm.predict(X_test_vec)

    # ---- metrics ----
    acc, acc_fraud, acc_nonfraud = compute_metrics(
        y_test, y_pred
    )

    print("====== 实验一：SVM 欺诈对话检测 ======")
    print(f"accuracy = {acc:.4f}")
    print(f"accuracy_fraud = {acc_fraud:.4f}")
    print(f"accuracy_nonfraud = {acc_nonfraud:.4f}")

    # ---- 保存错误案例（用于结果分析）----
    test_df = test_df.copy()
    test_df["pred_label"] = y_pred
    test_df["true_label"] = y_test

    error_df = test_df[test_df["pred_label"] != test_df["true_label"]]
    error_df.to_csv(
        "svm_error_cases.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n错误样本数量：{len(error_df)}")
    print("已保存到 svm_error_cases.csv")


# =========================
# 4. 运行
# =========================
if __name__ == "__main__":
    run_experiment()

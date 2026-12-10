"""经典分类器：只接受特征和可见失败标记，验证标签仅用于独立选参。"""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.metrics import f1_score, pairwise_distances, pairwise_distances_chunked

METHODS = ["K-Means", "Hierarchical", "Isolation Forest", "One-class SVM", "Two-stage PU"]
GRIDS = {
    "Isolation Forest": [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
    "One-class SVM": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6],
    "Two-stage PU": list(range(30, 71, 5)),
}
DEFAULTS = {"Isolation Forest": 0.3, "One-class SVM": 0.4, "Two-stage PU": 50}


def mean_positive_distance(unlabeled, positives):
    return np.concatenate(
        [
            chunk.mean(axis=1)
            for chunk in pairwise_distances_chunked(
                unlabeled, positives, metric="euclidean", working_memory=64
            )
        ]
    )


def fit_model(x, failing, method, parameter=None, distances=None):
    x, failing = np.asarray(x, dtype=float), np.asarray(failing, dtype=bool)
    if len(x) != len(failing) or x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("特征或失败标记无效")
    if not failing.any() or failing.all():
        raise ValueError("需要已知失败和未标注配置")
    positives, unlabeled = x[failing], x[~failing]
    if method in ("K-Means", "Hierarchical"):
        estimator = (
            KMeans(n_clusters=2, n_init=10, max_iter=300, random_state=42)
            if method == "K-Means"
            else AgglomerativeClustering(n_clusters=2, linkage="ward")
        )
        assigned = estimator.fit_predict(x)
        positive_cluster = int(np.argmax([np.sum(failing & (assigned == k)) for k in (0, 1)]))
        centers = np.vstack(
            [
                x[assigned == k].mean(axis=0)
                if np.any(assigned == k)
                else estimator.cluster_centers_[k]
                for k in (0, 1)
            ]
        )
        return dict(
            kind="cluster",
            estimator=estimator,
            centers=centers,
            positive_cluster=positive_cluster,
            distinct_clusters=int(len(np.unique(assigned))),
        )
    if method == "Isolation Forest":
        estimator = IsolationForest(
            n_estimators=100, contamination=parameter, random_state=42, n_jobs=1
        )
        estimator.fit(positives)
        return dict(kind="one_class", estimator=estimator)
    if method == "One-class SVM":
        estimator = OneClassSVM(nu=parameter, kernel="rbf", gamma="scale").fit(positives)
        return dict(kind="one_class", estimator=estimator)
    if method == "Two-stage PU":
        distances = mean_positive_distance(unlabeled, positives) if distances is None else distances
        reliable = distances >= np.percentile(distances, parameter)
        negatives = unlabeled[reliable]
        estimator = RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced", n_jobs=1
        )
        estimator.fit(
            np.vstack([positives, negatives]),
            np.r_[np.ones(len(positives)), np.zeros(len(negatives))],
        )
        return dict(kind="pu", estimator=estimator, reliable_negatives=int(len(negatives)))
    raise ValueError(method)


def predict_model(model, x):
    if model["kind"] == "cluster":
        distances = pairwise_distances(x, model["centers"])
        positive = model["positive_cluster"]
        total = distances.sum(axis=1)
        score = np.divide(
            distances[:, 1 - positive], total, out=np.full(len(x), 0.5), where=total > 0
        )
        # 按最近中心确定类别；等距时保持中心索引较小者，避免人为调整并列。
        prediction = (np.argmin(distances, axis=1) == positive).astype(int)
    elif model["kind"] == "one_class":
        score = model["estimator"].decision_function(x)
        prediction = (model["estimator"].predict(x) == 1).astype(int)
    else:
        score = model["estimator"].predict_proba(x)[:, list(model["estimator"].classes_).index(1)]
        prediction = (score > 0.5).astype(int)
    if not np.isfinite(score).all():
        raise ValueError("非有限分数")
    return np.asarray(score), np.asarray(prediction)


def tune(x, failing, validation_x, validation_y, method):
    if method not in GRIDS:
        return None, [], "not_required"
    if len(np.unique(validation_y)) != 2:
        return DEFAULTS[method], [], "single_validation_class_use_predeclared_default"
    records = []
    if method == "Isolation Forest":
        # contamination仅改变偏移量，不改变同一随机种子生成的树。
        estimator = IsolationForest(
            n_estimators=100, contamination="auto", random_state=42, n_jobs=1
        ).fit(x[failing])
        training_score, validation_score = estimator.score_samples(
            x[failing]
        ), estimator.score_samples(validation_x)
        for parameter in GRIDS[method]:
            prediction = validation_score >= np.percentile(training_score, 100 * parameter)
            records.append(
                dict(
                    parameter=parameter,
                    validation_f1=float(f1_score(validation_y, prediction, zero_division=0)),
                )
            )
    else:
        distances = (
            mean_positive_distance(x[~failing], x[failing]) if method == "Two-stage PU" else None
        )
        for parameter in GRIDS[method]:
            model = fit_model(x, failing, method, parameter, distances)
            _, prediction = predict_model(model, validation_x)
            records.append(
                dict(
                    parameter=parameter,
                    validation_f1=float(f1_score(validation_y, prediction, zero_division=0)),
                )
            )
    # 候选按预先列出的顺序打破并列，不查看评价结果。
    best = max(records, key=lambda r: r["validation_f1"])["parameter"]
    return best, records, "held_out_training_versions"

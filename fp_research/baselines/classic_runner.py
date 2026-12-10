"""对已生成的PULP特征执行五种经典分类器的固定版本五折比较。"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..evaluation.partitions import partitions
from ..evaluation.truth import ground_truth
from ..evaluation.metrics import classification
from ..io import digest, atomic_json
from .classic import METHODS, fit_model, predict_model, tune
from .classifier import load_features


def run(jobs, folders, output):
    threadpool_limits(limits=1)
    output = Path(output)
    if output.exists():
        raise ValueError("经典分类器输出目录已存在，请使用新运行名")
    splits, identities = partitions(jobs, folders)
    labels = {}
    for system, stratum in sorted({(j["system"], j["stratum"]) for j in jobs}):
        layer = Path(
            next(j["path"] for j in jobs if (j["system"], j["stratum"]) == (system, stratum))
        ).parent
        labels.update(
            {
                (r["system"], r["version"], r["configuration"]): r["label"]
                for r in ground_truth(layer.parent, {system: (layer.name,)})
            }
        )
    cache = {}

    def load(paths):
        matrices, masks, ids = [], [], []
        columns = None
        for path in paths:
            if path not in cache:
                cache[path] = load_features(path, "PULP")
            names, observed, frame = cache[path]
            if columns is not None and list(frame.columns) != columns:
                raise ValueError("特征列或顺序不一致")
            columns = list(frame.columns)
            matrices.append(frame.to_numpy())
            masks.extend(o == "F" for o in observed)
            ids.extend((*identities[path], n) for n in names)
        return np.concatenate(matrices), np.asarray(masks), ids

    output.mkdir(parents=True)
    rows = []
    strata = {(j["system"], j["version"]): j["stratum"] for j in jobs}
    for split, training, testing in splits:
        training = sorted(training, key=lambda p: identities[p][1])
        testing = sorted(testing, key=lambda p: identities[p][1])
        rng = np.random.default_rng(42 + int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        validation_ids = set(
            rng.permutation(len(training))[: max(1, int(np.ceil(0.2 * len(training))))]
        )
        inner = [p for i, p in enumerate(training) if i not in validation_ids]
        validation = [p for i, p in enumerate(training) if i in validation_ids]
        if not inner:
            raise ValueError("训练版本过少，不能独立划分验证集")
        x, failing, _ = load(training)
        ix, imask, _ = load(inner)
        vx, vm, vi = load(validation)
        vx = vx[~vm]
        vy = np.array([labels[k] for k, m in zip(vi, vm) if not m])
        tx, tm, ti = load(testing)
        chosen = [k for k, m in zip(ti, tm) if not m]
        receipts = []
        for method in METHODS:
            parameter, history, reason = tune(ix, imask, vx, vy, method)
            model = fit_model(x, failing, method, parameter)
            score, prediction = predict_model(model, tx[~tm])
            rows.extend(
                dict(
                    system=s,
                    version=v,
                    stratum=strata[s, v],
                    configuration=c,
                    method=method,
                    split=split,
                    score=float(a),
                    prediction=int(b),
                    status="scored",
                )
                for (s, v, c), a, b in zip(chosen, score, prediction)
            )
            receipts.append(
                dict(
                    method=method, parameter=parameter, selection=reason, validation_history=history
                )
            )
        atomic_json(
            output / (split + ".json"),
            dict(
                training=[identities[p] for p in training],
                validation=[identities[p] for p in validation],
                testing=[identities[p] for p in testing],
                inputs={
                    str(p / "PULP/features.csv"): digest(p / "PULP/features.csv")
                    for p in training + testing
                },
                methods=receipts,
            ),
        )
    data = pd.DataFrame(rows)
    if data.duplicated(["system", "version", "configuration", "method"]).any():
        raise ValueError("折外预测重复")
    data.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")

    data["label"] = [
        labels[s, v, c]
        for s, v, c in data[["system", "version", "configuration"]].itertuples(
            index=False, name=None
        )
    ]
    data.to_csv(output / "evaluated_predictions.csv", index=False, encoding="utf-8-sig")
    summary = [
        dict(method=m, **classification(f.label, f.prediction)) for m, f in data.groupby("method")
    ]
    pd.DataFrame(summary).to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    atomic_json(
        output / "completion.json",
        dict(
            status="complete",
            folds=len(splits),
            methods=METHODS,
            code_sha256=digest(Path(__file__)),
            artifacts={p.name: digest(p) for p in output.iterdir() if p.is_file()},
        ),
    )
    print("五种经典分类器完成：", output)

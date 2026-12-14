"""Grouped, nested cross-validation for elastic net, gradient boosting, and a small torch model."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bioumbrella.device import describe_device, get_device

LOGGER = logging.getLogger("bioumbrella.models")


@dataclass
class TrainConfig:
    outer_folds: int = 5
    inner_folds: int = 3
    alphas: tuple[float, ...] = (0.05, 0.3, 1.0)
    l1_ratios: tuple[float, ...] = (0.5, 0.85)
    logit_max_iter: int = 800
    gb_features: int = 400
    torch_features: int = 48
    torch_epochs: int = 30
    torch_hidden: int = 32
    torch_lr: float = 1e-3
    stability_draws: int = 20
    stability_fraction: float = 0.7
    stability_alpha: float = 0.2
    stability_l1_ratio: float = 0.7
    seed: int = 7
    model_names: tuple[str, ...] = ("elastic_net", "gradient_boosting", "multimodal")


@dataclass
class TrainResult:
    oof: pd.DataFrame
    stability: pd.DataFrame
    shap: pd.DataFrame
    coefficients: pd.DataFrame
    chosen_params: list[dict] = field(default_factory=list)
    device: str = "cpu"
    labs_used: list[str] = field(default_factory=list)
    elastic_net: Pipeline | None = None
    gradient_boosting: HistGradientBoostingClassifier | None = None
    torch_state: dict | None = None
    torch_genes: list[str] = field(default_factory=list)
    gb_genes: list[str] = field(default_factory=list)
    gene_names: list[str] = field(default_factory=list)


class MultiModalNet(torch.nn.Module):
    """Expression branch plus a clinical-lab branch, joined before a logit."""

    def __init__(self, n_genes: int, n_labs: int, hidden: int = 32):
        super().__init__()
        self.expression = torch.nn.Sequential(
            torch.nn.Linear(n_genes, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
        )
        self.labs = torch.nn.Sequential(
            torch.nn.Linear(n_labs, 8),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
        )
        self.head = torch.nn.Linear(hidden + 8, 1)

    def forward(self, expression: torch.Tensor, labs: torch.Tensor) -> torch.Tensor:
        hidden = torch.cat([self.expression(expression), self.labs(labs)], dim=1)
        return self.head(hidden).squeeze(-1)


def iter_grouped_folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int):
    """Yield train/test indices that never put one patient on both sides."""
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    class_counts = np.bincount(y)
    min_class = int(class_counts.min()) if len(class_counts) else 0
    n_splits = int(min(n_splits, n_groups, min_class))
    if n_splits < 2:
        raise ValueError(
            f"Need at least 2 groups in each class for grouped CV (groups={n_groups}, "
            f"min class={min_class})"
        )
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros((len(y), 1))
    for fold, (train_index, test_index) in enumerate(splitter.split(dummy, y, groups)):
        yield fold, train_index, test_index


def _make_logit(alpha: float, l1_ratio: float, max_iter: int, seed: int) -> LogisticRegression:
    """Elastic-net logistic regression across the sklearn C -> alpha rename."""
    import inspect

    parameters = inspect.signature(LogisticRegression.__init__).parameters
    kwargs = dict(
        solver="saga",
        l1_ratio=float(l1_ratio),
        class_weight="balanced",
        max_iter=int(max_iter),
        tol=1e-3,
        random_state=int(seed),
        n_jobs=-1,
    )
    if "alpha" in parameters:
        kwargs["alpha"] = float(alpha)
    else:
        kwargs["penalty"] = "elasticnet"
        kwargs["C"] = 1.0 / max(float(alpha), 1e-6)
    if "n_jobs" not in parameters:
        kwargs.pop("n_jobs")
    return LogisticRegression(**kwargs)


def _positive_probability(pipeline: Pipeline, features: np.ndarray) -> np.ndarray:
    classifier = pipeline.named_steps["clf"]
    probabilities = pipeline.predict_proba(features)
    classes = list(classifier.classes_)
    return probabilities[:, classes.index(1)]


def fit_predict_logit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float,
    l1_ratio: float,
    max_iter: int,
    seed: int,
) -> np.ndarray:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", _make_logit(alpha, l1_ratio, max_iter, seed)),
        ]
    )
    pipeline.fit(x_train, y_train.astype(int))
    return _positive_probability(pipeline, x_test)


def _logit_coefficients(
    x_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float,
    l1_ratio: float,
    max_iter: int,
    seed: int,
) -> np.ndarray:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", _make_logit(alpha, l1_ratio, max_iter, seed)),
        ]
    )
    pipeline.fit(x_train, y_train.astype(int))
    return pipeline.named_steps["clf"].coef_.ravel()


def select_logit_params(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    config: TrainConfig,
) -> tuple[float, float]:
    best = (config.alphas[0], config.l1_ratios[0])
    best_auc = -1.0
    try:
        folds = list(iter_grouped_folds(labels, groups, config.inner_folds, config.seed))
    except ValueError:
        return best
    for alpha in config.alphas:
        for l1_ratio in config.l1_ratios:
            scores = []
            for _, train_index, test_index in folds:
                y_train = labels[train_index]
                y_test = labels[test_index]
                if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                    continue
                predicted = fit_predict_logit(
                    features[train_index],
                    y_train,
                    features[test_index],
                    alpha,
                    l1_ratio,
                    config.logit_max_iter,
                    config.seed,
                )
                scores.append(roc_auc_score(y_test, predicted))
            if scores and float(np.mean(scores)) > best_auc:
                best_auc = float(np.mean(scores))
                best = (float(alpha), float(l1_ratio))
    return best


def _rank_genes_by_separation(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Absolute mean difference, a fast training-fold ranking. Higher is more separated."""
    scores = np.zeros(features.shape[1], dtype=float)
    positive = labels == 1
    negative = labels == 0
    if positive.sum() == 0 or negative.sum() == 0:
        return scores
    difference = features[positive].mean(axis=0) - features[negative].mean(axis=0)
    return np.abs(difference)


def _scale_pair(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(train, axis=0)
    std = np.nanstd(train, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return (train - mean) / std, (test - mean) / std, mean, std


def _torch_predict(
    model: MultiModalNet,
    expression: np.ndarray,
    labs: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(expression, dtype=torch.float32, device=device),
            torch.tensor(labs, dtype=torch.float32, device=device),
        )
        return torch.sigmoid(logits).detach().cpu().numpy()


def _fit_torch(
    x_train: np.ndarray,
    l_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None,
    l_val: np.ndarray | None,
    y_val: np.ndarray | None,
    epochs: int,
    hidden: int,
    learning_rate: float,
    seed: int,
) -> tuple[MultiModalNet, torch.device]:
    torch.manual_seed(seed)
    device = get_device()

    def train_on(device_used: torch.device) -> MultiModalNet:
        model = MultiModalNet(x_train.shape[1], l_train.shape[1], hidden=hidden).to(device_used)
        optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-3)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        xt = torch.tensor(x_train, dtype=torch.float32, device=device_used)
        lt = torch.tensor(l_train, dtype=torch.float32, device=device_used)
        yt = torch.tensor(y_train.astype(np.float32), dtype=torch.float32, device=device_used)
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_loss = float("inf")
        stale = 0
        for _ in range(epochs):
            model.train()
            optimiser.zero_grad()
            loss = loss_fn(model(xt, lt), yt)
            loss.backward()
            optimiser.step()
            if x_val is None or len(x_val) == 0 or len(np.unique(y_val)) < 1:
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                continue
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(
                    model(
                        torch.tensor(x_val, dtype=torch.float32, device=device_used),
                        torch.tensor(l_val, dtype=torch.float32, device=device_used),
                    ),
                    torch.tensor(y_val.astype(np.float32), dtype=torch.float32, device=device_used),
                ).item()
            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= 8:
                    break
        model.load_state_dict(best_state)
        return model

    try:
        return train_on(device), device
    except Exception:
        if device.type == "cpu":
            raise
        LOGGER.warning("MPS training failed; falling back to CPU")
        cpu = torch.device("cpu")
        return train_on(cpu), cpu


def _inner_validation(
    labels: np.ndarray, groups: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    try:
        folds = list(iter_grouped_folds(labels, groups, 5, seed))
    except ValueError:
        cut = max(1, int(round(0.8 * len(labels))))
        train = np.arange(cut)
        val = np.arange(cut, len(labels))
        if len(val) == 0:
            val = train[-1:]
            train = train[:-1]
        return train, val
    return folds[0][1], folds[0][2]


def _prepare_labs(labs: pd.DataFrame | None, index: pd.Index) -> tuple[np.ndarray, list[str]]:
    if labs is None or labs.empty:
        return np.zeros((len(index), 1), dtype=float), []
    aligned = labs.reindex(index)
    usable = [column for column in aligned.columns if aligned[column].notna().any()]
    if not usable:
        return np.zeros((len(index), 1), dtype=float), []
    values = aligned[usable].to_numpy(dtype=float)
    return values, usable


def _impute_labs(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    medians = np.nanmedian(train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    train = np.where(np.isfinite(train), train, medians)
    test = np.where(np.isfinite(test), test, medians)
    return train, test


def _fit_gbdt(x_train: np.ndarray, y_train: np.ndarray, params: dict, seed: int) -> HistGradientBoostingClassifier:
    # The sklearn default min_samples_leaf of 20 cannot split a fold of ~30 biopsies.
    leaf = max(2, min(20, int(len(y_train) // 5)))
    model = HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        max_iter=params.get("max_iter", 80),
        min_samples_leaf=leaf,
        l2_regularization=1.0,
        random_state=seed,
    )
    model.fit(x_train, y_train.astype(int))
    return model


def select_gbdt_params(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    config: TrainConfig,
) -> dict:
    grid = (
        {"learning_rate": 0.05, "max_depth": 3, "max_iter": 80},
        {"learning_rate": 0.1, "max_depth": 2, "max_iter": 80},
    )
    best = grid[0]
    best_auc = -1.0
    try:
        folds = list(iter_grouped_folds(labels, groups, config.inner_folds, config.seed + 1))
    except ValueError:
        return best
    for params in grid:
        scores = []
        for _, train_index, test_index in folds:
            if len(np.unique(labels[train_index])) < 2 or len(np.unique(labels[test_index])) < 2:
                continue
            model = _fit_gbdt(features[train_index], labels[train_index], params, config.seed)
            classes = list(model.classes_)
            predicted = model.predict_proba(features[test_index])[:, classes.index(1)]
            scores.append(roc_auc_score(labels[test_index], predicted))
        if scores and float(np.mean(scores)) > best_auc:
            best_auc = float(np.mean(scores))
            best = params
    return best


def stability_selection(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    genes: list[str],
    config: TrainConfig,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)
    unique_groups = np.unique(groups)
    frequency = np.zeros(features.shape[1], dtype=float)
    coefficient_sum = np.zeros(features.shape[1], dtype=float)
    used = 0
    draw_size = max(2, int(round(config.stability_fraction * len(unique_groups))))
    draw_size = min(draw_size, len(unique_groups))
    for _ in range(config.stability_draws):
        chosen = rng.choice(unique_groups, size=draw_size, replace=False)
        mask = np.isin(groups, chosen)
        if len(np.unique(labels[mask])) < 2 or mask.sum() < 4:
            continue
        coef = _logit_coefficients(
            features[mask],
            labels[mask],
            config.stability_alpha,
            config.stability_l1_ratio,
            config.logit_max_iter,
            config.seed,
        )
        frequency += (np.abs(coef) > 1e-8).astype(float)
        coefficient_sum += coef
        used += 1
    if used == 0:
        return pd.DataFrame(columns=["gene", "stability_frequency", "mean_coefficient"])
    return pd.DataFrame(
        {
            "gene": genes,
            "stability_frequency": frequency / used,
            "mean_coefficient": coefficient_sum / used,
        }
    )


def shap_values(model: HistGradientBoostingClassifier, features: np.ndarray, genes: list[str], seed: int) -> pd.DataFrame:
    import shap

    rng = np.random.default_rng(seed)
    take = np.arange(features.shape[0])
    if len(take) > 200:
        take = rng.choice(take, size=200, replace=False)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(features[take])
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    mean_abs = np.mean(np.abs(values), axis=0)
    return pd.DataFrame({"gene": genes, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )


def run_training(
    expression: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    labs: pd.DataFrame | None,
    config: TrainConfig,
) -> TrainResult:
    """Nested grouped CV. AUC inputs are out-of-fold; artefacts are full-data refits."""
    labels = labels.loc[expression.index].astype(int)
    groups = groups.loc[expression.index].astype(str)
    y = labels.to_numpy()
    group_values = groups.to_numpy()
    genes = expression.columns.astype(str).tolist()
    features = np.nan_to_num(expression.to_numpy(dtype=float), nan=0.0)
    lab_values, lab_names = _prepare_labs(labs, expression.index)
    oof = {
        name: np.full(len(y), np.nan)
        for name in config.model_names
    }
    fold_id = np.full(len(y), -1, dtype=int)
    chosen: list[dict] = []
    device_name = describe_device()

    for fold, train_index, test_index in iter_grouped_folds(y, group_values, config.outer_folds, config.seed):
        LOGGER.info(
            "outer fold %d: train %d, test %d", fold, len(train_index), len(test_index)
        )
        fold_id[test_index] = fold
        y_train = y[train_index]
        if "elastic_net" in config.model_names:
            alpha, l1_ratio = select_logit_params(features[train_index], y_train, group_values[train_index], config)
            chosen.append({"fold": fold, "alpha": alpha, "l1_ratio": l1_ratio})
            oof["elastic_net"][test_index] = fit_predict_logit(
                features[train_index],
                y_train,
                features[test_index],
                alpha,
                l1_ratio,
                config.logit_max_iter,
                config.seed,
            )
        ranking = _rank_genes_by_separation(features[train_index], y_train)
        if "gradient_boosting" in config.model_names:
            # Keep the tree model narrower than the sample count. Hundreds of
            # genes on a few dozen biopsies fit noise and the out-of-fold AUC collapses.
            k = min(config.gb_features, features.shape[1], max(10, len(train_index) // 2))
            selected = np.argsort(-ranking)[:k]
            params = select_gbdt_params(
                features[np.ix_(train_index, selected)],
                y_train,
                group_values[train_index],
                config,
            )
            model = _fit_gbdt(
                features[np.ix_(train_index, selected)], y_train, params, config.seed
            )
            classes = list(model.classes_)
            oof["gradient_boosting"][test_index] = model.predict_proba(
                features[np.ix_(test_index, selected)]
            )[:, classes.index(1)]
        if "multimodal" in config.model_names:
            k = min(config.torch_features, features.shape[1])
            selected = np.argsort(-ranking)[:k]
            inner_train, inner_val = _inner_validation(
                y_train, group_values[train_index], config.seed + fold
            )
            tr = train_index[inner_train]
            va = train_index[inner_val]
            gene_mean = features[train_index][:, selected].mean(axis=0)
            gene_std = features[train_index][:, selected].std(axis=0)
            gene_std = np.where((gene_std < 1e-6) | ~np.isfinite(gene_std), 1.0, gene_std)

            def scale_genes(index: np.ndarray) -> np.ndarray:
                return (features[np.ix_(index, selected)] - gene_mean) / gene_std

            medians = np.nanmedian(lab_values[train_index], axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0)

            def filled_labs(index: np.ndarray) -> np.ndarray:
                block = lab_values[index].copy()
                return np.where(np.isfinite(block), block, medians)

            lab_mean = filled_labs(train_index).mean(axis=0)
            lab_std = filled_labs(train_index).std(axis=0)
            lab_std = np.where((lab_std < 1e-6) | ~np.isfinite(lab_std), 1.0, lab_std)

            def scale_labs(index: np.ndarray) -> np.ndarray:
                return (filled_labs(index) - lab_mean) / lab_std

            model, device = _fit_torch(
                scale_genes(tr),
                scale_labs(tr),
                y[tr],
                scale_genes(va),
                scale_labs(va),
                y[va],
                config.torch_epochs,
                config.torch_hidden,
                config.torch_lr,
                config.seed + fold,
            )
            device_name = describe_device(device)
            oof["multimodal"][test_index] = _torch_predict(
                model, scale_genes(test_index), scale_labs(test_index), device
            )

    oof_frame = pd.DataFrame(
        {
            "sample_id": expression.index.astype(str),
            "patient_id": group_values,
            "label": y,
            "fold": fold_id,
        }
    )
    for name, values in oof.items():
        oof_frame[f"p_{name}"] = values

    # Full-data refits for artefacts and explanations. Metrics stay on the OOF columns.
    alpha, l1_ratio = select_logit_params(features, y, group_values, config)
    elastic = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", _make_logit(alpha, l1_ratio, config.logit_max_iter, config.seed)),
        ]
    )
    elastic.fit(features, y)
    coefficients = pd.DataFrame(
        {"gene": genes, "coefficient": elastic.named_steps["clf"].coef_.ravel()}
    )
    stability = stability_selection(features, y, group_values, genes, config)

    ranking = _rank_genes_by_separation(features, y)
    k_gb = min(config.gb_features, features.shape[1], max(10, len(y) // 2))
    gb_index = np.argsort(-ranking)[:k_gb]
    gb_genes = [genes[i] for i in gb_index]
    gb_params = select_gbdt_params(features[:, gb_index], y, group_values, config)
    gbdt = _fit_gbdt(features[:, gb_index], y, gb_params, config.seed)
    shap_frame = shap_values(gbdt, features[:, gb_index], gb_genes, config.seed)

    k_torch = min(config.torch_features, features.shape[1])
    torch_index = np.argsort(-ranking)[:k_torch]
    torch_genes = [genes[i] for i in torch_index]
    inner_train, inner_val = _inner_validation(y, group_values, config.seed)
    gene_mean = features[:, torch_index].mean(axis=0)
    gene_std = features[:, torch_index].std(axis=0)
    gene_std = np.where(gene_std < 1e-6, 1.0, gene_std)
    scaled_genes = (features[:, torch_index] - gene_mean) / gene_std
    lab_filled, _ = _impute_labs(lab_values, lab_values)
    lab_mean = np.nanmean(lab_filled, axis=0)
    lab_std = np.nanstd(lab_filled, axis=0)
    lab_std = np.where(lab_std < 1e-6, 1.0, lab_std)
    scaled_labs = (lab_filled - lab_mean) / lab_std
    torch_model, device = _fit_torch(
        scaled_genes[inner_train],
        scaled_labs[inner_train],
        y[inner_train],
        scaled_genes[inner_val],
        scaled_labs[inner_val],
        y[inner_val],
        config.torch_epochs,
        config.torch_hidden,
        config.torch_lr,
        config.seed,
    )
    device_name = describe_device(device)
    torch_state = {
        "state_dict": {key: value.detach().cpu() for key, value in torch_model.state_dict().items()},
        "genes": torch_genes,
        "labs": lab_names,
        "n_labs_input": int(scaled_labs.shape[1]),
        "hidden": config.torch_hidden,
        "gene_mean": gene_mean,
        "gene_std": gene_std,
        "lab_mean": lab_mean,
        "lab_std": lab_std,
        "device": device_name,
    }
    return TrainResult(
        oof=oof_frame,
        stability=stability,
        shap=shap_frame,
        coefficients=coefficients,
        chosen_params=chosen,
        device=device_name,
        labs_used=lab_names,
        elastic_net=elastic,
        gradient_boosting=gbdt,
        torch_state=torch_state,
        torch_genes=torch_genes,
        gb_genes=gb_genes,
        gene_names=genes,
    )


def predict_trained(
    result: TrainResult,
    expression: pd.DataFrame,
    labs: pd.DataFrame | None,
) -> pd.DataFrame:
    """Score a new cohort with the full-data refit stored on ``result``."""
    index = expression.index
    matrix = np.nan_to_num(expression.reindex(columns=result.gene_names).to_numpy(dtype=float), nan=0.0)
    scored = pd.DataFrame({"sample_id": index.astype(str)}, index=index)
    if result.elastic_net is not None:
        scored["p_elastic_net"] = _positive_probability(result.elastic_net, matrix)
    if result.gradient_boosting is not None:
        gb_matrix = np.nan_to_num(
            expression.reindex(columns=result.gb_genes).to_numpy(dtype=float), nan=0.0
        )
        classes = list(result.gradient_boosting.classes_)
        scored["p_gradient_boosting"] = result.gradient_boosting.predict_proba(gb_matrix)[
            :, classes.index(1)
        ]
    state = result.torch_state
    if state is not None:
        gene_matrix = np.nan_to_num(
            expression.reindex(columns=state["genes"]).to_numpy(dtype=float), nan=0.0
        )
        gene_matrix = (gene_matrix - state["gene_mean"]) / state["gene_std"]
        lab_values, _ = _prepare_labs(labs, index)
        if state["labs"] and labs is not None:
            lab_values = labs.reindex(index=index, columns=state["labs"]).to_numpy(dtype=float)
        width = int(state["n_labs_input"])
        if lab_values.shape[1] != width:
            fixed = np.zeros((len(index), width), dtype=float)
            copy = min(width, lab_values.shape[1])
            fixed[:, :copy] = lab_values[:, :copy]
            lab_values = fixed
        lab_values = np.where(np.isfinite(lab_values), lab_values, state["lab_mean"])
        lab_values = (lab_values - state["lab_mean"]) / state["lab_std"]
        network = MultiModalNet(len(state["genes"]), width, hidden=int(state["hidden"]))
        network.load_state_dict(state["state_dict"])
        device = get_device()
        try:
            scored["p_multimodal"] = _torch_predict(network.to(device), gene_matrix, lab_values, device)
        except Exception:
            device = torch.device("cpu")
            scored["p_multimodal"] = _torch_predict(network.to(device), gene_matrix, lab_values, device)
    return scored

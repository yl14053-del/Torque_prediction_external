"""Small, config-grouped linear probes; independent of the torque training code."""

import numpy as np


ALPHAS = np.logspace(-3, 5, 17)


def ridge_maps(train, query, alphas=ALPHAS):
    """Linear maps from training labels to predictions, with train-only scaling.

    Objective: sum_i (y_i - intercept - z_i @ w)^2 + alpha * ||w||^2.
    Input columns with training std < 1e-8 get scale 1. No target clipping.
    """
    train, query = np.asarray(train, float), np.asarray(query, float)
    mean, scale = train.mean(0), train.std(0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    z = (train - mean) / scale
    q = (query - mean) / scale
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    maps = np.einsum("qd,ad,nd->aqn", q @ vt.T,
                     s[None] / (s[None] ** 2 + np.asarray(alphas)[:, None]), u)
    # Center y without making its mean a penalized coefficient.
    maps -= maps.mean(-1, keepdims=True)
    return maps + 1.0 / len(train)


class GroupedProbe:
    """One ridge per output, one shared alpha selected for a parameter family.

    x: [record, output, feature], y: [record, output]. All records of a
    configuration stay together. The loader supplies the same number of
    calibration types per training configuration, so each config weighs equally.
    """

    def __init__(self, x, groups, query, alphas=ALPHAS):
        self.alphas = np.asarray(alphas)
        self.groups = np.asarray(groups)
        self.unique = np.unique(groups)
        if len(self.unique) < 3:
            raise ValueError("need at least three training configurations for grouped tuning")
        counts = [np.sum(self.groups == g) for g in self.unique]
        if len(set(counts)) != 1:
            raise ValueError("training configurations must have equal record counts")
        self.cv = []
        for group in self.unique:
            fit, test = np.flatnonzero(self.groups != group), np.flatnonzero(self.groups == group)
            maps = np.stack([ridge_maps(x[fit, h], x[test, h], alphas)
                             for h in range(x.shape[1])], axis=1)
            self.cv.append((fit, test, maps))
        self.final = np.stack([ridge_maps(x[:, h], query[:, h], alphas)
                               for h in range(x.shape[1])], axis=1)

    def fit_predict(self, y):
        """Never receives query labels. CV MAE is scaled per output on each fit fold."""
        losses = []
        oof = np.empty((len(self.alphas), *y.shape))
        for fit, test, maps in self.cv:
            predictions = np.einsum("ahqn,nh->aqh", maps, y[fit])
            # Each config supplies repeated measurements, not independent labels.
            scale = y[fit].std(0)
            scale = np.where(scale < 1e-12, 1.0, scale)
            losses.append((np.abs(predictions - y[test]) / scale).mean((1, 2)))
            oof[:, test] = predictions
        scores = np.mean(losses, axis=0)
        selected = int(np.argmin(scores))
        predictions = np.einsum("hqn,nh->qh", self.final[selected], y)
        return predictions, {
            "alpha": float(self.alphas[selected]),
            "alphas": self.alphas.tolist(),
            "group_cv_scaled_mae": scores.tolist(),
            "selected_cv_predictions": oof[selected].tolist(),
            "cv_note": "Tuning diagnostic only: encoder saw these configs; alpha selected on these folds.",
        }


def metrics(y, prediction, groups):
    """Config-balanced errors, before averaging repeated predictions.

    R2 is separately computed from config-mean predictions, per output, and is
    undefined with only one config. Joints never form the R2 sample dimension.
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    mae, mse, truths, means, spreads = [], [], [], [], []
    per_config = {}
    for group in unique:
        mask = groups == group
        if not np.allclose(y[mask], y[mask][0], atol=1e-10, rtol=0):
            raise ValueError(f"inconsistent physical labels within config {group}")
        error = prediction[mask] - y[mask]
        mae.append(np.abs(error).mean(0))
        mse.append((error ** 2).mean(0))
        truths.append(y[mask][0])
        means.append(prediction[mask].mean(0))
        spreads.append(prediction[mask].std(0))
        per_config[str(group)] = dict(records=int(mask.sum()), truth=truths[-1].tolist(),
                                     prediction_mean=means[-1].tolist(),
                                     prediction_std=spreads[-1].tolist(), mae=mae[-1].tolist())
    truths, means = np.asarray(truths), np.asarray(means)
    denom = ((truths - truths.mean(0)) ** 2).sum(0)
    r2 = [float(1 - ((means[:, h] - truths[:, h]) ** 2).sum() / d)
          if len(unique) >= 2 and d > 1e-12 else None for h, d in enumerate(denom)]
    return dict(configs=len(unique), records=len(y), mae=float(np.mean(mae)),
                mae_per_output=np.mean(mae, axis=0).tolist(),
                rmse=float(np.sqrt(np.mean(mse))),
                config_mean_r2_per_output=r2,
                mean_within_config_prediction_std=np.mean(spreads, axis=0).tolist(),
                per_config=per_config)

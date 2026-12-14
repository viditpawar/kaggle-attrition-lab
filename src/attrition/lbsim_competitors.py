"""Rounded public-score likelihood and conditional private draws for lbsim."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtr, ndtri, roots_legendre

SCORE_STEP = 1e-5


def score_ticks(scores: np.ndarray | float) -> np.ndarray:
    return np.rint(np.asarray(scores) / SCORE_STEP).astype(int)


def row_quantile(cdf: np.ndarray, rows: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Invert several discrete CDFs at once, with one unit interval per CDF."""
    bases = np.arange(len(cdf))
    bins = np.searchsorted((cdf + bases[:, None]).ravel(), rows + probabilities, side="right")
    return (bins - rows * cdf.shape[1]).clip(0, cdf.shape[1] - 1)


@dataclass(frozen=True)
class PublicModel:
    sigma_pub: float
    loading: float  # amplitude of the shared anchor/bank error, on both splits
    trial_corr: float  # within-team correlation in the remaining split error
    tuned_fraction: float
    trials: int  # upper trial count for a tuned team
    trial_sd: float  # true AUC spread among a team's trials

    @property
    def team_sd(self) -> float:
        return self.sigma_pub * np.sqrt((1 - self.loading**2) * self.trial_corr)

    @property
    def trial_noise_sd(self) -> float:
        return self.sigma_pub * np.sqrt((1 - self.loading**2) * (1 - self.trial_corr))

    @property
    def public_trial_sd(self) -> float:
        return float(np.hypot(self.trial_sd, self.trial_noise_sd))

    def likelihood(self) -> RoundedLikelihood:
        """Integrate P(display tick | strength, selected trial) over the trial maximum."""
        if not (np.isfinite([self.sigma_pub, self.trial_sd]).all() and self.sigma_pub > 0
                and 0 <= self.loading < 1 and 0 < self.trial_corr < 1 and self.trial_sd >= 0
                and 0 <= self.tuned_fraction <= 1 and self.trials >= 1):
            raise ValueError(f"invalid public model: {self}")
        nodes, weights = roots_legendre(128)
        quantiles = (nodes + 1) / 2
        # Untuned teams expose one file. Tuned teams have a 50/50 mix of two
        # trial counts. Conditional on the team error, the maximum has CDF Phi(x)**T.
        counts = np.array([1, max(1, self.trials // 2), self.trials])
        shares = np.array([1 - self.tuned_fraction, self.tuned_fraction / 2, self.tuned_fraction / 2])
        selected = self.public_trial_sd * ndtri(quantiles[None, :] ** (1 / counts[:, None]))
        radius = int(np.ceil((np.abs(selected).max() + 8 * self.team_sd) / SCORE_STEP))
        edges = (np.arange(-radius, radius + 2) - 0.5) * SCORE_STEP
        upper = (edges[None, :, None] - selected[:, None, :]) / self.team_sd
        by_trial = np.maximum(np.diff(ndtr(upper), axis=1), 0) * (weights / 2)
        by_trial *= shares[:, None, None]
        return RoundedLikelihood(radius, selected, counts, by_trial)


@dataclass(frozen=True)
class RoundedLikelihood:
    radius: int
    selected: np.ndarray
    counts: np.ndarray
    by_trial: np.ndarray  # trial-count class × displayed residual tick × quadrature node

    @property
    def mass(self) -> np.ndarray:
        return self.by_trial.sum(axis=(0, 2))

    def selected_trials(self, offsets: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        # Draw a trial count and its selected public score conditional on the rounded residual.
        weights = self.by_trial.transpose(1, 0, 2).reshape(2 * self.radius + 1, -1)
        cdf = weights.cumsum(axis=1)
        np.divide(cdf, cdf[:, -1:], out=cdf, where=cdf[:, -1:] > 0)
        index = row_quantile(cdf, offsets + self.radius, rng.random(offsets.shape))
        return self.selected.ravel()[index], self.counts[index // self.selected.shape[1]]


@dataclass(frozen=True)
class CalibratedBoard:
    first_strength: int
    prior: np.ndarray
    likelihood: RoundedLikelihood
    diagnostics: dict

    def predictive(self) -> tuple[np.ndarray, np.ndarray]:
        mass = fftconvolve(self.prior, self.likelihood.mass).clip(0)
        ticks = self.first_strength - self.likelihood.radius + np.arange(len(mass))
        return ticks, mass / mass.sum()

    def posterior(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # A rounded observed score maps each residual tick to one possible latent team strength.
        offsets = np.arange(-self.likelihood.radius, self.likelihood.radius + 1)
        index = scores[:, None] - offsets - self.first_strength
        mask = (index >= 0) & (index < len(self.prior))
        mass = np.where(mask, self.prior[index.clip(0, len(self.prior) - 1)], 0) * self.likelihood.mass
        cdf = mass.cumsum(axis=1)
        if np.any(cdf[:, -1] <= 0):
            raise ValueError("public score outside calibration support")
        return offsets, cdf / cdf[:, -1:]


def calibrate(scores: np.ndarray, cutoff: int, model: PublicModel,
              copies: np.ndarray | None = None, *, focus_cutoff: int | None = None) -> CalibratedBoard:
    """Fit a grid prior by matching the rounded histogram and its left-censored count.

    The fitted location absorbs the snapshot's common public shift. Private draws undo
    that shift explicitly. Fixed EM iterations regularize an ill-conditioned deconvolution.
    Copies share a modeled team's file. Their known public scores enter fit diagnostics
    without treating duplicate files as independent evidence for the strength prior.
    """
    visible = scores[scores >= cutoff]
    if not len(visible):
        raise ValueError("empty calibration window")
    likelihood = model.likelihood()
    kernel, radius = likelihood.mass, likelihood.radius
    first = cutoff - 2 * radius
    last = int(visible.max()) + radius
    prior = np.full(last - first + 1, 1 / (last - first + 1))
    first_public = first - radius
    cutoff_index = cutoff - first_public
    observed = np.bincount(visible - first_public, minlength=len(prior) + 2 * radius)
    censored = len(scores) - len(visible)
    for _ in range(160):
        predicted = fftconvolve(prior, kernel).clip(0)
        ratio = observed / np.maximum(predicted, 1e-100)
        ratio[:cutoff_index] = censored / max(predicted[:cutoff_index].sum(), 1e-100)
        prior *= fftconvolve(ratio, kernel[::-1], mode="valid").clip(0)
        prior /= prior.sum()

    board = CalibratedBoard(first, prior, likelihood, {})
    ticks, mass = board.predictive()
    n_copies = 0 if copies is None else len(copies)
    if n_copies:
        copy_counts = np.bincount((copies - first_public).clip(0), minlength=len(mass))
        mass = (len(scores) * mass + copy_counts) / (len(scores) + n_copies)
        visible = np.r_[visible, copies[copies >= cutoff]]
        observed += copy_counts
        censored += int((copies < cutoff).sum())
    observed_cdf = (censored + observed[cutoff_index:].cumsum()) / (len(scores) + n_copies)
    fitted_cdf = mass.cumsum()[cutoff_index:]
    in_window = ticks >= cutoff
    window_mass = mass[in_window].sum()
    conditional_cdf = mass[in_window].cumsum() / window_mass
    focus = (ticks >= focus_cutoff) if focus_cutoff is not None else in_window
    focus_observed = observed[focus].cumsum()
    focus_fitted = mass[focus].cumsum()
    quantiles = np.array([0.1, 0.5, 0.9, 0.99])
    observed_quantiles = np.quantile(visible, quantiles, method="inverted_cdf")
    fitted_quantiles = ticks[in_window][np.searchsorted(conditional_cdf, quantiles)]
    diagnostics = {
        "n_in_window": len(visible),
        "n_below_window": censored,
        "n_copies": n_copies,
        "fitted_fraction_in_window": float(window_mass),
        "max_cdf_error": float(np.max(np.abs(fitted_cdf - observed_cdf))),
        "focus_cutoff_gap": float(ticks[focus][0] * SCORE_STEP) if focus.any() else None,
        "focus_max_cdf_error": float(np.max(np.abs(focus_fitted / focus_fitted[-1]
                                                  - focus_observed / focus_observed[-1])))
        if focus.any() and focus_observed[-1] and focus_fitted[-1] else None,
        "quantile_levels": quantiles.tolist(),
        "observed_gap_quantiles": (observed_quantiles * SCORE_STEP).tolist(),
        "fitted_gap_quantiles": (fitted_quantiles * SCORE_STEP).tolist(),
    }
    return CalibratedBoard(first, prior, likelihood, diagnostics)


def private_trials(public: np.ndarray, counts: np.ndarray, model: PublicModel, scale: float,
                   final_pick: str, picks: int, rng: np.random.Generator, *, cv_sd: float = 0) -> np.ndarray:
    """Draw remaining trials given the observed maximum, then score the chosen files privately."""
    picks = min(picks, model.trials)
    shape = (*public.shape, model.trials)
    scores = np.empty(shape)
    scores[..., 0] = public
    # For a tuned team, the other public scores are iid normals truncated above at the maximum.
    probs = rng.random((*public.shape, model.trials - 1)) * ndtr(public / model.public_trial_sd)[..., None]
    scores[..., 1:] = model.public_trial_sd * ndtri(probs.clip(np.finfo(float).tiny))
    # Gaussian conditioning of true trial quality given its public score.
    weight = (model.trial_sd / model.public_trial_sd)**2
    truth = weight * scores + model.trial_sd * np.sqrt(1 - weight) * rng.standard_normal(shape)
    cv = truth + cv_sd * rng.standard_normal(shape)
    eligible = np.arange(model.trials) < counts[..., None]
    criterion = np.where(eligible, scores if final_pick == "public" else cv, -np.inf)
    indices = np.argpartition(criterion, -picks, axis=-1)[..., -picks:]
    private = truth + model.trial_noise_sd * scale * rng.standard_normal(shape)
    finalists = np.take_along_axis(private, indices, axis=-1)
    return np.where(indices < counts[..., None], finalists, -np.inf).max(axis=-1)


def private_competitors(board: CalibratedBoard, model: PublicModel, scores: np.ndarray,
                        public_anchor: np.ndarray, private_anchor: np.ndarray, *, scale: float,
                        split_corr: float, final_pick: str, picks: int, late_count: int,
                        late_cutoff: int, seed: int, cv_sd: float = 0) -> np.ndarray:
    """Private gaps vs our anchor in each paired draw, including optional new contenders."""
    bank_rng, current_rng, late_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    bank_public, bank_innovation = bank_rng.standard_normal((2, len(public_anchor)))
    bank_private = split_corr * bank_public + np.sqrt(1 - split_corr**2) * bank_innovation
    # An anchor shift enters every relative error with a minus sign. The bank factor
    # is shared by the modeled field. Using the paired anchors preserves dependence
    # with candidate gaps within each split, including the finite sampling case.
    sd = model.sigma_pub * model.loading / np.sqrt(2)
    shared_public = sd * (bank_public - public_anchor)
    shared_private = sd * scale * (bank_private - private_anchor)
    def draw_teams(ticks: np.ndarray, count: int, rng: np.random.Generator,
                   weights: np.ndarray | None = None) -> np.ndarray:
        unique_scores, score_rows = np.unique(ticks, return_inverse=True)
        offsets, cdf = board.posterior(unique_scores)
        out = np.empty((len(public_anchor), count))
        for start in range(0, len(out), 128):
            block = out[start:start + 128]
            rows = np.broadcast_to(score_rows, block.shape) if weights is None else rng.choice(
                score_rows, block.shape, p=weights)
            residual = offsets[row_quantile(cdf, rows, rng.random(block.shape))]
            selected, counts = board.likelihood.selected_trials(residual, rng)
            trial = private_trials(selected, counts, model, scale, final_pick, picks, rng, cv_sd=cv_sd)
            strength = (unique_scores[rows] - residual) * SCORE_STEP
            private_team = model.team_sd * scale * rng.standard_normal(block.shape)
            block[:] = strength + trial + private_team
        return out

    current = draw_teams(scores, len(scores), current_rng)
    if late_count:
        public_ticks, mass = board.predictive()
        eligible = (public_ticks >= late_cutoff) & (mass > 1e-14)
        late_mass = mass[eligible]
        if not len(late_mass):
            raise ValueError("no fitted mass within late entrant window")
        late = draw_teams(public_ticks[eligible], late_count, late_rng, late_mass / late_mass.sum())
        current = np.concatenate((current, late), axis=1)
    return current + (shared_private - shared_public)[:, None]

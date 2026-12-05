"""Forward-only analytic editors for the Qwen3 reasoning-closure token."""

import importlib.abc
import multiprocessing
import sys

import numpy as np


def _unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Diagnostic states provide no editable direction")
    return vector / norm


def _basis(centered, rank, variance):
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    if not len(singular) or singular[0] == 0:
        return np.empty((centered.shape[1], 0))
    nonzero = int(np.count_nonzero(singular > singular[0] * 1e-12))
    if rank is None:
        rank = np.searchsorted(np.cumsum(singular**2) / np.sum(singular**2), variance) + 1
    return vectors[:min(rank, nonzero), :].T


def _solve(matrix, rhs):
    try:
        from scipy.linalg import cho_factor, cho_solve
    except ImportError:
        chol = np.linalg.cholesky(matrix)
        return np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
    return cho_solve(cho_factor(matrix, check_finite=True), rhs, check_finite=True)


def protected_fishergate(covariance, delta, keep):
    covariance = np.asarray(covariance, dtype=np.float64)
    delta, keep = np.asarray(delta, dtype=np.float64), np.asarray(keep, dtype=np.float64)
    inverse_delta = _solve(covariance, delta)
    if keep.shape[1]:
        inverse_keep = _solve(covariance, keep)
        gram = keep.T @ inverse_keep
        inverse_delta -= inverse_keep @ _solve((gram + gram.T) / 2, keep.T @ inverse_delta)
    direction = _unit(inverse_delta)
    error = float(np.max(np.abs(keep.T @ direction), initial=0))
    if error >= 1e-7:
        raise ArithmeticError(f"Protected subspace residual {error:g} exceeds tolerance")
    return direction


def collect_phases(traces, close_token, open_token):
    buckets = {key: [] for key in ("start", "mid", "tail", "post")}
    gaps = []
    for trace in traces:
        tokens = trace.tokens
        hidden = np.asarray(trace.hidden, dtype=np.float64)
        start = tokens.index(open_token) + 1 if open_token in tokens else 0
        end = tokens.index(close_token, start) if close_token in tokens[start:] else len(tokens)
        count = end - start
        if count < 4:
            continue
        q1 = start + max(1, count // 4)
        q3 = start + max(2, (3 * count) // 4)
        buckets["start"].extend(hidden[start:q1])
        if end < len(tokens):
            buckets["mid"].extend(hidden[q1:q3])
        if trace.hit_max_tokens or trace.loop or end < len(tokens):
            buckets["tail"].extend(hidden[q3:end])
            gaps.extend(trace.logit_gaps[q3:end])
        if end < len(tokens):
            buckets["post"].extend(hidden[end + 1:])
    if any(not rows for rows in buckets.values()) or not gaps:
        raise ValueError("Insufficient reasoning-phase coverage to fit the analytic editors")
    return {key: np.asarray(rows, dtype=np.float64) for key, rows in buckets.items()}, np.array(gaps)


def fit_editor(phases, gaps, method, rank=None, variance=0.95, beta=0.72, multiplier=1.05):
    start, mid, tail, post = (np.asarray(phases[key], dtype=np.float64)
                              for key in ("start", "mid", "tail", "post"))
    if rank is not None and rank < 0 or not 0 < variance <= 1 or multiplier <= 0:
        raise ValueError("Invalid analytic solver configuration")
    normal = np.vstack((start, mid, post))
    keep = _basis(normal - normal.mean(axis=0), rank, variance)
    mu_tail = tail.mean(axis=0)
    neg = np.vstack((start, post))
    delta = mu_tail - neg.mean(axis=0)

    if method == "orthgate":
        direction = _unit(mu_tail - keep @ (keep.T @ mu_tail))
        normal_means = _basis(np.vstack((start.mean(axis=0), mid.mean(axis=0))), 2, 1.0)
        mu_post = post.mean(axis=0)
        post_perp = mu_post - normal_means @ (normal_means.T @ mu_post)
        if np.linalg.norm(post_perp) > 1e-12:
            direction = direction - beta * _unit(post_perp)
    elif method in ("fisher_lda", "ridge", "protected_fishergate"):
        if method == "ridge":
            samples = np.vstack((tail, neg))
            centered = samples - samples.mean(axis=0)
            denominator = max(1, len(centered) - 1)
        else:
            centered = np.vstack((tail - mu_tail, neg - neg.mean(axis=0)))
            denominator = max(1, len(centered) - 2)
        cov = centered.T @ centered / denominator
        cov.flat[::cov.shape[0] + 1] += max(0.1 * np.trace(cov) / cov.shape[0], 1e-12)
        direction = (protected_fishergate(cov, delta, keep) if method == "protected_fishergate"
                     else _unit(_solve(cov, delta)))
    else:
        raise ValueError(f"Unknown analytic editor {method}")

    projection = float(mu_tail @ direction)
    if projection < 0:
        direction, projection = -direction, -projection
    if not np.isfinite(projection) or projection <= 1e-12:
        raise ValueError("Direction cannot increase tail closure logits")
    gamma = multiplier * max(0.0, float(np.percentile(gaps, 3))) / projection
    error = float(np.max(np.abs(keep.T @ direction), initial=0))
    return direction, gamma, error


class _NoGradImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"mlx", "torch", "jax", "optax", "tensorflow", "autograd"}:
            raise ImportError("Autograd modules are disabled in the forward-only worker")
        return None


def _solve_worker(channel, args):
    sys.meta_path.insert(0, _NoGradImports())
    try:
        channel.send((None, fit_editor(*args)))
    except Exception as exc:
        channel.send((f"{type(exc).__name__}: {exc}", None))
    finally:
        channel.close()


def fit_isolated(phases, gaps, method, rank=None, variance=0.95, beta=0.72, multiplier=1.05, timeout=90):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_solve_worker, args=(
        child, (phases, gaps, method, rank, variance, beta, multiplier),
    ), daemon=True)
    process.start()
    child.close()
    try:
        if not parent.poll(timeout):
            raise TimeoutError("Analytic solver exceeded its time limit")
        error, result = parent.recv()
        if error:
            raise ValueError(error)
        return result
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
        process.join()

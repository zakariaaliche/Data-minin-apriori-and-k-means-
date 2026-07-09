"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         BREADBASKET K-MEANS CLUSTERING — ENHANCED & DOCUMENTED              ║
║                                                                              ║
║  Dataset : BreadBasket.csv                                                   ║
║  Columns : Transaction | Item | date_time | period_day | weekday_weekend     ║
║                                                                              ║
║  What this script does:                                                      ║
║    1. Loads bakery transaction data                                          ║
║    2. Engineers rich features per transaction                                ║
║    3. Clusters transactions using TWO K-Means variants:                      ║
║         • NumericalKMeans  — classic K-Means++ with multiple restarts        ║
║         • DensityKMeans    — density-aware variant for high-overlap data     ║
║    4. Evaluates quality with Elbow + Silhouette methods                      ║
║    5. Produces a 2×3 visualization panel                                     ║
║                                                                              ║
║  IMPROVEMENTS OVER ORIGINAL:                                                 ║
║    ✅ NaN probability crash fixed (K-Means++ init)                           ║
║    ✅ Empty cluster recovery                                                  ║
║    ✅ Duplicate row detection & zero-variance feature removal                ║
║    ✅ Density computation optimised for 9K+ transactions                     ║
║    ✅ Every line documented with purpose & reasoning                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np          # Numerical arrays, math operations
import pandas as pd         # Data loading and manipulation (DataFrames)
import matplotlib.pyplot as plt  # Plotting & visualization
from collections import Counter  # Counting item frequencies (utility)
import warnings
warnings.filterwarnings('ignore')   # Suppress sklearn/numpy deprecation noise


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 0 — SHARED UTILITY FUNCTIONS
#  These are reused by BOTH clustering algorithms below.
# ─────────────────────────────────────────────────────────────────────────────

def euclidean_distance(a, b):
    """
    Compute the straight-line (Euclidean) distance between two N-dim points.

    Formula: sqrt( sum( (a_i - b_i)^2 ) )

    Parameters
    ----------
    a, b : np.ndarray — two points of the same dimension

    Returns
    -------
    float — the distance between a and b

    Why: K-Means needs distances to decide which centroid is "closest".
    """
    return np.sqrt(np.sum((a - b) ** 2))


def assign_clusters(X, centroids):
    """
    Assign every data point to its nearest centroid (standard step in K-Means).

    For each point in X we compute its distance to every centroid and pick
    the index of the minimum distance — that becomes the cluster label.

    Parameters
    ----------
    X         : np.ndarray, shape (n_samples, n_features)
    centroids : np.ndarray, shape (K, n_features)

    Returns
    -------
    labels : np.ndarray of int, shape (n_samples,)
             labels[i] = index of the closest centroid for point i

    Why: This is the "Assignment" step of the classic K-Means EM loop.
    """
    labels = np.array([
        # For each point, find the centroid index with minimum distance
        np.argmin([euclidean_distance(point, c) for c in centroids])
        for point in X
    ])
    return labels


def compute_inertia(X, labels, centroids):
    """
    Compute Within-Cluster Sum of Squares (WCSS), also called "inertia".

    For each cluster k:  inertia_k = sum of squared distances from every
    point in cluster k to its centroid.

    Total inertia = sum over all clusters.

    Parameters
    ----------
    X         : np.ndarray (n_samples, n_features)
    labels    : np.ndarray (n_samples,)  — cluster assignment
    centroids : np.ndarray (K, n_features)

    Returns
    -------
    float — total inertia (lower = tighter clusters)

    Why: Inertia is the objective K-Means minimises. It also drives
         the Elbow Method — we plot inertia vs K and look for a "bend".
    """
    total = 0.0
    for k in range(len(centroids)):
        pts = X[labels == k]          # All points assigned to cluster k
        if len(pts) > 0:
            # Squared distance from each point to centroid k, summed
            total += np.sum((pts - centroids[k]) ** 2)
    return total


def silhouette_score_custom(X, labels):
    """
    Compute the mean Silhouette Coefficient for the clustering.

    For each point i:
      a(i) = mean distance to all OTHER points in the same cluster
      b(i) = mean distance to all points in the NEAREST other cluster
      s(i) = (b(i) - a(i)) / max(a(i), b(i))

    Score ranges from -1 (wrong cluster) to +1 (perfect cluster).
    0 means the point is on the boundary between two clusters.

    Parameters
    ----------
    X      : np.ndarray (n_samples, n_features)
    labels : np.ndarray (n_samples,)

    Returns
    -------
    float — mean silhouette score across all points

    Why: Inertia alone can be misleading (always drops as K increases).
         Silhouette is a "model-free" quality measure — the higher the better.
    """
    n = len(X)
    K = len(np.unique(labels))

    # Edge case: can't compute silhouette with only 1 cluster
    if K < 2:
        return 0.0

    s_scores = np.zeros(n)   # Store per-point silhouette values

    for i in range(n):
        my_cluster = labels[i]
        same_cluster = X[labels == my_cluster]

        # Edge case: singleton cluster → silhouette undefined → 0
        if len(same_cluster) <= 1:
            s_scores[i] = 0.0
            continue

        # a(i): mean distance to all other members of my cluster
        a_i = np.mean([
            euclidean_distance(X[i], x)
            for x in same_cluster
            if not np.array_equal(x, X[i])   # exclude the point itself
        ])

        # b(i): mean distance to all members of the NEAREST other cluster
        b_i = np.inf
        for k in range(K):
            if k == my_cluster:
                continue                      # skip own cluster
            other_cluster = X[labels == k]
            if len(other_cluster) == 0:
                continue
            mean_dist = np.mean([euclidean_distance(X[i], x) for x in other_cluster])
            b_i = min(b_i, mean_dist)         # keep the closest "foreign" cluster

        # Silhouette for point i
        s_scores[i] = (b_i - a_i) / max(a_i, b_i)

    return np.mean(s_scores)   # Average over all points


# ─────────────────────────────────────────────────────────────────────────────
#  ALGORITHM 1 — NUMERICAL K-MEANS (FIXED & IMPROVED)
#
#  Classic K-Means with:
#    • K-Means++ smart initialisation  (avoids bad random starts)
#    • Empty cluster recovery          (prevents degenerate solutions)
#    • Multiple restarts (n_init)      (keeps the best run)
#    • Elbow + Silhouette evaluation   (helps choose K)
# ─────────────────────────────────────────────────────────────────────────────

class NumericalKMeans:
    """
    Improved K-Means clustering for NUMERICAL (continuous) data.

    Main idea: iteratively assign points to the nearest centroid, then
    recompute centroids as cluster means, until convergence.

    Parameters
    ----------
    K            : int   — number of clusters (default 3)
    max_iter     : int   — maximum EM iterations per run (default 300)
    tol          : float — convergence threshold on centroid shift (default 1e-4)
    n_init       : int   — number of independent random restarts (default 10)
    random_state : int   — seed for reproducibility (default 42)
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=10, random_state=42):
        self.K = K                    # Number of clusters to find
        self.max_iter = max_iter      # Max EM iterations before forced stop
        self.tol = tol                # Stop when centroid moves < tol
        self.n_init = n_init          # How many times to restart from scratch
        self.random_state = random_state  # Reproducibility seed

        # Attributes populated after fit()
        self.centroids = None         # Final centroid positions (K × features)
        self.labels_ = None           # Cluster label for each training point
        self.inertia_ = None          # Final WCSS score
        self.n_iter_ = 0              # Iterations used in the best run
        self.silhouette_ = None       # Silhouette score of best run

    # ── INITIALIZATION ────────────────────────────────────────────────────────

    def _init_centroids_pp(self, X, seed):
        """
        K-Means++ initialisation — FIXED for NaN probability crash.

        Algorithm:
          1. Pick the first centroid uniformly at random from X.
          2. For each subsequent centroid:
             a. Compute D²(x) = squared distance from x to its nearest
                already-chosen centroid.
             b. Sample next centroid proportionally to D² (farther points
                are more likely — ensures spread-out starting positions).

        FIX details:
          • If all D² are zero (all points identical to existing centroids),
            fall back to a uniform random pick instead of dividing by zero.
          • Replace any NaN values with 0 before normalising.
          • Clip to non-negative values (numerical safety).

        Parameters
        ----------
        X    : np.ndarray (n_samples, n_features)
        seed : int — random seed for this particular restart

        Returns
        -------
        centroids : np.ndarray (K, n_features)
        """
        rng = np.random.RandomState(seed)   # Local RNG for this run
        n = len(X)

        # Step 1: Choose the first centroid uniformly at random
        centroids = [X[rng.randint(0, n)].copy()]

        for _ in range(1, self.K):             # Add K-1 more centroids
            # D²(x): min squared distance from x to any chosen centroid
            D_sq = np.array([
                min(euclidean_distance(x, c) ** 2 for c in centroids)
                for x in X
            ])

            # ── FIX 1: All distances zero → duplicate points everywhere ──
            # Dividing by zero would produce NaN probabilities → crash
            if D_sq.sum() == 0:
                centroids.append(X[rng.randint(0, n)].copy())
                continue                        # Skip rest of this iteration

            # ── FIX 2: Replace NaN values with 0 ──
            D_sq = np.nan_to_num(D_sq, nan=0.0)

            # ── FIX 3: Clip to non-negative (floating point can produce -ε) ──
            D_sq = np.maximum(D_sq, 0)

            # Normalize to get a valid probability distribution
            probs = D_sq / D_sq.sum()

            # ── FIX 4: Re-check after division (paranoia against edge cases) ──
            probs = np.nan_to_num(probs, nan=0.0)
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones(n) / n

            # Sample next centroid from the probability-weighted distribution
            centroids.append(X[rng.choice(n, p=probs)].copy())

        return np.array(centroids)   # Shape: (K, n_features)

    # ── EMPTY CLUSTER RECOVERY ─────────────────────────────────────────────

    def _fix_empty_clusters(self, X, labels, centroids):
        """
        Detect and recover empty clusters.

        Why clusters go empty: after an assignment step, some centroids may
        end up with zero points assigned (especially with K-Means++ or when
        K is large relative to dataset size).

        Recovery strategy: re-initialise the empty centroid to the point
        FARTHEST from its current (empty) centroid position. This is
        deterministic and spreads centroids out.

        Parameters
        ----------
        X         : np.ndarray (n_samples, n_features)
        labels    : np.ndarray (n_samples,) — current cluster assignments
        centroids : np.ndarray (K, n_features)

        Returns
        -------
        new_centroids : np.ndarray (K, n_features) — with empties fixed
        """
        new_centroids = centroids.copy()
        for k in range(self.K):
            if np.sum(labels == k) == 0:    # This cluster has zero members
                # Find the point farthest from this empty centroid
                distances = np.array([euclidean_distance(x, centroids[k]) for x in X])
                new_centroids[k] = X[np.argmax(distances)].copy()
        return new_centroids

    # ── SINGLE RUN ─────────────────────────────────────────────────────────

    def _run_once(self, X, seed):
        """
        Execute one complete K-Means run from a given seed.

        Steps:
          1. Initialise K centroids with K-Means++.
          2. LOOP:
             a. Assign each point to its nearest centroid (assign_clusters).
             b. Fix any empty clusters.
             c. Recompute centroids as the mean of assigned points.
             d. Check convergence: max centroid shift < tol → stop early.
          3. Return final centroids, labels, inertia, and iteration count.

        Parameters
        ----------
        X    : np.ndarray (n_samples, n_features)
        seed : int — random seed for K-Means++ init

        Returns
        -------
        (centroids, labels, inertia, n_iter) tuple
        """
        centroids = self._init_centroids_pp(X, seed)   # Smart initialisation

        for i in range(self.max_iter):
            # ── Assignment step ──────────────────────────────────────────
            labels = assign_clusters(X, centroids)

            # ── Safety: recover any empty clusters before update ─────────
            centroids = self._fix_empty_clusters(X, labels, centroids)

            # ── Update step: recompute centroids as cluster means ────────
            new_centroids = np.array([
                X[labels == k].mean(axis=0)   # Mean of all points in cluster k
                if np.sum(labels == k) > 0
                else centroids[k]             # Fallback (shouldn't happen after fix)
                for k in range(self.K)
            ])

            # ── Convergence check ────────────────────────────────────────
            # Maximum shift of any centroid in this iteration
            shift = np.max([
                euclidean_distance(new_centroids[k], centroids[k])
                for k in range(self.K)
            ])
            centroids = new_centroids         # Accept the update

            if shift < self.tol:
                # Early exit — centroids have stabilised
                return (centroids,
                        assign_clusters(X, centroids),
                        compute_inertia(X, labels, centroids),
                        i + 1)

        # Reached max_iter without converging — return current state
        labels = assign_clusters(X, centroids)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    # ── PUBLIC API ─────────────────────────────────────────────────────────

    def fit(self, X):
        """
        Fit the model: run K-Means n_init times, keep the BEST run.

        Why multiple restarts?
          K-Means is sensitive to initialisation. Even with K-Means++,
          one run might get unlucky. By running n_init times and keeping
          the lowest-inertia result, we dramatically improve reliability.

        Parameters
        ----------
        X : np.ndarray (n_samples, n_features) — already scaled data

        Returns
        -------
        self — for method chaining (e.g. model.fit(X).labels_)
        """
        best_inertia = np.inf    # Track the lowest (best) inertia seen
        best_centroids = None
        best_labels = None
        best_n_iter = 0

        for run in range(self.n_init):
            seed = self.random_state + run   # Different seed per run
            centroids, labels, inertia, n_iter = self._run_once(X, seed)

            if inertia < best_inertia:       # Is this the best run so far?
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter

        # Store results from the best run
        self.centroids = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter

        # Compute silhouette score for this clustering solution
        self.silhouette_ = silhouette_score_custom(X, self.labels_)
        return self

    def predict(self, X):
        """
        Assign new (unseen) points to the nearest trained centroid.

        Parameters
        ----------
        X : np.ndarray (n_samples, n_features)

        Returns
        -------
        labels : np.ndarray (n_samples,)
        """
        return assign_clusters(X, self.centroids)

    def run_elbow(self, X, k_range=range(2, 11)):
        """
        Run the Elbow Method: fit the model for each K in k_range.

        The "elbow" is the K where inertia stops dropping sharply.
        Simultaneously collects silhouette scores (peak = best K).

        Parameters
        ----------
        X       : np.ndarray — scaled data
        k_range : iterable of int — K values to try (default 2–10)

        Returns
        -------
        inertias    : dict {k: inertia}
        silhouettes : dict {k: silhouette_score}
        """
        inertias = {}
        silhouettes = {}

        print("  Running Elbow Method...")
        for k in k_range:
            # Create a fresh model for this K value
            model = NumericalKMeans(K=k, n_init=self.n_init, random_state=self.random_state)
            model.fit(X)
            inertias[k] = model.inertia_
            silhouettes[k] = model.silhouette_
            print(f"    K={k}: Inertia={model.inertia_:.1f}, Silhouette={model.silhouette_:.3f}")

        return inertias, silhouettes


# ─────────────────────────────────────────────────────────────────────────────
#  ALGORITHM 2 — DENSITY K-MEANS (OPTIMISED)
#
#  Extension of K-Means that incorporates local data density:
#    • Initialisation prefers HIGH-density regions (dense areas = better seeds)
#    • Assignment uses density-weighted distances (dense points "pull harder")
#    • Centroid update uses density-weighted means (denser points weigh more)
#
#  This is useful when clusters have very different densities, and plain
#  K-Means would place centroids in sparse regions.
# ─────────────────────────────────────────────────────────────────────────────

class DensityKMeans:
    """
    Density-aware K-Means clustering.

    Extra parameter:
    bandwidth : float or None
        Kernel bandwidth for Gaussian KDE density estimation.
        If None, automatically estimated from the data.
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4, n_init=10,
                 random_state=42, bandwidth=None):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.bandwidth = bandwidth        # Kernel bandwidth h for Gaussian KDE

        # Attributes populated after fit()
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0
        self.silhouette_ = None
        self.density_ = None              # Per-point density scores (0–1)

    # ── BANDWIDTH ESTIMATION ───────────────────────────────────────────────

    def _estimate_bandwidth(self, X):
        """
        Auto-estimate the KDE bandwidth h using a random sample.

        Method: median pairwise Euclidean distance × 0.3
          • Sampling (≤500 points) keeps it fast on large datasets.
          • The ×0.3 shrinkage prevents over-smoothing.

        Parameters
        ----------
        X : np.ndarray (n_samples, n_features)

        Returns
        -------
        float — estimated bandwidth h
        """
        from scipy.spatial.distance import pdist   # Efficient pairwise distances

        rng = np.random.RandomState(self.random_state)
        sample_size = min(500, len(X))             # Cap at 500 for speed
        idx = rng.choice(len(X), size=sample_size, replace=False)
        Xs = X[idx]                                # Random subsample

        dists = pdist(Xs, metric='euclidean')       # All pairwise distances in sample
        return np.median(dists) * 0.3 if len(dists) > 0 else 1.0

    # ── DENSITY COMPUTATION ───────────────────────────────────────────────

    def _compute_density(self, X):
        """
        Estimate local density at every point using a Gaussian kernel.

        Gaussian KDE:  density(x_i) = Σ_j  exp( -||x_i - x_j||² / (2h²) )

        Interpretation: a point in a crowded region gets a high score;
        an isolated point gets a low score.

        OPTIMISATION for n > 2000:
          Instead of computing n×n distances (very slow), we compute
          n×2000 distances using a random subsample as the "reference set".
          This is an approximation but ~5× faster on the BreadBasket dataset.

        Parameters
        ----------
        X : np.ndarray (n_samples, n_features)

        Returns
        -------
        density : np.ndarray (n_samples,) — normalised to [0, 1]
        """
        h = self.bandwidth                  # Kernel bandwidth
        n = len(X)

        if n > 2000:
            # ── FAST PATH: sample-based approximation ──────────────────
            rng = np.random.RandomState(self.random_state)
            sample_idx = rng.choice(n, size=2000, replace=False)
            X_sample = X[sample_idx]        # 2000-point reference set

            density = np.zeros(n)
            for i in range(n):
                # Vectorised: compute distance from X[i] to all 2000 sample pts
                dists = np.sqrt(np.sum((X_sample - X[i]) ** 2, axis=1))
                # Gaussian kernel applied to all distances at once
                density[i] = np.sum(np.exp(-(dists ** 2) / (2 * h ** 2)))
        else:
            # ── EXACT PATH: full n×n computation ──────────────────────
            density = np.zeros(n)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue           # Skip self-similarity
                    d = euclidean_distance(X[i], X[j])
                    density[i] += np.exp(-(d ** 2) / (2 * h ** 2))

        # Normalise to [0, 1] so densities are scale-independent
        if density.max() > 0:
            density = density / density.max()
        return density

    # ── DENSITY-AWARE INITIALIZATION ──────────────────────────────────────

    def _init_centroids_density(self, X, seed, density):
        """
        Density-aware centroid initialisation — FIXED for NaN.

        Strategy:
          1. First centroid = the DENSEST point (argmax of density).
          2. Each subsequent centroid = argmax of  density(x) × D_min(x),
             where D_min = distance to the nearest existing centroid.
             This balances density (good region) with distance (spread out).

        The small uniform noise `rng.uniform(0, 1e-6)` breaks ties without
        biasing the selection.

        Parameters
        ----------
        X       : np.ndarray (n_samples, n_features)
        seed    : int
        density : np.ndarray (n_samples,) — precomputed density scores

        Returns
        -------
        centroids : np.ndarray (K, n_features)
        """
        rng = np.random.RandomState(seed)
        n = len(X)

        # First centroid: highest-density point
        centroids = [X[np.argmax(density)].copy()]

        for _ in range(1, self.K):
            scores = np.zeros(n)
            for i in range(n):
                # Distance to nearest already-placed centroid
                D_min = min(euclidean_distance(X[i], c) for c in centroids)
                # Score = density × distance (high density + far away = good)
                scores[i] = density[i] * D_min

            # ── FIX: Handle NaN in scores ──
            scores = np.nan_to_num(scores, nan=0.0)

            if scores.sum() == 0:
                # All scores zero → fall back to uniform random choice
                centroids.append(X[rng.randint(0, n)].copy())
                continue

            # Tiny noise to break exact ties deterministically
            scores += rng.uniform(0, 1e-6, n)

            # Deterministic selection: take the highest-scoring point
            centroids.append(X[np.argmax(scores)].copy())

        return np.array(centroids)

    # ── DENSITY-WEIGHTED DISTANCE ─────────────────────────────────────────

    def _density_weighted_distance(self, x, centroid, density_x):
        """
        Modified distance that shrinks for high-density points.

        Formula: euclidean_distance(x, centroid) / (1 + density(x))

        Effect: a point in a dense region is "pulled" more strongly toward
        centroids than a sparse outlier — dense points dominate the clusters.

        Parameters
        ----------
        x         : np.ndarray — a single data point
        centroid  : np.ndarray — a centroid
        density_x : float — density score for point x (0–1)

        Returns
        -------
        float — modified distance
        """
        return euclidean_distance(x, centroid) / (1 + density_x)

    # ── DENSITY-AWARE ASSIGNMENT ──────────────────────────────────────────

    def _assign_clusters_density(self, X, centroids, density):
        """
        Assign each point to the nearest centroid using density-weighted distance.

        Uses _density_weighted_distance so that dense-region points are
        assigned more "confidently" (smaller effective distance).

        Parameters
        ----------
        X         : np.ndarray (n_samples, n_features)
        centroids : np.ndarray (K, n_features)
        density   : np.ndarray (n_samples,)

        Returns
        -------
        labels : np.ndarray (n_samples,) of int
        """
        labels = np.zeros(len(X), dtype=int)
        for i, point in enumerate(X):
            # Compute density-weighted distance to each centroid
            dists = [
                self._density_weighted_distance(point, c, density[i])
                for c in centroids
            ]
            labels[i] = np.argmin(dists)   # Assign to nearest centroid
        return labels

    # ── EMPTY CLUSTER RECOVERY (DENSITY VERSION) ──────────────────────────

    def _fix_empty_clusters(self, X, labels, centroids, density):
        """
        Recover empty clusters with density-weighted selection.

        Same idea as NumericalKMeans._fix_empty_clusters, but the
        "farthest point" is weighted by its density so we prefer to
        re-seed the empty cluster in a populated dense region.

        Parameters
        ----------
        X         : np.ndarray
        labels    : np.ndarray
        centroids : np.ndarray
        density   : np.ndarray (n_samples,)

        Returns
        -------
        new_centroids : np.ndarray
        """
        new_centroids = centroids.copy()
        for k in range(self.K):
            if np.sum(labels == k) == 0:   # Empty cluster detected
                # Score = density × distance to empty centroid
                scores = np.array([
                    density[i] * euclidean_distance(X[i], centroids[k])
                    for i in range(len(X))
                ])
                scores = np.nan_to_num(scores, nan=0.0)   # Safety: replace NaN
                new_centroids[k] = X[np.argmax(scores)].copy()
        return new_centroids

    # ── SINGLE RUN ─────────────────────────────────────────────────────────

    def _run_once(self, X, seed, density):
        """
        Execute one complete Density K-Means run.

        Same structure as NumericalKMeans._run_once, but:
          • Assignment uses density-weighted distances.
          • Centroid update uses density-weighted means (denser points
            contribute more to the new centroid position).

        Parameters
        ----------
        X       : np.ndarray (n_samples, n_features)
        seed    : int
        density : np.ndarray (n_samples,)

        Returns
        -------
        (centroids, labels, inertia, n_iter) tuple
        """
        centroids = self._init_centroids_density(X, seed, density)

        for i in range(self.max_iter):
            # Density-aware assignment
            labels = self._assign_clusters_density(X, centroids, density)

            # Fix any empty clusters
            centroids = self._fix_empty_clusters(X, labels, centroids, density)

            # Density-weighted centroid update
            new_centroids = np.zeros_like(centroids)
            for k in range(self.K):
                pts = X[labels == k]
                if len(pts) == 0:
                    new_centroids[k] = centroids[k]      # Nothing to update
                else:
                    # Weights = density scores of points in cluster k
                    w = density[labels == k] + 1e-8      # +eps avoids division by 0
                    w = w / w.sum()                      # Normalise to sum = 1
                    # Weighted average: denser points pull the centroid more
                    new_centroids[k] = np.average(pts, axis=0, weights=w)

            # Convergence check
            shift = np.max([
                euclidean_distance(new_centroids[k], centroids[k])
                for k in range(self.K)
            ])
            centroids = new_centroids

            if shift < self.tol:
                labels = self._assign_clusters_density(X, centroids, density)
                return centroids, labels, compute_inertia(X, labels, centroids), i + 1

        labels = self._assign_clusters_density(X, centroids, density)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    # ── PUBLIC API ─────────────────────────────────────────────────────────

    def fit(self, X):
        """
        Fit Density K-Means.

        Steps:
          1. Auto-estimate bandwidth if not provided.
          2. Compute density scores for all points (once, shared across restarts).
          3. Run n_init restarts, keep the best (lowest inertia).

        Why compute density ONCE?
          Density depends only on X (not the random seed), so we can compute
          it once and reuse it across all n_init runs → much faster.

        Parameters
        ----------
        X : np.ndarray (n_samples, n_features) — scaled data

        Returns
        -------
        self
        """
        # Auto bandwidth estimation if user didn't supply one
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)

        # Compute density scores — shared across all restarts
        print("  Computing density scores...")
        self.density_ = self._compute_density(X)

        best_inertia = np.inf
        best_centroids = None
        best_labels = None
        best_n_iter = 0

        for run in range(self.n_init):
            seed = self.random_state + run
            centroids, labels, inertia, n_iter = self._run_once(X, seed, self.density_)

            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter

        self.centroids = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        self.silhouette_ = silhouette_score_custom(X, self.labels_)
        return self

    def run_elbow(self, X, k_range=range(2, 11)):
        """
        Elbow method for Density K-Means.

        Density is computed once, then reused for all K values
        (density is independent of K).

        Parameters
        ----------
        X       : np.ndarray — scaled data
        k_range : iterable of int

        Returns
        -------
        inertias    : dict {k: inertia}
        silhouettes : dict {k: silhouette_score}
        """
        # Ensure bandwidth is set
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)

        # Compute density once for the entire elbow loop
        print("  Computing density for Elbow...")
        density = self._compute_density(X)

        inertias = {}
        silhouettes = {}

        print("  Running Elbow Method (Density K-Means)...")
        for k in k_range:
            model = DensityKMeans(
                K=k, n_init=self.n_init,
                random_state=self.random_state,
                bandwidth=self.bandwidth          # Reuse estimated bandwidth
            )
            model.density_ = density              # Inject precomputed density

            best_inertia = np.inf
            best_labels = None

            for run in range(self.n_init):
                _, labels, inertia, _ = model._run_once(X, self.random_state + run, density)
                if inertia < best_inertia:
                    best_inertia = inertia
                    best_labels = labels

            inertias[k] = best_inertia
            silhouettes[k] = silhouette_score_custom(X, best_labels)
            print(f"    K={k}: Inertia={best_inertia:.1f}, Silhouette={silhouettes[k]:.3f}")

        return inertias, silhouettes


# ─────────────────────────────────────────────────────────────────────────────
#  DATA PREPROCESSING
#
#  Converts raw BreadBasket.csv rows into a numerical feature matrix
#  suitable for K-Means.
#
#  Raw data format (one row per item purchased):
#    Transaction | Item | date_time | period_day | weekday_weekend
#
#  We aggregate to one row per TRANSACTION and build:
#    • total_items       — basket size
#    • unique_items      — variety in the basket
#    • period_encoded    — morning/afternoon/evening → 0/1/2
#    • day_encoded       — weekday/weekend → 0/1
#    • avg_hour          — mean purchase hour
#    • item_*            — one-hot encoded item columns (94 items)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess_breadbasket(filepath):
    """
    Load BreadBasket.csv and engineer features for K-Means.

    Parameters
    ----------
    filepath : str — path to BreadBasket.csv

    Returns
    -------
    X             : np.ndarray (n_transactions, n_features) — raw (unscaled)
    features_df   : pd.DataFrame — full feature table (useful for analysis)
    feature_cols  : list of str — column names matching X
    """
    print("\n" + "=" * 60)
    print("LOADING BREADBASKET DATA")
    print("=" * 60)

    # ── Step 1: Load raw CSV ──────────────────────────────────────────────
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records from {filepath}")
    print(f"Columns: {list(df.columns)}")
    print(f"Unique transactions: {df['Transaction'].nunique()}")
    print(f"Unique items: {df['Item'].nunique()}")

    print("\n🔧 Feature Engineering...")

    # ── Step 2: Transaction-level summary features ────────────────────────
    # Group by Transaction ID → compute basket size, variety, and metadata
    transaction_features = df.groupby('Transaction').agg({
        'Item': ['count', 'nunique'],              # total and unique item counts
        'period_day': lambda x: x.iloc[0],        # take first occurrence (same per transaction)
        'weekday_weekend': lambda x: x.iloc[0]    # same
    }).reset_index()
    transaction_features.columns = [
        'Transaction', 'total_items', 'unique_items', 'period_day', 'weekday_weekend'
    ]

    # ── Step 3: One-hot encode item purchases ─────────────────────────────
    # Creates 94 binary columns (item_Coffee, item_Tea, …)
    # Then sums per transaction so each column = "number of times bought"
    print("  Creating item frequency matrix...")
    item_dummies = pd.get_dummies(df['Item'], prefix='item')   # One-hot encode items
    item_features = (
        df[['Transaction']]
        .join(item_dummies)                # Attach item columns to Transaction IDs
        .groupby('Transaction')
        .sum()                             # Sum per transaction (count of each item)
        .reset_index()
    )

    # ── Step 4: Extract hour-of-day features ──────────────────────────────
    print("  Extracting time features...")
    df['hour'] = pd.to_datetime(df['date_time'], format='%d-%m-%Y %H:%M').dt.hour
    time_features = df.groupby('Transaction').agg(
        {'hour': ['mean', 'std']}
    ).reset_index()
    time_features.columns = ['Transaction', 'avg_hour', 'hour_std']
    time_features['hour_std'] = time_features['hour_std'].fillna(0)  # NaN for single-item transactions

    # ── Step 5: Encode categorical columns ───────────────────────────────
    # K-Means requires all inputs to be numerical
    period_map = {'morning': 0, 'afternoon': 1, 'evening': 2}
    day_map    = {'weekday': 0, 'weekend': 1}
    transaction_features['period_encoded'] = transaction_features['period_day'].map(period_map)
    transaction_features['day_encoded']    = transaction_features['weekday_weekend'].map(day_map)

    # ── Step 6: Merge all feature tables ─────────────────────────────────
    # Join on Transaction ID: summary + item_one_hot + time
    final_features = transaction_features.merge(item_features, on='Transaction')
    final_features = final_features.merge(time_features, on='Transaction')

    # Select only the numerical feature columns for the matrix X
    feature_columns = (
        ['total_items', 'unique_items', 'period_encoded', 'day_encoded', 'avg_hour']
        + [col for col in final_features.columns if col.startswith('item_')]
    )
    X = final_features[feature_columns].values   # Convert to numpy array

    # ── Step 7: Data Quality Checks ──────────────────────────────────────
    print(f"\n📊 Data Quality Check:")
    print(f"   Feature matrix shape: {X.shape}")

    # Remove zero-variance features (constant columns are useless for K-Means
    # and can cause NaN issues in silhouette computation)
    variances = np.var(X, axis=0)
    zero_var_mask = variances > 0             # True = keep, False = drop
    if not np.all(zero_var_mask):
        n_removed = np.sum(~zero_var_mask)
        X = X[:, zero_var_mask]               # Drop constant columns
        feature_columns = [f for i, f in enumerate(feature_columns) if zero_var_mask[i]]
        print(f"   Removed {n_removed} zero-variance features")

    # Warn if there are duplicate rows (common in transaction data)
    # Duplicates can cause K-Means++ probability crashes (D² = 0 everywhere)
    unique_rows = np.unique(X, axis=0)
    if len(unique_rows) < len(X):
        print(f"   Warning: {len(X) - len(unique_rows)} duplicate transactions found")

    print(f"   Final features: {len(feature_columns)}")
    return X, final_features, feature_columns


# ─────────────────────────────────────────────────────────────────────────────
#  CLUSTER ANALYSIS REPORTER
# ─────────────────────────────────────────────────────────────────────────────

def analyze_clusters(features_df, labels, feature_cols, algorithm_name):
    """
    Print a human-readable summary for each discovered cluster.

    For each cluster we report:
      • Number of transactions
      • Average basket size (total_items)
      • Average item variety (unique_items)
      • Most common time-of-day period
      • Most common day type (weekday/weekend)
      • Average hour of purchase
      • Top 5 most purchased items

    Parameters
    ----------
    features_df    : pd.DataFrame — output from load_and_preprocess_breadbasket
    labels         : np.ndarray (n_transactions,) — cluster assignments
    feature_cols   : list of str — feature column names
    algorithm_name : str — label for the printout header

    Returns
    -------
    features_df : pd.DataFrame — same df with a 'Cluster' column added
    """
    features_df = features_df.copy()
    features_df['Cluster'] = labels    # Attach cluster ID to each transaction
    K = len(np.unique(labels))

    print(f"\n{'=' * 60}")
    print(f"{algorithm_name} — CLUSTER ANALYSIS (K={K})")
    print(f"{'=' * 60}")

    for cluster_id in range(K):
        cluster_data = features_df[features_df['Cluster'] == cluster_id]

        print(f"\n📊 CLUSTER {cluster_id} (n={len(cluster_data)} transactions)")
        print(f"   Avg items:        {cluster_data['total_items'].mean():.1f}")
        print(f"   Avg unique items: {cluster_data['unique_items'].mean():.1f}")
        print(f"   Most common period: {cluster_data['period_day'].mode().values[0]}")
        print(f"   Most common day:    {cluster_data['weekday_weekend'].mode().values[0]}")
        print(f"   Avg hour:         {cluster_data['avg_hour'].mean():.1f}")

        # Top 5 items by purchase count in this cluster
        item_cols = [c for c in cluster_data.columns if c.startswith('item_')]
        item_counts = cluster_data[item_cols].sum().sort_values(ascending=False).head(5)
        print(f"   Top items:")
        for item, count in item_counts.items():
            print(f"      - {item.replace('item_', '')}: {int(count)}")

    return features_df


# ─────────────────────────────────────────────────────────────────────────────
#  VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(X, num_model, den_model, num_inertias, num_sil, den_inertias, den_sil, features_df):
    """
    Generate a 2×3 figure panel comparing the two algorithms.

    Layout:
      Row 1 (Numerical K-Means):
        [0,0] PCA scatter of cluster assignments
        [0,1] Elbow curve (inertia vs K)
        [0,2] Silhouette bar chart (score vs K)
      Row 2 (Density K-Means):
        [1,0] PCA scatter
        [1,1] Elbow curve
        [1,2] Silhouette bar chart

    PCA reduces the high-dimensional feature space to 2D for plotting.
    The green bar in silhouette charts marks the K with the best score.

    Parameters
    ----------
    X           : np.ndarray — scaled feature matrix
    num_model   : NumericalKMeans — fitted model
    den_model   : DensityKMeans  — fitted model
    num_inertias: dict {k: inertia} — from num_model.run_elbow()
    num_sil     : dict {k: silhouette}
    den_inertias: dict {k: inertia} — from den_model.run_elbow()
    den_sil     : dict {k: silhouette}
    features_df : pd.DataFrame — used only for shape information

    Saves plot to: breadbasket_kmeans_results.png
    """
    from sklearn.decomposition import PCA   # PCA lives in sklearn, import here

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("BreadBasket K-Means Clustering — All Ameliorations",
                 fontsize=14, fontweight='bold')
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6', '#1abc9c']

    # Reduce to 2D for visualisation
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # ── Helper: scatter plot of cluster assignments ──────────────────────
    def scatter_clusters(ax, labels, title, model_name):
        for k in range(len(np.unique(labels))):
            pts = X_pca[labels == k]     # Points in cluster k in PCA space
            ax.scatter(pts[:, 0], pts[:, 1],
                       c=colors[k], s=25, alpha=0.7, label=f'Cluster {k}')
        ax.set_title(f'{model_name}\n{title}', fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # ── Helper: elbow curve ──────────────────────────────────────────────
    def plot_elbow(ax, inertias, title):
        ks = list(inertias.keys())
        vs = list(inertias.values())
        ax.plot(ks, vs, 'bo-', linewidth=2, markersize=6)
        ax.set_title(f'Elbow — {title}', fontsize=10)
        ax.set_xlabel('K')
        ax.set_ylabel('Inertia')
        ax.grid(True, alpha=0.3)

    # ── Helper: silhouette bar chart ─────────────────────────────────────
    def plot_silhouette(ax, silhouettes, title):
        ks = list(silhouettes.keys())
        vs = list(silhouettes.values())
        # Highlight the best K in green; others in blue
        bar_colors = ['#2ecc71' if v == max(vs) else '#3498db' for v in vs]
        ax.bar(ks, vs, color=bar_colors, alpha=0.8, edgecolor='black')
        ax.set_title(f'Silhouette — {title}', fontsize=10)
        ax.set_xlabel('K')
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3, axis='y')

    # ── Row 1: Numerical K-Means ─────────────────────────────────────────
    scatter_clusters(axes[0, 0],
                     num_model.labels_,
                     f'Inertia={num_model.inertia_:.1f} | Sil={num_model.silhouette_:.3f}',
                     'Numerical K-Means')
    plot_elbow(axes[0, 1], num_inertias, 'Numerical')
    plot_silhouette(axes[0, 2], num_sil, 'Numerical')

    # ── Row 2: Density K-Means ───────────────────────────────────────────
    scatter_clusters(axes[1, 0],
                     den_model.labels_,
                     f'Inertia={den_model.inertia_:.1f} | Sil={den_model.silhouette_:.3f}',
                     'Density K-Means')
    plot_elbow(axes[1, 1], den_inertias, 'Density')
    plot_silhouette(axes[1, 2], den_sil, 'Density')

    plt.tight_layout()
    plt.savefig('breadbasket_kmeans_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✅ Plot saved to breadbasket_kmeans_results.png")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN EXECUTION
#  This block only runs when the script is executed directly (not imported).
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    # ── Configuration ────────────────────────────────────────────────────
    DATA_PATH = 'BreadBasket.csv'   # ← Update this path if needed

    try:
        # ── Step A: Load & preprocess ─────────────────────────────────────
        X, features_df, feature_cols = load_and_preprocess_breadbasket(DATA_PATH)

        # ── Step B: Standardise features ──────────────────────────────────
        # Z-score standardisation: mean=0, std=1
        # Required because features have very different scales
        # (e.g. avg_hour ∈ [7,21] vs item counts ∈ [0,50])
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)   # Shape: same as X, but normalised

        # ══════════════════════════════════════════════════════════════════
        print("\n" + "=" * 60)
        print("NUMERICAL K-MEANS")
        print("=" * 60)

        # Fit with K=3 clusters, 10 restarts, seed 42
        num_model = NumericalKMeans(K=3, n_init=10, random_state=42)
        num_model.fit(X_scaled)

        # Report quality metrics
        print(f"✅ Inertia:    {num_model.inertia_:.2f}")      # Lower = tighter clusters
        print(f"✅ Silhouette: {num_model.silhouette_:.3f}")   # Higher = better separation
        print(f"✅ Iterations: {num_model.n_iter_}")            # Convergence speed

        # Print per-cluster summaries
        features_df = analyze_clusters(features_df, num_model.labels_,
                                        feature_cols, "Numerical K-Means")

        # Run Elbow Method for K=2..7 to help validate choice of K=3
        print("\n  → Running Elbow Method (Numerical)...")
        num_inertias, num_sil = num_model.run_elbow(X_scaled, k_range=range(2, 8))

        # ══════════════════════════════════════════════════════════════════
        print("\n" + "=" * 60)
        print("DENSITY K-MEANS")
        print("=" * 60)

        # Fewer restarts (n_init=5) because density computation is expensive
        den_model = DensityKMeans(K=3, n_init=5, random_state=42)
        den_model.fit(X_scaled)

        print(f"✅ Bandwidth:  {den_model.bandwidth:.4f}")     # Estimated kernel width
        print(f"✅ Inertia:    {den_model.inertia_:.2f}")
        print(f"✅ Silhouette: {den_model.silhouette_:.3f}")
        print(f"✅ Iterations: {den_model.n_iter_}")

        features_df = analyze_clusters(features_df, den_model.labels_,
                                        feature_cols, "Density K-Means")

        print("\n  → Running Elbow Method (Density)...")
        den_inertias, den_sil = den_model.run_elbow(X_scaled, k_range=range(2, 7))

        # ══════════════════════════════════════════════════════════════════
        print("\n" + "=" * 60)
        print("GENERATING PLOTS")
        print("=" * 60)
        plot_results(
            X_scaled, num_model, den_model,
            num_inertias, num_sil,
            den_inertias, den_sil,
            features_df
        )

        # ══════════════════════════════════════════════════════════════════
        # Final summary table
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)
        print(f"  {'Algorithm':<22} {'Inertia':>10} {'Silhouette':>12} {'Iters':>7}")
        print(f"  {'-' * 53}")
        print(f"  {'Numerical K-Means':<22} {num_model.inertia_:>10.2f} {num_model.silhouette_:>12.3f} {num_model.n_iter_:>7}")
        print(f"  {'Density K-Means':<22} {den_model.inertia_:>10.2f} {den_model.silhouette_:>12.3f} {den_model.n_iter_:>7}")

        # List the 5 improvements (ameliorations) applied
        print("\n  Ameliorations applied:")
        print("    A1 — Smart initialization (K-Means++ / Density-aware)")
        print("    A2 — Empty cluster recovery")
        print("    A3 — Multiple restarts (n_init=10, keep best)")
        print("    A4 — Elbow method (auto-find best K)")
        print("    A5 — Silhouette score (cluster quality evaluation)")

    except FileNotFoundError:
        # Friendly error message if the CSV file is missing
        print(f"\n❌ ERROR: File '{DATA_PATH}' not found!")
        print("Please update DATA_PATH in the script to point to your BreadBasket.csv file.")

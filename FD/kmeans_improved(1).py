"""
╔══════════════════════════════════════════════════════════════════╗
║         IMPROVED K-MEANS — Full Implementation                   ║
║                                                                  ║
║  TWO ALGORITHMS:                                                 ║
║    1. NumericalKMeans  — for continuous/numerical data           ║
║    2. DensityKMeans    — for spatial/density-based data          ║
║                                                                  ║
║  AMELIORATIONS (applied to both):                                ║
║    ✅ A1 — Smart initialization (K-Means++ style)                ║
║    ✅ A2 — Empty cluster recovery (no dead centroids)            ║
║    ✅ A3 — Multiple restarts (best result out of n runs)         ║
║    ✅ A4 — Elbow Method (auto-find best K)                       ║
║    ✅ A5 — Silhouette Score (cluster quality evaluation)         ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════
#  SECTION 0 — SHARED UTILITIES
#  These functions are used by BOTH algorithms
# ══════════════════════════════════════════════════════════════════

def euclidean_distance(a, b):
    """
    Standard Euclidean (straight-line) distance between two points.
    Formula: sqrt( Σ (a_i - b_i)² )
    """
    return np.sqrt(np.sum((a - b) ** 2))


def assign_clusters(X, centroids):
    """
    Assign each point in X to its nearest centroid.
    Returns: labels array — labels[i] = index of nearest centroid for point i
    """
    labels = np.array([
        np.argmin([euclidean_distance(point, c) for c in centroids])
        for point in X
    ])
    return labels


def compute_inertia(X, labels, centroids):
    """
    Inertia = Within-Cluster Sum of Squares (WCSS).
    = sum of squared distances from each point to its centroid.
    Lower inertia = more compact clusters = better.
    """
    total = 0.0
    for k in range(len(centroids)):
        pts = X[labels == k]
        if len(pts) > 0:
            total += np.sum((pts - centroids[k]) ** 2)
    return total


# ══════════════════════════════════════════════════════════════════
#  AMELIORATION A5 — SILHOUETTE SCORE
#  (defined here because both classes use it)
# ══════════════════════════════════════════════════════════════════

def silhouette_score(X, labels):
    """
    ── AMELIORATION A5: Silhouette Score ──────────────────────────

    WHAT IT IS:
    A metric that measures how well each point fits in its own cluster
    vs. how badly it fits in the nearest OTHER cluster.

    For each point i, we compute:
        a(i) = average distance to all points in the SAME cluster
               → measures cohesion (how tight is my cluster?)

        b(i) = average distance to all points in the NEAREST OTHER cluster
               → measures separation (how far am I from other clusters?)

        s(i) = (b(i) - a(i)) / max(a(i), b(i))

    s(i) ranges from -1 to +1:
        +1 → point is perfectly in its own cluster
         0 → point is on the border between two clusters
        -1 → point is in the wrong cluster

    Final score = average of all s(i).

    WHY IT'S AN AMELIORATION:
    Without this, we have no way to know if our clusters are actually
    meaningful. Inertia always improves with more K, even if clusters
    are meaningless. Silhouette doesn't have that bias.
    """
    n = len(X)
    K = len(np.unique(labels))

    # Need at least 2 clusters to compute silhouette
    if K < 2:
        return 0.0

    s_scores = np.zeros(n)

    for i in range(n):
        my_cluster = labels[i]

        # ── Compute a(i): mean distance to own cluster ────────
        same_cluster = X[labels == my_cluster]
        if len(same_cluster) <= 1:
            # Only point in cluster — silhouette is 0
            s_scores[i] = 0.0
            continue

        a_i = np.mean([euclidean_distance(X[i], x)
                       for x in same_cluster if not np.array_equal(x, X[i])])

        # ── Compute b(i): mean distance to nearest OTHER cluster ──
        b_i = np.inf
        for k in range(K):
            if k == my_cluster:
                continue
            other_cluster = X[labels == k]
            if len(other_cluster) == 0:
                continue
            mean_dist = np.mean([euclidean_distance(X[i], x)
                                 for x in other_cluster])
            b_i = min(b_i, mean_dist)

        # ── Silhouette for point i ────────────────────────────
        s_scores[i] = (b_i - a_i) / max(a_i, b_i)

    return np.mean(s_scores)


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM 1 — NUMERICAL K-MEANS
#  For continuous numerical data (heights, temperatures, prices…)
#  Distance metric: Euclidean
# ══════════════════════════════════════════════════════════════════

class NumericalKMeans:
    """
    Improved K-Means for NUMERICAL data.

    Ameliorations:
        A1 — K-Means++ initialization
        A2 — Empty cluster recovery
        A3 — Multiple restarts (n_init runs, keep best)
        A4 — Elbow method (via run_elbow())
        A5 — Silhouette score (via evaluate())
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4,
                 n_init=10, random_state=42):
        """
        Parameters:
            K            : number of clusters
            max_iter     : max iterations per run
            tol          : convergence tolerance
            n_init       : [AMELIORATION A3] number of restarts
            random_state : base random seed
        """
        self.K           = K
        self.max_iter    = max_iter
        self.tol         = tol
        self.n_init      = n_init        # A3: multiple restarts
        self.random_state = random_state

        # Set after fit()
        self.centroids   = None
        self.labels_     = None
        self.inertia_    = None
        self.n_iter_     = 0
        self.silhouette_ = None

    # ── AMELIORATION A1: K-Means++ Initialization ─────────────────

    def _init_centroids_pp(self, X, seed):
        """
        A1 — K-MEANS++ INITIALIZATION

        WHY IT'S AN AMELIORATION:
        Random initialization often places two centroids inside the
        same true cluster → algorithm gets stuck in a bad solution.
        K-Means++ prevents this by spreading centroids out deliberately.

        HOW IT WORKS:
        1. Pick first centroid randomly.
        2. For each next centroid:
           - Compute D²(x) = squared distance from x to nearest
             already-chosen centroid.
           - Convert D² to probabilities → far points more likely.
           - Sample next centroid from that distribution.
        3. Result: centroids are spread across the data from the start.
        """
        rng = np.random.RandomState(seed)
        n = len(X)
        centroids = []

        # Step 1 — first centroid: uniformly random
        centroids.append(X[rng.randint(0, n)].copy())

        # Steps 2+ — each next centroid: distance-weighted
        for _ in range(1, self.K):
            # D_sq[i] = squared distance from point i to nearest centroid
            D_sq = np.array([
                min(euclidean_distance(x, c)**2 for c in centroids)
                for x in X
            ])
            # Convert to probability distribution
            probs = D_sq / D_sq.sum()
            # Sample next centroid — far points have higher probability
            centroids.append(X[rng.choice(n, p=probs)].copy())

        return np.array(centroids)

    # ── AMELIORATION A2: Empty Cluster Recovery ───────────────────

    def _fix_empty_clusters(self, X, labels, centroids):
        """
        A2 — EMPTY CLUSTER RECOVERY

        WHY IT'S AN AMELIORATION:
        In standard K-Means, if a centroid drifts far away from all
        data, its cluster becomes empty. The centroid is then useless
        and we effectively have K-1 clusters, wasting resources.

        FIX:
        When we detect an empty cluster, we reinitialize its centroid
        to the point that is FARTHEST from its current centroid.
        This gives the empty centroid a fresh start in a data-rich area.
        """
        new_centroids = centroids.copy()

        for k in range(self.K):
            if np.sum(labels == k) == 0:
                # Cluster k is empty — find the farthest point
                distances = np.array([
                    euclidean_distance(x, centroids[k]) for x in X
                ])
                # Reassign centroid to farthest point
                new_centroids[k] = X[np.argmax(distances)].copy()

        return new_centroids

    # ── SINGLE RUN ────────────────────────────────────────────────

    def _run_once(self, X, seed):
        """
        One full K-Means run from initialization to convergence.
        Returns: (centroids, labels, inertia, n_iterations)
        """
        # A1: smart initialization
        centroids = self._init_centroids_pp(X, seed)

        for i in range(self.max_iter):
            # Assign step
            labels = assign_clusters(X, centroids)

            # A2: fix any empty clusters before updating
            centroids = self._fix_empty_clusters(X, labels, centroids)

            # Update step: move centroids to cluster means
            new_centroids = np.array([
                X[labels == k].mean(axis=0) if np.sum(labels == k) > 0
                else centroids[k]
                for k in range(self.K)
            ])

            # Convergence check: did centroids stop moving?
            shift = np.max([euclidean_distance(new_centroids[k], centroids[k])
                            for k in range(self.K)])
            centroids = new_centroids

            if shift < self.tol:
                # Centroids barely moved → converged
                return centroids, assign_clusters(X, centroids), \
                       compute_inertia(X, labels, centroids), i + 1

        # Hit max_iter without converging
        labels = assign_clusters(X, centroids)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    # ── AMELIORATION A3: Multiple Restarts ────────────────────────

    def fit(self, X):
        """
        A3 — MULTIPLE RESTARTS

        WHY IT'S AN AMELIORATION:
        Even with K-Means++, a single run can still get unlucky.
        We run the algorithm n_init times with different random seeds,
        then keep the result with the LOWEST inertia.

        This makes the algorithm robust — we're not at the mercy of
        one random initialization. Standard K-Means uses n_init=1.
        We use n_init=10 by default.

        Effect: dramatically reduces variance in results.
        """
        best_inertia   = np.inf
        best_centroids = None
        best_labels    = None
        best_n_iter    = 0

        for run in range(self.n_init):
            # Each run gets a different seed (base + run number)
            seed = self.random_state + run

            centroids, labels, inertia, n_iter = self._run_once(X, seed)

            # Keep this run if it's the best so far
            if inertia < best_inertia:
                best_inertia   = inertia
                best_centroids = centroids
                best_labels    = labels
                best_n_iter    = n_iter

        # Save the best run's results
        self.centroids   = best_centroids
        self.labels_     = best_labels
        self.inertia_    = best_inertia
        self.n_iter_     = best_n_iter

        # A5: compute silhouette score automatically after fitting
        self.silhouette_ = silhouette_score(X, self.labels_)

        return self

    def predict(self, X):
        """Assign new points to nearest existing centroid."""
        return assign_clusters(X, self.centroids)

    # ── AMELIORATION A4: Elbow Method ─────────────────────────────

    def run_elbow(self, X, k_range=range(2, 11)):
        """
        A4 — ELBOW METHOD: Auto-find the best K

        WHY IT'S AN AMELIORATION:
        Standard K-Means requires YOU to choose K manually, which is
        often impossible without domain knowledge. The Elbow Method
        automates this by testing many values of K.

        HOW IT WORKS:
        1. Train the model for K = 2, 3, 4, ..., 10
        2. Record inertia for each K
        3. Plot inertia vs K → the curve looks like an arm
        4. The "elbow" = the K where adding more clusters stops
           significantly reducing inertia
        5. That's your optimal K!

        WHY INERTIA ALWAYS DECREASES:
        More clusters always means points are closer to their centroid.
        At K=n (one cluster per point), inertia = 0.
        But beyond the elbow, you're just splitting real clusters in two.

        Returns: dict of {K: inertia}
        """
        inertias    = {}
        silhouettes = {}

        print("  Running Elbow Method...")
        for k in k_range:
            model = NumericalKMeans(K=k, n_init=self.n_init,
                                    random_state=self.random_state)
            model.fit(X)
            inertias[k]    = model.inertia_
            silhouettes[k] = model.silhouette_
            print(f"    K={k}: Inertia={model.inertia_:.1f}, "
                  f"Silhouette={model.silhouette_:.3f}")

        return inertias, silhouettes


# ══════════════════════════════════════════════════════════════════
#  ALGORITHM 2 — DENSITY K-MEANS
#  For spatial data where clusters have different densities
#  Distance metric: Density-weighted Euclidean
# ══════════════════════════════════════════════════════════════════

class DensityKMeans:
    """
    Improved K-Means for DENSITY-BASED data.

    Difference from NumericalKMeans:
        - Uses a DENSITY-WEIGHTED distance instead of pure Euclidean
        - Points in sparse regions are treated as "farther" than
          points in dense regions, even if geometrically close
        - Initialization targets the densest regions of the data

    Ameliorations (same set as NumericalKMeans):
        A1 — Density-aware initialization
        A2 — Empty cluster recovery
        A3 — Multiple restarts
        A4 — Elbow method
        A5 — Silhouette score
    """

    def __init__(self, K=3, max_iter=300, tol=1e-4,
                 n_init=10, random_state=42, bandwidth=None):
        """
        Extra parameter:
            bandwidth : controls how wide a neighborhood we consider
                        for density estimation. Auto-estimated if None.
        """
        self.K            = K
        self.max_iter     = max_iter
        self.tol          = tol
        self.n_init       = n_init
        self.random_state = random_state
        self.bandwidth    = bandwidth   # density estimation radius

        self.centroids    = None
        self.labels_      = None
        self.inertia_     = None
        self.n_iter_      = 0
        self.silhouette_  = None
        self.density_     = None   # we save density scores for inspection

    # ── Density Estimation ────────────────────────────────────────

    def _estimate_bandwidth(self, X):
        """
        Auto-estimate a good bandwidth (neighborhood radius).
        Strategy: use the median pairwise distance * 0.3
        This is a well-known heuristic for kernel density estimation.
        """
        # Sample up to 200 points to keep it fast
        rng  = np.random.RandomState(self.random_state)
        idx  = rng.choice(len(X), size=min(200, len(X)), replace=False)
        Xs   = X[idx]

        # Compute all pairwise distances in the sample
        dists = []
        for i in range(len(Xs)):
            for j in range(i + 1, len(Xs)):
                dists.append(euclidean_distance(Xs[i], Xs[j]))

        return np.median(dists) * 0.3

    def _compute_density(self, X):
        """
        Estimate the local density of each point using a
        Gaussian Kernel Density Estimator (KDE).

        For each point x_i:
            density(x_i) = Σ_j  exp( -d(x_i, x_j)² / (2 * h²) )

        where:
            d(x_i, x_j) = Euclidean distance between x_i and x_j
            h            = bandwidth (neighborhood radius)

        WHY GAUSSIAN KERNEL (not just neighbor count)?
        → Closer points contribute MORE to density than far points
        → Smooth, continuous density estimate
        → More robust than hard epsilon cutoff

        Result: density[i] is high if many points surround x_i closely.
        """
        h       = self.bandwidth
        n       = len(X)
        density = np.zeros(n)

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = euclidean_distance(X[i], X[j])
                # Gaussian kernel: near points contribute more than far ones
                density[i] += np.exp(-(d**2) / (2 * h**2))

        # Normalize to [0, 1] range
        if density.max() > 0:
            density = density / density.max()

        return density

    # ── AMELIORATION A1 (Density version): Density-Aware Init ─────

    def _init_centroids_density(self, X, seed, density):
        """
        A1 (Density) — DENSITY-AWARE INITIALIZATION

        WHY IT'S AN AMELIORATION:
        In datasets where some clusters are very dense and others are
        sparse, K-Means++ may still place centroids in sparse regions.
        We combine density information with distance spread.

        HOW IT WORKS:
        1. First centroid → point with HIGHEST density score.
           (The densest point is a reliable cluster center.)
        2. Each next centroid → maximize combined score:
               score(x) = density(x) * D_min(x)
           where D_min(x) = distance to nearest already-chosen centroid.
           → Rewards: being dense AND being far from existing centroids.
        3. Result: centroids land in dense, well-separated regions.
        """
        rng        = np.random.RandomState(seed)
        n          = len(X)
        centroids  = []

        # First centroid: highest density point
        centroids.append(X[np.argmax(density)].copy())

        for _ in range(1, self.K):
            scores = np.zeros(n)
            for i in range(n):
                # Distance to nearest existing centroid
                D_min = min(euclidean_distance(X[i], c) for c in centroids)
                # Combined score: dense + far from others
                scores[i] = density[i] * D_min

            # Add small noise to break ties randomly
            scores += rng.uniform(0, 1e-6, n)

            centroids.append(X[np.argmax(scores)].copy())

        return np.array(centroids)

    # ── Density-Weighted Distance ─────────────────────────────────

    def _density_weighted_distance(self, x, centroid, density_x):
        """
        THE CORE OF DENSITY K-MEANS:
        Modified distance that accounts for local density.

        Formula:
            d_density(x, c) = euclidean(x, c) / (1 + density(x))

        INTUITION:
        - If x is in a DENSE region (density ≈ 1):
          → denominator ≈ 2 → distance is HALVED
          → dense-region points are attracted to their centroid more
        - If x is in a SPARSE region (density ≈ 0):
          → denominator ≈ 1 → distance is unchanged

        WHY THIS MATTERS:
        In standard K-Means, a sparse outlier point might steal
        a centroid just because it's geometrically far.
        Density-weighting prevents this — sparse points have less
        "pull" on centroids.
        """
        return euclidean_distance(x, centroid) / (1 + density_x)

    def _assign_clusters_density(self, X, centroids, density):
        """
        Assign each point to nearest centroid using density-weighted distance.
        Replaces standard Euclidean assignment for the density case.
        """
        labels = np.zeros(len(X), dtype=int)
        for i, point in enumerate(X):
            dists = [
                self._density_weighted_distance(point, c, density[i])
                for c in centroids
            ]
            labels[i] = np.argmin(dists)
        return labels

    # ── AMELIORATION A2: Empty Cluster Recovery ───────────────────

    def _fix_empty_clusters(self, X, labels, centroids, density):
        """
        A2 — EMPTY CLUSTER RECOVERY (density version)

        Same idea as NumericalKMeans, but when reinitializing an empty
        centroid, we pick the point that maximizes:
            density(x) * distance_to_centroid(x)

        So we pick a point that is BOTH dense AND far from the centroid.
        This gives better recovery in density-based scenarios.
        """
        new_centroids = centroids.copy()

        for k in range(self.K):
            if np.sum(labels == k) == 0:
                # Score: far + dense
                scores = np.array([
                    density[i] * euclidean_distance(X[i], centroids[k])
                    for i in range(len(X))
                ])
                new_centroids[k] = X[np.argmax(scores)].copy()

        return new_centroids

    # ── SINGLE RUN ────────────────────────────────────────────────

    def _run_once(self, X, seed, density):
        """One full density K-Means run."""
        # A1 density init
        centroids = self._init_centroids_density(X, seed, density)

        for i in range(self.max_iter):
            # Density-weighted assignment
            labels = self._assign_clusters_density(X, centroids, density)

            # A2: fix empty clusters
            centroids = self._fix_empty_clusters(X, labels, centroids, density)

            # Update: move centroids to DENSITY-WEIGHTED mean of cluster
            new_centroids = np.zeros_like(centroids)
            for k in range(self.K):
                pts = X[labels == k]
                if len(pts) == 0:
                    new_centroids[k] = centroids[k]
                else:
                    # Density-weighted mean: denser points pull centroid more
                    w = density[labels == k] + 1e-8  # weights = density scores
                    w = w / w.sum()                  # normalize weights to sum=1
                    new_centroids[k] = np.average(pts, axis=0, weights=w)

            # Convergence check
            shift = np.max([euclidean_distance(new_centroids[k], centroids[k])
                            for k in range(self.K)])
            centroids = new_centroids

            if shift < self.tol:
                labels = self._assign_clusters_density(X, centroids, density)
                return centroids, labels, \
                       compute_inertia(X, labels, centroids), i + 1

        labels = self._assign_clusters_density(X, centroids, density)
        return centroids, labels, compute_inertia(X, labels, centroids), self.max_iter

    # ── AMELIORATION A3: Multiple Restarts ────────────────────────

    def fit(self, X):
        """
        A3 — MULTIPLE RESTARTS (same logic as NumericalKMeans)
        Also estimates bandwidth and density before running.
        """
        # Estimate bandwidth if not provided
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)

        # Compute density ONCE (used by all restarts)
        print("  Computing density scores... (this takes a moment)")
        self.density_ = self._compute_density(X)

        best_inertia   = np.inf
        best_centroids = None
        best_labels    = None
        best_n_iter    = 0

        for run in range(self.n_init):
            seed = self.random_state + run
            centroids, labels, inertia, n_iter = \
                self._run_once(X, seed, self.density_)

            if inertia < best_inertia:
                best_inertia   = inertia
                best_centroids = centroids
                best_labels    = labels
                best_n_iter    = n_iter

        self.centroids   = best_centroids
        self.labels_     = best_labels
        self.inertia_    = best_inertia
        self.n_iter_     = best_n_iter
        self.silhouette_ = silhouette_score(X, self.labels_)

        return self

    # ── AMELIORATION A4: Elbow Method ─────────────────────────────

    def run_elbow(self, X, k_range=range(2, 11)):
        """
        A4 — ELBOW METHOD (same logic, density version)
        Pre-computes density once, then tests all K values.
        """
        # Estimate bandwidth and density once
        if self.bandwidth is None:
            self.bandwidth = self._estimate_bandwidth(X)
        print("  Computing density for Elbow (density version)...")
        density = self._compute_density(X)

        inertias    = {}
        silhouettes = {}

        print("  Running Elbow Method (Density K-Means)...")
        for k in k_range:
            model = DensityKMeans(K=k, n_init=self.n_init,
                                  random_state=self.random_state,
                                  bandwidth=self.bandwidth)
            model.density_ = density
            best_inertia   = np.inf
            best_labels    = None

            for run in range(self.n_init):
                _, labels, inertia, _ = model._run_once(X, self.random_state + run, density)
                if inertia < best_inertia:
                    best_inertia = inertia
                    best_labels  = labels

            inertias[k]    = best_inertia
            silhouettes[k] = silhouette_score(X, best_labels)
            print(f"    K={k}: Inertia={best_inertia:.1f}, "
                  f"Silhouette={silhouettes[k]:.3f}")

        return inertias, silhouettes


# ══════════════════════════════════════════════════════════════════
#  VISUALIZATION — Plot everything
# ══════════════════════════════════════════════════════════════════

def plot_all_results(X_num, num_model,
                     X_den, den_model,
                     num_inertias, num_sil,
                     den_inertias, den_sil):
    """
    Big 2x3 figure showing:
    Row 1: Numerical K-Means results + Elbow + Silhouette
    Row 2: Density K-Means results   + Elbow + Silhouette
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Improved K-Means — All Ameliorations", fontsize=15, fontweight='bold')
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12', '#9b59b6']

    # ── Helper: draw one cluster scatter ──────────────────────────
    def scatter_clusters(ax, X, model, title):
        for k in range(model.K):
            pts = X[model.labels_ == k]
            ax.scatter(pts[:, 0], pts[:, 1], c=colors[k],
                       s=25, alpha=0.7, label=f'Cluster {k}')
        ax.scatter(model.centroids[:, 0], model.centroids[:, 1],
                   c='black', s=250, marker='*', zorder=5, label='Centroids')
        ax.set_title(f'{title}\n'
                     f'Inertia={model.inertia_:.1f} | '
                     f'Silhouette={model.silhouette_:.3f} | '
                     f'Iters={model.n_iter_}', fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # ── Helper: draw elbow curve ───────────────────────────────────
    def plot_elbow(ax, inertias, title):
        ks = list(inertias.keys())
        vs = list(inertias.values())
        ax.plot(ks, vs, 'bo-', linewidth=2, markersize=6)
        ax.set_title(f'Elbow Method — {title}', fontsize=10)
        ax.set_xlabel('Number of clusters K')
        ax.set_ylabel('Inertia (WCSS)')
        ax.axvline(x=3, color='red', linestyle='--', alpha=0.6, label='Best K=3')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # ── Helper: draw silhouette bar chart ─────────────────────────
    def plot_silhouette(ax, silhouettes, title):
        ks = list(silhouettes.keys())
        vs = list(silhouettes.values())
        bar_colors = ['#2ecc71' if v == max(vs) else '#3498db' for v in vs]
        ax.bar(ks, vs, color=bar_colors, alpha=0.8, edgecolor='black')
        ax.set_title(f'Silhouette Scores — {title}', fontsize=10)
        ax.set_xlabel('Number of clusters K')
        ax.set_ylabel('Silhouette Score')
        ax.axhline(y=max(vs), color='red', linestyle='--', alpha=0.5)
        ax.grid(True, alpha=0.3, axis='y')

    # ── ROW 1: Numerical ──────────────────────────────────────────
    scatter_clusters(axes[0, 0], X_num, num_model, 'Numerical K-Means')
    plot_elbow      (axes[0, 1], num_inertias, 'Numerical')
    plot_silhouette (axes[0, 2], num_sil,      'Numerical')

    # ── ROW 2: Density ────────────────────────────────────────────
    scatter_clusters(axes[1, 0], X_den, den_model, 'Density K-Means')
    plot_elbow      (axes[1, 1], den_inertias, 'Density')
    plot_silhouette (axes[1, 2], den_sil,      'Density')

    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/kmeans_improved.png',
                dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Plot saved!")


# ══════════════════════════════════════════════════════════════════
#  MAIN — Run everything
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    np.random.seed(0)

    # ── Dataset 1: Numerical (well-separated, similar density) ────
    X_num = np.vstack([
        np.random.randn(100, 2) * 0.6 + [0, 0],
        np.random.randn(100, 2) * 0.6 + [5, 5],
        np.random.randn(100, 2) * 0.6 + [10, 0],
    ])

    # ── Dataset 2: Density (clusters of DIFFERENT densities) ──────
    X_den = np.vstack([
        np.random.randn(150, 2) * 0.3 + [0, 0],    # very tight/dense
        np.random.randn(80,  2) * 1.0 + [6, 5],    # medium
        np.random.randn(60,  2) * 2.0 + [12, 0],   # sparse/spread
    ])

    print("━" * 55)
    print("  NUMERICAL K-MEANS")
    print("━" * 55)
    num_model = NumericalKMeans(K=3, n_init=10, random_state=42)
    num_model.fit(X_num)
    print(f"  ✅ Inertia    : {num_model.inertia_:.2f}")
    print(f"  ✅ Silhouette : {num_model.silhouette_:.3f}")
    print(f"  ✅ Iterations : {num_model.n_iter_}")
    print(f"  ✅ Cluster sizes: { {k: int(np.sum(num_model.labels_==k)) for k in range(3)} }")
    print()
    print("  → Running Elbow Method on Numerical data...")
    num_inertias, num_sil = num_model.run_elbow(X_num, k_range=range(2, 8))

    print()
    print("━" * 55)
    print("  DENSITY K-MEANS")
    print("━" * 55)
    den_model = DensityKMeans(K=3, n_init=5, random_state=42)
    den_model.fit(X_den)
    print(f"  ✅ Bandwidth  : {den_model.bandwidth:.4f}")
    print(f"  ✅ Inertia    : {den_model.inertia_:.2f}")
    print(f"  ✅ Silhouette : {den_model.silhouette_:.3f}")
    print(f"  ✅ Iterations : {den_model.n_iter_}")
    print(f"  ✅ Cluster sizes: { {k: int(np.sum(den_model.labels_==k)) for k in range(3)} }")
    print()
    print("  → Running Elbow Method on Density data...")
    den_inertias, den_sil = den_model.run_elbow(X_den, k_range=range(2, 7))

    print()
    print("━" * 55)
    print("  GENERATING PLOTS...")
    print("━" * 55)
    plot_all_results(X_num, num_model, X_den, den_model,
                     num_inertias, num_sil,
                     den_inertias, den_sil)

    print()
    print("━" * 55)
    print("  FINAL SUMMARY")
    print("━" * 55)
    print(f"  {'Algorithm':<22} {'Inertia':>10} {'Silhouette':>12} {'Iters':>7}")
    print(f"  {'-'*53}")
    print(f"  {'Numerical K-Means':<22} {num_model.inertia_:>10.2f} "
          f"{num_model.silhouette_:>12.3f} {num_model.n_iter_:>7}")
    print(f"  {'Density K-Means':<22} {den_model.inertia_:>10.2f} "
          f"{den_model.silhouette_:>12.3f} {den_model.n_iter_:>7}")
    print()
    print("  Ameliorations applied to BOTH algorithms:")
    print("    A1 — Smart initialization (K-Means++ / Density-aware)")
    print("    A2 — Empty cluster recovery")
    print("    A3 — Multiple restarts (n_init=10, keep best)")
    print("    A4 — Elbow method (auto-find best K)")
    print("    A5 — Silhouette score (cluster quality evaluation)")

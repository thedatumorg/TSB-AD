"""
HYDRA: multi-level hierarchical anomaly detection with nearest-neighbor distances (approximate version).

Huang, Liu, Boniol, Paparrizos. "HYDRA: A Multi-Level Hierarchy-Driven Approach for Robust Anomaly Detection in
Time Series." Proceedings of the ACM on Management of Data 4(3), 2026. https://doi.org/10.1145/3802074

Copied from https://github.com/thedatumorg/HYDRA (Apache-2.0), commit 5f76abe: HYDRA/models/HYDRA_approx.py and
HYDRA/models/HNSW_index.py in one file. Changes, for reproducible results:
- the HNSW backend is required (`chroma-hnswlib`, imported as `hnswlib`): upstream fell back silently to exact
  sklearn neighbors when hnswlib was missing, so machines with and without it gave different scores;
- the HNSW index is built with `n_threads` threads (upstream: all cores), so the graph, and the scores, are the
  same on every run;
- the unused pynndescent parameters and the demo are removed.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

try:
    import hnswlib
    _HAS_HNSW = True
except ImportError:
    _HAS_HNSW = False


class ANNIndex:
    """Euclidean nearest neighbors with hnswlib (approximate) or sklearn (exact, only when asked for)."""

    def __init__(self, metric="euclidean", backend="hnsw", hnsw_M=16, hnsw_ef_construction=200, hnsw_ef=200,
                 n_threads=1):
        if backend not in {"hnsw", "sklearn"}:
            raise ValueError(f"Unknown ANN backend: {backend}. Choose from {{'hnsw', 'sklearn'}}.")
        if backend == "hnsw" and not _HAS_HNSW:
            raise ImportError("HYDRA needs hnswlib: pip install chroma-hnswlib (see TSB_AD/models/README.md)")
        self.metric = metric
        self.backend = backend
        self.n_threads = n_threads
        self.hnsw_M = hnsw_M
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef = hnsw_ef
        self.hnsw_space = "l2" if metric == "euclidean" else "ip"
        self._fitted = False
        self._X = None
        self._index = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float32, order="C")
        self._X = X
        n, d = X.shape

        if self.backend == "hnsw":
            p = hnswlib.Index(space=self.hnsw_space, dim=d)
            p.init_index(max_elements=n, ef_construction=self.hnsw_ef_construction, M=self.hnsw_M)
            p.add_items(X, num_threads=self.n_threads)  # parallel insertion builds a different graph on every run
            p.set_ef(self.hnsw_ef)
            self._index = p

        else:  # sklearn
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(
                n_neighbors=2, algorithm="auto", metric=self.metric,
                n_jobs=self.n_threads if self.n_threads != 0 else None
            )
            nn.fit(X)
            self._index = nn

        self._fitted = True
        return self

    def kneighbors(self, Xq=None, n_neighbors=1, return_distance=True):
        if not self._fitted:
            raise RuntimeError("ANNIndex not fitted yet.")

        if Xq is None:
            Xq = self._X
            is_self = True
        else:
            is_self = False

        Xq = np.asarray(Xq, dtype=np.float32, order="C")
        k = int(n_neighbors)
        extra = 1 if is_self else 0
        k_query = k + extra

        dist = ind = None
        if self.backend == "hnsw":
            ind, dist = self._index.knn_query(Xq, k=k_query, num_threads=self.n_threads)
            if self.hnsw_space == "l2":
                dist = np.sqrt(dist, where=dist >= 0, out=dist)
        elif self.backend == "sklearn":
            dist, ind = self._index.kneighbors(Xq, n_neighbors=k_query, return_distance=True)
        else:
            raise ValueError(f"Unknown backend at query time: {self.backend}")

        if ind is None or dist is None:
            raise RuntimeError(f"kneighbors() failed for backend={self.backend}")

        if is_self:
            rows = np.arange(ind.shape[0])
            sel = (ind == rows[:, None])
            has_self = sel.any(axis=1)

            pruned_i, pruned_d = [], []
            for i in range(ind.shape[0]):
                if has_self[i]:
                    j = np.argmax(sel[i])
                    mask = np.ones(ind.shape[1], dtype=bool); mask[j] = False
                else:
                    mask = np.ones(ind.shape[1], dtype=bool); mask[0] = False
                pruned_i.append(ind[i][mask][:k])
                pruned_d.append(dist[i][mask][:k])
            ind = np.vstack(pruned_i)
            dist = np.vstack(pruned_d)
        else:
            ind = ind[:, :k]
            dist = dist[:, :k]

        return (dist, ind) if return_distance else ind


def z_score(row):
    std = np.std(row)
    return (row - np.mean(row)) / (std if std > 1e-8 else 1.0)


class HYDRA:
    """
    HiAD: Hierarchical Anomaly Detection with window-based compression (with ANN).
    Compression uses the nearest *non-self* neighbor at every level.
    Each compressed level is scored against its own representatives.
    ANN indexes from subsequent compression iterations are reused where possible.
    """

    def __init__(self, win_size, stride=1, K=2, include_all_windows=True, debug=False,
                 # ANN related
                 ann_backend="hnsw",
                 hnsw_M=16, hnsw_ef_construction=100, hnsw_ef=40,
                 ann_threads=1, random_state=42):
        self.win_size = win_size
        self.stride = stride
        self.K = K
        self.include_all_windows = include_all_windows
        self.debug = debug
        self.rng = np.random.default_rng(random_state)

        # Storage
        self.ts_scores_mat = None
        self.win_scores_mat = None
        self.level0 = None

        # Kept for compatibility with the previous class API. Scoring indexes
        # are temporary and correctly aligned with the compressed levels.
        self.rep_ann_levels = []

        # ANN config
        self.ann_backend = ann_backend
        self.ann_params = dict(
            metric="euclidean",
            backend=ann_backend,
            hnsw_M=hnsw_M,
            hnsw_ef_construction=hnsw_ef_construction,
            hnsw_ef=hnsw_ef,
            n_threads=ann_threads
        )

    # ---------- Core utility functions ----------
    @staticmethod
    def relabel_zero_based(labels):
        """Reassign cluster/parent labels into contiguous 0..m-1 form."""
        _, inv = np.unique(labels, return_inverse=True)
        return inv

    @staticmethod
    def sliding_windows_view(x, win_size, stride=1):
        """Generate overlapping windows from 1D time series using zero-copy view."""
        slides = sliding_window_view(x, window_shape=win_size, axis=0)
        flat = slides.reshape((slides.shape[0], -1))
        return flat[::stride, :].astype(np.float32, copy=False)

    @staticmethod
    def compute_count(nearest_idx, N):
        """Count how many times each index is chosen as nearest neighbor."""
        return np.bincount(nearest_idx, minlength=N)

    @staticmethod
    def compress_once_dir(nearest_idx, count, rng=None):
        """
        Perform one-step directed merging:
        - If node i and j are nearest neighbors, orient toward larger count;
          resolve ties randomly, as in the original implementation.
        - Break occasional directed cycles before path compression, so K=1
          cannot hang on two mutually nearest-neighbor windows.
        """
        if rng is None:
            rng = np.random.default_rng()

        N = len(nearest_idx)
        parent = np.arange(N, dtype=np.int64)

        for i in range(N):
            j = nearest_idx[i]
            if i == j:
                continue
            if count[j] > count[i]:
                parent[i] = j
            elif count[j] < count[i]:
                parent[j] = i
            else:
                if rng.random() < 0.5:
                    parent[i] = j
                else:
                    parent[j] = i

        # The original independent random tie decisions can form a cycle
        # (e.g. 0 -> 1 -> 0 for a mutual nearest-neighbor pair). Resolve only
        # such cycles; all other parent links and random choices are preserved.
        visited_by = np.full(N, -1, dtype=np.int64)
        resolved = np.zeros(N, dtype=bool)
        for start in range(N):
            if resolved[start]:
                continue
            cur = start
            while not resolved[cur] and visited_by[cur] != start:
                visited_by[cur] = start
                cur = int(parent[cur])
            if not resolved[cur] and visited_by[cur] == start:
                cycle = [cur]
                nxt = int(parent[cur])
                while nxt != cur:
                    cycle.append(nxt)
                    nxt = int(parent[nxt])
                if len(cycle) > 1:
                    # Prefer the more popular node; draw randomly among ties.
                    cycle = np.asarray(cycle, dtype=np.int64)
                    top = cycle[count[cycle] == np.max(count[cycle])]
                    root = int(rng.choice(top))
                    parent[root] = root
            cur = start
            while not resolved[cur]:
                resolved[cur] = True
                cur = int(parent[cur])

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(N):
            parent[i] = find(i)

        roots = np.flatnonzero(parent == np.arange(N))
        labels = HYDRA.relabel_zero_based(parent)

        return labels, roots

    @staticmethod
    def reverse_windowing_min(score_win, win_size, stride):
        """
        Map window-level anomaly scores back to time series points.
        Uses averaging when multiple windows overlap the same point.
        """
        if stride == 1:
            num_win = len(score_win)
            weights = np.ones(win_size, dtype=float)
            out = np.convolve(score_win, weights, mode="full")
            denom = np.convolve(np.ones(num_win), weights, mode="full")
            return out[: denom.size] / denom
        else:
            num_win = len(score_win)
            T = stride * (num_win - 1) + win_size
            out = np.zeros(T, dtype=float)
            cnt = np.zeros(T, dtype=float)
            idx = np.arange(win_size)
            for i, s in enumerate(score_win):
                pos = i * stride + idx
                out[pos] += s
                cnt[pos] += 1
            return out / np.maximum(cnt, 1.0)

    # ---------- ANN helpers ----------
    def _build_ann(self, X):
        return ANNIndex(**self.ann_params).fit(X)

    def _nearest_indices_and_dist(self, X, n_neighbors=2, ann_obj=None):
        """
        Return non-self neighbor distances and indices and the index used.
        - If ann_obj is provided, reuse it; otherwise build a new index.
        """
        ann = ann_obj if ann_obj is not None else self._build_ann(X)
        dist, ind = ann.kneighbors(None, n_neighbors=n_neighbors, return_distance=True)  # self-query
        return dist, ind, ann

    # ---------- Hierarchical compression (store per-level ANN for scoring) ----------
    def tree_compress_collect_levels(self, windows):
        """
        Perform hierarchical compression of windows until reaching K representatives.
        Returns representative indices, parent mappings, and ANN indexes
        built on the PRE-compression representative set at each iteration.
        """
        N = len(windows)
        levels = [np.arange(N, dtype=np.int64)]
        parent_maps = []
        rep_levels_idx = []
        rep_ann_levels = []

        cur_idx = levels[-1]  # indices of all windows (L=0)
        cur_win = windows[cur_idx]  # database at level L
        level_id = 0

        while len(cur_idx) > self.K:
            # 1) Build index on R_L for nearest NON-SELF neighbor queries.
            #    n_neighbors=1 also works when R_L has only two members (K=1).
            dist_full, nn_full, ann_cur = self._nearest_indices_and_dist(cur_win, n_neighbors=1)
            dist = dist_full[:, 0]
            nn = nn_full[:, 0].astype(np.int64)

            # 2) Count popularity and compress to obtain reps(L+1)
            cnt = self.compute_count(nn, len(cur_idx))
            labels, roots = self.compress_once_dir(nn, cnt, self.rng)

            # Keep actual directed-merging roots, not arbitrary first cluster members.
            parent_maps.append(labels)
            next_idx = cur_idx[roots]
            rep_levels_idx.append(next_idx)

            # 3) Save index built on R_L.  It can score R_L, not R_(L+1).
            rep_ann_levels.append(ann_cur)

            # 4) Move to the next level
            levels.append(next_idx)
            cur_idx = next_idx
            cur_win = windows[cur_idx]
            level_id += 1

            # Record level-0 1NN distances for include_all_windows
            if level_id == 1:
                self.level0 = dist.astype(np.float32, copy=False)

        return rep_levels_idx, parent_maps, rep_ann_levels

    # ---------- Main pipeline ----------
    def compress_and_score_multi(self, X):
        """
        Run hierarchical compression and compute multi-level anomaly scores.
        Returns
        -------
        ts_scores_mat : array, shape (L, T)
            Time series anomaly scores at each level.
        win_scores_mat : array, shape (L, num_win)
            Window anomaly scores at each level.
        """
        # A model may be reused on multiple inputs: never reuse old level-0 scores.
        self.level0 = None
        self.ts_scores_mat = None
        self.win_scores_mat = None
        if self.K < 1:
            raise ValueError("K must be >= 1")

        X = np.asarray(X)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[1] > 1:
            # For multivariate, z-score each channel first (column-wise)
            X = np.apply_along_axis(z_score, axis=0, arr=X)

        # Windowing
        windows = self.sliding_windows_view(X, self.win_size, self.stride)

        win_scores_list = []
        ts_scores_list = []

        # Compress while retrieving the ANN used for scoring at each level
        rep_idx_levels_core, parent_maps, rep_ann_levels = self.tree_compress_collect_levels(windows)

        # Store hierarchy for visualization
        self.rep_levels_idx = rep_idx_levels_core
        self.parent_maps = parent_maps

        # Level 0: nearest non-self distance among all original windows.
        if self.include_all_windows:
            if self.level0 is None:
                if len(windows) == 1:
                    self.level0 = np.zeros(1, dtype=np.float32)
                else:
                    dist_full, _, _ = self._nearest_indices_and_dist(windows, n_neighbors=1)
                    self.level0 = dist_full[:, 0].astype(np.float32, copy=False)
            win_scores_list.append(self.level0)
            ts_scores_list.append(self.reverse_windowing_min(self.level0, self.win_size, self.stride))
            if self.debug:
                print(f"[Level {0}] reps={len(self.level0)}")

        # Each rep_idx_levels_core[j] is R_(j+1), but rep_ann_levels[j]
        # was built on R_j before compression. Reuse rep_ann_levels[j+1] to
        # score R_(j+1). The final representative level needs one new index.
        for j, rep_idx in enumerate(rep_idx_levels_core):
            if j + 1 < len(rep_ann_levels):
                ann_for_level = rep_ann_levels[j + 1]
            else:
                ann_for_level = self._build_ann(windows[rep_idx])

            # External query: self-matches of representatives are allowed (distance=0).
            dist, _ = ann_for_level.kneighbors(windows, n_neighbors=1, return_distance=True)
            win_scores = dist.ravel().astype(np.float32, copy=False)
            win_scores_list.append(win_scores)
            ts_scores_list.append(self.reverse_windowing_min(win_scores, self.win_size, self.stride))

            if self.debug:
                lvl_k = j + int(self.include_all_windows)
                print(f"[Level {lvl_k}] reps={len(rep_idx)}")

        if not win_scores_list:
            raise ValueError(
                "No scoring levels: include_all_windows=False and no compression "
                "occurred. Choose K < number of windows or include_all_windows=True."
            )

        # Stack outputs
        self.win_scores_mat = np.vstack(win_scores_list)
        self.ts_scores_mat = np.vstack(ts_scores_list)

        return self.ts_scores_mat, self.win_scores_mat

    def ensemble_maxpool_windows(self):
        if self.win_scores_mat is None or self.win_scores_mat.size == 0:
            raise ValueError("Run compress_and_score_multi first before ensemble.")

        W = self.win_scores_mat.astype(float, copy=True)
        mu = np.nanmean(W, axis=1, keepdims=True)
        sd = np.nanstd(W, axis=1, keepdims=True)
        ok = np.isfinite(sd) & (sd > 0)
        Z = np.zeros_like(W)
        Z[ok[:, 0]] = (W[ok[:, 0]] - mu[ok[:, 0]]) / sd[ok[:, 0]]

        win_score_final = np.max(Z, axis=0)
        ts_score_final = self.reverse_windowing_min(win_score_final, self.win_size, self.stride)
        return ts_score_final, win_score_final

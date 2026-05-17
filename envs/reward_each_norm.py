import numpy as np


class Reward:
    """
    Reward = w1 * z(production) - w2 * z(cost)

    - production: XMEAS[production_index]
    - cost: cost_fn(obs)

    z(x) = (x - mean) / std
    Means/stds can be:
      - provided explicitly, or
      - estimated online from first `warmup_steps` calls (default)
    """

    def __init__(
        self,
        cost_fn,
        production_index=17,   # 1-based XMEAS index
        warmup_steps=50,       # first N steps: estimate mean/std
        eps=1e-8,
        stats=None,            # optional dict: {"p_mean":..., "p_std":..., "c_mean":..., "c_std":...}
        w1=1.0,
        w2=1.0,
    ):
        self.cost_fn = cost_fn
        self.prod_idx0 = int(production_index) - 1
        self.warmup_steps = int(warmup_steps)
        self.eps = float(eps)
        self.w1 = float(w1)
        self.w2 = float(w2)

        # running stats accumulators
        self._n = 0
        self._p_sum = 0.0
        self._p_sumsq = 0.0
        self._c_sum = 0.0
        self._c_sumsq = 0.0

        # fixed stats (after warmup or if provided)
        self.p_mean = None
        self.p_std = None
        self.c_mean = None
        self.c_std = None

        if stats is not None:
            self.p_mean = float(stats["p_mean"])
            self.p_std = float(stats["p_std"])
            self.c_mean = float(stats["c_mean"])
            self.c_std = float(stats["c_std"])

    def reset(self):
        """Call this at episode reset if you want per-episode scaling."""
        self._n = 0
        self._p_sum = 0.0
        self._p_sumsq = 0.0
        self._c_sum = 0.0
        self._c_sumsq = 0.0
        self.p_mean = None
        self.p_std = None
        self.c_mean = None
        self.c_std = None

    def _finalize(self):
        # compute mean/std from accumulators
        n = max(self._n, 1)
        p_mean = self._p_sum / n
        c_mean = self._c_sum / n

        p_var = self._p_sumsq / n - p_mean * p_mean
        c_var = self._c_sumsq / n - c_mean * c_mean

        self.p_mean = float(p_mean)
        self.c_mean = float(c_mean)
        self.p_std = float(np.sqrt(max(p_var, 0.0)) + self.eps)
        self.c_std = float(np.sqrt(max(c_var, 0.0)) + self.eps)

    def __call__(self, obs, prev_mv, mv, shutdown=False):
        obs = np.asarray(obs, dtype=np.float64)

        p = float(obs[self.prod_idx0])
        c = float(self.cost_fn(obs))

        # warmup: estimate stats
        if self.p_mean is None:
            self._n += 1
            self._p_sum += p
            self._p_sumsq += p * p
            self._c_sum += c
            self._c_sumsq += c * c

            if self._n >= self.warmup_steps:
                self._finalize()

            # during warmup, return weighted unnormalized reward
            return float(self.w1 * p - self.w2 * c)

        # normalized reward: weighted influence
        zp = (p - self.p_mean) / self.p_std
        zc = (c - self.c_mean) / self.c_std
        return float(self.w1 * zp - self.w2 * zc)
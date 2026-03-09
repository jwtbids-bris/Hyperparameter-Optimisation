import math
import numpy as np

class TPE:
    def __init__(self,
                 gamma=0.2, # good/bad split
                 n_startup=10, # random sample to start
                 n_candidates=64, # how many lambda are sampled to find each config
                 prior_weight=1.0,
                 min_bandwidth=0.1, # for stability
                 seed=42):
        # save hyperparameters
        self.gamma = gamma
        self.n_startup = n_startup
        self.n_candidates = n_candidates
        self.prior_weight = prior_weight
        self.min_bandwidth = min_bandwidth
        self.rng = np.random.default_rng(seed)

        self.space = {
            "num_conv":    {"type": "categorical", "values": [1, 2, 3]},
            "num_fc":      {"type": "categorical", "values": [1, 2]}, 
            "num_filters": {"type": "pow2_round", "x_low": 4.0, "x_high": 7.0},
            "batch_size":  {"type": "categorical", "values": [32, 64, 128, 256]},
            "lr":          {"type": "loguniform", "low": 1e-5, "high": 1e-2},
            "l2_param":    {"type": "loguniform", "low": 1e-5, "high": 1e-2},
        }

        self.trials = []   # list[dict]
        self.losses = []   # list[float]
    
    # Random sampling to get TPE started:
    def sample_random(self):
        cfg = {}
        cfg["num_conv"] = int(self.rng.choice([1, 2, 3])) 
        cfg["num_fc"] = int(self.rng.choice([1, 2]))
        x_nf = self.rng.uniform(4.0, 7.0) # transform
        cfg["num_filters"] = int(np.clip(np.round(2 ** x_nf), 16, 128))
        cfg["batch_size"] = int(self.rng.choice([32, 64, 128, 256]))
        cfg["lr"] = float(10 ** self.rng.uniform(-5, -2))
        cfg["l2_param"] = float(10 ** self.rng.uniform(-5, -2))
        return cfg

    # Transformation helpers
    def _transform(self, name, x):
        spec = self.space[name]
        if spec["type"] == "loguniform":
            return np.log10(x)
        if spec["type"] == "pow2_round":
            x = np.clip(x, 1e-12, None)
            return np.log2(x)
        return x

    def _inverse_transform(self, name, x):
        spec = self.space[name]
        if spec["type"] == "loguniform":
            return 10 ** x
        if spec["type"] == "pow2_round":
            return int(np.clip(np.round(2 ** x), 16, 128))
        return x

    
    ####################################################################################
    # KDE Helper Functions:
    ####################################################################################
    def _silverman_bandwidth(self, samples):
        samples = np.asarray(samples, dtype=float)
        n = len(samples)

        if n <= 1:
            return self.min_bandwidth
        std = np.std(samples, ddof=1)
        if (not np.isfinite(std)) or std < 1e-12:
            return self.min_bandwidth

        h = 1.06 * std * (n ** (-1 / 5))
        return max(h, self.min_bandwidth)

    def _gaussian_pdf(self, x, mu, h):
        return (1.0 / (h * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mu) / h) ** 2)

    def _kde_pdf_1d(self, x, samples, h):
        if len(samples) == 0:
            return 1e-12
        return np.mean([self._gaussian_pdf(x, s, h) for s in samples]) + 1e-12

    # Samples a hyperparameter value from the KDE distribution:
    def _sample_from_kde_1d(self, samples, low, high):
        samples = np.asarray(samples, dtype=float)
        if len(samples) == 0:
            return float(self.rng.uniform(low, high))

        h = self._silverman_bandwidth(samples) # silvermans rule of thumb
        centre = float(self.rng.choice(samples)) # chooses random sample as centre
        x = centre + self.rng.normal(0.0, h) # adds gaussian noise
        return float(np.clip(x, low, high))

    #######################################################
    # Helper functions for catergorical distribution:
    #######################################################

    def _categorical_probs(self, values, observed_values):
        counts = {v: 0.0 for v in values}
        for x in observed_values: # counts observations of each value
            counts[x] += 1.0

        alpha = self.prior_weight # laplace smoothing to prevent 0 probabilities
        total = sum(counts.values()) + alpha * len(values) # computes total mass

        probs = {v: (counts[v] + alpha) / total for v in values} 
        return probs

    def _sample_categorical(self, probs):
        vals = list(probs.keys())
        ps = np.array([probs[v] for v in vals], dtype=float)
        ps = ps / ps.sum()
        idx = self.rng.choice(len(vals), p=ps)
        return vals[idx]

    
    ####################################################################################
    # KDE Estimation
    ####################################################################################
    
    def _split_good_bad(self):
        n = len(self.losses)
        if n == 0:
            return [], [], None

        n_good = max(1, int(math.ceil(self.gamma * n)))
        order = np.argsort(self.losses)

        good_idx = order[:n_good]
        bad_idx = order[n_good:]

        good_trials = [self.trials[i] for i in good_idx]
        bad_trials = [self.trials[i] for i in bad_idx]
        z_star = self.losses[good_idx[-1]]

        return good_trials, bad_trials, z_star

    # Marginal densities g and b:
    def _good_bad_pdf_for_param(self, param_name, value, good_trials, bad_trials):
        spec = self.space[param_name]
    
        # Categorical / discrete parameters
        if spec["type"] == "categorical":
            values = spec["values"]
    
            good_obs = [t[param_name] for t in good_trials]
            bad_obs = [t[param_name] for t in bad_trials]
    
            g_probs = self._categorical_probs(values, good_obs)
            b_probs = self._categorical_probs(values, bad_obs)
    
            g = g_probs[value]
            b = b_probs[value]
            return g, b
    
        # Continuous log-uniform parameters
        elif spec["type"] == "loguniform":
            low_t = np.log10(spec["low"])
            high_t = np.log10(spec["high"])
    
            x_t = self._transform(param_name, value)
    
            good_obs = [self._transform(param_name, t[param_name]) for t in good_trials]
            bad_obs = [self._transform(param_name, t[param_name]) for t in bad_trials]
    
            if len(good_obs) == 0:
                g = 1.0 / (high_t - low_t)
            else:
                hg = self._silverman_bandwidth(good_obs)
                g = self._kde_pdf_1d(x_t, good_obs, hg)
    
            if len(bad_obs) == 0:
                b = 1.0 / (high_t - low_t)
            else:
                hb = self._silverman_bandwidth(bad_obs)
                b = self._kde_pdf_1d(x_t, bad_obs, hb)
    
            return g, b
    
        # only for num_filters
        elif spec["type"] == "pow2_round":
            low_t = spec["x_low"]
            high_t = spec["x_high"]
    
            x_t = self._transform(param_name, value)
            good_obs = [self._transform(param_name, t[param_name]) for t in good_trials]
            bad_obs = [self._transform(param_name, t[param_name]) for t in bad_trials]
    
            if len(good_obs) == 0:
                g = 1.0 / (high_t - low_t)
            else:
                hg = self._silverman_bandwidth(good_obs)
                g = self._kde_pdf_1d(x_t, good_obs, hg)
    
            if len(bad_obs) == 0:
                b = 1.0 / (high_t - low_t)
            else:
                hb = self._silverman_bandwidth(bad_obs)
                b = self._kde_pdf_1d(x_t, bad_obs, hb)
    
            return g, b

        # Incase other argument been entered:
        else: 
            raise ValueError(f"Unknown parameter type for {param_name}")

    # Joint density - using log for stability
    def _score_config(self, cfg, good_trials, bad_trials):
        log_g = 0.0  
        log_b = 0.0

        for param_name in self.space.keys():
            g, b = self._good_bad_pdf_for_param(param_name, cfg[param_name], good_trials, bad_trials)
            log_g += math.log(g + 1e-32)
            log_b += math.log(b + 1e-32)

        log_ratio = log_b - log_g
        return log_g, log_b, log_ratio

    # Sample candidate from g(lambda):
    def _sample_from_good_model(self, good_trials):
        cfg = {}
    
        for param_name, spec in self.space.items():
            if spec["type"] == "categorical":
                good_obs = [t[param_name] for t in good_trials]
                probs = self._categorical_probs(spec["values"], good_obs)
                cfg[param_name] = self._sample_categorical(probs)
    
            elif spec["type"] == "loguniform":
                good_obs = [self._transform(param_name, t[param_name]) for t in good_trials]
                low_t = np.log10(spec["low"])
                high_t = np.log10(spec["high"])
                sample_t = self._sample_from_kde_1d(good_obs, low_t, high_t)
                cfg[param_name] = float(self._inverse_transform(param_name, sample_t))
    
            elif spec["type"] == "pow2_round":
                good_obs = [self._transform(param_name, t[param_name]) for t in good_trials]
                low_t = spec["x_low"]
                high_t = spec["x_high"]
                sample_t = self._sample_from_kde_1d(good_obs, low_t, high_t)
                cfg[param_name] = int(self._inverse_transform(param_name, sample_t))
    
            else:
                raise ValueError(f"Unknown type for {param_name}")
    
        return cfg

    ###########################################################################
    # SUGGEST NEW HYPERPARAMETER
    ###########################################################################
    def suggest(self):
        # If starting up, randomly generate:
        if len(self.trials) < self.n_startup:
            return self.sample_random()

        # Split all trials into good and bad
        good_trials, bad_trials, _ = self._split_good_bad()

        # If no good samples, return random
        if len(good_trials) == 0:
            return self.sample_random()

        # Sample n_candidates samples:
        candidates = [self._sample_from_good_model(good_trials) for _ in range(self.n_candidates)]

        # Pick candidate minimising b/g
        best_cfg = None
        best_log_ratio = float("inf")
        for cfg in candidates:
            _, _, log_ratio = self._score_config(cfg, good_trials, bad_trials)
            if log_ratio < best_log_ratio:
                best_log_ratio = log_ratio
                best_cfg = cfg
        return best_cfg

    # Records result of one eval
    def observe(self, cfg, loss):
        self.trials.append(dict(cfg))
        self.losses.append(float(loss))

    # Return best trial
    def best_trial(self):
        if len(self.losses) == 0:
            return None, None
        idx = int(np.argmin(self.losses))
        return self.trials[idx], self.losses[idx]

    def results_dataframe(self):
        try:
            import pandas as pd
        except ImportError:
            return None

        rows = []
        for cfg, loss in zip(self.trials, self.losses):
            row = dict(cfg)
            row["val_loss"] = loss
            rows.append(row)
        return pd.DataFrame(rows).sort_values("val_loss", ascending=True).reset_index(drop=True)
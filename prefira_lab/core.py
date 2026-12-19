"""Toy simulation of PreFira (arXiv:2612.27732): historical prescaling for
subspace optimization, and the two Fira failure mechanisms it fixes.

Fira (building on GaLore) keeps Adam states in a rank-r subspace P and adds
back the discarded residual gradient E = (I - P P^T) G, scaled column-wise by

    q_j = ||N_:,j|| / (||R_:,j|| + eps),   R = P^T G,  N = projected Adam dir.

PreFira's paper shows two ways this breaks and fixes both:

1. Zero scaling: if a column's projected gradient vanishes (the subspace
   captured only noise), q_j = 0 and the residual -- which may hold the
   entire true gradient -- is completely suppressed.  Fix: lower clipping
   k_j = max(alpha, b_j).
2. Same-sample coupling: q_j and the residual come from the *same* stochastic
   gradient, so Cov(q_j, alignment_j) can be negative enough to reverse the
   expected descent direction even when every q_j > 0.  Fix: historical
   prescaling -- b_t is a bias-corrected EMA of *past* ratios, fixed before
   the current sample is drawn, so the covariance term is exactly zero.

Plus momentum transport when the projection basis refreshes.

This module implements the optimizer family exactly as in the paper's
Section 2.2 / Algorithm 1 (AMSGrad-style Vmax, bias correction
c_t = sqrt(1-beta2^(t+1)) / (1-beta1^(t+1))), the paper's zero-scaling
counterexample construction (Eq. 10-11), an exact two-point same-sample
coupling oracle built from the paper's Figure 2 numbers (favourable residual
5 attenuated to 25/9, unfavourable -3 amplified to -6), a matrix oracle where
the adverse coupling arises from the q formula itself, and benign quadratic
problems for the regime where Fira works fine.  Pure standard library.
"""

import math
import random

# --------------------------------------------------------------------------
# small dense-matrix helpers (list of lists)
# --------------------------------------------------------------------------

def zeros(m, n):
    return [[0.0] * n for _ in range(m)]


def eye_col(m, i):
    v = [0.0] * m
    v[i] = 1.0
    return v


def transpose(A):
    return [list(col) for col in zip(*A)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def fro(A):
    return math.sqrt(sum(x * x for row in A for x in row))


def inner(A, B):
    return sum(a * b for ra, rb in zip(A, B) for a, b in zip(ra, rb))


def col_norms(A):
    m, n = len(A), len(A[0])
    return [math.sqrt(sum(A[i][j] ** 2 for i in range(m))) for j in range(n)]


def jacobi_eig(A, sweeps=100):
    """Eigendecomposition of a symmetric matrix by cyclic Jacobi rotations.

    Returns (eigenvalues, eigenvectors-as-columns) sorted descending.
    """
    n = len(A)
    a = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n)
                            if i != j))
        if off < 1e-14:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p]) \
                    if a[p][p] != a[q][q] else math.pi / 4.0
                # choose rotation that annihilates a[p][q]
                diff = a[q][q] - a[p][p]
                if abs(a[p][q]) < 1e-12 * (abs(diff) + 1e-300):
                    t = a[p][q] / diff if diff != 0 else 0.0
                else:
                    phi = diff / (2.0 * a[p][q])
                    t = (1.0 if phi >= 0 else -1.0) / (abs(phi) + math.sqrt(phi * phi + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = V[k][p], V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
    vals = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: -vals[i])
    vals = [vals[i] for i in order]
    V = [[V[row][i] for i in order] for row in range(n)]
    return vals, V


def top_svd_basis(G, r):
    """Top-r left singular vectors of G (m x r, orthonormal columns)."""
    m = len(G)
    cov = matmul(G, transpose(G))
    _, V = jacobi_eig(cov)
    return [[V[i][j] for j in range(r)] for i in range(m)]


def orthonormality_error(P):
    r = len(P[0])
    G = matmul(transpose(P), P)
    return max(abs(G[i][j] - (1.0 if i == j else 0.0))
               for i in range(r) for j in range(r))


# --------------------------------------------------------------------------
# optimizer family
# --------------------------------------------------------------------------

class SubspaceAdam:
    """GaLore / Fira / PreFira family, paper Section 2.2 + Algorithm 1.

    timing:
      'none'       GaLore: residual discarded (scale 0)
      'current'    Fira: q from the current stochastic gradient
      'historical' PreFira prescaling: bias-corrected EMA of past q
                   (rho=0 is one-step delayed scaling)
      'independent' q recomputed with an independent gradient sample's
                   projected norm (same N): kills coupling, keeps freshness
      'matrix'     one scalar q for all columns (matrix-level scaling)
      'matrix_hist' matrix-level historical EMA
      'unit'       residual added unscaled (GaLore+SGD-residual)
    clip_low / clip_high bound the applied scale (PreFira: clip_low=alpha).
    limiter_gamma: Fira norm-growth limiter on the residual update.
    transport: transport first moment across basis refreshes (PreFira).
    """

    def __init__(self, m, n, rank=1, eta=0.05, beta1=0.9, beta2=0.999,
                 eps=1e-8, timing="current", rho=0.8, clip_low=0.0,
                 clip_high=None, tau=200, transport=False,
                 limiter_gamma=None, fixed_P=None, amsgrad=True):
        self.m, self.n, self.rank = m, n, rank
        self.eta, self.beta1, self.beta2, self.eps = eta, beta1, beta2, eps
        self.timing, self.rho = timing, rho
        self.clip_low, self.clip_high = clip_low, clip_high
        self.tau, self.transport = tau, transport
        self.limiter_gamma = limiter_gamma
        self.fixed_P = fixed_P
        self.amsgrad = amsgrad
        self.P = fixed_P
        self.M = zeros(rank, n)
        self.V = zeros(rank, n)
        self.Vmax = zeros(rank, n)
        self.h = [0.0] * n          # EMA state of past ratios
        self.h_scalar = 0.0
        self.prev_res_norm = None
        self.t = 0
        self.last = {}

    # -- state size accounting (floats) ------------------------------------
    def state_floats(self):
        base = 2 * self.rank * self.n          # M, V (Vmax reuses V slot count
        if self.amsgrad:                        # in this toy; counted apart)
            base += self.rank * self.n
        base += self.m * self.rank              # projection basis P
        if self.timing in ("historical", "matrix_hist"):
            base += self.n                      # PreFira's extra O(n) state
        return base

    def _historical_b(self):
        if self.t == 0:
            return [0.0] * self.n
        denom = 1.0 - self.rho ** self.t
        return [hj / denom for hj in self.h]

    def step(self, G, G_indep=None):
        """One step on stochastic gradient G. Returns update direction D
        (parameters move W <- W - eta * D)."""
        t = self.t
        refreshed = False
        if self.fixed_P is not None:
            P = self.fixed_P
        elif self.P is None or t % self.tau == 0:
            new_P = top_svd_basis(G, self.rank)
            if self.P is not None and self.transport:
                # Mbar = P_new^T P_old M   (Eq. 18)
                self.M = matmul(matmul(transpose(new_P), self.P), self.M)
            refreshed = self.P is not None
            self.P = new_P
            P = self.P
        else:
            P = self.P

        R = matmul(transpose(P), G)                       # r x n
        PR = matmul(P, R)
        E = [[G[i][j] - PR[i][j] for j in range(self.n)]
             for i in range(self.m)]

        b1, b2 = self.beta1, self.beta2
        for i in range(self.rank):
            for j in range(self.n):
                self.M[i][j] = b1 * self.M[i][j] + (1 - b1) * R[i][j]
                self.V[i][j] = b2 * self.V[i][j] + (1 - b2) * R[i][j] ** 2
                if self.amsgrad:
                    self.Vmax[i][j] = max(self.Vmax[i][j], self.V[i][j])
        c_t = math.sqrt(1.0 - b2 ** (t + 1)) / (1.0 - b1 ** (t + 1))
        N = [[c_t * self.M[i][j] /
              (math.sqrt(self.Vmax[i][j] if self.amsgrad else self.V[i][j])
               + self.eps)
              for j in range(self.n)] for i in range(self.rank)]

        n_norm = col_norms(N)
        r_norm = col_norms(R)
        q = [n_norm[j] / (r_norm[j] + self.eps) for j in range(self.n)]
        q_scalar = fro(N) / (fro(R) + self.eps)

        if self.timing == "none":
            s = [0.0] * self.n
        elif self.timing == "unit":
            s = [1.0] * self.n
        elif self.timing == "current":
            s = q[:]
        elif self.timing == "historical":
            s = self._historical_b()
        elif self.timing == "independent":
            if G_indep is None:
                raise ValueError("independent timing needs G_indep")
            R2 = matmul(transpose(P), G_indep)
            r2 = col_norms(R2)
            s = [n_norm[j] / (r2[j] + self.eps) for j in range(self.n)]
        elif self.timing == "matrix":
            s = [q_scalar] * self.n
        elif self.timing == "matrix_hist":
            b = 0.0 if t == 0 else self.h_scalar / (1.0 - self.rho ** t)
            s = [b] * self.n
        else:
            raise ValueError(self.timing)

        s = [max(self.clip_low, sj) for sj in s]
        if self.clip_high is not None:
            s = [min(self.clip_high, sj) for sj in s]

        PN = matmul(P, N)
        res = [[E[i][j] * s[j] for j in range(self.n)] for i in range(self.m)]
        limiter_factor = 1.0
        if self.limiter_gamma is not None:
            rn = fro(res)
            if self.prev_res_norm and rn > self.limiter_gamma * self.prev_res_norm:
                limiter_factor = self.limiter_gamma * self.prev_res_norm / rn
                res = [[x * limiter_factor for x in row] for row in res]
            self.prev_res_norm = fro(res)

        D = [[PN[i][j] + res[i][j] for j in range(self.n)]
             for i in range(self.m)]

        # reserve current ratios for the future (PreFira step 11)
        for j in range(self.n):
            self.h[j] = self.rho * self.h[j] + (1 - self.rho) * q[j]
        self.h_scalar = self.rho * self.h_scalar + (1 - self.rho) * q_scalar

        self.last = {"q": q, "s": s, "R": R, "E": E, "N": N, "P": P,
                     "refreshed": refreshed,
                     "limiter_factor": limiter_factor,
                     "res_norm": fro(res)}
        self.t += 1
        return D


class FullAdam:
    """Full-parameter Adam baseline (paper Eq. 3-4)."""

    def __init__(self, m, n, eta=0.05, beta1=0.9, beta2=0.999, eps=1e-8):
        self.m, self.n, self.eta = m, n, eta
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.M, self.V, self.Vmax = zeros(m, n), zeros(m, n), zeros(m, n)
        self.t = 0
        self.last = {}

    def state_floats(self):
        return 3 * self.m * self.n

    def step(self, G, G_indep=None):
        t, b1, b2 = self.t, self.beta1, self.beta2
        for i in range(self.m):
            for j in range(self.n):
                self.M[i][j] = b1 * self.M[i][j] + (1 - b1) * G[i][j]
                self.V[i][j] = b2 * self.V[i][j] + (1 - b2) * G[i][j] ** 2
                self.Vmax[i][j] = max(self.Vmax[i][j], self.V[i][j])
        c_t = math.sqrt(1.0 - b2 ** (t + 1)) / (1.0 - b1 ** (t + 1))
        D = [[c_t * self.M[i][j] / (math.sqrt(self.Vmax[i][j]) + self.eps)
              for j in range(self.n)] for i in range(self.m)]
        self.t += 1
        return D


def make_optimizer(name, m, n, **kw):
    """Named arms used across benchmarks."""
    presets = {
        "galore":        dict(timing="none"),
        "fira":          dict(timing="current"),
        "fira_clip":     dict(timing="current", clip_low=0.1),
        "prescale":      dict(timing="historical", rho=0.0),
        "ema":           dict(timing="historical", rho=0.8),
        "prefira":       dict(timing="historical", rho=0.8, clip_low=0.1,
                              transport=True),
        "prefira_rho0":  dict(timing="historical", rho=0.0, clip_low=0.1,
                              transport=True),
        "independent":   dict(timing="independent", clip_low=0.1),
        "matrix_fira":   dict(timing="matrix"),
        "unit_residual": dict(timing="unit"),
    }
    if name == "full_adam":
        return FullAdam(m, n, eta=kw.get("eta", 0.05),
                        beta1=kw.get("beta1", 0.9), beta2=kw.get("beta2", 0.999),
                        eps=kw.get("eps", 1e-8))
    cfg = dict(presets[name])
    cfg.update(kw)
    return SubspaceAdam(m, n, **cfg)


# --------------------------------------------------------------------------
# Problem 1: the paper's zero-scaling counterexample (Eq. 10-11)
# --------------------------------------------------------------------------

class ZeroScalingProblem:
    """f(W) = (L/2)||e1^T W||^2,  Ghat = grad f + xi * sigma_tilde * D,
    D = diag(0, 1, sqrt2, ..., sqrt(n-1)), xi Rademacher, W0 = lam e1 e1^T.
    If L*lam < sigma_tilde every noise singular value dominates the signal,
    the top-r subspace is orthogonal to e1, R_:,1 = 0, q_1 = 0, and the true
    gradient (entirely in the residual) is suppressed forever."""

    def __init__(self, n=10, L=1.0, lam=0.5, sigma_tilde=1.0, seed=0):
        self.n, self.L, self.lam, self.sigma_tilde = n, L, lam, sigma_tilde
        self.rng = random.Random(seed)
        self.W = zeros(n, n)
        self.W[0][0] = lam

    def loss(self):
        return 0.5 * self.L * sum(x * x for x in self.W[0])

    def grad_norm(self):
        return self.L * math.sqrt(sum(x * x for x in self.W[0]))

    def true_grad(self):
        G = zeros(self.n, self.n)
        for j in range(self.n):
            G[0][j] = self.L * self.W[0][j]
        return G

    def sample_grad(self):
        xi = 1.0 if self.rng.random() < 0.5 else -1.0
        G = self.true_grad()
        for i in range(1, self.n):
            G[i][i] += xi * self.sigma_tilde * math.sqrt(i)
        return G


def run_zero_scaling(name, steps=5000, eta=0.05, rank=1, tau=200, seed=0,
                     n=10, L=1.0, lam=0.5, sigma_tilde=1.0, **kw):
    prob = ZeroScalingProblem(n=n, L=L, lam=lam, sigma_tilde=sigma_tilde,
                              seed=seed)
    opt = make_optimizer(name, n, n, rank=rank, eta=eta, tau=tau, **kw)
    q1_seen, s1_seen = [], []
    for _ in range(steps):
        if not math.isfinite(prob.grad_norm()) or prob.grad_norm() > 1e100:
            break                      # diverged; keep the huge value
        G = prob.sample_grad()
        G2 = prob.sample_grad() if name == "independent" else None
        D = opt.step(G, G_indep=G2)
        for i in range(n):
            for j in range(n):
                prob.W[i][j] -= eta * D[i][j]
        if isinstance(opt, SubspaceAdam):
            q1_seen.append(opt.last["q"][0])
            s1_seen.append(opt.last["s"][0])
    return {"loss": prob.loss(), "grad_norm": prob.grad_norm(),
            "w00": prob.W[0][0],
            "q1_max": max(q1_seen) if q1_seen else None,
            "s1_mean": (sum(s1_seen) / len(s1_seen)) if s1_seen else None}


# --------------------------------------------------------------------------
# Problem 2: same-sample coupling, exact two-point oracle
# --------------------------------------------------------------------------

# Figure 2 of the paper: favourable residual 5 attenuated to 25/9 (q=5/9),
# unfavourable residual -3 amplified to -6 (q=2).  E[a]=1>0, E[q]=23/18,
# E[q a] = (25/9 - 6)/2 = -29/18.  Projected alignment p=2/9 makes the total
# expected alignment -25/18, matching the figure caption.
COUPLING_STATES = ((5.0, 5.0 / 9.0), (-3.0, 2.0))   # (residual a, scale q)
COUPLING_P = 2.0 / 9.0                              # projected alignment


def coupling_expectations(coupling=1.0, clip_low=0.0, clip_high=None,
                          batch=1):
    """Exact E[alignment] for fresh (same-sample) vs historical scaling.

    coupling s in [0,1] interpolates q_state toward its mean:
    q(s) = qbar + s (q_state - qbar); s=0 is independent scaling.
    batch B: q averaged over B i.i.d. draws including the current one --
    enumerated exactly over the 2^B draw combinations (B <= 10).
    """
    states = COUPLING_STATES
    qbar = sum(q for _, q in states) / 2.0

    def clip(q):
        q = max(clip_low, q)
        return min(clip_high, q) if clip_high is not None else q

    # fresh: enumerate current state and B-1 other draws for the average
    fresh = 0.0
    for mask in range(2 ** batch):
        draws = [states[(mask >> k) & 1] for k in range(batch)]
        a_cur = draws[0][0]
        q_avg = sum(qbar + coupling * (q - qbar) for _, q in draws) / batch
        fresh += clip(q_avg) * a_cur / 2 ** batch
    # historical: scale from past draws only, independent of a_cur
    hist = 0.0
    for mask in range(2 ** batch):
        draws = [states[(mask >> k) & 1] for k in range(batch)]
        q_avg = sum(qbar + coupling * (q - qbar) for _, q in draws) / batch
        hist += clip(q_avg) / 2 ** batch
    hist *= sum(a for a, _ in states) / 2.0
    return {"fresh_residual": fresh, "hist_residual": hist,
            "fresh_total": COUPLING_P + fresh,
            "hist_total": COUPLING_P + hist,
            "cov": fresh - qbar * 1.0 if batch == 1 and clip_low == 0
                   and clip_high is None else None,
            "qbar": qbar}


def run_coupling(name, steps=3000, eta=0.001, z0=10.0, seed=0, rho=0.9,
                 clip_low=0.0, clip_high=None, limiter_gamma=None):
    """Scalar linear-region dynamics z_{t+1} = z_t - eta * D_t, f(z)=z,
    D_t = p + s_t a_t with (a_t, q_t) from the two-point oracle.
    name: 'fira' (s=q_t), 'prescale' (s=q_{t-1}), 'ema'/'prefira'
    (bias-corrected EMA of past q, prefira also clips below)."""
    rng = random.Random(seed)
    z = z0
    h, q_prev, prev_abs = 0.0, 0.0, None
    if name == "prefira":
        clip_low = max(clip_low, 0.1)
    for t in range(steps):
        a, q = COUPLING_STATES[0 if rng.random() < 0.5 else 1]
        if name == "fira":
            s = q
        elif name == "prescale":
            s = q_prev
        elif name in ("ema", "prefira"):
            s = 0.0 if t == 0 else h / (1.0 - rho ** t)
        elif name == "independent":
            _, q2 = COUPLING_STATES[0 if rng.random() < 0.5 else 1]
            s = q2
        else:
            raise ValueError(name)
        s = max(clip_low, s)
        if clip_high is not None:
            s = min(clip_high, s)
        D = COUPLING_P + s * a
        if limiter_gamma is not None and prev_abs:
            cap = limiter_gamma * prev_abs
            if abs(D) > cap:
                D = math.copysign(cap, D)
        prev_abs = abs(D)
        z -= eta * D
        h = rho * h + (1 - rho) * q
        q_prev = q
    return z


# Matrix oracle where adverse coupling arises from the q formula itself.
# P = e1 fixed (basis predetermined between refreshes), one column, beta1=
# beta2=eps=0 so N = sign(R) exactly and q = 1/|R|.  States (equiprobable):
#   favourable:   G = (1.8,  5)   q = 1/1.8
#   unfavourable: G = (0.2, -3)   q = 1/0.2 = 5
# True gradient g = E[G] = (1, 1).  Residual alignment a = g2 * E2 = a_state.
MATRIX_COUPLING_STATES = ((1.8, 5.0), (0.2, -3.0))


def matrix_coupling_expectations():
    """Exact enumeration through the real optimizer step (fresh vs delayed
    scale), resetting momentum each draw so N=sign(R) holds exactly."""
    out = {}
    for mode in ("fresh", "historical"):
        total = 0.0
        for cur in MATRIX_COUPLING_STATES:
            for prev in MATRIX_COUPLING_STATES:
                opt = SubspaceAdam(2, 1, rank=1, eta=1.0, beta1=0.0,
                                   beta2=0.0, eps=0.0,
                                   timing="current" if mode == "fresh"
                                   else "historical",
                                   rho=0.0,
                                   fixed_P=[[1.0], [0.0]])
                if mode == "historical":
                    opt.step([[prev[0]], [prev[1]]])   # seed q_prev
                    opt.M = zeros(1, 1); opt.V = zeros(1, 1)
                    opt.Vmax = zeros(1, 1)
                D = opt.step([[cur[0]], [cur[1]]])
                total += (D[0][0] + D[1][0]) / 4.0    # <g, D>, g=(1,1)
        out[mode] = total
    return out


# --------------------------------------------------------------------------
# Problem 3: benign ill-conditioned quadratic (Fira's home turf)
# --------------------------------------------------------------------------

class QuadraticProblem:
    """f(W) = 0.5 * sum_i h_i ||W_i - W*_i||^2, row curvatures h_i
    log-spaced in [h_min, h_max]; stochastic gradient adds Gaussian noise.
    Optional abrupt scale shift of the noise / curvature at a given step,
    and a drifting optimum, to probe EMA staleness."""

    def __init__(self, m=16, n=8, h_min=0.1, h_max=10.0, noise=0.1,
                 seed=0, drift=0.0):
        self.m, self.n, self.noise, self.drift = m, n, noise, drift
        rng = random.Random(seed)
        self.h = [h_min * (h_max / h_min) ** (i / max(1, m - 1))
                  for i in range(m)]
        self.Wstar = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(m)]
        self.W = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(m)]
        self.rng = random.Random(seed + 1000003)
        self.t = 0
        self.noise_scale = 1.0

    def loss(self):
        return 0.5 * sum(self.h[i] * (self.W[i][j] - self.Wstar[i][j]) ** 2
                         for i in range(self.m) for j in range(self.n))

    def true_grad(self):
        return [[self.h[i] * (self.W[i][j] - self.Wstar[i][j])
                 for j in range(self.n)] for i in range(self.m)]

    def sample_grad(self):
        G = self.true_grad()
        sig = self.noise * self.noise_scale
        return [[G[i][j] + self.rng.gauss(0, sig) for j in range(self.n)]
                for i in range(self.m)]

    def advance(self):
        if self.drift:
            for i in range(self.m):
                for j in range(self.n):
                    self.Wstar[i][j] += self.drift * math.sin(
                        0.01 * self.t + i + j)
        self.t += 1


def run_quadratic(name, steps=300, eta=0.05, rank=2, tau=50, seed=0,
                  m=16, n=8, noise=0.1, h_min=0.1, h_max=10.0,
                  shift_step=None, shift_factor=1.0, drift=0.0, **kw):
    prob = QuadraticProblem(m=m, n=n, h_min=h_min, h_max=h_max, noise=noise,
                            seed=seed, drift=drift)
    opt = make_optimizer(name, m, n, rank=rank, eta=eta, tau=tau, **kw)
    align_sum, q_all, s_all = 0.0, [], []
    max_loss = prob.loss()
    for t in range(steps):
        if not math.isfinite(prob.loss()) or prob.loss() > 1e100:
            break
        if shift_step is not None and t == shift_step:
            prob.noise_scale = shift_factor
        G = prob.sample_grad()
        G2 = prob.sample_grad() if name == "independent" else None
        D = opt.step(G, G_indep=G2)
        align_sum += inner(prob.true_grad(), D)
        for i in range(m):
            for j in range(n):
                prob.W[i][j] -= eta * D[i][j]
        prob.advance()
        max_loss = max(max_loss, prob.loss())
        if isinstance(opt, SubspaceAdam):
            q_all.extend(opt.last["q"])
            s_all.extend(opt.last["s"])
    return {"loss": prob.loss(), "max_loss": max_loss,
            "mean_alignment": align_sum / steps,
            "q_mean": sum(q_all) / len(q_all) if q_all else None,
            "q_p10": sorted(q_all)[len(q_all) // 10] if q_all else None,
            "s_mean": sum(s_all) / len(s_all) if s_all else None}


def mean_over_seeds(fn, seeds, key="loss"):
    vals = [fn(seed=s)[key] for s in seeds]
    return sum(vals) / len(vals)


# --------------------------------------------------------------------------
# diagnostics: alignment decomposition, transport, stale-momentum blow-up
# --------------------------------------------------------------------------

def alignment_decomposition():
    """Eq. 13 on the two-point oracle: E[q a] = E[q]E[a] + Cov(q, a)."""
    eq = sum(q for _, q in COUPLING_STATES) / 2.0
    ea = sum(a for a, _ in COUPLING_STATES) / 2.0
    eqa = sum(q * a for a, q in COUPLING_STATES) / 2.0
    return {"E_q": eq, "E_a": ea, "E_qa": eqa, "cov": eqa - eq * ea}


def transport_alignment(angle_deg, rank=2, m=8, seed=0):
    """Momentum M lives in basis P_old; basis rotates by angle; compare
    cosine of the lifted momentum P_new M (retain coordinates) vs
    P_new (P_new^T P_old M) (transport) against the true P_old M."""
    rng = random.Random(seed)
    # random orthonormal P_old via Gram-Schmidt
    cols = []
    for _ in range(rank):
        v = [rng.gauss(0, 1) for _ in range(m)]
        for c in cols:
            d = sum(a * b for a, b in zip(v, c))
            v = [a - d * b for a, b in zip(v, c)]
        nv = math.sqrt(sum(x * x for x in v))
        cols.append([x / nv for x in v])
    P_old = [[cols[j][i] for j in range(rank)] for i in range(m)]
    # perturbed basis: P_old + tan(angle) * random, re-orthonormalised --
    # mimics an SVD refresh on a perturbed gradient (uneven rotation)
    th = math.radians(angle_deg)
    new_cols = [[c[i] + math.tan(th) * rng.gauss(0, 1) / math.sqrt(m)
                 for i in range(m)] for c in cols]
    # re-orthonormalise (rotations of distinct vectors stay near-orthonormal)
    ortho = []
    for c in new_cols:
        v = c[:]
        for cc in ortho:
            d = sum(a * b for a, b in zip(v, cc))
            v = [a - d * b for a, b in zip(v, cc)]
        nv = math.sqrt(sum(x * x for x in v))
        ortho.append([x / nv for x in v])
    P_new = [[ortho[j][i] for j in range(rank)] for i in range(m)]
    M = [[rng.gauss(0, 1)] for _ in range(rank)]     # r x 1 momentum
    true_lift = matmul(P_old, M)
    retain_lift = matmul(P_new, M)
    trans_lift = matmul(P_new, matmul(matmul(transpose(P_new), P_old), M))

    def cos(A, B):
        return inner(A, B) / (fro(A) * fro(B))
    return {"cos_retain": cos(true_lift, retain_lift),
            "cos_transport": cos(true_lift, trans_lift),
            "norm_ratio_transport": fro(trans_lift) / fro(true_lift)}


def stale_momentum_q(eps=1e-8, beta1=0.9, beta2=0.999, steps=50):
    """Column whose projected gradient is large for a while, then exactly 0
    while the residual is nonzero: N stays alive on momentum, ||R||=0, so
    q = ||N||/eps explodes.  Returns q at the first zero-R step and the
    residual amplification it causes."""
    opt = SubspaceAdam(2, 1, rank=1, eta=1.0, beta1=beta1, beta2=beta2,
                       eps=eps, timing="current", fixed_P=[[1.0], [0.0]])
    for _ in range(steps):
        opt.step([[1.0], [0.0]])
    D = opt.step([[0.0], [1.0]])     # R=0, residual = 1
    return {"q": opt.last["q"][0], "residual_update": D[1][0],
            "N": opt.last["N"][0][0]}

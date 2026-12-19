"""Benchmarks for prefira-lab: Fira's two failure mechanisms, PreFira's
fixes, and the benign regime.  Run: python3 benchmarks/bench_prefira.py"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from prefira_lab.core import (  # noqa: E402
    SubspaceAdam, alignment_decomposition, coupling_expectations,
    make_optimizer, matrix_coupling_expectations, run_coupling,
    run_quadratic, run_zero_scaling, stale_momentum_q, transport_alignment,
)

QUAD = dict(m=12, n=6, steps=250, tau=25)


def avg(fn, seeds=range(4), key="loss"):
    """Median over seeds: q-spike explosions make the mean meaningless;
    worst-case behaviour is reported separately in tables 9 and 14."""
    vals = sorted(fn(s)[key] for s in seeds)
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])


def table(title):
    print(f"\n## {title}")


def main():
    t0 = time.time()

    table("1. Zero scaling (paper Eq. 10, App. D.1 params: n=10, r=1, "
          "L=1, lam=0.5, sigma_tilde=1, eta=0.05, 5000 steps)")
    print(f"{'arm':<14} {'loss':>10} {'|grad|':>10} {'q1 max':>8} {'s1 mean':>8}")
    for name in ("galore", "fira", "prescale", "ema", "fira_clip",
                 "prefira", "matrix_fira", "unit_residual", "full_adam"):
        r = run_zero_scaling(name, steps=5000)
        q1 = f"{r['q1_max']:.3f}" if r["q1_max"] is not None else "-"
        s1 = f"{r['s1_mean']:.3f}" if r["s1_mean"] is not None else "-"
        print(f"{name:<14} {r['loss']:>10.6f} {r['grad_norm']:>10.6f} "
              f"{q1:>8} {s1:>8}")

    table("2. Zero scaling vs signal/noise and rank (Fira, 500 steps, "
          "|grad| final; stuck = L*lam)")
    print(f"{'lam':>6} " + " ".join(f"{'r=' + str(r):>12}" for r in (1, 4, 9))
          + f" {'prefira r=1':>12}")
    for lam in (0.1, 0.3, 0.5, 0.9, 1.5, 2.0, 4.0):
        cells = []
        for rank in (1, 4, 9):
            r = run_zero_scaling("fira", steps=500, rank=rank, lam=lam)
            cells.append(f"{r['grad_norm']:>12.4g}")
        rp = run_zero_scaling("prefira", steps=500, rank=1, lam=lam)
        print(f"{lam:>6} " + " ".join(cells) + f" {rp['grad_norm']:>12.4g}")

    table("3. Lower clip alpha in the zero-scaling trap (PreFira rho=0.8, "
          "500 steps)")
    print(f"{'alpha':>8} {'|grad|':>12}")
    for alpha in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
        r = run_zero_scaling("prefira", steps=500, clip_low=alpha)
        print(f"{alpha:>8} {r['grad_norm']:>12.6f}")

    table("4. Same-sample coupling: exact expected alignment (Eq. 13)")
    d = alignment_decomposition()
    print(f"E[q]={d['E_q']:.4f}  E[a]={d['E_a']:.4f}  "
          f"E[q]E[a]={d['E_q'] * d['E_a']:.4f}  Cov(q,a)={d['cov']:.4f}  "
          f"E[qa]={d['E_qa']:.4f}")
    for label, kw in (("fresh (Fira)", {}),
                      ("fresh + clip_low=0.1", dict(clip_low=0.1)),
                      ("fresh + clip_high=0.8", dict(clip_high=0.8)),
                      ("fresh + clip_high=1.5", dict(clip_high=1.5))):
        e = coupling_expectations(**kw)
        print(f"{label:<26} fresh total {e['fresh_total']:>8.4f}   "
              f"historical total {e['hist_total']:>8.4f}")

    table("5. Coupling strength and batch averaging (exact fresh total; "
          "sign flip = divergence)")
    print("coupling s: " + "  ".join(
        f"s={s}: {coupling_expectations(coupling=s)['fresh_total']:.3f}"
        for s in (0.0, 0.25, 0.5, 0.519, 0.75, 1.0)))
    print("batch B:    " + "  ".join(
        f"B={b}: {coupling_expectations(batch=b)['fresh_total']:.3f}"
        for b in (1, 2, 4, 8, 10)))

    table("6. Coupling dynamics z (f(z)=z linear region, z0=10, eta=1e-3, "
          "3000 steps, mean of 32 seeds; up = diverging)")
    for name, kw in (("fira", {}), ("fira+limiter1.01",
                                      dict(limiter_gamma=1.01)),
                     ("fira+clip_high0.8", dict(clip_high=0.8)),
                     ("prescale", {}), ("ema", {}), ("prefira", {}),
                     ("independent", {})):
        zs = [run_coupling(name.split("+")[0], seed=s, **kw)
              for s in range(32)]
        print(f"{name:<20} z_final mean {sum(zs) / len(zs):>8.3f}  "
              f"frac z>10 {sum(1 for z in zs if z > 10) / len(zs):.2f}")

    table("7. Matrix oracle: coupling arising from the q formula itself "
          "(P=e1, beta1=beta2=eps=0, exact enumeration)")
    e = matrix_coupling_expectations()
    print(f"E[<g,D>] fresh {e['fresh']:.4f}   historical {e['historical']:.4f}"
          f"   (g=(1,1), states G=(1.8,5)/(0.2,-3))")
    print("mean alignment over 4000 steps, beta1 sweep (beta2=0.999):")
    for beta1 in (0.0, 0.5, 0.9, 0.99):
        for timing in ("current", "historical"):
            opt = SubspaceAdam(2, 1, rank=1, eta=1.0, beta1=beta1,
                               beta2=0.999, eps=1e-8, timing=timing, rho=0.0,
                               clip_low=0.1 if timing == "historical" else 0.0,
                               fixed_P=[[1.0], [0.0]])
            import random
            rng = random.Random(0)
            tot = 0.0
            for _ in range(4000):
                G = [[1.8], [5.0]] if rng.random() < 0.5 else [[0.2], [-3.0]]
                D = opt.step(G)
                tot += D[0][0] + D[1][0]
            print(f"  beta1={beta1:<5} {timing:<11} {tot / 4000:>8.4f}")

    table("8. Benign quadratic (12x6, h in [0.1,10], noise 0.1, rank 2, "
          "eta 0.05, 250 steps, median loss of 6 seeds)")
    print(f"{'arm':<14} {'loss':>9} {'mean align':>11} {'q mean':>8} "
          f"{'q p10':>8}")
    for name in ("galore", "fira", "fira_clip", "ema", "prefira",
                 "independent", "matrix_fira", "unit_residual", "full_adam"):
        rs = [run_quadratic(name, seed=s, **QUAD) for s in range(6)]
        loss = sorted(r["loss"] for r in rs)[3]
        al = sum(r["mean_alignment"] for r in rs) / 6
        qm = rs[0]["q_mean"]
        qp = rs[0]["q_p10"]
        print(f"{name:<14} {loss:>9.4f} {al:>11.3f} "
              f"{qm if qm is None else round(qm, 3)!s:>8} "
              f"{qp if qp is None else round(qp, 3)!s:>8}")

    table("9. Rank sweep on benign quadratic (median loss, 4 seeds)")
    print(f"{'rank':>6} {'galore':>9} {'fira':>9} {'prefira':>9}")
    for rank in (1, 2, 4, 8, 12):
        row = [avg(lambda s, name=name, rank=rank:
                   run_quadratic(name, seed=s, rank=rank, **QUAD))
               for name in ("galore", "fira", "prefira")]
        print(f"{rank:>6} " + " ".join(f"{v:>9.4f}" for v in row))

    table("10. Refresh interval tau and momentum transport (benign quad)")
    print(f"{'tau':>6} {'fira':>9} {'prefira':>9} {'prefira no-transport':>22}")
    for tau in (5, 25, 125, 250):
        kw = dict(QUAD, tau=tau)
        f = avg(lambda s: run_quadratic("fira", seed=s, **kw))
        p = avg(lambda s: run_quadratic("prefira", seed=s, **kw))
        pn = avg(lambda s: run_quadratic("prefira", seed=s, transport=False,
                                         **kw))
        print(f"{tau:>6} {f:>9.4f} {p:>9.4f} {pn:>22.4f}")
    print("transport geometry (cosine to true lifted momentum, 8 seeds):")
    for ang in (5, 15, 30, 60, 85):
        rs = [transport_alignment(ang, seed=s) for s in range(8)]
        cr = sum(r["cos_retain"] for r in rs) / 8
        ct = sum(r["cos_transport"] for r in rs) / 8
        print(f"  perturb {ang:>3}deg  retain {cr:.4f}  transport {ct:.4f}")

    table("11. EMA decay rho: benign vs noise shift x10 at step 125 vs "
          "drifting optimum (PreFira, median loss 4 seeds)")
    for label, kw in (("benign", {}),
                      ("noise x10 shift", dict(shift_step=125,
                                               shift_factor=10.0)),
                      ("noise x0.1 shift", dict(shift_step=125,
                                                shift_factor=0.1)),
                      ("drift 0.005", dict(drift=0.005))):
        cells = {rho: avg(lambda s, rho=rho:
                          run_quadratic("prefira", seed=s, rho=rho, **QUAD,
                                        **kw))
                 for rho in (0.0, 0.5, 0.8, 0.95, 0.99)}
        fira = avg(lambda s: run_quadratic("fira", seed=s, **QUAD, **kw))
        print(f"{label:<18} " + "  ".join(f"rho={r}: {v:.3f}"
                                          for r, v in cells.items())
              + f"  fira: {fira:.3f}")

    table("12. Lower clip alpha on benign quadratic (PreFira rho=0.8; "
          "alpha -> 1 approaches unit/SGD residual)")
    for noise in (0.1, 1.0):
        cells = {a: avg(lambda s, a=a:
                        run_quadratic("prefira", seed=s, clip_low=a,
                                      noise=noise, **QUAD))
                 for a in (0.0, 0.03, 0.1, 0.3, 1.0, 3.0)}
        print(f"noise={noise:<5} " + "  ".join(f"a={a}: {v:.3f}"
                                               for a, v in cells.items()))

    table("13. eta x noise on benign quadratic (median loss, 3 seeds)")
    for eta in (0.02, 0.05, 0.1):
        for noise in (0.01, 0.1, 1.0):
            row = {name: avg(lambda s, name=name:
                             run_quadratic(name, seed=s, eta=eta, noise=noise,
                                           **QUAD), seeds=range(3))
                   for name in ("fira", "prefira", "unit_residual",
                                "full_adam")}
            print(f"eta={eta:<5} noise={noise:<5} " +
                  "  ".join(f"{k} {v:.3f}" for k, v in row.items()))

    table("14. q blow-up: stale momentum + vanishing projected gradient")
    for eps in (1e-8, 1e-5, 1e-3, 1e-2):
        r = stale_momentum_q(eps=eps)
        print(f"eps={eps:<7g} q at first R=0 step {r['q']:>14.4g}  "
              f"(||N||={r['N']:.3f})")
    print("escape-from-trap explosion (lam=2, r=9, 500 steps, |grad|):")
    for name, kw in (("fira eps=1e-8", dict()),
                     ("fira eps=1e-3", dict(eps=1e-3)),
                     ("fira clip_high=2", dict(clip_high=2.0)),
                     ("prefira", dict()),
                     ("ema (no clip)", dict())):
        arm = name.split()[0]
        r = run_zero_scaling(arm, steps=500, rank=9, lam=2.0, **kw)
        print(f"  {name:<18} {r['grad_norm']:.4g}")

    print("rank-1 quadratic rescue (final loss per seed, 4 seeds):")
    for name in ("fira", "prefira"):
        for label, kw in (("plain", {}), ("clip_high=2", dict(clip_high=2.0)),
                          ("eps=1e-3", dict(eps=1e-3)),
                          ("eps=1e-2", dict(eps=1e-2))):
            vals = [run_quadratic(name, seed=s, rank=1, **QUAD, **kw)["loss"]
                    for s in range(4)]
            print(f"  {name:<8} {label:<12} " +
                  " ".join(f"{v:.3g}" for v in vals))
    rs = [run_quadratic("prefira", seed=s, rank=1, **QUAD) for s in range(4)]
    print("  prefira rank-1 max loss along trajectory: " +
          " ".join(f"{r['max_loss']:.3g}" for r in rs))

    table("15. Optimizer state (floats) for a 1024x1024 matrix")
    print(f"{'rank':>6} {'full Adam':>11} {'GaLore/Fira':>12} "
          f"{'PreFira':>9} {'+error-feedback':>16}")
    for rank in (16, 64, 256):
        fira = make_optimizer("fira", 1024, 1024, rank=rank)
        pre = make_optimizer("prefira", 1024, 1024, rank=rank)
        full = make_optimizer("full_adam", 1024, 1024)
        print(f"{rank:>6} {full.state_floats():>11} "
              f"{fira.state_floats():>12} {pre.state_floats():>9} "
              f"{fira.state_floats() + 1024 * 1024:>16}")

    print(f"\n(total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

"""Sanity tests: run `python3 test_model.py`. Every check prints PASS/FAIL."""
import numpy as np

import markov
import slam_sim

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


# 1. textbook value: server winning 60% of points holds 73.6% of games
check("hold prob at p=0.60", abs(markov.p_game(0.6) - 0.7357) < 1e-3, f"{markov.p_game(0.6):.4f}")
# 2. symmetry: equal players -> 50%
for f in ("tb7", "tb10", "adv"):
    v = float(markov.p_match(0.64, 0.64, 5, f))
    check(f"equal players 50% ({f})", abs(v - 0.5) < 1e-9, f"{v:.6f}")
# 3. analytic best-of-5 matches point-by-point simulation
rng = np.random.default_rng(1)
for pa, pb, fin in ((0.66, 0.62, "tb10"), (0.64, 0.64, "adv"), (0.60, 0.68, "tb7")):
    n = 6000
    wins = sum(markov.simulate_match(pa, pb, 5, fin, rng)["winner"] == 0 for _ in range(n))
    exact = float(markov.p_match(pa, pb, 5, fin))
    se = (exact * (1 - exact) / n) ** 0.5
    check(f"Markov = point-by-point sim ({pa},{pb},{fin})", abs(wins / n - exact) < 4 * se,
          f"exact {exact:.3f}, simulated {wins/n:.3f}")
# 4. best of 5 favours the better player more than best of 3
p3 = float(markov.p_match(0.66, 0.63, 3)); p5 = float(markov.p_match(0.66, 0.63, 5, "tb10"))
check("BO5 > BO3 for the favourite", p5 > p3, f"BO3 {p3:.3f} vs BO5 {p5:.3f}")
# 5. inverse mapping round-trips
d = markov.edge_from_match_prob(0.7, "hard", 3)
check("edge <-> probability round trip", abs(markov.match_prob_from_edge(d, "hard", 3) - 0.7) < 1e-3)
# 6. tournament simulator: equal players -> each wins ~1/128
P = np.full((128, 128), 0.5)
reach = slam_sim.simulate(P, 40000, seed=3)
check("equal field: title chance ~1/128", abs(reach[:, -1].mean() - 1 / 128) < 1e-6 and reach[:, -1].max() < 0.02)
# 7. a dominant player in a weak field wins almost always
P = np.full((128, 128), 0.5); P[0, :] = 0.97; P[:, 0] = 0.03; np.fill_diagonal(P, 0.5)
reach = slam_sim.simulate(P, 20000, seed=4)
check("97% per match -> ~0.97^7 title", abs(reach[0, -1] - 0.97**7) < 0.01, f"{reach[0,-1]:.3f} vs {0.97**7:.3f}")
# 8. seeded draw keeps 1 and 2 in opposite halves
d = slam_sim.seeded_random_draw(list(range(128)), np.random.default_rng(0))
check("seeds 1/2 opposite halves", d.index(0) < 64 <= d.index(1))
check("draw is a permutation", sorted(d) == list(range(128)))

# The funnel numbers for the video
print("\nFunnel: a 55% point edge on BOTH serve and return vs an equal player")
for share in (0.51, 0.52, 0.53, 0.55):
    # total point share ~ share when serve and return are both shifted equally
    edge = 2 * (share - 0.5) * 1.0
    pa, pb = markov.serve_probs(edge, "hard")
    g = 0.5 * (markov.p_game(pa) + 1 - markov.p_game(pb))
    s = float(markov.p_set_avg(pa, pb))
    m3 = float(markov.p_match(pa, pb, 3)); m5 = float(markov.p_match(pa, pb, 5, "tb10"))
    print(f"  points {share:.0%} -> games {g:.1%} -> sets {s:.1%} -> BO3 match {m3:.1%} -> BO5 match {m5:.1%}"
          f" -> 7 straight BO5 wins {m5**7:.1%}")
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")

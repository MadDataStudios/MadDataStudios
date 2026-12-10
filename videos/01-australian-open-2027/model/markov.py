"""Exact point -> game -> set -> match probabilities for tennis (Markov chain),
plus a point-by-point simulator used to check the maths and to make the
"funnel" animation numbers.

Conventions
-----------
pa = probability player A wins a point on A's serve
pb = probability player B wins a point on B's serve
All functions accept floats or numpy arrays (elementwise).

Final-set rules ("final"):
  "tb7"  - normal 7-point tiebreak at 6-6
  "tb10" - 10-point tiebreak at 6-6 (all four Slams since 2022)
  "adv"  - advantage set, play on until someone is 2 games clear
"""
import numpy as np

# Average serve-point win rate on each surface (ATP tour level, rough long-run values).
SURFACE_SERVE = {"hard": 0.645, "clay": 0.625, "grass": 0.665, "carpet": 0.655}


def p_game(p):
    """P(server holds) when the server wins each point with prob p."""
    p = np.asarray(p, dtype=float)
    q = 1 - p
    deuce_win = p * p / (p * p + q * q)
    return p**4 * (1 + 4 * q + 10 * q * q) + 20 * (p * q) ** 3 * deuce_win


def _tb_server_is_a(k):
    # point 0: A serves; then B,B,A,A,B,B,...
    return k == 0 or ((k - 1) // 2) % 2 == 1


def p_tiebreak(pa, pb, n=7):
    """P(A wins a first-to-n (win by 2) tiebreak), A serving the first point."""
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    # P(A wins from a tie once both have n-1): each 2-point pair has one serve each
    win2 = pa * (1 - pb)
    lose2 = (1 - pa) * pb
    from_tie = win2 / (win2 + lose2)
    prob = {(0, 0): np.ones_like(pa)}
    win = np.zeros_like(pa)
    for total in range(0, 2 * n - 1):
        for a in range(0, total + 1):
            b = total - a
            if (a, b) not in prob:
                continue
            if a >= n - 1 and b >= n - 1:  # reached n-1 all
                continue
            pr = prob.pop((a, b))
            pw = pa if _tb_server_is_a(total) else 1 - pb
            for na, nb, w in ((a + 1, b, pw), (a, b + 1, 1 - pw)):
                if na == n and nb <= n - 2:
                    win = win + pr * w
                elif nb == n and na <= n - 2:
                    pass
                else:
                    prob[(na, nb)] = prob.get((na, nb), 0) + pr * w
    tie = prob.get((n - 1, n - 1), 0)
    return win + tie * from_tie


def p_set(pa, pb, mode="tb7", a_serves_first=True):
    """P(A wins a set). mode: 'tb7', 'tb10' or 'adv' (what happens at 6-6)."""
    pa = np.asarray(pa, dtype=float)
    pb = np.asarray(pb, dtype=float)
    ga, gb = p_game(pa), p_game(pb)
    prob = {(0, 0): np.ones_like(pa)}
    win = np.zeros_like(pa)
    for total in range(0, 12):
        for a in range(0, total + 1):
            b = total - a
            if (a, b) not in prob:
                continue
            pr = prob.pop((a, b))
            a_serving = (total % 2 == 0) == a_serves_first
            pw = ga if a_serving else 1 - gb
            for na, nb, w in ((a + 1, b, pw), (a, b + 1, 1 - pw)):
                if (na == 6 and nb <= 4) or (na == 7 and nb == 5):
                    win = win + pr * w
                elif (nb == 6 and na <= 4) or (nb == 7 and na == 5):
                    pass
                else:
                    prob[(na, nb)] = prob.get((na, nb), 0) + pr * w
    # remaining states: (5,5) handled above via 12 games loop -> we are at (6,6)
    tie = prob.get((6, 6), 0)
    if mode == "adv":
        h_a, h_b = (ga, gb) if a_serves_first else (gb, ga)
        if a_serves_first:
            w2, l2 = ga * (1 - gb), (1 - ga) * gb
        else:
            w2, l2 = (1 - gb) * ga, gb * (1 - ga)
        from_tie = w2 / (w2 + l2)
    else:
        n = 10 if mode == "tb10" else 7
        from_tie = p_tiebreak(pa, pb, n) if a_serves_first else 1 - p_tiebreak(pb, pa, n)
    return win + tie * from_tie


def p_set_avg(pa, pb, mode="tb7"):
    """Set win prob averaged over who serves first (server order alternates)."""
    return 0.5 * (p_set(pa, pb, mode, True) + p_set(pa, pb, mode, False))


def p_match(pa, pb, best_of=3, final="tb7"):
    s = p_set_avg(pa, pb, "tb7")
    f = s if final == "tb7" else p_set_avg(pa, pb, final)
    if best_of == 3:
        return s * s + 2 * s * (1 - s) * f
    return s**3 + 3 * s**3 * (1 - s) + 6 * s**2 * (1 - s) ** 2 * f


def serve_probs(edge, surface="hard"):
    """Turn a point 'edge' d (A's serve% + return% advantage over B) into (pa, pb)."""
    s0 = SURFACE_SERVE.get(surface, 0.645)
    edge = np.asarray(edge, dtype=float)
    pa = np.clip(s0 + edge / 2, 0.30, 0.97)
    pb = np.clip(s0 - edge / 2, 0.30, 0.97)
    return pa, pb


# ---------- lookup grids so ratings can be converted fast ----------
_GRID = np.linspace(-0.5, 0.5, 2001)
_CACHE = {}


def _grid(surface, best_of, final):
    key = (surface, best_of, final)
    if key not in _CACHE:
        pa, pb = serve_probs(_GRID, surface)
        _CACHE[key] = p_match(pa, pb, best_of, final)
    return _CACHE[key]


def match_prob_from_edge(edge, surface="hard", best_of=3, final="tb7"):
    return np.interp(edge, _GRID, _grid(surface, best_of, final))


def edge_from_match_prob(p, surface="hard", best_of=3, final="tb7"):
    return np.interp(p, _grid(surface, best_of, final), _GRID)


_GS_CACHE = {}


def game_share_from_edge(edge, surface="hard"):
    """Expected share of games won (approx: equal number of service games)."""
    if surface not in _GS_CACHE:
        pa, pb = serve_probs(_GRID, surface)
        _GS_CACHE[surface] = 0.5 * (p_game(pa) + 1 - p_game(pb))
    return np.interp(edge, _GRID, _GS_CACHE[surface])


def edge_from_game_share(gs, surface="hard"):
    game_share_from_edge(0.0, surface)
    return np.interp(gs, _GS_CACHE[surface], _GRID)


def slam_final_set_rule(slug, year):
    """Final-set format at each Slam by year."""
    if year >= 2022:
        return "tb10"
    if slug == "us-open":
        return "tb7"
    if slug == "australian-open" and year >= 2019:
        return "tb10"
    if slug == "wimbledon" and year >= 2019:
        return "adv"  # 12-12 tiebreak 2019-21; treated as advantage (tiny difference)
    return "adv"


# ---------- point-by-point simulator ----------
def simulate_match(pa, pb, best_of=5, final="tb10", rng=None):
    """Play one match point by point. Returns dict with winner (0=A) and counts."""
    rng = rng or np.random.default_rng()
    sets = [0, 0]
    points = [0, 0]
    games_total = [0, 0]
    server = 0
    need = best_of // 2 + 1
    set_no = 0
    while max(sets) < need:
        set_no += 1
        is_final = set_no == best_of
        mode = final if is_final else "tb7"
        g = [0, 0]
        while True:
            if g[0] == 6 and g[1] == 6 and mode != "adv":
                n = 10 if mode == "tb10" else 7
                t = [0, 0]
                k = 0
                first = server
                while True:
                    srv = first if (k == 0 or ((k - 1) // 2) % 2 == 1) else 1 - first
                    p = pa if srv == 0 else pb
                    won_by_server = rng.random() < p
                    w = srv if won_by_server else 1 - srv
                    t[w] += 1
                    points[w] += 1
                    k += 1
                    if max(t) >= n and abs(t[0] - t[1]) >= 2:
                        break
                gw = 0 if t[0] > t[1] else 1
                g[gw] += 1
                games_total[gw] += 1
                server = 1 - first
                break
            p = pa if server == 0 else pb
            s = [0, 0]
            while True:
                w_srv = rng.random() < p
                w = server if w_srv else 1 - server
                s[w] += 1
                points[w] += 1
                if max(s) >= 4 and abs(s[0] - s[1]) >= 2:
                    break
            gw = 0 if s[0] > s[1] else 1
            g[gw] += 1
            games_total[gw] += 1
            server = 1 - server
            if (max(g) >= 6 and abs(g[0] - g[1]) >= 2):
                break
        sets[0 if g[0] > g[1] else 1] += 1
    return {"winner": 0 if sets[0] > sets[1] else 1, "sets": tuple(sets),
            "points": tuple(points), "games": tuple(games_total)}

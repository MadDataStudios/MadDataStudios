"""Check that tennisdata.app IDs will link to the CC BY IDs: fake a tennisdata file
from the 2021-22 CC BY rows (abbreviated names, new IDs) and see if linking recovers them."""
import numpy as np
from load_data import load_ccby, link_ids

cc = load_ccby()
o = cc[cc.date >= "2021-01-01"].copy()
def abbrev(n):
    p = str(n).split()
    return " ".join(p[1:]) + " " + p[0][0] + "." if len(p) > 1 else n
fake = o.assign(w_name=o.w_name.map(abbrev), l_name=o.l_name.map(abbrev),
                w_id="td" + o.w_id.astype(str), l_id="td" + o.l_id.astype(str),
                date=o.date + np.random.default_rng(0).integers(0, 7, len(o)).astype("timedelta64[D]"))
m = link_ids(cc, fake)
truth = {"td" + str(i): i for i in set(o.w_id) | set(o.l_id)}
right = sum(m.get(k) == v for k, v in truth.items())
wrong = sum(k in m and m[k] != v for k, v in truth.items())
print(f"players in 2021-22: {len(truth)}, linked correctly: {right}, linked wrongly: {wrong}, unlinked: {len(truth)-right-wrong}")
for nm in ["Carlos Alcaraz", "Jannik Sinner", "Alexander Zverev", "Novak Djokovic", "Alex de Minaur", "Felix Auger-Aliassime"]:
    pid = o[o.w_name == nm].w_id.iloc[0]
    print(nm, "->", "OK" if m.get("td" + str(pid)) == pid else "MISSING")

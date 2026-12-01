#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NL-UE lower-level model + ESP/GSP best-response pricing game.

Implements the model in Section 4 of the manuscript:
  * generalized path costs  c_{j,p,w} = F_j + r_j*phi_{j,p,w} + beta_t*T_{p} (+ tolls)
  * energy per path         phi_{j,p,w} = sum_a [rho_j*T0_a + iota_j*T0_a*alpha*(x_a/K_a)^b]
  * nested logit modal split; PT is the outside alternative
  * MSA with path-set expansion (Appendix H, Algorithm 2)
  * best-response pricing game between ESP and GSP (Algorithm 1)
  * indicators of Section 4.4, plus the aggregate efficiency sum(P)/sum(Q)

All model parameters are in PARAMS below.

Usage
  python nl_model.py --scenario tau45                 # one scenario
  python nl_model.py --all --workers 4                # all scenarios in parallel
  python nl_model.py --fixed-prices 1.22 8.16 --scenario tau45   # evaluate one price pair
"""
import argparse
import heapq
import json
import math
import time
from pathlib import Path
from multiprocessing import Pool

import warnings

import numpy as np
from openpyxl import Workbook, load_workbook

# numpy 2.x + macOS Accelerate raises spurious FP warnings in matmul; results verified identical to einsum
warnings.filterwarnings("ignore", message=".*encountered in matmul")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EDGES, OD_FILE = "network_edges.xlsx", {0: "od_demand_matrix.xlsx"}

PARAMS = dict(
    # ---- values stated in the manuscript (Section 5.2) -------------------
    beta_t=25.0,        # value of travel time, RMB/h
    F_G=28.0,           # fixed cost per GV trip, RMB
    F_E=32.0,           # fixed cost per EV trip, RMB
    rho_G=7.5,          # baseline GV fuel use, L/h of free-flow time
    iota_G=0.7,         # incremental GV fuel use, L/h of congestion delay
    rho_E=11.34,        # baseline EV electricity use, kWh/h of free-flow time
    iota_E=0.1,         # incremental EV electricity use, kWh/h of congestion delay
    beta_eta=0.116,     # gasoline-to-electricity conversion, L/kWh
    mu=3.0,             # PT ticket fare, RMB
    tau_G=5.55,         # wholesale fuel cost, RMB/L
    # ---- other parameters ------------------------------------------------
    theta=0.1,          # logit scale, 1/RMB
    sigma_V=0.2,        # private-vehicle nest parameter, 0 < sigma_V <= 1
    alpha=0.15,         # BPR coefficient
    b=4.0,              # BPR exponent
    t0_unit_hours=1 / 60,   # network t0 in minutes, lengths in km
    rE_max=5.0,         # upper price bound for EV charging, RMB/kWh (lower = tau_E); not binding
    rG_max=15.0,        # upper price bound for GV refuelling, RMB/L (lower = tau_G); not binding
    br_fit=True,        # smoothed and damped best response (the profit functions are flat near the optimum)
    CS0=0.0,            # baseline consumer surplus CS^o per OD pair
    # emission factor gamma(psi) = EF*psi^2 - ES*psi + ET  [g CO2/km, psi in km/h]
    # U-shape: minimum 150 g/km at 70 km/h, 280 g/km at 20 km/h
    EF=0.052, ES=7.28, ET=404.8,
)

# PT operating energy, kWh/h (manuscript Table 1, benchmark network)
PT_ENERGY = {0: 98584.0}

# Scenarios of Section 5.2
SCENARIOS = {
    "tau65": dict(tau_E=0.65, stage=0, tolls=0),
    "tau45": dict(tau_E=0.45, stage=0, tolls=0),
    "tau25": dict(tau_E=0.25, stage=0, tolls=0),
    "toll1": dict(tau_E=0.45, stage=0, tolls=1),
    "toll2": dict(tau_E=0.45, stage=0, tolls=2),
    "toll3": dict(tau_E=0.45, stage=0, tolls=3),
}


# =========================================================================
# Data
# =========================================================================
def _rows(path):
    ws = load_workbook(path, read_only=True, data_only=True).active
    return list(ws.iter_rows(values_only=True))


class Network:
    def __init__(self, params):
        p = params
        rows = _rows(DATA / EDGES)
        hdr = [str(h) for h in rows[0]]
        ix = {h: i for i, h in enumerate(hdr)}
        recs = [r for r in rows[1:] if r[0] is not None]
        self.frm = np.array([int(r[ix["from"]]) for r in recs])
        self.to = np.array([int(r[ix["to"]]) for r in recs])
        self.cap = np.array([float(r[ix["cap"]]) for r in recs])
        self.length = np.array([float(r[ix["length"]]) for r in recs])
        self.t0 = np.array([float(r[ix["t0"]]) for r in recs]) * p["t0_unit_hours"]
        self.nodes = sorted(set(self.frm) | set(self.to))
        self.nL = len(recs)
        self.adj = {n: [] for n in self.nodes}
        for li in range(self.nL):
            self.adj[int(self.frm[li])].append((li, int(self.to[li])))

    def load_od(self, stage):
        if stage not in OD_FILE:
            raise FileNotFoundError(f"no OD file for PT stage {stage}")
        rows = _rows(DATA / OD_FILE[stage])
        ods, D, cS, LS = [], [], [], []
        for r in rows[1:]:
            if r[0] is None:
                continue
            o, d, dem, pc, pl = int(r[0]), int(r[1]), float(r[2]), float(r[3]), float(r[4])
            if o != d and dem > 0:
                ods.append((o, d)); D.append(dem); cS.append(pc); LS.append(pl)
        return ods, np.array(D), np.array(cS), np.array(LS)   # LS: PT journey distance, km

    def shortest_tree(self, origin, cost):
        dist = {n: math.inf for n in self.nodes}
        pred = {n: -1 for n in self.nodes}
        dist[origin] = 0.0
        heap = [(0.0, origin)]
        while heap:
            du, u = heapq.heappop(heap)
            if du > dist[u]:
                continue
            for li, v in self.adj[u]:
                nd = du + cost[li]
                if nd < dist[v] - 1e-12:
                    dist[v] = nd; pred[v] = li
                    heapq.heappush(heap, (nd, v))
        return pred

    def path_links(self, pred, origin, dest):
        links = []
        n = dest
        while n != origin:
            li = pred[n]
            if li < 0:
                return None
            links.append(li)
            n = int(self.frm[li])
        return tuple(reversed(links))


class PathSet:
    """Growing set of paths for one mode, with a dense path-link incidence matrix."""

    def __init__(self, nL, cap=4096):
        self.nL = nL
        self.inc = np.zeros((cap, nL))
        self.od = np.zeros(cap, dtype=int)
        self.n = 0
        self.index = {}

    def add(self, w, links):
        key = (w, links)
        pid = self.index.get(key)
        if pid is not None:
            return pid
        if self.n == self.inc.shape[0]:
            self.inc = np.vstack([self.inc, np.zeros_like(self.inc)])
            self.od = np.concatenate([self.od, np.zeros_like(self.od)])
        self.inc[self.n, list(links)] = 1.0
        self.od[self.n] = w
        self.index[key] = self.n
        self.n += 1
        return self.n - 1

    @property
    def A(self):
        return self.inc[: self.n]


# =========================================================================
# Lower level: NL-UE (Algorithm 2, Appendix H)
# =========================================================================
def _lse(a, b):
    m = np.maximum(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


class NLUE:
    MODES = ("G", "E")

    def __init__(self, net, stage, params):
        self.net, self.p = net, params
        self.ods, self.D, self.cS, self.LS = net.load_od(stage)
        self.nW = len(self.ods)
        self.paths = {m: PathSet(net.nL) for m in self.MODES}
        self.f = {m: np.zeros(0) for m in self.MODES}
        self.by_origin = {}
        for w, (o, d) in enumerate(self.ods):
            self.by_origin.setdefault(o, []).append((w, d))

    # link-level quantities -------------------------------------------------
    def link_state(self, x):
        p, net = self.p, self.net
        cong = net.t0 * p["alpha"] * (x / net.cap) ** p["b"]   # congestion delay, h
        t = net.t0 + cong
        return t, cong

    def link_cost(self, mode, r, t, cong, toll):
        p, net = self.p, self.net
        rho, iota = (p["rho_G"], p["iota_G"]) if mode == "G" else (p["rho_E"], p["iota_E"])
        energy = rho * net.t0 + iota * cong
        return p["beta_t"] * t + r * energy + toll, energy

    def solve(self, rE, rG, toll=None, iters=400, warm=False, tol=1e-4, n0=0):
        p, net = self.p, self.net
        toll = np.zeros(net.nL) if toll is None else toll
        r = {"G": rG, "E": rE}
        F = {"G": p["F_G"], "E": p["F_E"]}
        th, sg = p["theta"], p["sigma_V"]
        if not warm:
            for m in self.MODES:
                self.f[m] = np.zeros(self.paths[m].n)
            x = np.zeros(net.nL)
            n0 = 0
        else:
            x = self._link_flows()
        gaps = None
        for n in range(1, iters + 1):
            t, cong = self.link_state(x)
            sp, u, cp = {}, {}, {}
            for m in self.MODES:
                cl, _ = self.link_cost(m, r[m], t, cong, toll)
                ids = np.zeros(self.nW, dtype=int)
                for o, lst in self.by_origin.items():
                    pred = net.shortest_tree(o, cl)
                    for w, d in lst:
                        ids[w] = self.paths[m].add(w, net.path_links(pred, o, d))
                sp[m] = ids
                if self.f[m].size < self.paths[m].n:
                    self.f[m] = np.concatenate([self.f[m], np.zeros(self.paths[m].n - self.f[m].size)])
                cp[m] = F[m] + self.paths[m].A @ cl
                u[m] = cp[m][ids]
            # nested logit demand
            aG, aE = -th / sg * u["G"], -th / sg * u["E"]
            logPhi = _lse(aG, aE)
            S = -th * self.cS
            den = _lse(sg * logPhi, S)
            dG = self.D * np.exp(aG + (sg - 1) * logPhi - den)
            dE = self.D * np.exp(aE + (sg - 1) * logPhi - den)
            dmode = {"G": dG, "E": dE}
            # convergence check on the current (pre-update) pattern
            if n % 10 == 0 or n == iters:
                gaps = self._gaps(cp, u, dmode)
                if max(gaps) < tol:
                    break
            # MSA step with all-or-nothing auxiliary flows
            step = 1.0 / (n + n0)
            for m in self.MODES:
                g = np.zeros(self.paths[m].n)
                np.add.at(g, sp[m], dmode[m])
                self.f[m] = (1 - step) * self.f[m] + step * g
            x = self._link_flows()
        self.r, self.toll, self.x = r, toll, x
        self.iters_used, self.gaps = n, gaps
        return gaps

    def _link_flows(self):
        x = np.zeros(self.net.nL)
        for m in self.MODES:
            if self.paths[m].n:
                x += self.paths[m].A.T @ self.f[m][: self.paths[m].n]
        return x

    def _gaps(self, cp, u, dmode):
        route_num = route_den = dem = 0.0
        for m in self.MODES:
            f = self.f[m][: self.paths[m].n]
            od = self.paths[m].od[: self.paths[m].n]
            route_num += float(f @ (cp[m] - u[m][od]))
            route_den += float(f @ cp[m])
            cur = np.bincount(od, weights=f, minlength=self.nW)
            dem += float(np.abs(cur - dmode[m]).sum())
        return (route_num / max(route_den, 1e-9), dem / self.D.sum())

    # indicators ----------------------------------------------------------------
    def indicators(self, tau_E, pt_energy):
        p, net = self.p, self.net
        t, cong = self.link_state(self.x)
        out = {}
        th, sg = p["theta"], p["sigma_V"]
        u, dem, pkm, energy, tce = {}, {}, {}, {}, 0.0
        for m in self.MODES:
            A, f = self.paths[m].A, self.f[m][: self.paths[m].n]
            od = self.paths[m].od[: self.paths[m].n]
            cl, e_link = self.link_cost(m, self.r[m], t, cong, self.toll)
            cp = (p["F_G"] if m == "G" else p["F_E"]) + A @ cl
            u[m] = np.full(self.nW, np.inf)
            np.minimum.at(u[m], od, cp)
            dem[m] = np.bincount(od, weights=f, minlength=self.nW)
            plen = A @ net.length
            ptime = A @ t
            pkm[m] = float(f @ plen)
            energy[m] = float(f @ (A @ e_link))
            if m == "G" and p["EF"] is not None:
                psi = plen / ptime
                gamma = p["EF"] * psi ** 2 - p["ES"] * psi + p["ET"]
                tce = float(f @ (gamma * plen)) / 1e6   # tonnes CO2
        D = self.D
        dS = D - dem["G"] - dem["E"]
        pkm["S"] = float(dS @ self.LS)
        QE, FG, QS = energy["E"], energy["G"], pt_energy
        QG = FG / p["beta_eta"]
        etaE, etaG, etaS = pkm["E"] / QE, pkm["G"] / FG, pkm["S"] / QS
        logPhi = _lse(-th / sg * u["G"], -th / sg * u["E"])
        logsum = _lse(sg * logPhi, -th * self.cS) / th
        out.update(
            r_E=self.r["E"], r_G=self.r["G"],
            Pi_E=(self.r["E"] - tau_E) * QE, Pi_G=(self.r["G"] - p["tau_G"]) * FG,
            toll_revenue=float(self.toll @ self.x),
            trips_E=float(dem["E"].sum()), trips_G=float(dem["G"].sum()), trips_S=float(dS.sum()),
            pkm_E=pkm["E"], pkm_G=pkm["G"], pkm_S=pkm["S"],
            energy_E_kWh=QE, fuel_G_L=FG, energy_G_kWheq=QG, energy_S_kWh=QS,
            eta_E=etaE, eta_G_pkm_per_L=etaG, eta_G_kWheq=p["beta_eta"] * etaG, eta_S=etaS,
            SEE_sum=etaE + etaS + p["beta_eta"] * etaG,
            SEE_agg=(pkm["E"] + pkm["G"] + pkm["S"]) / (QE + QG + QS),
            TCS_paper=float(logsum.sum() + p["CS0"] * self.nW),
            TCS_demand_weighted=float((D * logsum).sum()),
            STT_vehh=float(self.x @ t),          # Eq. STT: road vehicle-hours
            TCE_t=tce if p["EF"] is not None else None,
            iters=self.iters_used, gap_route=self.gaps[0], gap_demand=self.gaps[1],
        )
        return out

    def od_table(self):
        dG = np.bincount(self.paths["G"].od[: self.paths["G"].n], weights=self.f["G"][: self.paths["G"].n], minlength=self.nW)
        dE = np.bincount(self.paths["E"].od[: self.paths["E"].n], weights=self.f["E"][: self.paths["E"].n], minlength=self.nW)
        return [(o, d, float(self.D[w]), float(dE[w]), float(dG[w]), float(self.D[w] - dE[w] - dG[w]))
                for w, (o, d) in enumerate(self.ods)]


# =========================================================================
# Upper level: best-response game (Algorithm 1)
# =========================================================================
class Game:
    def __init__(self, model, tau_E, toll=None, iters=600):
        self.m, self.tau_E, self.toll = model, tau_E, toll
        self.iters = iters
        self.cache = {}

    def profits(self, rE, rG):
        # Every evaluation is a cold start with a fixed iteration budget, so profits are a
        # deterministic function of prices (warm starts made best responses cycle on noise).
        key = (round(rE, 4), round(rG, 4))
        if key in self.cache:
            return self.cache[key]
        m = self.m
        m.solve(rE, rG, self.toll, iters=self.iters)
        ind = m.indicators(self.tau_E, 0.0 + 1.0)
        val = (ind["Pi_E"], ind["Pi_G"])
        self.cache[key] = val
        return val

    def best_response(self, who, other, lo, hi, tol=0.005):
        f = (lambda r: self.profits(r, other)[0]) if who == "E" else (lambda r: self.profits(other, r)[1])
        grid = np.linspace(lo, hi, 9)
        vals = [f(r) for r in grid]
        k = int(np.argmax(vals))
        a, c = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        g = (math.sqrt(5) - 1) / 2
        x1, x2 = c - g * (c - a), a + g * (c - a)
        f1, f2 = f(x1), f(x2)
        while c - a > tol:
            if f1 < f2:
                a, x1, f1 = x1, x2, f2
                x2 = a + g * (c - a); f2 = f(x2)
            else:
                c, x2, f2 = x2, x1, f1
                x1 = c - g * (c - a); f1 = f(x1)
        best = max([(f1, x1), (f2, x2), (vals[k], grid[k])])
        r = float(best[1])
        if getattr(self, "fit", False):
            # flat profit peaks + MSA noise: take the vertex of a quadratic fitted around the peak
            xs = np.unique(np.clip(np.linspace(r - 0.3, r + 0.3, 13), lo, hi))
            ys = [f(x) for x in xs]
            c2, c1, _ = np.polyfit(xs, ys, 2)
            if c2 < 0:
                r = float(np.clip(-c1 / (2 * c2), xs.min(), xs.max()))
        return r

    def equilibrium(self, rE0, rG0, p, tol=0.01, max_outer=12, log=print):
        rE, rG = rE0, rG0
        lo_E, hi_E = self.tau_E, p["rE_max"]
        lo_G, hi_G = p["tau_G"], p["rG_max"]
        hist = []
        self.fit = bool(p.get("br_fit", False))
        damp = 0.5 if self.fit else 1.0
        if self.fit:
            max_outer = 30
        for it in range(1, max_outer + 1):
            rG_new = rG + damp * (self.best_response("G", rE, lo_G, hi_G) - rG)
            rE_new = rE + damp * (self.best_response("E", rG_new, lo_E, hi_E) - rE)
            log(f"  outer {it}: r_G={rG_new:.3f} r_E={rE_new:.3f}")
            done = abs(rG_new - rG) <= tol and abs(rE_new - rE) <= tol
            hist.append((rE_new, rG_new))
            rE, rG = rE_new, rG_new
            if done:
                break
            # numerical two-cycle of small amplitude: take its midpoint
            if len(hist) >= 3 and abs(hist[-1][0] - hist[-3][0]) <= tol and abs(hist[-1][1] - hist[-3][1]) <= tol \
                    and abs(hist[-1][0] - hist[-2][0]) <= 5 * tol and abs(hist[-1][1] - hist[-2][1]) <= 5 * tol:
                rE, rG = (hist[-1][0] + hist[-2][0]) / 2, (hist[-1][1] + hist[-2][1]) / 2
                log(f"  two-cycle, midpoint r_G={rG:.3f} r_E={rE:.3f}")
                break
        return rE, rG


# =========================================================================
# Runner
# =========================================================================
def tolled_links(net, params, k, rE, rG):
    """The k most congested links (v/c) in the tau45 no-toll benchmark equilibrium."""
    m = NLUE(net, 0, params)
    m.solve(rE, rG, iters=800)
    vc = m.x / net.cap
    return [int(i) for i in np.argsort(-vc)[:k]]


def golden_max(f, a, c, tol):
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = c - g * (c - a), a + g * (c - a)
    f1, f2 = f(x1), f(x2)
    while c - a > tol:
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (c - a); f2 = f(x2)
        else:
            c, x2, f2 = x2, x1, f1
            x1 = c - g * (c - a); f1 = f(x1)
    return (x1, f1) if f1 >= f2 else (x2, f2)


def optimize_tolls(model, links, rE, rG, tmax=30.0, rounds=2, log=print):
    """Revenue-maximizing tolls on `links` for given energy prices: coordinate-wise grid + golden search."""
    nL = model.net.nL
    v = np.zeros(len(links))

    def revenue(vec):
        toll = np.zeros(nL); toll[links] = vec
        model.solve(rE, rG, toll, iters=600)
        return float(toll @ model.x)

    for _ in range(rounds):
        for i in range(len(links)):
            def f(z, i=i):
                w = v.copy(); w[i] = z
                return revenue(w)
            grid = np.linspace(0, tmax, 11)
            vals = [f(z) for z in grid]
            k = int(np.argmax(vals))
            z, _ = golden_max(f, grid[max(k - 1, 0)], grid[min(k + 1, 10)], 0.01)
            v[i] = z
        log(f"  tolls {np.round(v, 2).tolist()} revenue {revenue(v):.0f}")
    toll = np.zeros(nL); toll[links] = v
    return toll


def run_scenario(name, params=None, fixed=None, out_dir=HERE / "output"):
    params = dict(PARAMS if params is None else params)
    sc = SCENARIOS[name]
    net = Network(params)
    model = NLUE(net, sc["stage"], params)
    t0 = time.time()
    logf = open(out_dir / f"{name}.log", "w")
    log = lambda s: (print(f"[{name}] {s}", flush=True), logf.write(s + "\n"), logf.flush())
    toll = None
    if fixed:
        rE, rG = fixed
        model.solve(rE, rG, toll, iters=800)
    elif sc["tolls"]:
        # benchmark (tau45, no toll) prices are needed to pick the tolled links
        bench = json.loads((out_dir / "tau45.json").read_text())
        rE, rG = bench["r_E"], bench["r_G"]
        links = tolled_links(net, params, sc["tolls"], rE, rG)
        log(f"tolled links {[(int(net.frm[i]), int(net.to[i])) for i in links]}")
        # toll authority and platforms: alternate toll optimisation and price game until prices settle
        for it in range(4):
            toll = optimize_tolls(model, links, rE, rG, log=log)
            game = Game(model, sc["tau_E"], toll)
            rE_new, rG_new = game.equilibrium(rE, rG, params, log=log)
            done = abs(rE_new - rE) <= 0.01 and abs(rG_new - rG) <= 0.01
            rE, rG = rE_new, rG_new
            if done:
                break
        model.solve(rE, rG, toll, iters=800)
    else:
        game = Game(model, sc["tau_E"], toll)
        rE, rG = game.equilibrium(1.2, 8.2, params, log=log)
        model.solve(rE, rG, toll, iters=800)
    ind = model.indicators(sc["tau_E"], PT_ENERGY[sc["stage"]])
    ind.update(scenario=name, tau_E=sc["tau_E"], stage=sc["stage"],
               tolled_links=[(int(net.frm[i]), int(net.to[i]), float(toll[i])) for i in np.nonzero(toll)[0]] if toll is not None else [],
               runtime_s=round(time.time() - t0, 1), params={k: v for k, v in params.items()})
    (out_dir / f"{name}.json").write_text(json.dumps(ind, indent=2))
    wb = Workbook(); ws = wb.active; ws.title = "OD"
    ws.append(["origin", "destination", "demand", "ev_flow", "gv_flow", "pt_flow"])
    for row in model.od_table():
        ws.append(row)
    wb.save(out_dir / f"{name}_od.xlsx")
    log(f"done in {ind['runtime_s']} s: r_E={rE:.3f} r_G={rG:.3f} Pi_E={ind['Pi_E']:.0f} Pi_G={ind['Pi_G']:.0f} "
        f"SEE_sum={ind['SEE_sum']:.4f} SEE_agg={ind['SEE_agg']:.4f} gaps={ind['gap_route']:.1e},{ind['gap_demand']:.1e}")
    logf.close()
    return ind


def _run(args):
    return run_scenario(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCENARIOS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fixed-prices", nargs=2, type=float, metavar=("R_E", "R_G"))
    ap.add_argument("--set", nargs="*", default=[], help="override params, e.g. sigma_V=0.7 theta=0.1")
    ap.add_argument("--out", default="output", help="output folder name under this directory")
    a = ap.parse_args()
    params = dict(PARAMS)
    for kv in a.set:
        k, v = kv.split("=")
        params[k] = None if v == "None" else float(v)
    out = HERE / a.out; out.mkdir(exist_ok=True)
    if a.all:
        first = [n for n in SCENARIOS if not SCENARIOS[n]["tolls"]]
        later = [n for n in SCENARIOS if SCENARIOS[n]["tolls"]]   # need tau45.json
        with Pool(a.workers) as pool:
            res = pool.map(_run, [(n, params, None, out) for n in first])
            res += pool.map(_run, [(n, params, None, out) for n in later])
        (out / "summary.json").write_text(json.dumps(res, indent=2))
    else:
        run_scenario(a.scenario, params, a.fixed_prices, out)

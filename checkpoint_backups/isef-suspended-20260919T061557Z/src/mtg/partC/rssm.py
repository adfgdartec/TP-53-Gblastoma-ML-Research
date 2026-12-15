"""Part C2: recurrent state-space world model (Dreamer family) adapted for workup policies.

Structure (per stay, blocks t = 0..T-1):
    e        ~ Cat(K)                         static etiology latent (ablation: K = 1)
    h_0      = f0(static, e)
    z_t      ~ p(z_t | h_t, e)                prior;  q(z_t | h_t, emb_t) posterior
    x_t      ~ N(dec_x(h_t, z_t, e))          only measured entries contribute
    m_t      ~ Bern(dec_m(h_t, z_t, e))       measurement pattern is modelled, not imputed
    r_t      ~ Cat(W[e])  if a_t = 1          workup result depends on etiology only
    done_t   ~ Bern(dec_done(h_t, z_t, e, a_t))
    y        ~ Bern(dec_y(h_t, z_t, e, a_t, done_t)) at the stay's last block
    h_{t+1}  = GRU(h_t, [z_t, a_t, e, static])
emb_t is computed from (x_t, m_t, a_{t-1}, r_{t-1}, static): the decision at t sees x_t
but not the result of the workup ordered at t.

q(e | o_{<=t}) comes from a causal GRU; the ELBO uses q at the last block, and a
consistency term pulls earlier q_t toward it so the filtered belief is usable online.

What this model does NOT do: remove confounding. Its transition p(z_{t+1} | h_t, z_t, a_t)
is fitted on logged data; if clinicians act on information outside (h, z), imagined
rollouts inherit that bias. State this wherever model-based estimates are reported.

Requires torch (not needed for the rest of the package).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("rssm.py requires PyTorch: pip install torch") from exc


# --------------------------------------------------------------------------
def to_tensors(long: pd.DataFrame, static: pd.DataFrame, obs_cols, static_cols, n_results: int,
               horizon: int, norm: dict | None = None):
    """Pack the long table into padded [B, T, ...] tensors. `norm` holds train-set means/sds."""
    stays = static["stay_id"].to_numpy()
    pos = {s: i for i, s in enumerate(stays)}
    B, T, J = len(stays), horizon, len(obs_cols)
    X = np.zeros((B, T, J), np.float32)
    M = np.zeros((B, T, J), np.float32)
    A = np.zeros((B, T), np.float32)
    WR = np.full((B, T), n_results, np.int64)  # n_results == "no result"
    RISK = np.zeros((B, T), np.float32)
    DONE = np.zeros((B, T), np.float32)
    LAST = np.zeros((B, T), np.float32)
    VALID = np.zeros((B, T), np.float32)
    bi = long["stay_id"].map(pos).to_numpy()
    ti = long["t"].to_numpy()
    raw = long[obs_cols].to_numpy(np.float32)
    if norm is None:
        norm = {"mu": np.nanmean(raw, 0), "sd": np.nanstd(raw, 0) + 1e-6,
                "smu": static[static_cols].mean().to_numpy(np.float32),
                "ssd": static[static_cols].std().to_numpy(np.float32) + 1e-6}
    z = (raw - norm["mu"]) / norm["sd"]
    msk = ~np.isnan(z)
    X[bi, ti] = np.where(msk, z, 0.0)
    M[bi, ti] = msk
    A[bi, ti] = long["a"].to_numpy()
    wr = long["wres"].to_numpy()
    WR[bi, ti] = np.where(wr >= 0, wr, n_results)
    RISK[bi, ti] = long["at_risk"].to_numpy()
    DONE[bi, ti] = long["done"].to_numpy()
    LAST[bi, ti] = long["last"].to_numpy()
    VALID[bi, ti] = 1.0
    S = ((static[static_cols].to_numpy(np.float32) - norm["smu"]) / norm["ssd"]).astype(np.float32)
    S = np.nan_to_num(S)
    Y = static["y"].to_numpy(np.float32)
    t = lambda a: torch.from_numpy(a)
    # A stable per-stay key. Needed by the bootstrapped ensemble (bet 5): a member's
    # subsample has to be the same set of stays in every epoch and in every split, and a
    # mask drawn per minibatch would be resampled each pass and average away the very
    # diversity the ensemble exists to create.
    SID = stays.astype(np.int64)
    batch = dict(X=t(X), M=t(M), A=t(A), WR=t(WR), RISK=t(RISK), DONE=t(DONE), LAST=t(LAST),
                 VALID=t(VALID), S=t(S), Y=t(Y), SID=t(SID))
    return batch, norm


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


def _gauss_kl(qm, qs, pm, ps):
    return (torch.log(ps / qs) + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5).sum(-1)


class WorldModel(nn.Module):
    def __init__(self, obs_dim: int, n_results: int, static_dim: int, K: int = 4,
                 use_etiology: bool = True, deter: int = 64, stoch: int = 16, hidden: int = 128):
        super().__init__()
        self.J, self.R, self.Sd = obs_dim, n_results, static_dim
        self.K = K if use_etiology else 1
        self.use_e = use_etiology
        self.stoch = stoch
        emb_in = 2 * obs_dim + 1 + (n_results + 1) + static_dim
        self.embed = _mlp(emb_in, hidden, hidden)
        self.e_rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.e_head = nn.Linear(hidden, self.K)
        self.e_prior = nn.Parameter(torch.zeros(self.K))
        self.h0 = nn.Linear(static_dim + self.K, deter)
        self.cell = nn.GRUCell(stoch + 1 + self.K + static_dim, deter)
        self.prior = _mlp(deter + self.K, hidden, 2 * stoch)
        self.post = _mlp(deter + hidden, hidden, 2 * stoch)
        feat = deter + stoch + self.K
        self.dec_x = _mlp(feat, hidden, 2 * obs_dim)
        self.dec_m = _mlp(feat, hidden, obs_dim)
        self.dec_done = _mlp(feat + 1, hidden, 1)
        self.dec_y = _mlp(feat + 2, hidden, 1)
        self.dec_pib = _mlp(feat, hidden, 1)
        if use_etiology:
            self.W = nn.Parameter(torch.randn(self.K, n_results) * 0.1)
        else:
            self.dec_wres = _mlp(feat, hidden, n_results)

    # ---- helpers ---------------------------------------------------------
    @staticmethod
    def _split(o, min_std=0.1):
        m, s = o.chunk(2, -1)
        return m, F.softplus(s) + min_std

    def _embed(self, b):
        B, T, _ = b["X"].shape
        a_prev = torch.cat([torch.zeros(B, 1), b["A"][:, :-1]], 1).unsqueeze(-1)
        wr_prev = torch.cat([torch.full((B, 1), self.R, dtype=torch.long), b["WR"][:, :-1]], 1)
        wr_oh = F.one_hot(wr_prev, self.R + 1).float()
        s = b["S"].unsqueeze(1).expand(B, T, self.Sd)
        return self.embed(torch.cat([b["X"], b["M"], a_prev, wr_oh, s], -1))

    def _e_sample(self, logits, hard=True):
        if self.K == 1:
            return torch.ones(logits.shape[0], 1)
        return F.gumbel_softmax(logits, tau=1.0, hard=hard)  # straight-through one-hot

    # ---- training objective ----------------------------------------------
    def loss(self, b, free_nats=1.0, kl_balance=0.8, cons_w=0.1):
        X, M, A, V = b["X"], b["M"], b["A"], b["VALID"]
        B, T, _ = X.shape
        emb = self._embed(b)
        er, _ = self.e_rnn(emb)
        qe_t = self.e_head(er)  # [B, T, K]
        last = (V.sum(1).long() - 1).clamp(min=0)
        qe_logits = qe_t[torch.arange(B), last]
        log_qe = F.log_softmax(qe_logits, -1)
        log_pe = F.log_softmax(self.e_prior, -1)
        kl_e = (log_qe.exp() * (log_qe - log_pe)).sum(-1)
        cons = (log_qe.detach().exp().unsqueeze(1) * (log_qe.detach().unsqueeze(1) - F.log_softmax(qe_t, -1))).sum(-1)
        cons = (cons * V).sum(1) / V.sum(1).clamp(min=1)
        e = self._e_sample(qe_logits)

        h = torch.tanh(self.h0(torch.cat([b["S"], e], -1)))
        elbo_t = []
        stats = {"ll_x": 0.0, "ll_y": 0.0, "kl_z": 0.0}
        for t in range(T):
            pm, ps = self._split(self.prior(torch.cat([h, e], -1)))
            qm, qs = self._split(self.post(torch.cat([h, emb[:, t]], -1)))
            z = qm + qs * torch.randn_like(qs)
            f = torch.cat([h, z, e], -1)
            a_t = A[:, t:t + 1]
            mu, sd = self._split(self.dec_x(f), min_std=0.05)
            ll_x = (torch.distributions.Normal(mu, sd).log_prob(X[:, t]) * M[:, t]).sum(-1)
            ll_m = -F.binary_cross_entropy_with_logits(self.dec_m(f), M[:, t], reduction="none").sum(-1)
            ll_done = -F.binary_cross_entropy_with_logits(self.dec_done(torch.cat([f, a_t], -1)).squeeze(-1),
                                                          b["DONE"][:, t], reduction="none")
            yin = torch.cat([f, a_t, b["DONE"][:, t:t + 1]], -1)
            ll_y = -F.binary_cross_entropy_with_logits(self.dec_y(yin).squeeze(-1), b["Y"], reduction="none") * b["LAST"][:, t]
            ll_pib = -F.binary_cross_entropy_with_logits(self.dec_pib(f).squeeze(-1), A[:, t], reduction="none") * b["RISK"][:, t]
            wr = b["WR"][:, t].clamp(max=self.R - 1)
            if self.use_e:
                logW = F.log_softmax(self.W, -1)  # [K, R]
                ll_r = (e @ logW).gather(1, wr.unsqueeze(1)).squeeze(1)
            else:
                ll_r = F.log_softmax(self.dec_wres(f), -1).gather(1, wr.unsqueeze(1)).squeeze(1)
            ll_r = ll_r * A[:, t] * (b["WR"][:, t] < self.R).float()  # unreadable results are skipped
            kl_lhs = _gauss_kl(qm.detach(), qs.detach(), pm, ps)
            kl_rhs = _gauss_kl(qm, qs, pm.detach(), ps.detach())
            kl = kl_balance * kl_lhs.clamp(min=free_nats) + (1 - kl_balance) * kl_rhs.clamp(min=free_nats)
            elbo_t.append((ll_x + ll_m + ll_done + ll_y + ll_pib + ll_r - kl) * V[:, t])
            stats["ll_x"] += float((ll_x * V[:, t]).sum()); stats["ll_y"] += float((ll_y * V[:, t]).sum())
            stats["kl_z"] += float((kl * V[:, t]).sum())
            h = self.cell(torch.cat([z, a_t, e, b["S"]], -1), h)
        elbo = torch.stack(elbo_t, 1).sum(1) - kl_e
        total = -elbo.mean() + cons_w * cons.mean()
        return total, {k: v / B for k, v in stats.items()}

    # ---- filtering belief over etiology (for FQE state and EIG) ------------
    @torch.no_grad()
    def etiology_belief(self, b):
        er, _ = self.e_rnn(self._embed(b))
        return F.softmax(self.e_head(er), -1)  # [B, T, K], uses o_{<=t}

    # ---- model-based OPE ---------------------------------------------------
    @torch.no_grad()
    def imagine_risk(self, b, policy: str, eps: float = 0.05, n_samples: int = 64, horizon: int | None = None):
        """Risk under `policy` in {early, never, delay_usual}, imagining from each stay's
        first observed block. Returns (mean risk, per-stay risk)."""
        H = horizon or b["X"].shape[1]
        emb0 = self._embed(b)[:, :1]
        er, _ = self.e_rnn(emb0)
        qe = F.softmax(self.e_head(er[:, 0]), -1)
        B = qe.shape[0]
        rep = lambda x: x.repeat_interleave(n_samples, 0)
        qe, S, e0 = rep(qe), rep(b["S"]), rep(emb0[:, 0])
        e = F.one_hot(torch.multinomial(qe, 1).squeeze(1), self.K).float()
        h = torch.tanh(self.h0(torch.cat([S, e], -1)))
        qm, qs = self._split(self.post(torch.cat([h, e0], -1)))
        z = qm + qs * torch.randn_like(qs)
        at_risk = torch.ones(B * n_samples)
        alive = torch.ones(B * n_samples)
        y = torch.zeros(B * n_samples)
        for t in range(H):
            f = torch.cat([h, z, e], -1)
            if policy == "early":
                p1 = torch.full_like(at_risk, 1 - eps if t == 0 else eps)
            elif policy == "never":
                p1 = torch.full_like(at_risk, eps)
            elif policy == "delay_usual":
                p1 = torch.full_like(at_risk, eps) if t == 0 else torch.sigmoid(self.dec_pib(f).squeeze(-1))
            else:
                raise KeyError(policy)
            a = torch.bernoulli(p1) * at_risk * alive
            at_risk = at_risk * (1 - a)
            a_ = a.unsqueeze(-1)
            done = torch.bernoulli(torch.sigmoid(self.dec_done(torch.cat([f, a_], -1)).squeeze(-1))) * alive
            end_now = alive * (done if t < H - 1 else torch.ones_like(done))
            py = torch.sigmoid(self.dec_y(torch.cat([f, a_, done.unsqueeze(-1)], -1)).squeeze(-1))
            y = y + end_now * torch.bernoulli(py)
            alive = alive * (1 - end_now)
            h = self.cell(torch.cat([z, a_, e, S], -1), h)
            pm, ps = self._split(self.prior(torch.cat([h, e], -1)))
            z = pm + ps * torch.randn_like(ps)
        per_stay = y.view(B, n_samples).mean(1)
        return float(per_stay.mean()), per_stay.numpy()


# --------------------------------------------------------------------------
def train_world_model(long, static, obs_cols, static_cols, n_results, horizon, cfg: dict,
                      val_frac=0.15, seed=0, verbose=True, ckpt_dir=None, resume=False, meta=None):
    """Fit with early stopping on a stay-level validation split. Returns (model, norm, history).

    With ckpt_dir set, a checkpoint (model, optimiser, epoch, RNG, normalisation stats, history,
    early-stopping counters) is written atomically every epoch; resume=True continues from the
    latest one. The returned model is the best-validation checkpoint. Normalisation statistics
    are computed on the training stays only."""
    from mtg.checkpoint import CheckpointManager, rng_state, run_metadata, set_rng_state

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = static["stay_id"].to_numpy()
    val_ids = set(rng.choice(ids, int(len(ids) * val_frac), replace=False))
    st_tr = static[~static["stay_id"].isin(val_ids)]
    st_va = static[static["stay_id"].isin(val_ids)]
    lg_tr = long[long["stay_id"].isin(st_tr["stay_id"])]
    lg_va = long[long["stay_id"].isin(st_va["stay_id"])]
    btr, norm = to_tensors(lg_tr, st_tr, obs_cols, static_cols, n_results, horizon)
    bva, _ = to_tensors(lg_va, st_va, obs_cols, static_cols, n_results, horizon, norm)
    model = WorldModel(len(obs_cols), n_results, len(static_cols), K=cfg.get("K", 4),
                       use_etiology=cfg.get("latent_etiology", True), deter=cfg.get("deter_dim", 64),
                       stoch=cfg.get("stoch_dim", 16), hidden=cfg.get("hidden", 128))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 3e-4))
    bs = cfg.get("batch_size", 64)
    n = btr["X"].shape[0]
    best, best_state, bad, hist = math.inf, None, 0, []
    start = 0
    mgr = CheckpointManager(ckpt_dir, keep_last=cfg.get("keep_last", 3)) if ckpt_dir else None
    if mgr and resume and (ck := mgr.latest()) is not None:
        st = ck["state"]
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        set_rng_state(st["rng"])
        best, bad, hist, start = st["best"], st["bad"], st["history"], st["epoch"] + 1
        best_state = mgr.best()["state"]["model"]
        if verbose:
            print(f"resumed at epoch {start}")
    meta = meta or run_metadata(seed=seed, latent_etiology=cfg.get("latent_etiology", True))
    for ep in range(start, cfg.get("epochs", 200)):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            mb = {k: v[idx] for k, v in btr.items()}
            loss, _ = model.loss(mb, cfg.get("kl_free_nats", 1.0), cfg.get("kl_balance", 0.8))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss, vstats = model.loss(bva, cfg.get("kl_free_nats", 1.0), cfg.get("kl_balance", 0.8))
        hist.append({"epoch": ep, "val_loss": float(vloss), **vstats})
        if verbose and ep % 10 == 0:
            print(f"epoch {ep:4d}  val_loss {float(vloss):.3f}")
        if float(vloss) < best - 1e-3:
            best, bad = float(vloss), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if mgr:
            mgr.save(ep, {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": rng_state(),
                          "epoch": ep, "best": best, "bad": bad, "history": hist, "norm": norm},
                     metric=float(vloss), meta=meta, backend="torch")
        if bad >= cfg.get("patience", 20):
            break
    model.load_state_dict(best_state)
    return model, norm, pd.DataFrame(hist)


def model_based_contrasts(model: WorldModel, batch: dict, eps: float, n_samples: int = 64) -> dict:
    """Third OPE estimator (model-based). Report next to WIS and FQE, never alone."""
    r = {p: model.imagine_risk(batch, p, eps, n_samples)[0] for p in ("early", "never", "delay_usual")}
    return {**{f"risk_{k}": v for k, v in r.items()},
            "E1_rd_mb": r["early"] - r["delay_usual"], "E2_rd_mb": r["early"] - r["never"]}

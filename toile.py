# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""La toile : une pesée de preuves écrite sur des cumuls, apprise en avançant.

    passages_cumuls   l'opérateur de pesée, écrit sur les covariances cumulées ;
    ToileCumuls       une toile complète en avançant : elle prévoit un paquet d'expériences, puis l'apprend ;
    OubliAdaptatif    une mémoire dont l'oubli est écrit par une toile.

Un passage de l'opérateur coûte p^2 (p preuves), quel que soit le nombre d'expériences déjà vues.
"""
import math

import numpy as np
import torch

import toile_base as ts

DT, DEV = ts.DT, ts.DEV


def _ligne(v):
    """Un tableau numpy [...] -> un tenseur [1, ...] au type et au lieu du calcul."""
    return torch.tensor(v[None], dtype=DT, device=DEV)


def passages_cumuls(Cxx, cxy, vy, taus, W, K, porte=None):
    """L'opérateur de pesée écrit sur les cumuls. Rend les poids W [B, L, p] après au plus K passages.

    Cxx [B, p, p] : covariances des preuves ; cxy [B, p] : covariances à la cible ; vy [B] : variance de la cible ;
    taus [B, L] : le niveau de bruit de chaque ligne ; W [B, L, p] : les poids de départ (zéros : pesée complète).

    porte=None : le niveau est retranché de tout lien au reste qui le dépasse, puis l'échelle est ramenée à un.
    Avec une porte, le niveau ne fait qu'ouvrir ou fermer : sous le niveau, poids zéro ; au-dessus, le lien entier.
        "franche"   la porte est relue à chaque passage sur le lien au reste ;
        "acquise"   une forme qui a passé la porte une fois (ou qui porte déjà un poids) reste pesée avec son lien
                    entier jusqu'au bout, même quand son lien au reste repasse sous le niveau.
    """
    Bn, p = cxy.shape
    L = taus.shape[1]
    s = torch.sqrt(Cxx.diagonal(dim1=1, dim2=2).clamp(min=0.0)) + 1e-300
    C = Cxx / (s[:, :, None] * s[:, None, :])
    D = torch.empty(Bn, L, p, dtype=DT, device=DEV)
    # la diagonale ne dépend que du niveau : elle n'est calculée qu'une fois par niveau distinct
    vus = {}
    for l in range(L):
        # un niveau propre à chaque problème n'est pas mis en commun
        cle = float(taus[0, l]) if bool((taus[:, l] == taus[0, l]).all()) else ("propre", l)
        if cle not in vus:
            Cs_ = ts.ded(C, taus[:, l, None, None])
            Cs_.diagonal(dim1=1, dim2=2).zero_()
            Ct = Cs_.abs()
            vus[cle] = s * (s + (Ct @ s[:, :, None])[:, :, 0])
        D[:, l] = vus[cle]
    s3 = s[:, None, :]
    t3 = taus[:, :, None]
    for passage in range(K):
        WC = W @ Cxx
        xr = cxy[:, None, :] - WC
        vr = (vy[:, None] - 2 * (W * cxy[:, None, :]).sum(2) + (WC * W).sum(2)).clamp(min=0.0)
        sr = torch.sqrt(vr)[:, :, None] + 1e-300
        cd = ts.ded(xr / (s3 * sr), t3)
        if porte is not None:
            cb = xr / (s3 * sr)
            ouv = cb.abs() > t3
            if porte == "acquise":
                acq = ouv | (W.abs() > 0) if passage == 0 else acq | ouv
                ouv = acq
            cd = cb * ouv.to(DT)
        d = cd * s3 * sr / D
        Cd = d @ Cxx
        zz = (Cd * d).sum(2)
        ok = zz >= 1e-32
        if not bool(ok.any()):
            break
        # le pas est ajusté sur la seule direction de l'opérateur
        W = W + torch.where(ok, (d * xr).sum(2) / zz.clamp(min=1e-300), torch.zeros_like(zz))[:, :, None] * d
    return W


class ToileCumuls:
    """Une toile complète en avançant, sur cumuls entiers : B cibles, q preuves.

    prevoit(Pn) avant de voir un paquet, apprend(Pn, yn, pred) après. Le niveau de bruit est lu sur la propre erreur
    de prévision de la toile en avançant ; les poids gardés d'un paquet au suivant valent 1 - part de bruit.

    Réglages posés après la construction, éteints par défaut :
        oubli   "adaptatif" : la part des cumuls gardée à chaque paquet est écrite par une toile de l'oubli ;
        boost   un nombre b : la part de bruit lue (en amplitude) reçoit b / racine(n), puis est bornée entre zéro et
                un ; avec b = -1, elle est déduite du bruit d'échantillon comme l'est chaque lien ;
        borne   vrai : la part de bruit (en énergie) ne descend pas sous le bruit de sa propre lecture,
                part lue x racine(2 / M), M = expériences sur lesquelles l'erreur a été lue ;
        fixe    un nombre m, ou un par ligne : le niveau n'est pas lu, il vaut m / racine(n) ;
        porte   "franche" ou "acquise" : voir passages_cumuls.
    """

    def __init__(self, B, q, K=32, recent=False):
        """K : passages de l'opérateur à chaque paquet.

        recent=True : la part de bruit se lit sur la moitié récente des paquets déjà prévus, et non sur tous.
        L'erreur des premiers paquets est celle d'une toile qui n'a encore rien appris ; la compter comme du bruit
        monterait le niveau à tort."""
        self.recent, self.hist = recent, []
        self.fixe = None
        self.oubli = None
        self.boost = False
        self.borne = False
        self.porte = None
        self.q, self.n, self.K = q, 0, K
        self.Sx = torch.zeros(B, q, dtype=DT, device=DEV)
        self.Sy = torch.zeros(B, dtype=DT, device=DEV)
        self.Sxx = torch.zeros(B, q, q, dtype=DT, device=DEV)
        self.Sxy = torch.zeros(B, q, dtype=DT, device=DEV)
        self.Syy = torch.zeros(B, dtype=DT, device=DEV)
        self.et = torch.zeros(B, dtype=DT, device=DEV)
        self.yt = torch.zeros(B, dtype=DT, device=DEV)
        self.npr = torch.zeros(B, dtype=DT, device=DEV)
        self.W = torch.zeros(B, 1, q, dtype=DT, device=DEV)
        self.mx = self.my = None
        self.s = self.sy = None
        self.k = torch.zeros(B, dtype=DT, device=DEV)
        self.niv = torch.zeros(B, dtype=DT, device=DEV)
        # expériences en mémoire quand chaque paquet a été prévu, et sa taille
        self.hn = []
        # la toile de l'oubli, ce qu'elle attend d'apprendre, et les parts gardées qu'elle a écrites
        self.TA = None
        self.att_a = None
        self.alphas = []

    def prevoit(self, Pn):
        """La prévision du paquet Pn [B, m, q] ; None tant que la toile n'a rien appris."""
        if self.mx is None:
            return None
        return self.my[:, None] + ((Pn - self.mx[:, None, :]) @ self.W[:, 0, :, None])[:, :, 0]

    def _alpha_adaptatif(self, Pn, yn, pred):
        """L'oubli qui s'adapte : la part des cumuls gardée pour ce paquet (1 : rien n'est oublié).

        Ce qui est suivi : le lien de chaque preuve à la cible (en écarts-types), lu sur le paquet qui arrive, à
        côté de celui que la toile tient en mémoire. Une toile de l'oubli (une seule, toutes preuves et toutes lignes
        ensemble) prévoit de combien ce lien, au paquet suivant, s'écartera de la mémoire, à partir de l'écart
        d'aujourd'hui x et de x croisé avec trois lectures du paquet (surprise de la toile, part de bruit lue,
        ln(expériences en mémoire)). La part reprise g qu'elle écrit est la même pour toutes les preuves (les cumuls
        restent une vraie table de recoupes) ; elle est tenue entre celle d'une moyenne simple, m / (n + m), et un ;
        la part gardée vaut m (1 - g) / (g n). Tant que la toile de l'oubli n'a rien établi, rien n'est oublié."""
        if self.mx is None or self.s is None:
            return 1.0
        m = Pn.shape[1]
        n = float(self.n)
        den = (self.s * self.sy[:, None]).clamp(min=1e-300)
        z = torch.nan_to_num((((Pn - self.mx[:, None, :]) * (yn - self.my[:, None])[:, :, None]).mean(1)) / den)
        cz = torch.nan_to_num((self.Sxy / n - self.mx * self.my[:, None]) / den)
        x = (z - cz).reshape(1, -1)
        if self.TA is None:
            self.TA = ToileCumuls(1, 4, K=32, recent=True)
        if self.att_a is not None:
            self.TA.apprend(self.att_a[0], (z - self.att_a[1]).reshape(1, -1), self.att_a[2])
        if pred is None:
            sur = 0.0
        else:
            sur = float((torch.sqrt(((yn - pred) ** 2).mean(1))
                         / (torch.sqrt(self.part2) * self.sy).clamp(min=1e-300)).median()) - 1.0
        F = torch.stack([x[0], x[0] * sur, x[0] * float(torch.sqrt(self.part2).median()),
                         x[0] * math.log(max(n, 1.0))], 1)[None]
        pa = self.TA.prevoit(F)
        self.att_a = (F, cz, pa)
        g0 = m / (n + m)
        if pa is None:
            g = g0
        else:
            g = min(max(float(((pa - self.TA.my[:, None]) * x).sum() / (x * x).sum().clamp(min=1e-300)), g0), 1.0)
        al = min(max(m * (1.0 - g) / (g * n), 0.0), 1.0)
        self.alphas.append(al)
        return al

    def apprend(self, Pn, yn, pred):
        """Apprend le paquet Pn [B, m, q], yn [B, m] ; pred est ce que prevoit(Pn) a rendu avant (ou None)."""
        m = Pn.shape[1]
        q = self.q
        # al : part des cumuls gardée pour ce paquet (1 : rien n'est oublié)
        al = 1.0
        if self.oubli == "adaptatif":
            al = self._alpha_adaptatif(Pn, yn, pred)
        if pred is not None:
            e2 = ((yn - pred) ** 2).sum(1)
            y2 = ((yn - self.my[:, None]) ** 2).sum(1)
            self.et = al * self.et + e2
            self.yt = al * self.yt + y2
            self.npr = al * self.npr + m
            self.hist.append((e2, y2))
            self.hn.append((float(self.n), m))
        self.Sx = al * self.Sx + Pn.sum(1)
        self.Sy = al * self.Sy + yn.sum(1)
        self.Sxx = al * self.Sxx + Pn.transpose(1, 2) @ Pn
        self.Sxy = al * self.Sxy + (Pn * yn[:, :, None]).sum(1)
        self.Syy = al * self.Syy + (yn * yn).sum(1)
        self.n = al * self.n + m
        if self.n < 8:
            return
        n = float(self.n)
        mx, my = self.Sx / n, self.Sy / n
        Cxx = self.Sxx / n - mx[:, :, None] * mx[:, None, :]
        cxy = self.Sxy / n - mx * my[:, None]
        vy = (self.Syy / n - my * my).clamp(min=1e-300)
        # une preuve qui ne bouge pas encore : colonne neutre
        diagonale = Cxx.diagonal(dim1=1, dim2=2)
        vf = (diagonale > 1e-12 * diagonale.amax(1, keepdim=True).clamp(min=1e-300)).to(DT)
        Cxx = Cxx * vf[:, :, None] * vf[:, None, :] + torch.diag_embed(1.0 - vf)
        cxy = cxy * vf
        s = torch.sqrt(Cxx.diagonal(dim1=1, dim2=2))
        Cc = torch.nan_to_num(Cxx / (s[:, :, None] * s[:, None, :]), nan=0.0).clamp(min=-1.0, max=1.0)
        norme = math.sqrt(2 * math.log(q) / n)
        c2 = (((Cc * Cc).sum((1, 2)) - q) / (q * (q - 1))).clamp(min=0.0, max=1.0)
        red = torch.sqrt(1 - torch.sqrt(c2))
        Cd = ts.ded(Cc.abs(), torch.full((Cc.shape[0], 1, 1), 1.0 / math.sqrt(n), dtype=DT, device=DEV))
        Cd.diagonal(dim1=1, dim2=2).zero_()
        # le compte de preuves : les liens au-dessus du bruit, chacun divisé par un plus ses recoupes
        k = ((cxy.abs() / (s * torch.sqrt(vy)[:, None]) > norme).to(DT) / (1 + Cd.sum(2))).sum(1).clamp(min=0.5)
        et_, yt_ = self.et, self.yt
        if self.recent and self.hist:
            h = self.hist[len(self.hist) // 2:]
            et_ = sum(a for a, _ in h)
            yt_ = sum(b for _, b in h)
        part2 = torch.where(yt_ > 0, (et_ / yt_.clamp(min=1e-300)).clamp(max=1.0), torch.ones_like(et_))
        p0_ = part2
        if self.boost:
            part2 = (torch.sqrt(part2) + float(self.boost) / math.sqrt(n)).clamp(min=0.0, max=1.0) ** 2
        if self.borne and self.hist:
            if self.recent:
                Mb_ = torch.full_like(part2, float(sum(m_ for _, m_ in self.hn[len(self.hist) // 2:])))
            else:
                Mb_ = self.npr
            part2 = torch.maximum(part2, p0_ * torch.sqrt(2.0 / Mb_.clamp(min=2.0)))
        self.part_lue = torch.sqrt(part2)
        niv = norme * part2 / (part2 + k / n) * red
        if self.fixe is not None:
            # un nombre, ou un niveau par ligne (plusieurs niveaux essayés côte à côte)
            niv = torch.as_tensor(self.fixe, dtype=DT, device=DEV).expand_as(niv).clone() / math.sqrt(n)
        self.k, self.niv, self.part2 = k, niv, part2
        depart = (1.0 - torch.sqrt(part2)).clamp(min=0.0, max=1.0)[:, None, None] * self.W
        W = passages_cumuls(Cxx, cxy, vy, niv[:, None], depart, self.K, porte=self.porte)
        self.W = torch.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0) * vf[:, None, :]
        self.mx, self.my = mx, my
        self.s, self.sy = s, torch.sqrt(vy)


class OubliAdaptatif:
    """Une mémoire dont l'oubli est écrit par une toile. c grandeurs suivies ensemble (même toile pour toutes).

    avance(d, met) : d [c] ce qui vient d'arriver ; met [c, nmet] des lectures disponibles à ce moment. L'écart
    x = d - mémoire est repris pour une part qui n'est pas fixée : une toile prévoit (moyenne des `horizon` arrivées
    suivantes) - mémoire à partir de x et de x croisé avec |x| rapporté à sa dispersion, ln(arrivées comptées) et
    les lectures données ; la mémoire avance de cette prévision. La part reprise change donc à chaque arrivée.
    Tant que la toile n'a rien établi : moyenne simple. self.part garde la part reprise médiane de chaque arrivée.

    borne=True        la part reprise est tenue entre zéro et un.
    moyenne=True      un terme de plus, x / (arrivées comptées + 1), la part que reprendrait une moyenne simple : si
                      rien ne bouge, la toile peut ne garder que lui.
    persistance=True  deux termes de plus. x croisé avec le produit des deux derniers écarts rapportés à leur
                      dispersion (même signe deux fois de suite : le niveau a bougé ; signes contraires : un à-coup
                      de bruit), et x croisé avec la part de variance que porte la mémoire.
    """

    def __init__(self, c, nmet=0, horizon=1, borne=False, K=64, moyenne=False, persistance=False):
        self.pers = persistance
        nmet = nmet + 2 * int(persistance)
        self.mems = None
        self.nm0 = nmet
        self.moy = moyenne
        self.T = ToileCumuls(1, 3 + nmet + int(moyenne), K=K, recent=True)
        self.mu = np.zeros(c)
        self.cnt = 0
        self.sx2 = np.zeros(c)
        self.att = []
        self.h, self.borne, self.part = horizon, borne, []

    def repart(self):
        """Un nouveau parcours : les mémoires repartent de zéro, la toile de l'oubli est gardée."""
        self.mu = np.zeros_like(self.mu)
        self.cnt = 0
        self.sx2 = np.zeros_like(self.sx2)
        self.att = []
        self.part = []
        if hasattr(self, "zp"):
            del self.zp, self.v
        if hasattr(self, "ms"):
            del self.ms

    def avec_memoires(self, mems=(0.5, 0.8, 0.95), K=64):
        """Donne à la toile de l'oubli des mémoires fixes de l'écart comme instruments. Rend self.

        À appeler juste après la construction. Pour chaque longueur de mémoire, l'instrument est la moyenne des
        écarts rapportée à son bruit, en valeur absolue : de combien de fois son bruit la mémoire s'est fait
        dépasser dans le même sens, sur cette durée. C'est ce qui distingue « rien ne bouge » de « ça bouge »."""
        self.mems = tuple(mems)
        self.T = ToileCumuls(1, 3 + self.nm0 + int(self.moy) + len(self.mems), K=K, recent=True)
        return self

    def avance(self, d, met=None):
        """Reçoit l'arrivée d [c] ; rend la mémoire [c] après elle."""
        for a in self.att:
            a[3] = a[3] + d
            a[4] += 1
        while self.att and self.att[0][4] >= self.h:
            F, mub, pa, s_, k_ = self.att.pop(0)
            self.T.apprend(_ligne(F), _ligne(s_ / k_ - mub), pa)
        x = d - self.mu
        dis = np.sqrt(self.sx2 / max(self.cnt, 1)) if self.cnt else np.abs(x) + 1e-300
        if self.mems is not None:
            if not hasattr(self, "ms"):
                self.ms = [[0.0, np.zeros_like(x), 0.0] for _ in self.mems]
            zc = x / np.maximum(dis, 1e-300)
            cols = []
            for a_, st in zip(self.mems, self.ms):
                st[0] = a_ * st[0] + 1.0
                st[1] = a_ * st[1] + zc
                st[2] = a_ * a_ * st[2] + 1.0
                cols.append(np.clip(np.abs(st[1]) / math.sqrt(st[2]), 0.0, 10.0))
            mm = np.stack(cols, 1)
            met = mm if met is None else np.concatenate([met, mm], 1)
        if self.pers:
            if not hasattr(self, "zp"):
                self.zp = np.zeros_like(x)
                self.v = np.ones_like(x)
            z_ = x / np.maximum(dis, 1e-300)
            mp = np.stack([np.clip(z_ * self.zp, -10.0, 10.0), self.v], 1)
            met = mp if met is None else np.concatenate([met, mp], 1)
        F = np.stack([x, x * np.abs(x) / np.maximum(dis, 1e-300), x * math.log(self.cnt + 1.0)]
                     + ([x / (self.cnt + 1.0)] if self.moy else [])
                     + ([] if met is None else [x * met[:, i] for i in range(met.shape[1])]), 1)
        pa = self.T.prevoit(_ligne(F))
        xs = np.where(np.abs(x) > 1e-300, x, 1e-300)
        pas = x / (self.cnt + 1.0) if pa is None else pa[0].cpu().numpy()
        if self.borne:
            pas = np.clip(pas / xs, 0.0, 1.0) * x
        if self.pers:
            g_ = np.clip(pas / xs, 0.0, 1.0)
            self.v = (1.0 - g_) ** 2 * self.v + g_ ** 2
            self.zp = z_
        self.att.append([F, self.mu.copy(), pa, np.zeros_like(x), 0])
        self.mu = self.mu + pas
        self.cnt += 1
        self.sx2 = self.sx2 + x * x
        self.part.append(float(np.median(pas / xs)))
        return self.mu

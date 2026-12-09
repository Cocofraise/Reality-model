# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Système complet, protocole unifié. Modèle 1 (la marche dans les formes), ligne naïve (tout le dictionnaire).

    python systeme_final.py --systemes oscillateur,cocotte,pendule,populations,loi:coulomb --tirages 5

Un cas = un système (ou une loi) dans un tirage ; ses expériences de réglage forment une catégorie.

L'OPÉRATEUR. Il maximise la corrélation, pesée en Pearson : poids d'une forme = son lien à la cible ÷ (1 + ses
recoupes). Le seuil d'écoute agit sur le lien à la cible ET sur les recoupes : signe(c) × max(|c| − seuil, 0) / (1 −
seuil), soit 0 sous le seuil et de 0 à 1 au-dessus. Une seule table de corrélations par toile ; les recoupes d'un
seuil s'y lisent à la volée (`Recoupes`). Rien n'est écarté à vie : tout est relu à chaque paquet. La boucle interne
(`pesee`) ne fait que mener les poids d'une passe à leur terme, à seuil FIXE.

LES PASSES SUR LE RESTE. Passe 1 : la mécanique entière sur la cible. Passe k ≥ 2 : la même mécanique entière sur le
reste (la cible moins ce que les passes d'avant expliquent), ramené à son propre écart-type, avec sa propre toile de
l'expérience, sa propre toile du seuil (qui lit les mesures de CE reste) et son propre optimiseur. On s'arrête à la passe
qui ne pèse plus rien. La règle livrée est la somme des règles des passes.

DEUX ACTIONS SÉPARÉES, À CHAQUE PASSE
  1. Marche avant, cas par cas, sans rien pondérer : chaque expérience est d'abord prévue (en enchaînant les
     prévisions, pour un mouvement) par les huit seuils de la grille, et l'on relève leurs erreurs ; puis les toiles
     l'apprennent.
  2. Après, sur les relevés de tous les cas : l'optimiseur de la passe se calibre, puis écrit le seuil employé.

LES TOILES
  toile de l'expérience  une par grandeur ; familles, angles et marche sur ses mesures ; oubli adaptatif (une part
                         gardée écrite par sa toile de l'oubli) ; ses huit lignes sont la même pesée à huit seuils.
  toile du seuil         ses mesures : ce que la toile de l'expérience lit sur elle-même, au seuil qu'elle emploierait
                         à ce moment ; familles, angles et marche sur ces mesures ; quatre cibles sur une seule toile,
                         une par format d'évaluation : le seuil de la grille au meilleur gain cumulé sur toutes les
                         expériences déjà vues, compté dans ce format, moins l'ancre. Ses cumuls gardent tout.
  optimiseur du seuil    un par passe, partagé par tous les cas, avec son oubli adaptatif ; sans familles ; il
                         pèse les quatre formats (par le seuil que chacun désigne) ; sa cible est le seuil qui maximise
                         le mélange de leurs gains cumulés ; seuil employé = ancre + sa sortie.
Formats d'évaluation, gain d'un seuil sur l'ancre, d'erreurs e et e1 : écart e1 − e ; carré e1² − e² ; relatif
(e1 − e) / e1 ; logarithme ln e1 − ln e.

CE QUE LE LECTEUR DOIT SAVOIR (redit dans la sortie)
  - Un seuil continu est un indice dans la grille, interpolé entre deux seuils voisins.
  - Garde ajoutée aux passes sur le reste : une passe k ≥ 2 n'est retenue que si, sur les expériences du réglage
    prévues avant d'être apprises, elle fait mieux que les passes d'avant seules. Sans elle, une passe au seuil nul
    pèse toujours quelque chose et la suite ne s'arrête pas.
  - Ajouté le 08/12 (le pendule, tirage 1, enchaînait 249 passes, chacune à peine meilleure) : un ajout dont la variance
    est sous 1e-12 fois celle de la cible ne pèse rien ; profondeur limite de 12 passes par cas (--profondeur) ; chaque
    cas est jugé et écrit (cas_*.npz) dès qu'il s'arrête.
  - Un seul jeu d'outils (tout ce qui est disponible) : il n'y a pas d'optimiseur de l'expérience ici.
"""
import argparse
import math
import os
import time

import numpy as np
import torch

import outils as sc
import toile_base as ts
from sc_lois import LOIS
from sc_systemes import SYSTEMES
from toile import ToileCumuls

GRILLE = np.array(sc.SEUILS, float)                         # multiples du niveau lu
G = len(GRILLE)
ANCRE = int(np.argmin(np.abs(GRILLE - 1.0)))                # la ligne au niveau lu
FORMATS = (("écart", lambda e1, e: e1 - e),
           ("carré", lambda e1, e: e1 ** 2 - e ** 2),
           ("relatif", lambda e1, e: (e1 - e) / np.maximum(e1, 1e-12)),
           ("logarithme", lambda e1, e: np.log(np.maximum(e1, 1e-12)) - np.log(np.maximum(e, 1e-12))))
R = len(FORMATS)
PLANCHER = 1e-12                                            # plancher numérique de la taille d'un ajout (variance / variance)
METRIQUES = ["erreur lue", "part de bruit lue", "part des formes actives", "preuves par expérience", "niveau lu",
             "1 / racine(n)"]
PLAGES = [(0, 1), (0, 1), (0, 1), (0, 1), (0, 4), (0, 1)]
PLAFOND = 0.95                                              # celui de la déduction (toile_base.ded)


def multiple(k):
    """Indice continu dans la grille -> multiple du niveau lu."""
    return float(np.interp(np.clip(k, 0, G - 1), np.arange(G), GRILLE))


# --------------------------------------------------------------------------------------------------------------------
# L'opérateur
# --------------------------------------------------------------------------------------------------------------------
class Recoupes:
    """Les recoupes déduites d'un seuil, lues à la volée sur l'unique table de corrélations :
        r_j(seuil) = Σ_{l ≠ j} max(|C_jl| − seuil, 0) / (1 − seuil) × écart_l      (la diagonale l = j est exclue).
    Chaque ligne de |C| est rangée une fois par ordre décroissant, avec ses sommes cumulées ; pour un seuil, on compte
    combien de recoupes le dépassent et on lit deux sommes. Aucune table par seuil."""

    def __init__(self, Cxx, s):
        C = (Cxx[0] / (s[0][:, None] * s[0][None, :])).abs()
        C.fill_diagonal_(0.0)
        v, i = torch.sort(C, dim=1, descending=True)
        ecarts = s[0][i]
        self.v, self.cv, self.cs, self.p = v, torch.cumsum(v * ecarts, 1), torch.cumsum(ecarts, 1), C.shape[0]

    def lit(self, seuils):
        """seuils [L] -> r [L, p]."""
        lignes = []
        for t in seuils.clamp(max=PLAFOND):                  # jamais de division par 1 − seuil = 0
            n = torch.searchsorted(-self.v, -t.expand(self.p, 1).contiguous())[:, 0]      # recoupes au-dessus du seuil
            j = (n - 1).clamp(min=0)[:, None]
            zero = torch.zeros(self.p, dtype=ts.DT, device=ts.DEV)
            a = torch.where(n > 0, self.cv.gather(1, j)[:, 0], zero)
            b = torch.where(n > 0, self.cs.gather(1, j)[:, 0], zero)
            lignes.append((a - t * b) / (1.0 - t))
        return torch.stack(lignes, 0)


FORME = "canon"     # "canon" : la forme de départ, lien ÷ (1 + recoupes), seuil déduit, passes sur le reste ;
#                     "cramer" : la solution exacte du lot entier (règle de Cramer), gardée vers zéro (choisi par --forme)


def pesee_cramer(Cxx, cxy, seuils, W):
    """La solution exacte du lot entier, avec sa garde vers zéro : le seuil de chaque ligne est ajouté au terme propre de
    chaque forme, w = (R + seuil · I)⁻¹ q, sur les corrélations. C'est la garde qui joue pour le bloc exact le rôle que la
    valeur absolue joue pour le canon (un dénominateur qui ne peut pas tomber à zéro) ; le seuil n'est pas déduit des
    liens, ce qui casse l'inverse (L'opérateur de déflation, version 0.1, annexe G). La table est décomposée une fois par
    ses axes propres ; chaque seuil ne coûte ensuite qu'un produit. À seuil nul il ne reste que le plancher numérique
    (1e-10 fois le plus grand axe), et la ligne est la solution exacte sans garde. Rend (W, 1)."""
    s = torch.sqrt(Cxx.diagonal(dim1=1, dim2=2).clamp(min=0.0)) + 1e-300
    R = Cxx / (s[:, :, None] * s[:, None, :])
    lam, V = torch.linalg.eigh(R)
    t = seuils.clamp(min=0.0, max=PLAFOND)[:, :, None]                                    # [1, L, 1]
    inv = 1.0 / (lam.clamp(min=0.0)[:, None, :] + t + 1e-10 * lam.amax(1)[:, None, None])  # [1, L, p]
    a = (V.transpose(1, 2) @ (cxy / s)[:, :, None])[:, :, 0]                              # liens sur les axes propres
    w = ((inv * a[:, None, :]) @ V.transpose(1, 2)) / s[:, None, :]
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0), 1


def pesee(Cxx, cxy, vy, seuils, W, K):
    """Mène à leur terme les poids de L lignes, chacune à son seuil, FIXE pendant toute la pesée.
    Cxx [1, p, p], cxy [1, p], vy [1], seuils [1, L], W [1, L, p] (départ). Rend (W, nombre de pas faits).
    Avec FORME = "cramer", la solution exacte du lot entier, gardée vers zéro par le seuil (pesee_cramer)."""
    if FORME == "cramer":
        return pesee_cramer(Cxx, cxy, seuils, W)
    s = torch.sqrt(Cxx.diagonal(dim1=1, dim2=2).clamp(min=0.0)) + 1e-300
    s3 = s[:, None, :]
    seuils = seuils.clamp(max=PLAFOND)
    D = s3 * (s3 + Recoupes(Cxx, s).lit(seuils[0])[None])
    faits = 0
    for _ in range(K):
        WC = W @ Cxx
        xr = cxy[:, None, :] - WC                                                         # lien au reste
        vr = (vy[:, None] - 2 * (W * cxy[:, None, :]).sum(2) + (WC * W).sum(2)).clamp(min=1e-300)
        sr = torch.sqrt(vr)[:, :, None]
        d = ts.ded(xr / (s3 * sr), seuils[:, :, None]) * s3 * sr / D                      # Pearson, déduit, puis l'amplitude
        zz = ((d @ Cxx) * d).sum(2)
        ok = zz >= 1e-32
        if not bool(ok.any()):
            break
        W = W + torch.where(ok, (d * xr).sum(2) / zz.clamp(min=1e-300), torch.zeros_like(zz))[:, :, None] * d
        faits += 1
    return torch.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0), faits


# --------------------------------------------------------------------------------------------------------------------
# Les toiles
# --------------------------------------------------------------------------------------------------------------------
class ToileExp:
    """La toile de l'expérience d'une grandeur : une table, huit lignes (la grille des seuils), oubli adaptatif."""

    def __init__(self, D, y):
        A, self.moyenne, self.ecart, self.vivant = sc.mise_a_l_echelle(D)
        self.ym = float(y.mean())
        self.p = A.shape[1]
        self.Xt, self.yt = sc.tenseur(A[None]), sc.tenseur((y - self.ym)[None])
        self.T = sc.toile(1, self.p)
        self.T.boost, self.T.borne = -1, True
        zeros = lambda *forme: torch.zeros(*forme, dtype=ts.DT, device=ts.DEV)
        self.W, self.et, self.y2 = zeros(1, G, self.p), zeros(G), zeros(1)
        self.mx = self.my = None
        self.pas_faits = []

    def _table(self):
        """La table de la toile, telle qu'elle est maintenant (une forme qui ne bouge pas encore reste neutre)."""
        T = self.T
        n = float(T.n)
        mx, my = T.Sx / n, T.Sy / n
        Cxx = T.Sxx / n - mx[:, :, None] * mx[:, None, :]
        d = Cxx.diagonal(dim1=1, dim2=2)
        vf = (d > 1e-12 * d.amax(1, keepdim=True).clamp(min=1e-300)).to(ts.DT)
        return dict(Cxx=Cxx * vf[:, :, None] * vf[:, None, :] + torch.diag_embed(1.0 - vf),
                    cxy=(T.Sxy / n - mx * my[:, None]) * vf, vy=(T.Syy / n - my * my).clamp(min=1e-300),
                    mx=mx, my=my, vf=vf, niv=float(T.niv[0]))

    def apprend(self, a, b):
        T = self.T
        Pn, yn = self.Xt[:, a:b].contiguous(), self.yt[:, a:b].contiguous()
        prevu = None if self.mx is None else self.my[:, None] + (self.W[0] @ (Pn[0] - self.mx[0]).T)
        T.apprend(Pn, yn, T.prevoit(Pn))
        garde = T.alphas[-1] if getattr(T, "alphas", None) else 1.0
        if prevu is not None:                                # ce que chaque ligne mesure sur elle-même, en avançant
            self.et = garde * self.et + ((yn - prevu) ** 2).sum(1)
            self.y2 = garde * self.y2 + ((yn - self.my[:, None]) ** 2).sum(1)
        if T.mx is None:
            return
        t = self._table()
        reprise = float((1.0 - torch.sqrt(T.part2[0])).clamp(min=0.0, max=1.0))
        W, faits = pesee(t["Cxx"], t["cxy"], t["vy"], sc.tenseur(GRILLE)[None] * t["niv"], reprise * self.W, sc.PASSAGES)
        self.W = W * t["vf"][:, None, :]
        self.mx, self.my = t["mx"], t["my"]
        self.pas_faits.append(faits)

    def prete(self):
        return self.mx is not None

    def modeles(self):
        """(coefficients [G, p], ordonnées [G]) sur les formes telles quelles."""
        return sc.vers_les_formes(self.W[0].cpu().numpy(), self.mx.cpu().numpy(), self.my.cpu().numpy(), self.moyenne,
                                  self.ecart, self.vivant, self.ym)

    def metriques(self, ligne):
        """Ce que la toile lit sur elle-même, à la ligne (au seuil) qu'elle emploierait maintenant."""
        T, y2 = self.T, float(self.y2[0])
        n = max(float(T.n), 1.0)
        erreur = math.sqrt(min(float(self.et[ligne]) / y2, 1.0)) if y2 > 0 else 1.0
        niveau = float(T.niv[0]) / math.sqrt(2.0 * math.log(max(self.p, 2)) / n)
        return [erreur, float(T.part_lue[0]), float((self.W[0, ligne].abs() > 1e-12).sum()) / self.p,
                min(float(T.k[0]) / n, 1.0), niveau, 1.0 / math.sqrt(n)]

    def fige(self):
        """Rend, sur processeur, ce qu'il faut pour repeser à n'importe quel seuil ; libère la carte."""
        fige = {c: (v.cpu() if torch.is_tensor(v) else v) for c, v in self._table().items()}
        fige.update(W=self.W.cpu(), moyenne=self.moyenne, ecart=self.ecart, vivant=self.vivant, ym=self.ym,
                    garde=sc.part_gardee(self.T), pas=float(np.mean(self.pas_faits)) if self.pas_faits else 0.0)
        del self.T, self.Xt, self.yt
        sc.libere()
        return fige


def repese(fige, k):
    """La règle d'une grandeur au seuil d'indice continu k, pesée sur la table gardée. Rend (coefficients [p], ordonnée)."""
    d = {c: (v.to(ts.DEV) if torch.is_tensor(v) else v) for c, v in fige.items()}
    k = float(np.clip(k, 0, G - 1))
    bas = int(math.floor(k))
    if k == bas:
        W = d["W"][:, bas:bas + 1]
    else:
        seuil = torch.tensor([[multiple(k) * d["niv"]]], dtype=ts.DT, device=ts.DEV)
        W = pesee(d["Cxx"], d["cxy"], d["vy"], seuil, d["W"][:, bas:bas + 1], sc.PASSAGES)[0] * d["vf"][:, None, :]
    coef, ordonnee = sc.vers_les_formes(W[0].cpu().numpy(), d["mx"].cpu().numpy(), d["my"].cpu().numpy(), d["moyenne"],
                                        d["ecart"], d["vivant"], d["ym"])
    sc.libere()
    return coef[0], float(ordonnee[0])


class ToileSeuil:
    """La toile du seuil d'un cas, pour une passe : quatre cibles (une par format) sur une seule toile ; familles,
    angles et marche sur ses mesures. Ses cumuls gardent tout : elle ne voit qu'une ligne par expérience."""

    dico = None                                             # le même dictionnaire pour toutes : construit une fois

    def __init__(self):
        if ToileSeuil.dico is None:
            ToileSeuil.dico = sc.dico_briques(METRIQUES, PLAGES, METRIQUES)
        self.rapide, self.q = ToileSeuil.dico
        self.T = ToileCumuls(R, self.q, K=sc.PASSAGES, recent=True)
        self.T.boost, self.T.borne = -1, True

    def _formes(self, mesures):
        F = sc.net(self.rapide.calcule(np.array([mesures], float)))
        return sc.tenseur(F[None]).expand(R, -1, -1).contiguous()

    def lit(self, mesures):
        """Les quatre seuils désignés (indices continus dans la grille) : ancre + ce que la toile dit."""
        p = self.T.prevoit(self._formes(mesures))
        return np.full(R, float(ANCRE)) if p is None else np.clip(ANCRE + p[:, 0].cpu().numpy(), 0, G - 1)

    def apprend(self, mesures, decalages):
        F = self._formes(mesures)
        self.T.apprend(F, sc.tenseur(np.asarray(decalages, float)[:, None]), self.T.prevoit(F))

    def poids(self):
        return int((self.T.W.abs() > 0).sum()) if self.T.mx is not None else 0


def seuil_du_melange(cumul):
    """Le seuil de la grille qui maximise le mélange des quatre formats : le gain cumulé de chaque format [R, G],
    ramené à son amplitude sur la grille (pour que les quatre se comparent), puis leur somme."""
    return float((cumul / np.maximum(cumul.std(1, keepdims=True), 1e-300)).sum(0).argmax())


def optimiseur_du_seuil(releves):
    """L'optimiseur du seuil d'une passe : un seul pour tous les cas, calibré après leurs marches avant, sur leurs
    relevés, avec son oubli adaptatif. Ses instruments : les seuils que les quatre formats désignent, avant
    l'expérience. Sa cible : le seuil qui maximise le mélange des gains des quatre formats, cette expérience comprise.
    (Sur une seule expérience les quatre formats désignent le même seuil, celui de la plus petite erreur : ils sont tous
    décroissants en l'erreur. Ils ne se séparent qu'une fois cumulés sur les expériences ; d'où le cumul.)
    L'un et l'autre sont comptés depuis l'ancre. Rend (seuil employé par cas, poids des formats, part gardée)."""
    T = sc.toile(1, R)
    T.boost, T.borne = -1, True
    for i in range(min(len(r["rel_e"]) for r in releves)):
        x = np.array([r["rel_s"][i] for r in releves]) - ANCRE
        y = np.array([seuil_du_melange(r["rel_c"][i]) for r in releves]) - ANCRE
        Xt, yt = sc.tenseur(x[None]), sc.tenseur(y[None])
        T.apprend(Xt, yt, T.prevoit(Xt))
    p = T.prevoit(sc.tenseur((np.array([r["s_fin"] for r in releves]) - ANCRE)[None]))
    k = np.full(len(releves), float(ANCRE)) if p is None else np.clip(ANCRE + p[0].cpu().numpy(), 0, G - 1)
    W = np.zeros(R) if T.mx is None else np.nan_to_num(T.W[0, 0].cpu().numpy())
    return k, W, sc.part_gardee(T)


# --------------------------------------------------------------------------------------------------------------------
# Les cas
# --------------------------------------------------------------------------------------------------------------------
class Mouvement:
    """Un système dynamique dans un tirage. Un paquet = une expérience entière, prévue en enchaînant les prévisions."""

    def __init__(self, cle, k):
        self.cle, self.k, self.nom = cle, k, "%s, tirage %d" % (cle, k)
        self.systeme = SYSTEMES[cle]
        self.passages = sc.PASSAGES_SYSTEME.get(cle, 256)
        t = self.systeme.tirage(k)
        self.Xe, self.Xn = t.X_regler, t.X_neuves
        ne, pas = self.systeme.n_etats, self.Xe.shape[0]
        Ya = sc.a_plat(t.Y_regler_bruitee)
        self.echelle = np.array([float(self.Xe[:, :, j].std()) for j in range(ne)])
        self.jeu = sc.JeuOutils(self.systeme, sc.LECTURES, self.Xe, Ya)
        self.D, self.Y = self.jeu.D, [Ya[:, j] for j in range(ne)]
        self.bords = [i * pas for i in range(self.Xe.shape[1] + 1)]

    def erreurs(self, regles, i):
        """Erreur de chaque règle candidate sur l'expérience i, prévue de suite. regles : par grandeur (coef [C, p],
        ordonnées [C]). Rend [C], en écarts-types."""
        X = self.Xe[:, i:i + 1]
        return sc.erreur_jointe(sc.prevoit_suite(self.jeu, regles, X), X, self.echelle)

    def juge(self, regle):
        """Écarts de la prévision enchaînée à la mesure sur les expériences neuves [pas, m, ne], en % de l'écart-type."""
        ne = self.systeme.n_etats
        echelle = np.array([float(self.Xn[:, :, j].std()) for j in range(ne)])
        E = sc.prevoit_suite(self.jeu, [(c[None], np.array([o])) for c, o in regle], self.Xn)
        return sc.ecarts(E, self.Xn, echelle)[0].astype(np.float32)

    def rien(self):
        ne = self.systeme.n_etats
        echelle = np.array([float(self.Xn[:, :, j].std()) for j in range(ne)])
        return (100.0 * np.abs(self.Xn[:1, :, :ne] - self.Xn[:, :, :ne]) / echelle).astype(np.float32)


class Loi:
    """Une loi lue à un instant, dans un tirage. Un paquet d'expériences tient lieu d'expérience ; pas de temps."""

    def __init__(self, cle, k):
        self.cle, self.k, self.nom = "loi:" + cle, k, "loi %s, tirage %d" % (cle, k)
        self.loi = LOIS[cle]
        self.passages = sc.PASSAGES_SYSTEME.get(cle, 256)
        t = self.loi.tirage(k)
        noms, X, y, self.Xn, self.yn, en_log = sc.prepare_loi(self.loi, t)
        self.dico, marche = sc.dico_loi(self.loi, noms, X, y, en_log)
        self.marche = marche or en_log
        ordre = np.random.default_rng(0).permutation(len(y))
        self.D, self.Y = [self.dico.formes(X)[ordre]], [y[ordre]]
        self.bords = sorted(set(int(round(len(y) * q / sc.PAQUETS)) for q in range(sc.PAQUETS + 1)))
        self.ecart, self.ymoy, self.hors = float(y.std()), float(y.mean()), t.hors_plage
        self.echelle = np.full(len(self.yn), float(self.yn[~self.hors].std()))
        if cle.startswith("gaz") and self.hors.any():        # le gaz rapporte l'écart hors plage au lot hors plage
            self.echelle[self.hors] = float(self.yn[self.hors].std())

    def erreurs(self, regles, i):
        a, b = self.bords[i], self.bords[i + 1]
        coef, ordonnee = regles[0]
        return np.sqrt((sc.net(self.D[0][a:b] @ coef.T + ordonnee - self.Y[0][a:b, None]) ** 2).mean(0)) / self.ecart

    def juge(self, regle):
        coef, ordonnee = regle[0]
        return (100.0 * np.abs(sc.net(self.dico.formes(self.Xn) @ coef + ordonnee) - self.yn) / self.echelle).astype(np.float32)

    def rien(self):
        return (100.0 * np.abs(self.ymoy - self.yn) / self.echelle).astype(np.float32)


# --------------------------------------------------------------------------------------------------------------------
# Une passe
# --------------------------------------------------------------------------------------------------------------------
def marche_avant(cas, acquis):
    """La marche avant d'une passe, pour un cas. acquis : la règle des passes d'avant, par grandeur (coef [p],
    ordonnée). Chaque grandeur apprend le reste, ramené à son écart-type. Rend les relevés et les tables gardées."""
    sc.PASSAGES = cas.passages
    toiles, ecarts = [], []
    for D, y, (coef, ordonnee) in zip(cas.D, cas.Y, acquis):
        reste = y - (D @ coef + ordonnee)
        ecarts.append(float(reste.std()) or 1.0)
        toiles.append(ToileExp(D, reste / ecarts[-1]))
    seuil, cumul, ligne = ToileSeuil(), np.zeros((R, G)), ANCRE
    rel_e, rel_s, rel_c, avant = [], [], [], []
    for i in range(len(cas.bords) - 1):
        if toiles[0].prete():
            regles = []
            for T, s, (coef, ordonnee) in zip(toiles, ecarts, acquis):                  # les huit lignes, puis l'acquis seul
                c, o = T.modeles()
                regles.append((np.concatenate([coef[None] + s * c, coef[None]], 0), np.concatenate([ordonnee + s * o, [ordonnee]])))
            e = cas.erreurs(regles, i)
            mesures = list(np.mean([T.metriques(ligne) for T in toiles], 0))
            rel_e.append(e[:G])
            avant.append(e[G])
            rel_s.append(seuil.lit(mesures))                  # désignés avant d'apprendre cette expérience
            for r, (_, gain) in enumerate(FORMATS):
                cumul[r] += gain(e[ANCRE], e[:G])
            rel_c.append(cumul.copy())                        # les gains cumulés, cette expérience comprise
            seuil.apprend(mesures, cumul.argmax(1) - ANCRE)
            ligne = int(cumul[0].argmax())                    # le seuil qu'elle emploierait maintenant
        for T in toiles:
            T.apprend(cas.bords[i], cas.bords[i + 1])
    fin = seuil.lit(list(np.mean([T.metriques(ligne) for T in toiles], 0)))
    releve = dict(rel_e=np.array(rel_e), rel_s=np.array(rel_s), rel_c=np.array(rel_c), avant=np.array(avant), s_fin=fin, cumul=cumul,
                  poids_seuil=seuil.poids(), formes_seuil=seuil.q, ecarts=ecarts, figees=[T.fige() for T in toiles])
    del seuil
    sc.libere()
    return releve


def regle_de_passe(cas, releve, k):
    """La règle que la passe ajoute, au seuil d'indice k : par grandeur (coef [p], ordonnée)."""
    sc.PASSAGES = cas.passages
    regle = []
    for fige, s in zip(releve["figees"], releve["ecarts"]):
        coef, ordonnee = repese(fige, k)
        regle.append((s * coef, s * ordonnee))
    return regle


def somme(a, b):
    return [(ca + cb, oa + ob) for (ca, oa), (cb, ob) in zip(a, b)]


def formes_lues(regle):
    return [int((np.abs(c) > 0).sum()) for c, _ in regle]


# --------------------------------------------------------------------------------------------------------------------
# Le rejeu
# --------------------------------------------------------------------------------------------------------------------
def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--systemes", default="oscillateur,cocotte,pendule,populations",
                   help="clés séparées par des virgules ; « loi:<clé> » pour une loi lue à un instant")
    a.add_argument("--tirages", type=int, default=5)
    a.add_argument("--dossier", default=os.path.join(sc.ICI, "systeme_final_resultats"))
    a.add_argument("--profondeur", type=int, default=12,
                   help="profondeur limite : nombre maximum de passes d'un cas (la première comprise)")
    a.add_argument("--forme", default="canon", choices=("canon", "cramer"),
                   help="pesée de la toile de l'expérience : la forme de départ avec son seuil (canon, celle des tableaux "
                        "publiés), ou la solution exacte du lot entier, le seuil en garde sur le terme propre (cramer)")
    o = a.parse_args()
    global FORME
    FORME = o.forme
    debut = time.time()
    os.makedirs(o.dossier, exist_ok=True)
    journal = open(os.path.join(o.dossier, "resultats.txt"), "w", encoding="utf-8")

    def P(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        journal.write(s + "\n")                               # écrit au fil de l'eau : rien n'est perdu si la passe s'arrête
        journal.flush()

    P("SYSTÈME COMPLET, PROTOCOLE UNIFIÉ : modèle 1, ligne naïve | pesée %s | calcul sur %s" % (FORME, ts.DEV))
    cles = o.systemes.split(",")
    tous = []
    for cle in cles:
        if cle.startswith("loi:"):
            tous += [Loi(cle[4:], k) for k in range(min(o.tirages, LOIS[cle[4:]].n_tirages))]
        else:
            tous += [Mouvement(cle, k) for k in range(min(o.tirages, SYSTEMES[cle].n_tirages))]
    for c in tous:
        c.regle = [(np.zeros(D.shape[1]), 0.0) for D in c.D]
        c.passes, c.echec = 0, False

    def cloture(c):
        """Le cas s'arrête : il est jugé tout de suite sur ses expériences neuves et écrit sur disque (rien n'attend la fin
        des autres cas)."""
        sc.PASSAGES = c.passages
        grille = [c.juge(q) for q in c.passe1["grille"]]
        meilleur = int(np.argmin([g.mean() for g in grille]))
        c.jug, c.formes = {"ne rien prévoir": c.rien()}, {}
        for nom, regle, ec in (("modèle 1, naïf", c.regle, None),
                               ("   passe 1 seule", c.passe1["modele"], None),
                               ("   passe 1, à l'ancre (seuil x1)", c.passe1["ancre"], grille[ANCRE]),
                               ("   repère : passe 1, meilleur seuil de la grille connu après coup",
                                c.passe1["grille"][meilleur], grille[meilleur])):
            c.jug[nom] = c.juge(regle) if ec is None else ec
            c.formes[nom] = formes_lues(regle)
        c.bilan = "%d passe(s) retenue(s) ; seuil de la passe 1 x%.2f ; meilleur seuil de la passe 1 connu après coup x%g" % (
            c.passes, multiple(c.passe1["k"]), GRILLE[meilleur])
        np.savez_compressed(os.path.join(o.dossier, "cas_%s.npz" % c.nom.replace(", ", "_").replace(" ", "_").replace(":", "")),
                            passes=c.passes, seuil_passe1=multiple(c.passe1["k"]), meilleur_seuil=GRILLE[meilleur],
                            **{nom.strip(): v for nom, v in c.jug.items()},
                            **{"formes | " + nom.strip(): np.array(v) for nom, v in c.formes.items()})
        c.passe1 = None                                      # les règles de la grille ne servent plus
        sc.libere()

    actifs, passe = list(tous), 0
    while actifs:
        passe += 1
        P("")
        P("PASSE %d : %d cas" % (passe, len(actifs)))
        releves = []
        for c in list(actifs):
            try:
                r = marche_avant(c, c.regle)
            except RuntimeError as erreur:                   # la carte n'a pas tenu ce cas : il sort, les autres continuent
                P("   %s : ABANDONNÉ à la passe %d (%s)" % (c.nom, passe, str(erreur).split("\n")[0][:160]))
                actifs.remove(c)
                c.echec = c.echec or passe == 1
                sc.libere()
                if not c.echec:
                    cloture(c)
                continue
            releves.append(r)
            P("   %s : marche avant faite ; pas par paquet %s ; la toile de l'expérience garde %s de ses cumuls ; toile du seuil :"
              " %d poids non nuls sur %d formes x %d cibles ; seuils désignés %s (%.0f s)" % (
                  c.nom, " / ".join("%.0f" % f["pas"] for f in r["figees"]),
                  " / ".join("%.3f" % f["garde"] for f in r["figees"]), r["poids_seuil"], r["formes_seuil"], R,
                  ", ".join("%s x%.2f" % (n, multiple(s)) for (n, _), s in zip(FORMATS, r["s_fin"])), time.time() - debut))
        if not actifs:
            break
        kk, W, garde = optimiseur_du_seuil(releves)
        P("   optimiseur du seuil de la passe %d, partagé par les %d cas : poids des formats %s ; son oubli garde %.3f" % (
            passe, len(actifs), ", ".join("%s %+.3f" % (n, w) for (n, _), w in zip(FORMATS, W)), garde))
        suivants = []
        for c, r, k in zip(actifs, releves, kk):
            if not math.isfinite(float(k)):
                # l'optimiseur du seuil n'a rien pu départager (toutes les lignes égales) : la ligne de l'ancre
                k = float(ANCRE)
            ajout = regle_de_passe(c, r, k)
            # taille de l'ajout : variance de ce qu'il prévoit, rapportée à la variance de la cible ; sous le plancher
            # numérique 1e-12 il ne pèse rien (une passe qui n'ajoute que de l'arrondi ne relance pas une passe)
            taille = max(float(np.var(D @ ca + oa)) / max(float(np.var(y)), 1e-300) for D, y, (ca, oa) in zip(c.D, c.Y, ajout))
            pese = any(f > 0 for f in formes_lues(ajout)) and taille > PLANCHER
            g = int(round(float(np.clip(k, 0, G - 1))))
            e_avant, e_passe = float(r["avant"].sum()), float(r["rel_e"][:, g].sum())
            mieux = passe == 1 or e_passe < e_avant
            limite = pese and mieux and passe >= o.profondeur
            if passe == 1:                                   # gardé pour les lignes de comparaison
                c.passe1 = dict(k=k, modele=ajout, ancre=regle_de_passe(c, r, float(ANCRE)),
                                grille=[regle_de_passe(c, r, float(q)) for q in range(G)])
            if pese and mieux:
                c.regle, c.passes = somme(c.regle, ajout), passe
                if not limite:
                    suivants.append(c)
            P("   %s : seuil employé x%.2f ; formes pesées %s ; taille de l'ajout %.3g ; erreur sur le réglage %.6g contre %.6g"
              " avant ; %s" % (
                  c.nom, multiple(k), formes_lues(ajout), taille, e_passe, e_avant,
                  ("retenue ; profondeur limite de %d passes atteinte : arrêt" % o.profondeur if limite else "retenue")
                  if pese and mieux else ("ne pèse rien : arrêt" if not pese else
                                          "ne fait pas mieux que les passes d'avant sur le réglage : arrêt")))
            r["figees"] = None
            if c not in suivants:
                cloture(c)
                P("   %s : jugé et écrit ; %s (%.0f s)" % (c.nom, c.bilan, time.time() - debut))
        actifs = suivants
    P("")
    for cle in cles:
        ici = [c for c in tous if c.cle == cle and not c.echec]
        if not ici:
            P("%s : aucun cas mené au bout." % cle)
            continue
        brut, formes = {}, {}
        for c in ici:
            for nom, v in c.jug.items():
                brut.setdefault(nom, []).append(v)
            for nom, v in c.formes.items():
                formes.setdefault(nom, []).append(v)
            P("   %s : %s" % (c.nom, c.bilan))
        P("")
        if cle.startswith("loi:"):
            hors = ici[0].hors
            P("%s : SORTIE UNIFIÉE. Écart de la prévision à la mesure, en %% de l'écart-type de la cible des expériences neuves"
              " dans la plage ; %d neuves dans la plage, %d hors plage, %d tirage(s).%s" % (
                  ici[0].loi.nom, int((~hors).sum()), int(hors.sum()), len(ici),
                  "" if ici[0].marche else " Toile de l'expérience SANS LA MARCHE (plus de %d instruments)." % sc.INSTRUMENTS_MARCHE))
            for nom, v in brut.items():
                ec = np.array(v)
                cout = None if nom not in formes else "%.0f" % np.mean([f[0] for f in formes[nom]])
                for zone, masque in (("dans la plage", ~hors), ("hors plage", hors)):
                    if masque.any():
                        sc.ecrit_bloc(P, nom, zone, sc.statistiques(ec[:, None, masque]), None, cout)
            np.savez_compressed(os.path.join(o.dossier, "loi_%s_modele1_ecarts.npz" % cle[4:]), hors_plage=hors,
                                **{nom.strip(): np.array(v) for nom, v in brut.items()})
        else:
            systeme = ici[0].systeme
            P("%s : SORTIE UNIFIÉE. Écart de la prévision à la mesure, en %% de l'écart-type de la grandeur, à chaque point de %d"
              " pas prévus de suite sur ses seules prévisions ; %d expériences neuves par tirage, %d tirages." % (
                  systeme.nom, systeme.pas, systeme.n_neuves, len(ici)))
            for nom, v in brut.items():
                ec = np.array(v)
                for j in range(systeme.n_etats):
                    cout = None if nom not in formes else "%.0f" % np.mean([f[j] for f in formes[nom]])
                    sc.ecrit_bloc(P, nom, systeme.noms[j], sc.statistiques(ec[:, :, :, j]), None, cout)
            np.savez_compressed(os.path.join(o.dossier, "%s_modele1_ecarts.npz" % cle),
                                **{nom.strip(): np.array(v) for nom, v in brut.items()})
        P("")
    P("Moyenne ± écart-type entre tirages ; quadratique = racine de la moyenne des carrés ; p90, p99 et pire : par expérience"
      " neuve, tous tirages.")
    P("À SAVOIR : un seuil continu est un indice de la grille, interpolé ; une passe sur le reste n'est retenue que si elle fait"
      " mieux que les passes d'avant sur les expériences du réglage prévues avant d'être apprises, et si son ajout dépasse le"
      " plancher numérique (variance de l'ajout > 1e-12 x variance de la cible) ; profondeur limite : %d passes par cas ;"
      " chaque cas est jugé et écrit (cas_*.npz) dès qu'il s'arrête ; un seul jeu d'outils, donc" % o.profondeur +
      " pas d'optimiseur de l'expérience.")
    P("(%.0f s)" % (time.time() - debut))
    journal.close()


if __name__ == "__main__":
    main()

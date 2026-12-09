# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Outils communs du système complet : réglages, dictionnaires de formes, lectures d'un système, prévision enchaînée,
statistiques de la sortie unifiée. Le rejeu des expériences est dans `systeme_final.py`.

    dictionnaires   Dico, construit_dico (familles, angles, marche du modèle 1), dico_briques (toiles du haut),
                    DicoColonnes (lois lues en logarithme), DicoRecroise, dico_loi
    un système      JeuOutils (ses lectures et un dictionnaire par grandeur), prevoit_suite (plusieurs pas de suite
                    sur ses seules prévisions), ecarts, erreur_jointe
    une loi         prepare_loi
    la sortie       statistiques, ecrit_bloc
"""
import math
import os

import numpy as np
import torch

import formes as fp
import toile_base as ts
from formes import Formes
from sc_systemes import Lectures
from toile import ToileCumuls

ICI = os.path.dirname(os.path.abspath(__file__))
SEUILS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)        # la grille des seuils d'écoute, en multiples du niveau lu
TOURS = (0.25, 0.5, 1.0, 2.0, 4.0)                         # fréquences des angles, en tours sur la plage d'un instrument
LECTURES = dict(avant=True, cumul=False, parcours=True)    # ce qu'un système dynamique donne à lire : l'instant, la
#                                                            lecture d'avant, les lectures du parcours
PASSAGES = 256                                             # pas d'une pesée, au plus ; réglé par système
PASSAGES_SYSTEME = {"pendule": 1024, "populations": 1024}  # les deux mouvements sans commande
PAQUETS = 40                                               # une loi lue à un instant est apprise en quarante paquets
INSTRUMENTS_MARCHE = 16     # au-delà, la marche donnée à tous les instruments ne tient pas sur une carte de 12 Go
RECROISE = 16               # les preuves les plus pesées, recroisées avec chaque forme simple (ordre trois)


def tenseur(a):
    """Un tableau numpy -> un tenseur au type et au lieu du calcul."""
    return torch.tensor(np.ascontiguousarray(a), dtype=ts.DT, device=ts.DEV)


def net(a):
    """Remplace les valeurs non finies : zéro pour un non-nombre, +/- 1e30 pour un infini."""
    return np.nan_to_num(a, nan=0.0, posinf=1e30, neginf=-1e30)


def libere():
    """Rend la mémoire de la carte graphique qui n'est plus employée."""
    if ts.DEV.type == "cuda":
        torch.cuda.empty_cache()


def toile(lignes, formes):
    """Une toile du montage complet : une lecture en avançant, avec son propre oubli adaptatif sur ses cumuls (la part
    gardée à chaque paquet est écrite par une toile de l'oubli ; tant qu'elle n'a rien établi, rien n'est oublié)."""
    T = ToileCumuls(lignes, formes, K=PASSAGES, recent=True)
    T.oubli = "adaptatif"
    return T


def part_gardee(T):
    """Part des cumuls gardée d'un paquet au suivant, en médiane (1 : rien n'est oublié)."""
    a = getattr(T, "alphas", None)
    return float(np.median(a)) if a else 1.0


class Rapide:
    """Recalcule les formes d'un dictionnaire `Formes` déjà réglé, colonne par colonne, sans rien d'autre.

    Chaque forme est le produit de deux colonnes d'une table de base (un, formes simples, sinus, cosinus, tangentes).
    Sert pendant une prévision de plusieurs pas, où le dictionnaire est relu à chaque pas sur un état prévu.
    """

    def __init__(self, formes, echantillon):
        self.f = formes
        self.ops = [op for op, _ in fp.SIMPLES]
        k, no, nq = len(formes.noms), len(self.ops), len(formes.cycles)
        self.b_sin = 1 + k * no
        self.b_cos = self.b_sin + k * nq
        self.b_tan = self.b_cos + k * nq
        simple = lambda i, op: 1 + i * no + self.ops.index(op)
        cycle = lambda i, nf, q: (self.b_sin if nf == "sin" else self.b_cos) + i * nq + formes.cycles.index(q)
        ia, ib = [], []
        for g in formes.genealogie:
            if g[0] in self.ops:
                a, b = simple(g[1][0], g[0]), 0
            elif g[0] == "cycle":
                a, b = cycle(g[1][0], g[2][0], g[2][1]), 0
            elif g[0] == "tangente":
                a, b = self.b_tan + g[1][0] * nq + formes.cycles.index(g[2]), 0
            elif g[0] == "produit":
                a, b = simple(g[1][0], g[2][0]), simple(g[1][1], g[2][1])
            elif g[0] == "troisieme":
                nf, q, op, i, j = g[2]
                a, b = cycle(i, nf, q), simple(j, op)
            else:
                raise ValueError("forme non prise en charge : %s" % (g[0],))
            ia.append(a)
            ib.append(b)
        self.ia, self.ib = np.array(ia), np.array(ib)
        ecart = np.abs(self.calcule(echantillon) - net(formes.decline(echantillon))).max()
        assert ecart < 1e-9, "le calcul rapide des formes s'écarte du dictionnaire (%g)" % ecart

    def calcule(self, X, colonnes=None):
        """Les formes de X [n, k] ; `colonnes` : ne calculer que celles-là."""
        f = self.f
        Z = f._zero(np.asarray(X, float)) / f.ech[None, :]
        n, k = Z.shape
        S = []
        for op, fonction in fp.SIMPLES:
            v = fonction(Z, 1e-6)
            if f.masque is not None and op in ("inv", "inv2", "ln"):
                v = np.where(np.abs(Z) < f.masque, 0.0, v)
            S.append(v)
        blocs = [np.ones((n, 1)), np.stack(S, 2).reshape(n, -1)]
        if f.cycles:
            u = (Z - f.lo) / f.la
            a = 2.0 * math.pi * u[:, :, None] * np.array(f.cycles)[None, None, :]
            s, c = np.sin(a), np.cos(a)
            blocs += [s.reshape(n, -1), c.reshape(n, -1), (s * c / (c * c + 1e-2)).reshape(n, -1)]
        M = np.concatenate(blocs, 1)
        ia, ib = (self.ia, self.ib) if colonnes is None else (self.ia[colonnes], self.ib[colonnes])
        return net(M[:, ia] * M[:, ib])


class Dico:
    """Le dictionnaire d'une grandeur : instruments -> formes."""

    def __init__(self, formes, echantillon, colonnes=None):
        self.formes_ = formes
        self.rapide = Rapide(formes, echantillon[:64])
        self.proposees = len(formes.genealogie)
        self.colonnes = np.arange(self.proposees) if colonnes is None else np.asarray(colonnes)
        self.p = len(self.colonnes)

    def formes(self, X):
        """Les formes du dictionnaire, calculées sur X."""
        return self.rapide.calcule(X, self.colonnes)


def construit_dico(noms, zeros, X, mesures, marche=True):
    """Le dictionnaire d'une grandeur : familles par instrument, angles, et la marche (chaque angle croisé avec chaque
    forme simple). Les instruments de `mesures` reçoivent angles et marche ; les autres, leurs familles seules.
    Rien n'est récolté pour 1/x, 1/x² et ln|x| à moins de 0,1 de l'échelle, et ces formes ne sont pas données aux
    instruments qui traversent zéro (les variations, tenues sur des prévisions)."""
    f = Formes(noms, zeros=zeros, cycles=TOURS, tan=True, troisieme=marche)
    f.masque, f.garde = 0.1, True
    f.regle(X)
    f.cycles_sur = f.troisieme_sur = list(mesures)
    f.decline(X[:8])                                         # fixe la liste des formes
    return Dico(f, X)


def mise_a_l_echelle(D):
    """Centre et réduit chaque forme. Rend (formes à l'échelle, moyennes, écarts-types, formes qui bougent)."""
    ecart = D.std(0)
    vivant = ecart > 1e-9
    ecart = np.where(vivant, ecart, 1.0)
    moyenne = D.mean(0)
    A = (D - moyenne) / ecart
    A[:, ~vivant] = 0.0
    return A, moyenne, ecart, vivant


def vers_les_formes(W, mx, my, moyenne, ecart, vivant, ym):
    """Poids appris sur les formes mises à l'échelle -> (coefficients, ordonnée) sur les formes telles quelles."""
    W = np.nan_to_num(W) * vivant
    return W / ecart, my + ym - ((moyenne / ecart + mx) * W).sum(1)


def pese_reference(D, y, graine=0):
    """L'écriture de référence : une lecture en avançant, 40 paquets mêlés, bruit lu sur la moitié récente et déduit
    de 1/racine(n), borné par sa propre lecture. Rend (coefficients [1, p], ordonnée [1], poids à l'échelle)."""
    A, moyenne, ecart, vivant = mise_a_l_echelle(D)
    ym = float(y.mean())
    ordre = np.random.default_rng(graine).permutation(len(y))
    n, p = A.shape
    T = ToileCumuls(1, p, K=PASSAGES, recent=True)
    T.boost, T.borne = -1, True
    Xt, yt = tenseur(A[ordre][None]), tenseur((y - ym)[ordre][None])
    bords = sorted(set(int(round(n * k / PAQUETS)) for k in range(PAQUETS + 1)))
    for a, b in zip(bords[:-1], bords[1:]):
        T.apprend(Xt[:, a:b], yt[:, a:b], T.prevoit(Xt[:, a:b]))
    W = T.W[:, 0].cpu().numpy()
    coef, ordonnee = vers_les_formes(W, T.mx.cpu().numpy(), T.my.cpu().numpy(), moyenne, ecart, vivant, ym)
    del T, Xt, yt
    libere()
    return coef, ordonnee, np.nan_to_num(W[0]) * vivant


def dico_briques(noms, plages, axes):
    """Le dictionnaire d'une toile du haut (toile seuil, optimiseurs) : ses briques passent par le même dictionnaire
    que les mesures. La souplesse d'abord : familles et angles pour chaque brique. Puis de quoi poser une marche là
    où la souplesse ne suffit pas : chaque angle des axes donnés, croisé avec chaque forme simple de chaque brique.
    Rend (le calcul rapide des formes, leur nombre)."""
    tirage = np.random.default_rng(0)
    grille = np.stack([tirage.uniform(bas, haut, 512) for bas, haut in plages], 1)
    f = Formes(noms, cycles=TOURS, tan=True, troisieme=True)
    f.masque, f.garde, f.cycles_sur, f.troisieme_sur = 0.1, True, list(noms), list(axes)
    f.regle(grille)
    f.decline(grille)
    return Rapide(f, grille[:64]), len(f.genealogie)


def a_plat(A):
    """[pas, expériences, k] -> [expériences x pas, k], rangé expérience par expérience."""
    return A.transpose(1, 0, 2).reshape(-1, A.shape[2])


class JeuOutils:
    """Un jeu d'outils sur un système : ses lectures, et par grandeur un dictionnaire et les formes du réglage."""

    def __init__(self, systeme, options, Xe, Ya):
        self.systeme = systeme
        self.lecteur = Lectures(systeme, **options)
        self.pas, self.n_exp = Xe.shape[0], Xe.shape[1]
        L = a_plat(self.lecteur.tout(Xe))
        self.plage = (L.min(0), L.max(0))
        ne = systeme.n_etats
        mesures = list(systeme.noms)
        self.dicos, self.D = [], []
        lus = [L if j == 0 else np.concatenate([L, Ya[:, :j]], 1) for j in range(ne)]
        for j in range(ne):
            noms = list(self.lecteur.noms) + list(systeme.cibles[:j])
            # angles et marche vont aux instruments mesurés et à la variation de la première grandeur, donnée à la
            # seconde
            dico = construit_dico(noms, systeme.zeros, lus[j], mesures + list(systeme.cibles[:j]))
            self.dicos.append(dico)
            self.D.append(dico.formes(lus[j]))
        # la variation de la première grandeur, donnée en instrument à la seconde, est bornée comme les autres lectures
        self.plage_j = [(np.concatenate([self.plage[0], Ya[:, :j].min(0)]),
                         np.concatenate([self.plage[1], Ya[:, :j].max(0)]))
                        for j in range(ne)]
        self.Ya = Ya


def prevoit_suite(jeu, modeles, X):
    """Prévoir plusieurs pas de suite sur ses seules prévisions. C candidats prévoient m expériences.

    X [pas, m, k] : les mesures ; seuls le premier état et les données connues d'avance (les commandes) en sont lus.
    À chaque pas, chaque lecture est bornée à la plage où elle a été vue au réglage, et l'état prévu aux bornes
    physiques du système. Rend les états prévus [C, pas, m, n_etats] (l'état avant chaque pas)."""
    systeme, lecteur, dicos = jeu.systeme, jeu.lecteur, jeu.dicos
    C = modeles[0][0].shape[0]
    pas, m, _ = X.shape
    ne = systeme.n_etats
    Xr = np.tile(X, (1, C, 1))
    coef = [np.repeat(c, m, axis=0) for c, _ in modeles]
    ordonnee = [np.repeat(o, m, axis=0) for _, o in modeles]
    bas, haut = np.array([b[0] for b in systeme.bornes]), np.array([b[1] for b in systeme.bornes])
    etat = Xr[0, :, :ne].copy()
    E = np.zeros((pas, C * m, ne))
    ligne = lecteur.depart(Xr[0])
    for t in range(pas):
        E[t] = etat
        if t > 0:
            ligne = lecteur.suite(etat, Xr[t])
        variation = np.zeros((C * m, ne))
        for j in range(ne):
            lu = ligne if j == 0 else np.concatenate([ligne, variation[:, :j]], 1)
            lu = np.clip(lu, jeu.plage_j[j][0], jeu.plage_j[j][1])
            variation[:, j] = net((dicos[j].formes(lu) * coef[j]).sum(1) + ordonnee[j])
        etat = np.clip(net(etat + variation), bas, haut)
    return E.reshape(pas, C, m, ne).transpose(1, 0, 2, 3)


def ecarts(E, X, echelle):
    """Écart de chaque point prévu à la mesure, en % de l'écart-type de la grandeur. E [C, pas, m, ne] -> même forme."""
    return 100.0 * np.abs(E - X[None, :, :, :E.shape[3]]) / echelle


def erreur_jointe(E, X, echelle):
    """Erreur de chaque candidat sur les expériences prévues : racine de la moyenne des carrés des écarts, toutes
    grandeurs et tous points réunis, en écarts-types. E [C, pas, m, ne] -> [C]."""
    return np.sqrt(((net(E - X[None, :, :, :E.shape[3]]) / echelle) ** 2).mean((1, 2, 3)))


def statistiques(ec):
    """ec [tirages, pas, expériences] : écarts en % de l'écart-type. Rend le bloc de la sortie unifiée."""
    par_tirage = ec.mean((1, 2))
    # une valeur par expérience neuve, en quadratique
    par_experience = np.sqrt((ec ** 2).mean(1)).reshape(-1)
    return dict(moyenne=float(par_tirage.mean()), pm=float(par_tirage.std()),
                quadratique=float(math.sqrt((ec ** 2).mean())),
                p90=float(np.percentile(par_experience, 90)), p99=float(np.percentile(par_experience, 99)),
                pire=float(par_experience.max()), au_dela=int((par_experience > 200.0).sum()),
                experiences=int(par_experience.size))


def ecrit_bloc(P, nom, grandeur, s, un_pas=None, cout=None):
    """Écrit une ligne de la sortie unifiée."""
    P("      %-34s %-12s | moyenne %7.1f ± %5.1f | quadratique %8.1f | p90 %8.1f | p99 %8.1f | pire %8.1f | "
      "au-delà de 200 %% : %3d / %d%s%s" % (
          nom, grandeur, s["moyenne"], s["pm"], s["quadratique"], s["p90"], s["p99"], s["pire"], s["au_dela"],
          s["experiences"], "" if un_pas is None else " | à un pas %5.1f" % un_pas,
          "" if cout is None else " | formes gardées %s" % cout))


class DicoColonnes:
    """Lecture en logarithme : chaque colonne est donnée telle quelle. Une loi en puissances y est une somme, et rien
    d'autre n'est proposé (ni angle ni marche, qui n'auraient pas de sens hors de la plage)."""

    def __init__(self, k):
        self.proposees = self.p = k

    def formes(self, X):
        """Les colonnes de X, telles quelles."""
        return np.asarray(X, float)


class DicoRecroise:
    """Le recroisement : les preuves les plus pesées, chacune multipliée par chaque forme simple de chaque instrument.
    C'est ce qui écrit un couplage à trois (une force qui dépend d'un sens, d'une intensité et d'une distance)."""

    def __init__(self, dico, simples, tete):
        self.dico, self.simples, self.tete = dico, simples, np.asarray(tete)
        self.proposees = self.p = dico.p + len(self.tete) * simples.p

    def formes(self, X):
        """Les formes du dictionnaire, calculées sur X."""
        G, F = self.dico.formes(X), self.simples.formes(X)
        return np.concatenate([G] + [G[:, [t]] * F for t in self.tete], 1)


def prepare_loi(loi, t):
    """Les données d'un tirage telles que la toile les reçoit. Rend (noms, X, y, X neuves, y neuves, en logarithme ?).

    Les mesures qui contiennent la réponse sont retirées. Le gaz est lu en logarithme, instruments et cible (les
    colonnes qui ne sont pas toujours positives restent telles quelles)."""
    noms = [n for n in loi.noms if n not in loi.directes]
    garde = [i for i, n in enumerate(loi.noms) if n not in loi.directes]
    X, Xn, y, yn = t.X_regler[:, garde], t.X_neuves[:, garde], t.y_regler_bruitee, t.y_neuves
    en_log = loi.lecture == "logarithme"
    if loi.cle.startswith("gaz"):
        positif = (X > 0).all(0) & (Xn > 0).all(0)
        X, Xn = X.copy(), Xn.copy()
        X[:, positif], Xn[:, positif] = np.log(X[:, positif]), np.log(Xn[:, positif])
        y, yn, en_log = np.log(y), np.log(yn), True
    return noms, X, y, Xn, yn, en_log


def dico_loi(loi, noms, X, y, en_log):
    """Le dictionnaire d'une loi lue à un instant. Rend (dictionnaire, marche donnée ?).
    Lue en logarithme (les lois en puissances, le gaz) : chaque colonne telle quelle, ni famille ni angle ni marche."""
    if en_log:
        return DicoColonnes(len(noms)), False
    marche = len(noms) <= INSTRUMENTS_MARCHE
    dico = construit_dico(noms, loi.zeros, X, noms, marche=marche)
    # le recroisement : les preuves les plus pesées, croisées avec les formes simples de chaque instrument
    base = Formes(noms, zeros=loi.zeros)
    base.masque, base.garde = 0.1, True
    base.regle(X)
    base.decline(X[:8])
    operations = [op for op, _ in fp.SIMPLES]
    simples = Dico(base, X, [i for i, g in enumerate(base.genealogie) if g[0] in operations])
    tete = np.argsort(-np.abs(pese_reference(dico.formes(X), y)[2]))[:RECROISE]
    return DicoRecroise(dico, simples, tete), marche

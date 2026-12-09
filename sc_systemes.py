# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Quatre systèmes dynamiques simulés et les lectures dérivées de leurs instruments.

Systèmes (dictionnaire SYSTEMES) :
    cocotte       intérieur d'une cocotte-minute (eau, vapeur, air, soupape à 2 bar), mesures faisables seules ;
    oscillateur   masse-ressort à frottement sec, avec une butée, poussée par une force commandée ;
    pendule       pendule à grande amplitude, sans frottement ;
    populations   proies et prédateurs (Lotka-Volterra).

Chaque système rend des tableaux X [pas, expériences, instruments] et Y [pas, expériences, 2], où Y est la variation
à un pas des deux grandeurs d'état (les deux premières colonnes de X). Les générateurs sont déterministes pour un
générateur aléatoire numpy donné.

La classe Lectures ajoute aux instruments mesurés des lectures qui dépendent du passé (variation précédente, cumul
des commandes, lectures du parcours). Le même code les tient sur des mesures et pendant une prévision de plusieurs pas.

Dépendance : numpy seul.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Optional

import numpy as np

# ----------------------------------------------------------------------------------------------------------------
# La cocotte-minute : thermodynamique d'équilibre de l'intérieur d'une cuve rigide.
#   Pression = air (gaz parfait) + vapeur saturante (loi d'Antoine, NIST Chemistry WebBook, Bridgeman et Aldrich 1964,
#   employée ici de 298 à 400 K, au-delà de la plage donnée par la source). Chaleur latente par Clausius-Clapeyron.
#   Chaleur du liquide par l'équation de Shomate (NIST Chemistry WebBook, Chase 1998).
#   Idéalisations : équilibre à chaque instant, gaz parfaits (c_v de l'air 5/2 R, de la vapeur 3 R), liquide de masse
#   volumique fixe.
# ----------------------------------------------------------------------------------------------------------------
R_GAZ = 8.314462618            # J/mol/K
M_EAU = 18.0153e-3             # kg/mol
V_CUVE = 6.0e-3                # m3
RHO_LIQUIDE = 960.0            # kg/m3
P_SOUPAPE = 2.0e5              # Pa
P_PIECE = 1.01325e5            # Pa
T_PIECE = 293.15               # K
T_DEPART = 303.15              # K
PAS_COCOTTE = 5.0              # secondes entre deux lectures
SOUS_PAS_COCOTTE = 20
ANTOINE_A, ANTOINE_B, ANTOINE_C = 5.08354, 1663.125, -45.622
SHOMATE = (-203.6060, 1523.290, -3196.413, 2474.455, 3.855326)
LN10 = math.log(10.0)


def pression_saturante(T):
    """Pression de vapeur saturante de l'eau (Pa) à la température T (K)."""
    return 1e5 * 10.0 ** (ANTOINE_A - ANTOINE_B / (T + ANTOINE_C))


def _pente_log_saturante(T):
    """Dérivée de ln(pression saturante) par rapport à T."""
    return LN10 * ANTOINE_B / (T + ANTOINE_C) ** 2


def _chaleur_liquide(T):
    """Chaleur massique de l'eau liquide (J/kg/K)."""
    t = T / 1000.0
    return (SHOMATE[0] + SHOMATE[1] * t + SHOMATE[2] * t * t + SHOMATE[3] * t ** 3 + SHOMATE[4] / (t * t)) / M_EAU


def pression_cocotte(T, n_air, m_eau):
    """Pression totale (Pa) : air restant + vapeur saturante."""
    return n_air * R_GAZ * T / (V_CUVE - m_eau / RHO_LIQUIDE) + pression_saturante(T)


def _avance_cocotte(T, n_air, m_eau, Q):
    """Un pas de lecture. Rend T, l'air restant, l'eau restante et la part du pas passée soupape ouverte."""
    dt = PAS_COCOTTE / SOUS_PAS_COCOTTE
    ouverte = np.zeros_like(T)
    for _ in range(SOUS_PAS_COCOTTE):
        Ps = pression_saturante(T)
        dl = _pente_log_saturante(T)
        Vg = V_CUVE - m_eau / RHO_LIQUIDE
        mv = Ps * Vg * M_EAU / (R_GAZ * T)
        ml = m_eau - mv
        L = R_GAZ / M_EAU * T * T * dl
        Ce = (ml * _chaleur_liquide(T) + mv * 3.0 * R_GAZ / M_EAU + n_air * 2.5 * R_GAZ
              + mv * (dl - 1.0 / T) * (L - R_GAZ * T / M_EAU))
        Pt = n_air * R_GAZ * T / Vg + Ps
        so = (Pt >= P_SOUPAPE) & (Q > 0)
        y = np.clip(Ps / Pt, 0.0, 1.0)
        G = (n_air / T + Ps * dl * Vg / (R_GAZ * T)) / np.maximum(1.0 - y, 1e-9)
        dT = np.where(so, Q * dt / (Ce + G * (y * M_EAU * L + (1.0 - y) * R_GAZ * T)), Q * dt / Ce)
        dn = np.where(so, G * dT, 0.0)
        n_air = np.maximum(n_air - (1.0 - y) * dn, 0.0)
        m_eau = m_eau - y * M_EAU * dn
        T = T + dT
        ouverte += so / SOUS_PAS_COCOTTE
    return T, n_air, m_eau, ouverte


def cocottes(n, pas, rng):
    """n cocottes suivies `pas` lectures : départ à 30 degrés, eau liquide, chauffe à puissance fixe puis extinction.

    Instruments : T (degrés), P (bar), chauffe commandée (W), masse d'eau mise au départ (kg), deux mesures sans lien.
    La perte vers la pièce (propre à chaque cocotte) n'est pas lue. Cibles : variations de T et de P au pas suivant.
    Régime vrai : 0 fermée avec son air, 1 soupape ouverte, 2 fermée après avoir perdu de l'air.
    """
    T = np.full(n, T_DEPART)
    m0 = rng.uniform(1.2, 3.0, n)
    m_eau = m0.copy()
    n_air = P_PIECE * (V_CUVE - m_eau / RHO_LIQUIDE) / (R_GAZ * T)
    n_air0 = n_air.copy()
    puissance = rng.uniform(800.0, 2000.0, n)
    perte = rng.uniform(3.0, 8.0, n)
    arret = rng.integers(120, 220, n)
    eteint = np.zeros(n, bool)
    X, Y, R = [], [], []
    for t in range(pas):
        eteint |= t >= arret
        feu = np.where(eteint, 0.0, puissance)
        Q = feu - perte * (T - T_PIECE)
        P0 = pression_cocotte(T, n_air, m_eau)
        T1, n_air1, m_eau1, ouverte = _avance_cocotte(T, n_air, m_eau, Q)
        P1 = pression_cocotte(T1, n_air1, m_eau1)
        X.append(np.stack([T - 273.15, P0 / 1e5, feu, m0, rng.standard_normal(n), rng.standard_normal(n)], 1))
        Y.append(np.stack([T1 - T, (P1 - P0) / 1e5], 1))
        R.append(np.where(ouverte > 0.5, 1, np.where(n_air < 0.9 * n_air0, 2, 0)))
        T, n_air, m_eau = T1, n_air1, m_eau1
    return np.array(X), np.array(Y), np.array(R)


# ----------------------------------------------------------------------------------------------------------------
# L'oscillateur à frottement sec et butée.
# ----------------------------------------------------------------------------------------------------------------
RAIDEUR = 1.0                  # ressort
FROTTEMENT_VISQUEUX = 0.05
FROTTEMENT_SEC = 0.15
RAIDEUR_BUTEE = 8.0
POSITION_BUTEE = 0.6
PAS_OSCILLATEUR = 0.05         # temps entre deux lectures
SOUS_PAS_OSCILLATEUR = 10
VITESSE_NULLE = 1e-6


def oscillateurs(n, pas, rng):
    """n oscillateurs suivis `pas` lectures, poussés par une force commandée (somme de trois sinusoïdes).

    Instruments : x, v, F, deux mesures sans lien. Cibles : variations de x et de v au pas suivant.
    Régime vrai : 2 x (en butée) + (v > 0).
    """
    w = rng.uniform(0.3, 2.5, (3, n))
    a = rng.uniform(0.2, 0.8, (3, n))
    ph = rng.uniform(0, 2 * math.pi, (3, n))
    x = rng.uniform(-0.5, 0.5, n)
    v = rng.uniform(-0.5, 0.5, n)
    dt = PAS_OSCILLATEUR / SOUS_PAS_OSCILLATEUR
    X, Y, R = [], [], []
    for t in range(pas):
        F = (a * np.sin(w * (t * PAS_OSCILLATEUR) + ph)).sum(0)
        x0, v0 = x.copy(), v.copy()
        for _ in range(SOUS_PAS_OSCILLATEUR):
            f = -RAIDEUR * x - FROTTEMENT_VISQUEUX * v - RAIDEUR_BUTEE * np.maximum(0.0, x - POSITION_BUTEE) + F
            arrete = np.abs(v) < VITESSE_NULLE
            colle = arrete & (np.abs(f) <= FROTTEMENT_SEC)
            acc = np.where(colle, 0.0, f - FROTTEMENT_SEC * np.where(arrete, np.sign(f), np.sign(v)))
            vn = v + acc * dt
            vn = np.where((np.sign(vn) != np.sign(v)) & (np.abs(v) >= VITESSE_NULLE) & (np.abs(f) <= FROTTEMENT_SEC),
                          0.0, vn)
            vn = np.where(colle, 0.0, vn)
            x = x + vn * dt
            v = vn
        X.append(np.stack([x0, v0, F, rng.standard_normal(n), rng.standard_normal(n)], 1))
        Y.append(np.stack([x - x0, v - v0], 1))
        R.append((x0 > POSITION_BUTEE).astype(int) * 2 + (v0 > 0).astype(int))
    return np.array(X), np.array(Y), np.array(R)


# ----------------------------------------------------------------------------------------------------------------
# Le pendule et les populations : deux lois sans commande, intégrées par Runge-Kutta d'ordre 4.
# ----------------------------------------------------------------------------------------------------------------
PAS_LOI = 0.1                  # temps entre deux lectures
SOUS_PAS_LOI = 10
MOMENTS = 100                  # un état est pris entre 0 et 99 pas après le départ de son mouvement
N_SANS_LIEN = 3


def loi_pendule(s):
    """Dérivée de l'état (angle, vitesse) d'un pendule sans frottement."""
    return np.stack([s[:, 1], -np.sin(s[:, 0])], 1)


def depart_pendule(n, rng):
    """Angles entre -2 et 2 radians, vitesses entre -0,8 et 0,8."""
    return np.stack([rng.uniform(-2, 2, n), rng.uniform(-0.8, 0.8, n)], 1)


def energie_pendule(s):
    """Quantité conservée par le pendule."""
    return s[:, 1] ** 2 / 2 - np.cos(s[:, 0])


def loi_populations(s):
    """Dérivée de l'état (proies, prédateurs), Lotka-Volterra à coefficients unité."""
    return np.stack([s[:, 0] * (1 - s[:, 1]), s[:, 1] * (s[:, 0] - 1)], 1)


def depart_populations(n, rng):
    """Deux populations entre 0,5 et 2."""
    return rng.uniform(0.5, 2.0, (n, 2))


def invariant_populations(s):
    """Quantité conservée par les deux populations."""
    return s[:, 0] - np.log(np.maximum(s[:, 0], 1e-9)) + s[:, 1] - np.log(np.maximum(s[:, 1], 1e-9))


def runge_kutta(loi, s, dt, sous_pas=SOUS_PAS_LOI):
    """L'état un pas `dt` plus tard, par Runge-Kutta d'ordre 4 en `sous_pas` sous-pas."""
    h = dt / sous_pas
    for _ in range(sous_pas):
        k1 = loi(s)
        k2 = loi(s + h / 2 * k1)
        k3 = loi(s + h / 2 * k2)
        k4 = loi(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def etats_quelconques(loi, depart, n, rng):
    """n états pris à un moment quelconque (0 à 99 pas) de n mouvements différents."""
    s = depart(n, rng)
    k = rng.integers(0, MOMENTS, n)
    o = s.copy()
    for h in range(1, MOMENTS):
        s = runge_kutta(loi, s, PAS_LOI)
        o[k == h] = s[k == h]
    return o


def mesures_sans_lien(n, rng):
    """Trois mesures sans lien avec l'état, retirées à chaque lecture."""
    return rng.normal(0, 1, (n, N_SANS_LIEN))


def mouvements(loi, depart, n, pas, rng):
    """n mouvements suivis `pas` lectures : état, trois mesures sans lien ; cible = état suivant moins état présent."""
    V = [etats_quelconques(loi, depart, n, rng)]
    for _ in range(pas):
        V.append(runge_kutta(loi, V[-1], PAS_LOI))
    V = np.array(V)
    B = mesures_sans_lien(n * pas, rng).reshape(pas, n, N_SANS_LIEN)
    return np.concatenate([V[:-1], B], 2), V[1:] - V[:-1], None


# ----------------------------------------------------------------------------------------------------------------
# Le conteneur commun.
# ----------------------------------------------------------------------------------------------------------------
class Tirage(NamedTuple):
    """Les données d'un tirage."""
    X_regler: np.ndarray           # [pas ou 1, n_regler, k]
    Y_regler: np.ndarray           # cible sans bruit
    Y_regler_bruitee: np.ndarray   # cible avec le bruit posé
    R_regler: Optional[np.ndarray]
    X_neuves: np.ndarray           # [pas, n_neuves, k]
    Y_neuves: np.ndarray
    R_neuves: Optional[np.ndarray]
    ecart_cible: np.ndarray        # écart-type de la cible sans bruit au réglage, par grandeur


@dataclass
class Systeme:
    """Un système simulé : ses instruments, ses tailles, son générateur.

    Les n_etats premières colonnes de X sont les grandeurs d'état ; les autres (`commandes`) sont des commandes ou
    des mesures données, connues d'avance pendant une prévision de plusieurs pas.
    """
    cle: str
    nom: str
    noms: list
    cibles: tuple
    zeros: dict
    bornes: tuple
    pas: int
    n_regler: int
    n_neuves: int
    n_tirages: int
    generateur: Callable = field(repr=False)
    bruit_cible: float = 0.02
    n_etats: int = 2
    graine: int = 900
    horizons: tuple = (50, 150, 300)
    regimes: tuple = ()
    marches: str = ""
    reglage_isole: bool = False        # vrai : réglage sur des états isolés d'un seul pas, pas sur des parcours
    dt: float = 1.0
    loi: Optional[Callable] = field(default=None, repr=False)
    depart: Optional[Callable] = field(default=None, repr=False)
    conservee: Optional[Callable] = field(default=None, repr=False)

    @property
    def commandes(self):
        """Indices des colonnes de X connues d'avance pendant une prévision de plusieurs pas."""
        return list(range(self.n_etats, len(self.noms)))

    def gen(self, n_experiences, rng):
        """n_experiences parcours de `pas` lectures. Rend (X, Y, R) ; R vaut None s'il n'y a pas de régime."""
        return self.generateur(n_experiences, self.pas, rng)

    def graines(self, tirage):
        """(graine du réglage, graine des expériences neuves, graine du bruit posé sur la cible).

        Quand `reglage_isole` est vrai, les trois sont la même : un seul générateur aléatoire sert tout le tirage,
        dans un ordre fixe. Seule la méthode `tirage` le reproduit alors fidèlement.
        """
        g = self.graine + tirage
        return (g, g, g) if self.reglage_isole else (g, g + 1000, g + 2000)

    def bruite(self, Y, rng):
        """Pose le bruit sur la cible Y [pas, n, n_etats]. Rend (cible bruitée, écart-type par grandeur).

        Le bruit est tiré expérience par expérience (tous les pas de la première, puis de la deuxième...).
        """
        pas, n, e = Y.shape
        Yv = Y.transpose(1, 0, 2).reshape(-1, e)
        sd = Yv.std(0)
        Yb = Yv + self.bruit_cible * sd * rng.standard_normal(Yv.shape)
        return Yb.reshape(n, pas, e).transpose(1, 0, 2), sd

    def tirage(self, k):
        """Les données du tirage k (0 à n_tirages - 1) : réglage, cible bruitée, expériences neuves."""
        if self.reglage_isole:
            return self._tirage_isole(k)
        g_regler, g_neuves, g_bruit = self.graines(k)
        Xr, Yr, Rr = self.gen(self.n_regler, np.random.default_rng(g_regler))
        Xn, Yn, Rn = self.gen(self.n_neuves, np.random.default_rng(g_neuves))
        Yb, sd = self.bruite(Yr, np.random.default_rng(g_bruit))
        return Tirage(Xr, Yr, Yb, Rr, Xn, Yn, Rn, sd)

    def _tirage_isole(self, k):
        """Réglage sur n_regler états isolés (un pas chacun), puis n_neuves mouvements ; un seul générateur."""
        rng = np.random.default_rng(self.graine + k)
        etat = etats_quelconques(self.loi, self.depart, self.n_regler, rng)
        Y = runge_kutta(self.loi, etat, self.dt) - etat
        sd = Y.std(0)
        Yb = Y + rng.normal(0, 1, Y.shape) * self.bruit_cible * sd
        X = np.concatenate([etat, mesures_sans_lien(self.n_regler, rng)], 1)
        Xn, Yn, Rn = self.gen(self.n_neuves, rng)
        return Tirage(X[None], Y[None], Yb[None], None, Xn, Yn, Rn, sd)

    def pince(self, etats):
        """Ramène des états prévus [m, n_etats] dans les bornes ; une valeur non finie va à la borne haute."""
        o = np.empty_like(etats, dtype=float)
        for j, (bas, haut) in enumerate(self.bornes):
            o[:, j] = np.clip(np.nan_to_num(etats[:, j], nan=haut, posinf=haut, neginf=bas), bas, haut)
        return o

    def trajectoire(self, X, Y):
        """Les états vrais [pas + 1, n, n_etats] : ceux lus à chaque pas, puis l'état après le dernier pas."""
        e = self.n_etats
        return np.concatenate([X[:, :, :e], (X[-1:, :, :e] + Y[-1:])], 0)

    def exacte_euler(self, X0, pas=None):
        """La loi exacte intégrée par la méthode d'Euler au pas de lecture, depuis X0 [m, >= n_etats].

        Rend les états [pas + 1, m, n_etats], pincés aux bornes à chaque pas. Réservé aux systèmes dont la loi est
        une équation sans commande (pendule, populations).
        """
        if self.loi is None:
            raise ValueError("pas de loi exacte sans commande pour le système « %s »" % self.cle)
        s = np.array(X0[:, :self.n_etats], dtype=float)
        E = [s]
        for _ in range(self.pas if pas is None else pas):
            s = self.pince(s + self.dt * self.loi(s))
            E.append(s)
        return np.array(E)


def _systeme_loi(cle, nom, etat, loi, depart, conservee):
    """Fabrique un système sans commande (pendule, populations)."""
    return Systeme(
        cle=cle, nom=nom, noms=list(etat) + ["mesure sans lien %d" % (i + 1) for i in range(N_SANS_LIEN)],
        cibles=tuple("variation de %s" % n for n in etat), zeros={}, bornes=((-1e3, 1e3), (-1e3, 1e3)),
        # réglage sur 40 mouvements entiers, comme la cocotte et l'oscillateur : le modèle observe un déroulement.
        # (Un réglage sur 600 états isolés d'un seul pas reste disponible : reglage_isole=True, n_regler=600.)
        pas=200, n_regler=40, n_neuves=200, n_tirages=10, horizons=(1, 10, 50, 100, 200), reglage_isole=False,
        dt=PAS_LOI, loi=loi, depart=depart, conservee=conservee,
        generateur=lambda n, pas, rng: mouvements(loi, depart, n, pas, rng))


SYSTEMES = {
    "cocotte": Systeme(
        cle="cocotte", nom="LA COCOTTE",
        noms=["T", "P", "chauffe", "masse d'eau", "mesure sans lien 1", "mesure sans lien 2"],
        cibles=("variation de T", "variation de P"), zeros={"T": 273.15}, bornes=((1.0, 400.0), (0.01, 50.0)),
        pas=300, n_regler=40, n_neuves=40, n_tirages=5, dt=PAS_COCOTTE, generateur=cocottes,
        regimes=("ferme avec son air", "soupape ouverte", "ferme apres perte d'air"),
        marches="la soupape s'ouvre a P = 2 bar si le feu est allume ; "
                "l'air perdu ne se lit sur aucun instrument seul"),
    "oscillateur": Systeme(
        cle="oscillateur", nom="L'OSCILLATEUR A FROTTEMENT SEC ET BUTEE",
        noms=["x", "v", "F", "mesure sans lien 1", "mesure sans lien 2"],
        cibles=("variation de x", "variation de v"), zeros={}, bornes=((-20.0, 20.0), (-20.0, 20.0)),
        pas=300, n_regler=40, n_neuves=40, n_tirages=5, dt=PAS_OSCILLATEUR, generateur=oscillateurs,
        regimes=("hors butee, v < 0", "hors butee, v > 0", "en butee, v < 0", "en butee, v > 0"),
        marches="la butee a x = 0,6 ; le frottement saute a v = 0"),
    "pendule": _systeme_loi(
        "pendule", "pendule a grande amplitude (loi en sinus, absent du jeu de formes)",
        ("angle", "vitesse"), loi_pendule, depart_pendule, energie_pendule),
    "populations": _systeme_loi(
        "populations", "proies et predateurs, Lotka-Volterra (loi en produits)",
        ("proies", "predateurs"), loi_populations, depart_populations, invariant_populations),
}


# ----------------------------------------------------------------------------------------------------------------
# Les lectures dérivées.
# ----------------------------------------------------------------------------------------------------------------
class _Suivi:
    """Tient, expérience par expérience, ce qui dépend du passé. Un appel de `pas` par lecture, dans l'ordre."""

    def __init__(self, lectures):
        self.l = lectures
        self.t = 0

    def pas(self, X):
        """X [m, k] : les instruments de l'instant. Rend la ligne complète [m, k2]."""
        l, e = self.l, self.l.n_etats
        m, k = X.shape
        if self.t == 0:
            self.depart = X[:, :e].copy()
            self.prec = X.copy()
            self.haut = X[:, :e].copy()
            self.cumul = np.zeros((m, k - e))
            self.duree = np.zeros((m, k - e))
            self.repere = np.repeat(X[:, None, :e], k - e, 1)
            self.echelle = np.abs(X[:, e:]).mean(0) + 1e-12
        V = X - self.prec
        self.cumul = self.cumul + X[:, e:]
        self.haut = np.maximum(self.haut, X[:, :e])
        change = np.abs(V[:, e:]) > 1e-9 * self.echelle[None, :] if self.t else np.zeros((m, k - e), bool)
        self.duree = np.where(change, 0.0, self.duree + (1.0 if self.t else 0.0))
        self.repere = np.where(change[:, :, None], X[:, None, :e], self.repere)
        blocs = [X]
        if l.avant:
            blocs.append(V)
        if l.cumul:
            blocs.append(self.cumul)
        if l.parcours:
            h = float(self.t)
            ecart = X[:, :e] - self.depart
            corde = ((X[:, None, :e] - self.repere) / np.maximum(self.duree, 1.0)[:, :, None]).reshape(m, -1)
            if l.parcours != "changement":
                blocs += [np.full((m, 1), h), ecart, ecart / max(h, 1.0), self.haut]
            blocs += [self.duree, corde]
        self.prec = X.copy()
        self.t += 1
        return np.concatenate(blocs, 1)


class Lectures:
    """Ajoute aux instruments mesurés : la lecture d'avant (variation précédente de chaque instrument), le cumul des
    commandes, et les lectures du parcours (temps et pente depuis le dernier changement d'une commande). Chaque
    famille s'allume à part.

    parcours=True donne le jeu complet : horloge, écart au départ, pente depuis le départ et plus haut atteint de
    chaque grandeur d'état, puis temps depuis le dernier changement de chaque commande et corde (pente) de chaque
    grandeur d'état depuis ce changement. parcours="changement" ne garde que ces deux dernières familles.

    Colonnes, dans l'ordre : instruments mesurés, variations précédentes, cumuls, lectures du parcours.
    """

    def __init__(self, systeme, avant=True, cumul=False, parcours=False):
        if parcours not in (False, True, "changement"):
            raise ValueError("parcours vaut False, True ou \"changement\"")
        self.systeme, self.avant, self.cumul, self.parcours = systeme, avant, cumul, parcours
        self.n_etats = systeme.n_etats
        etat, donnes = list(systeme.noms[:self.n_etats]), list(systeme.noms[self.n_etats:])
        self.noms = list(systeme.noms)
        self.traverse_zero = []
        if avant:
            self._ajoute(["variation precedente de %s" % n for n in systeme.noms], signe=True)
        if cumul:
            self._ajoute(["cumul de %s" % n for n in donnes])
        if parcours:
            if parcours != "changement":
                self._ajoute(["horloge"])
                self._ajoute(["ecart au depart de %s" % n for n in etat], signe=True)
                self._ajoute(["pente depuis le depart de %s" % n for n in etat], signe=True)
                self._ajoute(["plus haut atteint de %s" % n for n in etat])
            self._ajoute(["temps depuis le changement de %s" % d for d in donnes])
            self._ajoute(["corde de %s depuis le changement de %s" % (n, d) for d in donnes for n in etat], signe=True)
        self._suivi = None

    def _ajoute(self, noms, signe=False):
        """Range une famille de colonnes ; `signe` : différences, dont la valeur peut changer de signe."""
        self.noms += noms
        if signe:
            self.traverse_zero += noms

    def tout(self, X):
        """Les lectures sur des mesures X [pas, n_experiences, k]. Rend [pas, n_experiences, k2]."""
        suivi = _Suivi(self)
        return np.array([suivi.pas(X[t]) for t in range(X.shape[0])])

    def depart(self, X0):
        """Commence une prévision de plusieurs pas. X0 [m, k] : les instruments lus au premier pas. Rend [m, k2]."""
        self._suivi = _Suivi(self)
        return self._suivi.pas(np.asarray(X0, dtype=float))

    def suite(self, etats_prevus, donnees_t):
        """La ligne d'instruments au pas suivant quand l'état est une prévision.

        etats_prevus [m, n_etats] ; donnees_t [m, k] : la ligne mesurée de ce pas, dont seules les colonnes de
        commandes sont lues. Rend [m, k2].
        """
        if self._suivi is None:
            raise RuntimeError("appeler depart() avant suite()")
        X = np.array(donnees_t, dtype=float)
        X[:, :self.n_etats] = etats_prevus
        return self._suivi.pas(X)

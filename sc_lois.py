# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Des lois physiques sans temps : une grandeur est prévue à partir des autres mesures de la même expérience.

Lois (dictionnaire LOIS) :
    coulomb, dipole, force_dipoles, kepler, stefan, pendule
                    six lois en puissances ; chaque grandeur est lue une fois proprement et trois fois avec du bruit ;
    bille           une bille aimantée : son poids, plus l'attraction d'un aimant en 1/r^4 ;
    aimants         deux aimants qui s'attirent ou se repoussent selon leur orientation ;
    eau             la densité de l'eau autour de 4 degrés, la température lue en kelvins ;
    gaz             un gaz simulé, particules et parois ; la pression est comptée choc par choc ;
    gaz_premiere    le même gaz, avec d'autres graines et d'autres tailles.

Chaque loi rend, par tirage, des expériences de réglage et des expériences neuves. Quand la loi a une plage « hors
réglage », les expériences neuves la contiennent, repérées par un masque. Les générateurs sont déterministes pour un
générateur aléatoire numpy donné.

Deux échelles de lecture, dites par le champ `lecture` :
    "logarithme"    les colonnes et la cible sont déjà en logarithme (les six lois en puissances) ;
    "brute"         les colonnes et la cible sont les mesures telles quelles (tous les autres cas).

Dépendance : numpy seul.
"""
from dataclasses import dataclass, field
from typing import Callable, NamedTuple, Optional

import numpy as np


def _sans_lien(n, rng, combien):
    """`combien` mesures sans lien avec la loi (bruit normal réduit), une colonne chacune."""
    return [rng.normal(0, 1, n) for _ in range(combien)]


def _noms_sans_lien(combien):
    """Les noms de `combien` mesures sans lien."""
    return ["mesure sans lien %d" % (i + 1) for i in range(combien)]


# ----------------------------------------------------------------------------------------------------------------
# Les six lois en puissances : cible = produit des grandeurs, chacune à son exposant.
#   Chaque grandeur donne quatre colonnes : une lecture propre, puis trois lectures à 5 % de bruit. Quatre mesures
#   sans lien ferment le lot. La cible est lue à 1 % près. Tout est rendu en logarithme : la loi y est une somme.
# ----------------------------------------------------------------------------------------------------------------
N_DOUBLONS = 3                 # lectures bruitées de chaque grandeur, après sa lecture propre
BRUIT_DOUBLON = 0.05           # bruit relatif d'une lecture bruitée
BRUIT_CIBLE_PUISSANCES = 0.01  # bruit relatif de la lecture de la cible
N_SANS_LIEN_PUISSANCES = 4
PLAGE_SANS_LIEN = (0.5, 2)     # les mesures sans lien gardent cette plage, même hors de la plage de réglage
PLAGE_PUISSANCES = (0.5, 2.0)
PLAGE_PUISSANCES_HORS = (2.0, 4.0)


def puissances(exposants, n, rng, plages):
    """n expériences d'une loi en puissances. Rend (X, cible sans bruit, cible lue), le tout en logarithme.

    exposants : {grandeur: exposant}, dans l'ordre des colonnes ; plages : {grandeur: (bas, haut)}.
    """
    bas = np.array([plages[g][0] for g in exposants])
    haut = np.array([plages[g][1] for g in exposants])
    V = rng.uniform(bas, haut, (n, len(exposants)))
    produit = np.prod(V ** np.array(list(exposants.values())), 1)
    lecture = np.exp(rng.normal(0, BRUIT_CIBLE_PUISSANCES, n))
    colonnes = []
    for j in range(len(exposants)):
        colonnes += [V[:, j]] + [V[:, j] * np.exp(rng.normal(0, BRUIT_DOUBLON, n)) for _ in range(N_DOUBLONS)]
    colonnes += [rng.uniform(*PLAGE_SANS_LIEN, n) for _ in range(N_SANS_LIEN_PUISSANCES)]
    return np.log(np.array(colonnes).T), np.log(produit), np.log(produit * lecture)


def _noms_puissances(exposants):
    """Les colonnes d'une loi en puissances, et leur regroupement par grandeur lue."""
    familles = {g: [g] + ["%s (lecture bruitee %d)" % (g, i + 1) for i in range(N_DOUBLONS)] for g in exposants}
    familles["sans lien"] = _noms_sans_lien(N_SANS_LIEN_PUISSANCES)
    return [nom for groupe in familles.values() for nom in groupe], familles


# ----------------------------------------------------------------------------------------------------------------
# Trois lois lues sur leurs mesures brutes. La cible reçoit un bruit de 2 % de son écart-type.
# ----------------------------------------------------------------------------------------------------------------
BRUIT_CIBLE_BRUTES = 0.02      # en part de l'écart-type de la cible sans bruit
N_SANS_LIEN_BRUTES = 3
PESANTEUR = 9.8
ZERO_KELVIN = 273.15           # ce qu'on ajoute à des degrés Celsius pour lire en kelvins
T_DENSITE_MAXIMALE = 277.15    # 4 degrés, en kelvins
COURBURE_EAU = 0.008
EFFET_PRESSION_EAU = 0.02
PART_MASSE_AIMANTS = 0.5


def _lit_cible(y, rng):
    """La cible lue : la cible plus un bruit normal de 2 % de son écart-type."""
    return y + rng.normal(0, BRUIT_CIBLE_BRUTES * y.std(), len(y))


def bille(n, rng, plages):
    """Une bille aimantée : force = poids + attraction d'un aimant en 1/r^4. L'aimant ne compte que de près.

    Colonnes : masse de la bille, force de l'aimant M, distance r, trois mesures sans lien.
    """
    m = rng.uniform(*plages["masse"], n)
    M = rng.uniform(*plages["aimant M"], n)
    r = rng.uniform(*plages["distance r"], n)
    y = PESANTEUR * m + M / r ** 4
    lue = _lit_cible(y, rng)
    return np.array([m, M, r] + _sans_lien(n, rng, N_SANS_LIEN_BRUTES)).T, y, lue


def aimants(n, rng, plages):
    """Deux aimants : force = s M / r^4 + un terme toujours présent ; s = +1 ou -1 selon l'orientation.

    Colonnes : force de l'aimant M, distance r, orientation s, masse m, trois mesures sans lien.
    """
    M = rng.uniform(*plages["aimant M"], n)
    r = rng.uniform(*plages["distance r"], n)
    s = rng.choice([-1.0, 1.0], n)
    m = rng.uniform(*plages["masse"], n)
    y = s * M / r ** 4 + PART_MASSE_AIMANTS * m
    lue = _lit_cible(y, rng)
    return np.array([M, r, s, m] + _sans_lien(n, rng, N_SANS_LIEN_BRUTES)).T, y, lue


def eau(n, rng, plages):
    """L'eau autour de 4 degrés : la densité monte puis descend, avec un petit effet de pression.

    Colonnes : température en kelvins, pression, trois mesures sans lien. La plage de température est donnée en
    degrés Celsius ; le décalage vers les kelvins est ajouté après le tirage.
    """
    T = rng.uniform(*plages["T (degres Celsius)"], n) + ZERO_KELVIN
    pression = rng.uniform(*plages["pression"], n)
    y = 1.0 - COURBURE_EAU * (T - T_DENSITE_MAXIMALE) ** 2 + EFFET_PRESSION_EAU * pression
    lue = _lit_cible(y, rng)
    return np.array([T, pression] + _sans_lien(n, rng, N_SANS_LIEN_BRUTES)).T, y, lue


# ----------------------------------------------------------------------------------------------------------------
# Le gaz : des particules de deux masses dans une boîte cubique, vol libre, rebonds élastiques sur les parois.
#   La pression n'est donnée par aucune formule : c'est l'impulsion cédée aux parois, comptée choc par choc, divisée
#   par la surface et la durée. Chaque expérience tire au hasard le nombre de particules, le côté de la boîte, la
#   température et la part de l'espèce lourde. Unités de la simulation (constante de Boltzmann égale à un).
# ----------------------------------------------------------------------------------------------------------------
DUREE_GAZ = 20.0               # durée d'observation d'une expérience
MASSE_LEGERE, MASSE_LOURDE = 1.0, 4.0
FAMILLES_GAZ = {
    "globale": ["volume", "nombre de particules", "thermometre", "energie totale", "densite", "masse totale"],
    "fine": ["energie par particule", "energie par particule (echantillon de 10 %)", "vitesse quadratique",
             "vitesse maximale", "cadence des chocs", "impulsion par choc", "pression sur une seule paroi",
             "temps de traversee", "chocs par particule"],
    "partielle": ["vieille jauge", "microphone", "vitesse moyenne", "part de l'espece lourde"],
    "sans lien": ["couleur de la boite", "heure de l'experience", "moyenne des etiquettes", "numero de serie",
                  "bruit du laboratoire"],
}
NOMS_GAZ = [nom for famille in FAMILLES_GAZ.values() for nom in famille]
# deux mesures qui lisent presque la pression elle-même : elles sont retirées du lot avant la lecture
DIRECTES_GAZ = ("pression sur une seule paroi", "vieille jauge")
PLAGES_GAZ = {"nombre de particules": (200, 2000), "cote de la boite": (1.0, 3.0), "temperature": (0.5, 4.0)}
PLAGES_GAZ_HORS = {"nombre de particules": (2000, 4000), "cote de la boite": (3.0, 4.5), "temperature": (4.0, 8.0)}


def _chocs_par_axe(v, x, L):
    """Nombre de rebonds de chaque particule sur chaque axe pendant la durée d'observation."""
    parcours = np.abs(v) * DUREE_GAZ
    avant_paroi = np.where(v > 0, L - x, x)              # distance jusqu'à la première paroi rencontrée
    chocs = np.floor((parcours - avant_paroi) / L).astype(int) + 1
    return np.where(parcours < avant_paroi, 0, chocs)


def experience_gaz(N, L, T, part_lourde, rng):
    """Une expérience : N particules, boîte de côté L, température T. Rend (pression comptée, mesures).

    Les mesures suivent l'ordre de NOMS_GAZ : six globales, neuf fines, quatre partielles, cinq sans lien.
    """
    m = np.where(rng.random(N) < part_lourde, MASSE_LOURDE, MASSE_LEGERE)
    v = rng.normal(0, 1, (N, 3)) * np.sqrt(T / m)[:, None]
    x = rng.random((N, 3)) * L
    av = np.abs(v)
    chocs = _chocs_par_axe(v, x, L)
    impulsion = 2 * m[:, None] * av * chocs              # cédée aux parois, par particule et par axe
    # rebonds sur une seule des six parois : un sur deux, selon le sens du départ
    chocs_paroi = np.where(v[:, 0] > 0, (chocs[:, 0] + 1) // 2, chocs[:, 0] // 2)
    pression = impulsion.sum() / (6 * L * L * DUREE_GAZ)
    pression_paroi = (2 * m * av[:, 0] * chocs_paroi).sum() / (L * L * DUREE_GAZ)
    energie = 0.5 * m * (v * v).sum(1)
    vitesse = np.sqrt((v * v).sum(1))
    n_chocs = chocs.sum()
    echantillon = max(N // 10, 5)
    etiquettes = rng.random(N)
    cadence = n_chocs / DUREE_GAZ
    mesures = [
        # globales
        L ** 3, float(N), T * (1 + 0.03 * rng.normal()), energie.sum(), N / L ** 3, m.sum(),
        # fines
        energie.mean(), energie[:echantillon].mean(), (vitesse ** 2).mean(), vitesse.max(), cadence,
        impulsion.sum() / max(n_chocs, 1), pression_paroi, L / vitesse.mean(), n_chocs / N,
        # partielles
        pression * (1 + 0.4 * rng.normal()), cadence * np.exp(0.5 * rng.normal()), vitesse.mean(), m.mean(),
        # sans lien
        rng.random(), rng.random() * 24, etiquettes.mean(), rng.random(), rng.normal(),
    ]
    return pression, mesures


def gaz(n, rng, plages):
    """n expériences de gaz. Rend (X, pression comptée, la même) : aucun bruit n'est posé sur la cible."""
    X, y = [], []
    for _ in range(n):
        N = int(rng.integers(*plages["nombre de particules"]))
        L = rng.uniform(*plages["cote de la boite"])
        T = rng.uniform(*plages["temperature"])
        pression, mesures = experience_gaz(N, L, T, rng.random(), rng)
        X.append(mesures)
        y.append(pression)
    y = np.array(y)
    return np.array(X), y, y.copy()


# ----------------------------------------------------------------------------------------------------------------
# Le conteneur commun.
# ----------------------------------------------------------------------------------------------------------------
class Tirage(NamedTuple):
    """Les données d'un tirage."""
    X_regler: np.ndarray             # [n_regler, k]
    y_regler: np.ndarray             # cible sans bruit
    y_regler_bruitee: np.ndarray     # cible avec le bruit posé (celle que la toile reçoit)
    X_neuves: np.ndarray             # [n_neuves + n_hors, k] : dans la plage d'abord, hors plage ensuite
    y_neuves: np.ndarray             # cible lue, avec le bruit posé
    hors_plage: np.ndarray           # masque : vrai pour une expérience neuve tirée hors de la plage de réglage
    ecart_cible: float               # écart-type de la cible sans bruit au réglage
    y_neuves_sans_bruit: np.ndarray  # la même cible neuve, avant le bruit


@dataclass
class Loi:
    """Une loi sans temps : ses instruments, sa cible, ses plages, ses tailles, son générateur.

    plages        plage de réglage de chaque grandeur tirée (ce ne sont pas toujours des colonnes de X) ;
    plages_hors   plage des expériences neuves « hors réglage », ou None quand la loi n'en a pas ;
    graine        (réglage, neuves, hors plage) : deux graines égales partagent un seul générateur aléatoire,
                  employé dans cet ordre ; le tirage k ajoute k à chacune ;
    bruit_cible   0,01 en logarithme pour les lois en puissances, 0,02 fois l'écart-type de la cible pour les lois
                  en mesures brutes, zéro pour le gaz ;
    familles      regroupement des colonnes (lectures d'une même grandeur, niveaux de mesure, mesures sans lien) ;
    exposants     la loi vraie quand elle est en puissances : {grandeur: exposant} ;
    zeros         ce qu'il faut ajouter à une colonne pour la lire depuis son zéro physique.
    """
    cle: str
    nom: str
    noms: list
    cible: str
    plages: dict
    n_regler: int
    n_neuves: int
    n_tirages: int
    bruit_cible: float
    graine: tuple
    generateur: Callable = field(repr=False)
    plages_hors: Optional[dict] = None
    n_hors: int = 0
    lecture: str = "brute"
    zeros: dict = field(default_factory=dict)
    familles: dict = field(default_factory=dict)
    exposants: dict = field(default_factory=dict)
    directes: tuple = ()

    @property
    def sans_lien(self):
        """Indices des colonnes sans lien avec la cible."""
        return [self.noms.index(nom) for nom in self.familles.get("sans lien", [])]

    def colonnes(self, noms):
        """Indices des colonnes nommées."""
        return [self.noms.index(nom) for nom in noms]

    def gen(self, n, rng, plages=None):
        """n expériences dans `plages` (par défaut la plage de réglage). Rend (X, cible sans bruit, cible lue)."""
        return self.generateur(n, rng, self.plages if plages is None else plages)

    def graines(self, k):
        """(graine du réglage, des expériences neuves, des expériences hors plage) du tirage k."""
        return tuple(g + k for g in self.graine)

    def tirage(self, k=0):
        """Les données du tirage k (0 à n_tirages - 1) : réglage, puis expériences neuves, puis hors plage."""
        if not 0 <= k < self.n_tirages:
            raise ValueError("la loi « %s » a %d tirage(s)" % (self.cle, self.n_tirages))
        hasards = {}
        for g in self.graines(k):
            if g not in hasards:
                hasards[g] = np.random.default_rng(g)
        g_regler, g_neuves, g_hors = self.graines(k)
        Xr, yr, yr_lue = self.gen(self.n_regler, hasards[g_regler])
        Xn, yn, yn_lue = self.gen(self.n_neuves, hasards[g_neuves])
        hors = np.zeros(self.n_neuves, bool)
        if self.plages_hors is not None:
            Xh, yh, yh_lue = self.gen(self.n_hors, hasards[g_hors], self.plages_hors)
            Xn, yn, yn_lue = np.concatenate([Xn, Xh]), np.concatenate([yn, yh]), np.concatenate([yn_lue, yh_lue])
            hors = np.concatenate([hors, np.ones(self.n_hors, bool)])
        return Tirage(Xr, yr, yr_lue, Xn, yn_lue, hors, float(yr.std()), yn)


def _loi_en_puissances(cle, nom, cible, exposants):
    """Fabrique une loi en puissances : 400 expériences de réglage, 2 000 neuves, 2 000 hors plage, 10 tirages."""
    noms, familles = _noms_puissances(exposants)
    return Loi(
        cle=cle, nom=nom, noms=noms, cible=cible, lecture="logarithme", familles=familles, exposants=exposants,
        plages={g: PLAGE_PUISSANCES for g in exposants}, plages_hors={g: PLAGE_PUISSANCES_HORS for g in exposants},
        n_regler=400, n_neuves=2000, n_hors=2000, n_tirages=10, bruit_cible=BRUIT_CIBLE_PUISSANCES,
        graine=(100, 100, 100),
        generateur=lambda n, rng, plages: puissances(exposants, n, rng, plages))


def _loi_brute(cle, nom, colonnes, cible, plages, generateur, zeros=None):
    """Fabrique une loi lue sur ses mesures brutes : 600 expériences de réglage, 3 000 neuves, 10 tirages.

    Aucune expérience n'est tirée hors de la plage de réglage pour ces lois : le masque rendu est faux partout.
    `gen` accepte d'autres plages pour qui veut en tirer.
    """
    sans_lien = _noms_sans_lien(N_SANS_LIEN_BRUTES)
    return Loi(
        cle=cle, nom=nom, noms=list(colonnes) + sans_lien, cible=cible, familles={"sans lien": sans_lien},
        plages=plages, zeros=zeros or {}, n_regler=600, n_neuves=3000, n_tirages=10,
        bruit_cible=BRUIT_CIBLE_BRUTES, graine=(400, 400, 400), generateur=generateur)


def _loi_gaz(cle, nom, n_regler, n_neuves, n_hors, graine):
    """Fabrique le gaz : un seul tirage, des graines fixes."""
    return Loi(
        cle=cle, nom=nom, noms=list(NOMS_GAZ), cible="pression", familles=FAMILLES_GAZ, directes=DIRECTES_GAZ,
        plages=PLAGES_GAZ, plages_hors=PLAGES_GAZ_HORS, n_regler=n_regler, n_neuves=n_neuves, n_hors=n_hors,
        n_tirages=1, bruit_cible=0.0, graine=graine, generateur=gaz)


LOIS = {
    "coulomb": _loi_en_puissances(
        "coulomb", "Coulomb  F = q1 q2 / r^2", "force F", {"q1": 1, "q2": 1, "r": -2}),
    "dipole": _loi_en_puissances(
        "dipole", "champ d'un dipole magnetique  B = m / r^3", "champ B", {"m": 1, "r": -3}),
    "force_dipoles": _loi_en_puissances(
        "force_dipoles", "force entre deux dipoles  F = m1 m2 / r^4", "force F", {"m1": 1, "m2": 1, "r": -4}),
    "kepler": _loi_en_puissances(
        "kepler", "Kepler  T = a^1,5 / M^0,5", "periode T", {"a": 1.5, "M": -0.5}),
    "stefan": _loi_en_puissances(
        "stefan", "Stefan  P = A T^4", "puissance P", {"A": 1, "T": 4}),
    "pendule": _loi_en_puissances(
        "pendule", "pendule  T = (L / g)^0,5", "periode T", {"L": 0.5, "g": -0.5}),
    "bille": _loi_brute(
        "bille", "bille aimantee : poids + aimant en 1/r^4", ("masse", "aimant M", "distance r"), "force",
        {"masse": (0.5, 2), "aimant M": (0.5, 2), "distance r": (0.5, 3)}, bille),
    "aimants": _loi_brute(
        "aimants", "deux aimants, attraction ou repulsion", ("aimant M", "distance r", "orientation s", "masse"),
        "force", {"aimant M": (0.5, 2), "distance r": (0.6, 2), "masse": (0.5, 2)}, aimants),
    # la température est déjà lue depuis son zéro physique (kelvins) : rien à lui ajouter
    "eau": _loi_brute(
        "eau", "l'eau autour de 4 degres, temperature en kelvins", ("T", "pression"), "densite",
        {"T (degres Celsius)": (0, 10), "pression": (0.5, 1.5)}, eau, zeros={"T": 0.0}),
    # trois générateurs aléatoires distincts : réglage, expériences neuves, expériences hors plage
    "gaz": _loi_gaz("gaz", "gaz simule, pression comptee choc par choc", 400, 600, 600, (11, 10, 12)),
    # réglage et expériences neuves tirés à la suite du même générateur aléatoire
    "gaz_premiere": _loi_gaz("gaz_premiere", "gaz simule, premiere execution", 400, 400, 300, (0, 0, 2)),
}

# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Le dictionnaire automatique : chaque instrument est décliné seul en une liste de formes.

Formes simples de chaque instrument x (table SIMPLES) :
    x                      lois proportionnelles
    signe(x), |x|          le sens seul ; l'amplitude sans le sens
    ln|x|                  produits et puissances
    1/x, 1/x^2             raison inverse
    x^2, racine|x|         énergies, diffusion
Puis, selon les options :
    sinus, cosinus, tangente   à des fréquences données en tours sur la plage de l'instrument lue au réglage
    produits deux à deux       entre les écritures x, 1/x et ln|x| de deux instruments différents
    troisième étage            chaque sinus ou cosinus multiplié par chaque forme simple de chaque instrument

Avant d'être décliné, chaque instrument est ramené à son zéro naturel s'il est donné (273,15 pour des degrés
Celsius) et à son échelle (médiane de |x| au réglage), gardés pour relire d'autres expériences de la même façon.

Deux formes tirées du même instrument sont la même preuve sous deux écritures, même quand leur recoupe mesurée est
nulle (x et x^2 pour un x symétrique ; sinus et cosinus). Le dictionnaire le sait par construction et le rend :
    genealogie[k]   = (opération, instruments parents, ...) de la forme k
    familles[i]     = les formes qui descendent de l'instrument i (un produit appartient aux familles de ses deux
                      facteurs)
    liees[k, l]     = vrai si les formes k et l ont un parent commun
"""
import math

import numpy as np


def _inv(x, e):
    """1/x, tenu fini près de zéro."""
    return x / (x * x + e * e)


def _ln(x, e):
    """ln|x|, tenu fini près de zéro."""
    return np.log(np.maximum(np.abs(x), e))


# (nom de l'opération, fonction de x et de la garde e près de zéro), dans l'ordre des colonnes
SIMPLES = (
    ("x", lambda x, e: x),
    ("signe", lambda x, e: np.sign(x)),
    ("abs", lambda x, e: np.abs(x)),
    ("ln", _ln),
    ("inv", _inv),
    ("inv2", lambda x, e: _inv(x, e) ** 2),
    ("carre", lambda x, e: x * x),
    ("racine", lambda x, e: np.sqrt(np.abs(x))),
)
ECRIT = {
    "x": "%s",
    "signe": "signe(%s)",
    "abs": "|%s|",
    "ln": "ln|%s|",
    "inv": "1/%s",
    "inv2": "1/%s^2",
    "carre": "%s^2",
    "racine": "racine|%s|",
}


class Formes:
    """Décline des instruments en formes. Appeler regle(X) une fois, puis decline(X) autant de fois qu'il faut."""

    def __init__(self, noms, zeros=None, produits=True, cycles=(), tan=False, troisieme=False):
        """noms : les instruments ; zeros : {nom: décalage à ajouter pour partir du zéro naturel}.

        produits   : produits deux à deux entre les écritures x, 1/x et ln|x| d'instruments différents.
        cycles     : fréquences, en tours sur la plage de l'instrument lue au réglage (par exemple
                     (0.25, 0.5, 1, 2, 4)). Chaque instrument reçoit son sinus et son cosinus à chacune.
        tan        : la tangente (tenue finie) aux mêmes fréquences.
        troisieme  : troisième étage. Chaque sinus ou cosinus de chaque instrument est multiplié par chaque forme
                     simple de chaque instrument (le signe compris). Le poids d'une forme peut ainsi changer le long
                     d'un instrument : une marche devient une somme de formes.

        Réglages posés après la construction, éteints par défaut :
        garde          vrai : 1/x, 1/x^2 et ln|x| ne sont donnés qu'aux instruments qui ne passent pas par zéro sur
                       la plage du réglage (l'inverse d'une grandeur qui traverse zéro explose près de zéro).
        masque         un nombre : 1/x, 1/x^2 et ln|x| valent zéro pour les expériences où l'instrument est plus
                       près de zéro que `masque` fois son échelle. Loin de zéro la forme est entière.
        cycles_sur     None : sinus, cosinus et tangente pour tous les instruments ; sinon la liste des noms qui en
                       reçoivent.
        troisieme_sur  None : le troisième étage croise les formes simples de tous les instruments ; sinon de ceux
                       de la liste seuls.
        """
        self.noms = list(noms)
        self.zeros = dict(zeros or {})
        self.produits = produits
        self.ech = None
        self.cycles = tuple(cycles)
        self.tan = tan
        self.troisieme = troisieme
        self.garde = False
        self.sur = None
        self.masque = None
        self.cycles_sur = None
        self.troisieme_sur = None

    def regle(self, X):
        """Lit l'échelle de chaque instrument et sa plage. Rend self.

        L'échelle est la médiane de |x| après retour au zéro naturel ; si elle est nulle, la moyenne de |x|."""
        Z = self._zero(np.asarray(X, float))
        A = np.abs(Z)
        med = np.median(A, 0)
        moy = A.mean(0)
        self.ech = np.array([float(med[i] if med[i] > 0 else (moy[i] if moy[i] > 0 else 1.0))
                             for i, n in enumerate(self.noms)])
        Zs = Z / self.ech[None, :]
        self.lo = Zs.min(0)
        self.la = np.maximum(Zs.max(0) - self.lo, 1e-300)
        self.sur = ((Zs.min(0) > 0) | (Zs.max(0) < 0)) & (np.abs(Zs).min(0) > 1e-3)
        return self

    def _zero(self, X):
        """Ramène chaque instrument à son zéro naturel."""
        return X + np.array([self.zeros.get(n, 0.0) for n in self.noms])[None, :]

    def decline(self, X):
        """X [n, k] : les instruments. Rend D [n, p], les formes.

        Écrit self.noms_formes, self.genealogie, self.familles, self.liees."""
        assert self.ech is not None, "appeler regle() d'abord"
        Z = self._zero(np.asarray(X, float)) / self.ech[None, :]
        n, k = Z.shape
        e = 1e-6
        C, G = [], []
        prod = {}
        simp = {}
        cyc = []
        for i, nm in enumerate(self.noms):
            x = Z[:, i]
            for op, f in SIMPLES:
                if self.garde and self.sur is not None and not self.sur[i] and op in ("inv", "inv2", "ln"):
                    continue
                v = f(x, e)
                if self.masque is not None and op in ("inv", "inv2", "ln"):
                    v = np.where(np.abs(x) < self.masque, 0.0, v)
                C.append(v)
                G.append((op, (i,)))
                simp[(i, op)] = v
                if op in ("x", "inv", "ln"):
                    prod[(i, op)] = v
            if self.cycles and (self.cycles_sur is None or nm in self.cycles_sur):
                u = (x - self.lo[i]) / self.la[i]
                for q in self.cycles:
                    a = 2.0 * math.pi * q * u
                    for nf, f in (("sin", np.sin), ("cos", np.cos)):
                        v = f(a)
                        C.append(v)
                        G.append(("cycle", (i,), (nf, q)))
                        cyc.append((i, nf, q, v))
                    if self.tan:
                        c_ = np.cos(a)
                        C.append(np.sin(a) * c_ / (c_ * c_ + 1e-2))
                        G.append(("tangente", (i,), q))
        if self.produits:
            cles = sorted(prod)
            for a in range(len(cles)):
                for b in range(a + 1, len(cles)):
                    (i, oa), (j, ob) = cles[a], cles[b]
                    if i == j:
                        # x . 1/x, x . ln x : mêmes preuves que la famille de l'instrument
                        continue
                    C.append(prod[cles[a]] * prod[cles[b]])
                    G.append(("produit", (i, j), (oa, ob)))
        if self.troisieme:
            for i, nf, q, v in cyc:
                for (j, op), w in simp.items():
                    if self.troisieme_sur is not None and self.noms[j] not in self.troisieme_sur:
                        continue
                    C.append(v * w)
                    G.append(("troisieme", (i, j) if i != j else (i,), (nf, q, op, i, j)))
        D = np.stack(C, 1)
        self.genealogie = G
        p = D.shape[1]
        self.noms_formes = [self._nom(g) for g in G]
        self.familles = {i: [q for q, g in enumerate(G) if i in g[1]] for i in range(k)}
        A = np.zeros((p, k), bool)
        for q, g in enumerate(G):
            A[q, list(g[1])] = True
        self.liees = (A.astype(int) @ A.T.astype(int)) > 0
        return D

    def _nom(self, g):
        """Le nom lisible d'une forme, d'après sa généalogie."""
        if g[0] == "produit":
            return "%s x %s" % (ECRIT[g[2][0]] % self.noms[g[1][0]], ECRIT[g[2][1]] % self.noms[g[1][1]])
        if g[0] == "cycle":
            return "%s(%g tour de %s)" % (g[2][0], g[2][1], self.noms[g[1][0]])
        if g[0] == "tangente":
            return "tan(%g tour de %s)" % (g[2], self.noms[g[1][0]])
        if g[0] == "troisieme":
            return "%s(%g tour de %s) x %s" % (g[2][0], g[2][1], self.noms[g[2][3]],
                                               ECRIT[g[2][2]] % self.noms[g[2][4]])
        return ECRIT[g[0]] % self.noms[g[1][0]]

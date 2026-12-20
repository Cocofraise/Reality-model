# Système complet, protocole unifié

*English version below.*

Ce dépôt contient le script qui rejoue, avec un seul montage et une seule sortie, les expériences du papier
« Un modèle statistique de la réalité pour l'apprentissage automatique : modélisation du monde en marche avant, régression et prédiction » (Vincent Mathieu Malet), annexe C,
DOI [10.5281/zenodo.24988366](https://doi.org/10.5281/zenodo.24988366).

## Ce que fait le script

`systeme_final.py` simule un système physique, règle un modèle sur les seules mesures de quelques expériences, puis
prévoit des expériences neuves et écrit l'écart entre la prévision et la mesure.

- Pour un **système dynamique**, le modèle prévoit la variation de chaque grandeur d'état ; une expérience neuve est
  ensuite prévue plusieurs centaines de pas de suite, sur les seules prévisions du modèle.
- Pour une **loi lue à un instant**, une grandeur est prévue à partir des autres mesures de la même expérience.

Aucune loi n'est donnée au modèle. Il reçoit des mesures et un dictionnaire de formes de ces mesures (familles,
angles, et la marche : chaque angle croisé avec chaque forme simple), et il pèse lesquelles portent de la preuve.

## Le montage

![Schéma : ce que le modèle reçoit, sa table de corrélations, le poids de chaque preuve](figures/schema_fr.png)

**L'opérateur.** Poids d'une forme = son lien à la cible, divisé par un plus ses recoupes avec les autres formes ;
tout est pesé en corrélations. Le *seuil d'écoute* agit sur le lien à la cible et sur les recoupes : sous le seuil,
une corrélation compte pour zéro ; au-dessus, elle est ramenée entre zéro et un. Une forme sous le seuil n'est pas
écartée : elle est relue à chaque paquet d'expériences.

**Les toiles.**

| Toile | Rôle |
|---|---|
| toile de l'expérience | une par grandeur ; construit la règle sur toutes les expériences du réglage ; oubli adaptatif |
| toile du seuil | écrit le seuil d'écoute comme une formule de ce que la toile de l'expérience lit sur elle-même |
| optimiseur du seuil | un par passe, partagé par tous les cas ; pèse quatre formats d'évaluation et écrit le seuil employé |

**Deux actions séparées.** D'abord la marche avant, cas par cas : chaque expérience est prévue, puis apprise, et l'on
relève l'erreur de huit seuils. Ensuite, sur les relevés de tous les cas, l'optimiseur du seuil se calibre.

**Les passes sur le reste.** Une fois la règle écrite, la même mécanique entière est rejouée sur le reste (la cible
moins ce que la règle explique), avec ses propres toiles. On s'arrête quand une passe ne pèse plus rien, ou ne fait
pas mieux que les passes d'avant sur les expériences du réglage prévues avant d'être apprises. La règle livrée est
la somme des passes ; elle s'emploie seule, sans toile.

Ce script joue la ligne « naïve » (tout le dictionnaire) avec la marche dans les formes.

## Ce qu'il lui faut

- Python 3 (essayé avec Python 3.13)
- numpy et torch : `pip install -r requirements.txt` (essayé avec numpy 2.3 et torch 2.11)
- Une carte graphique est facultative : le calcul se fait sur la carte si torch la voit, sinon sur le processeur.
  Sans carte, les systèmes dynamiques sont longs.

## Comment le lancer

Une loi, un tirage (deux à trois minutes sur processeur) :

```
python systeme_final.py --systemes loi:coulomb --tirages 1
```

Tout ce que le papier rapporte :

```
python systeme_final.py --systemes oscillateur,cocotte,loi:coulomb,loi:dipole,loi:force_dipoles,loi:kepler,loi:stefan,loi:pendule,loi:eau,loi:bille,loi:aimants,loi:gaz,pendule,populations --tirages 5
```

| Option | Rôle | Défaut |
|---|---|---|
| `--systemes` | clés séparées par des virgules ; `loi:<clé>` pour une loi | les quatre systèmes dynamiques |
| `--tirages` | nombre de tirages (graines différentes) par système | `5` |
| `--dossier` | dossier où écrire les sorties | `systeme_final_resultats`, à côté du script |
| `--profondeur` | nombre maximum de passes d'un cas, la première comprise | `12` |
| `--forme` | pesée de la toile de l'expérience : `canon` (la forme de départ avec son seuil, celle des tableaux du papier) ou `cramer` (la solution exacte du lot entier, le seuil en garde sur le terme propre) | `canon` |

Les deux pesées montrent deux usages possibles du modèle. Le canon pèse chaque forme à part, sans laisser les formes se
compenser, et le seuil appris est déduit des liens : il décide lesquelles parlent. Cramer résout le système entier, et
les formes se compensent ; le seuil appris y est ajouté au terme propre de chaque forme, (R + seuil · I)⁻¹ q, comme garde
vers zéro, car le déduire des liens casse l'inverse. Ce sont deux opérations de nature différente, qui ne filtrent pas
le bruit de la même façon
(*L'opérateur de déflation*, version 0.1, annexe G, DOI [10.5281/zenodo.25003112](https://doi.org/10.5281/zenodo.25003112)).

![Les deux pesées sur trois cas](figures/formes_fr.png)

Sur ces trois cas (deux tirages, première grandeur), les deux pesées font jeu égal sur la loi de Coulomb et le pendule ;
sur l'oscillateur, Cramer gardé fait mieux et son écart entre tirages est plus petit. Deux tirages ne suffisent pas à
départager davantage. Avec Cramer, le lancement de ces trois cas a pris 364 secondes, contre 587 avec le canon.

L'optimiseur du seuil est partagé par tous les cas d'un même lancement : pour retrouver les chiffres du papier, il
faut lancer la liste complète d'un seul coup, dans cet ordre. Ce lancement a pris 6 910 secondes (un peu moins de
deux heures) sur une carte graphique de 12 Go.

Systèmes dynamiques :

| Clé | Système |
|---|---|
| `cocotte` | intérieur d'une cocotte-minute : eau, vapeur, air, soupape |
| `oscillateur` | masse-ressort à frottement sec, avec une butée, poussée par une force commandée |
| `pendule` | pendule à grande amplitude, sans frottement |
| `populations` | proies et prédateurs (Lotka-Volterra) |

Lois lues à un instant :

| Clé | Loi |
|---|---|
| `loi:coulomb` | Coulomb, F = q1 q2 / r² |
| `loi:dipole` | champ d'un dipôle magnétique, B = m / r³ |
| `loi:force_dipoles` | force entre deux dipôles, F = m1 m2 / r⁴ |
| `loi:kepler` | Kepler, T = a^1,5 / M^0,5 |
| `loi:stefan` | Stefan, P = A T⁴ |
| `loi:pendule` | période du pendule, T = (L / g)^0,5 |
| `loi:bille` | bille aimantée : poids + aimant en 1/r⁴ |
| `loi:aimants` | deux aimants, attraction ou répulsion selon l'orientation |
| `loi:eau` | densité de l'eau autour de 4 degrés |
| `loi:gaz` | gaz simulé, pression comptée choc par choc |
| `loi:gaz_premiere` | le même gaz, avec d'autres graines et d'autres tailles |

Le pendule existe sous les deux formes : `pendule` (le mouvement) et `loi:pendule` (la période).

## Ce qu'il écrit

Dans le dossier de sortie :

- `resultats.txt` : le texte affiché pendant le calcul, écrit au fil de l'eau. Pour chaque passe : ce que chaque
  toile a fait (formes pesées, part de mémoire gardée, seuil employé). Puis, par système, la sortie unifiée.
- `<clé>_modele1_ecarts.npz` (ou `loi_<clé>_modele1_ecarts.npz`) : les écarts bruts par expérience neuve, un tableau
  par ligne de la sortie, en % de l'écart-type de la grandeur prévue. Pour une loi, le fichier contient aussi le
  masque `hors_plage` des expériences neuves tirées hors de la plage de réglage.
- `cas_<nom>.npz` : un fichier par cas (un système, un tirage), écrit dès que le cas s'arrête : passes retenues,
  seuil de la première passe, meilleur seuil connu après coup, écarts de chaque ligne, formes lues.

**La sortie unifiée.** Écart de la prévision à la mesure sur les expériences neuves, en % de l'écart-type de la
grandeur : moyenne ± écart-type entre tirages, quadratique (racine de la moyenne des carrés), 90e et 99e centiles,
pire expérience, nombre d'expériences au-delà de 200 %, et nombre de formes lues par la règle livrée.

| Ligne | Ce qu'elle est |
|---|---|
| `ne rien prévoir` | le système reste dans son état de départ (une loi : la moyenne du réglage) |
| `modèle 1, naïf` | la règle livrée, toutes passes sommées |
| `passe 1 seule` | la règle de la première passe |
| `passe 1, à l'ancre (seuil x1)` | la première passe au seuil lu, sans toile du seuil ni optimiseur |
| `repère : ... connu après coup` | le meilleur des huit seuils, choisi en regardant les expériences neuves : un repère, pas un résultat |

Les tableaux bordés de bordeaux du papier sont tirés de ces fichiers.

## Limites, dites dans la sortie

- Un seuil continu est un indice dans la grille des huit seuils, interpolé entre deux voisins.
- Une passe sur le reste n'est retenue que si elle fait mieux que les passes d'avant sur le réglage et si ce qu'elle
  ajoute dépasse un plancher numérique (variance de l'ajout > 1e-12 fois celle de la cible) ; un cas ne reçoit pas
  plus de douze passes. Ce sont trois règles ajoutées : sans le plancher, une passe dont l'ajout est nul à la
  précision de la machine peut être retenue sans fin.
- Les lois en puissances et le gaz sont lus en logarithme : chaque colonne est donnée telle quelle, sans famille,
  angle ni marche. Pour les autres lois, la marche n'est donnée que jusqu'à seize instruments.
- Un seul jeu de lectures est donné à la toile de l'expérience (l'instant, la lecture d'avant, les lectures du
  parcours).
- Tous les systèmes sont simulés ou posés par leur formule.

## Fichiers

| Fichier | Contenu |
|---|---|
| `systeme_final.py` | le point d'entrée : l'opérateur, les toiles, les passes, la sortie |
| `outils.py` | réglages, dictionnaires de formes, prévision enchaînée, statistiques |
| `toile.py` | la toile apprise en avançant sur des cumuls, et son oubli adaptatif |
| `toile_base.py` | type et lieu du calcul, corrélation déduite d'un seuil |
| `formes.py` | le dictionnaire automatique de formes |
| `sc_systemes.py` | les systèmes dynamiques simulés et leurs lectures |
| `sc_lois.py` | les lois lues à un instant |
| `figures/` | les images de cette page |

## Licence

Creative Commons Attribution - Pas d'utilisation commerciale 4.0 International (CC BY-NC 4.0), voir `LICENSE`.

---

# Complete system, unified protocol

This repository holds the script that replays, with a single setup and a single output, the experiments of the paper
"A Statistical Model of Reality for Machine Learning: Forward World Modeling, Regression, and Prediction" (Vincent Mathieu Malet), Appendix C, DOI
[10.5281/zenodo.24988366](https://doi.org/10.5281/zenodo.24988366). The code and its
comments are in French; this page gives what is needed to run it and read its output.

## What the script does

`systeme_final.py` simulates a physical system, tunes a model on the measurements of a few experiments only, then
predicts new experiments and writes the gap between prediction and measurement.

- For a **dynamical system**, the model predicts the change of each state variable; a new experiment is then
  predicted several hundred steps in a row, on the model's own predictions.
- For a **law read at one instant**, one quantity is predicted from the other measurements of the same experiment.

No law is given to the model. It receives measurements and a dictionary of forms of those measurements (families,
angles, and the step: each angle crossed with each simple form), and it weighs which ones carry evidence.

## The setup

![Diagram: what the model receives, its table of correlations, the weight of each piece of evidence](figures/schema_en.png)

**The operator.** Weight of a form = its link to the target, divided by one plus what it shares with the other
forms; everything is weighed as correlations. The *listening threshold* acts on the link to the target and on the
shared part: below the threshold a correlation counts as zero; above it, it is rescaled between zero and one. A form
below the threshold is not discarded: it is read again at every batch of experiments.

**The webs.**

| Web | Role |
|---|---|
| experiment web (`toile de l'expérience`) | one per quantity; builds the rule on all tuning experiments; adaptive forgetting |
| threshold web (`toile du seuil`) | writes the listening threshold as a formula of what the experiment web reads on itself |
| threshold optimiser (`optimiseur du seuil`) | one per pass, shared by all cases; weighs four evaluation formats and writes the threshold in use |

**Two separate actions.** First the forward run, case by case: each experiment is predicted, then learned, and the
error of eight thresholds is recorded. Then, on the records of all cases, the threshold optimiser is calibrated.

**Passes on the remainder.** Once the rule is written, the same whole mechanism is replayed on the remainder (the
target minus what the rule explains), with its own webs. It stops when a pass weighs nothing, or does no better than
the earlier passes on tuning experiments predicted before being learned. The delivered rule is the sum of the
passes; it runs on its own, without any web.

This script plays the "naive" line (the whole dictionary) with the step built into the forms.

## Requirements

- Python 3 (tried with Python 3.13)
- numpy and torch: `pip install -r requirements.txt` (tried with numpy 2.3 and torch 2.11)
- A graphics card is optional: computation runs on the card if torch sees it, otherwise on the processor. Without a
  card, the dynamical systems are slow.

## How to run it

One law, one draw (two to three minutes on a processor):

```
python systeme_final.py --systemes loi:coulomb --tirages 1
```

Everything the paper reports:

```
python systeme_final.py --systemes oscillateur,cocotte,loi:coulomb,loi:dipole,loi:force_dipoles,loi:kepler,loi:stefan,loi:pendule,loi:eau,loi:bille,loi:aimants,loi:gaz,pendule,populations --tirages 5
```

| Option | Role | Default |
|---|---|---|
| `--systemes` | comma-separated keys; `loi:<key>` for a law | the four dynamical systems |
| `--tirages` | number of draws (different seeds) per system | `5` |
| `--dossier` | folder where outputs are written | `systeme_final_resultats`, next to the script |
| `--profondeur` | maximum number of passes for one case, the first included | `12` |
| `--forme` | weighing of the experiment canvas: `canon` (the starting form with its threshold, the one of the paper's tables) or `cramer` (the exact solution of the whole batch, the threshold as a guard on the own term) | `canon` |

The two weighings show two possible uses of the model. The canon weighs each form on its own, without letting forms
compensate, and the learnt threshold is deducted from the links: it decides which ones speak. Cramer solves the whole
system, and forms compensate; the learnt threshold is added to the own term of each form, (R + threshold · I)⁻¹ q, as a
guard towards zero, because deducting it from the links breaks the inverse. They are two operations of a different nature, which do not filter noise the same way
(*The Deflation Operator*, version 0.1, appendix G, DOI [10.5281/zenodo.25003112](https://doi.org/10.5281/zenodo.25003112)).

![The two weighings on three cases](figures/formes_en.png)

On these three cases (two draws, first quantity), the two weighings are level on Coulomb's law and the pendulum; on the
oscillator, guarded Cramer does better and its spread between draws is smaller. Two draws are not enough to tell them
further apart. With Cramer, the launch of these three cases took 364 seconds, against 587 with the canon.

The threshold optimiser is shared by all cases of one launch: to recover the paper's figures, the full list must be
launched in one go, in this order. That launch took 6,910 seconds (a little under two hours) on a 12 GB graphics
card.

Dynamical systems:

| Key | System |
|---|---|
| `cocotte` | inside of a pressure cooker: water, steam, air, relief valve |
| `oscillateur` | mass-spring with dry friction and a stop, driven by a commanded force |
| `pendule` | large-amplitude pendulum, no friction |
| `populations` | prey and predators (Lotka-Volterra) |

Laws read at one instant:

| Key | Law |
|---|---|
| `loi:coulomb` | Coulomb, F = q1 q2 / r² |
| `loi:dipole` | field of a magnetic dipole, B = m / r³ |
| `loi:force_dipoles` | force between two dipoles, F = m1 m2 / r⁴ |
| `loi:kepler` | Kepler, T = a^1.5 / M^0.5 |
| `loi:stefan` | Stefan, P = A T⁴ |
| `loi:pendule` | period of the pendulum, T = (L / g)^0.5 |
| `loi:bille` | magnetised ball: weight + magnet in 1/r⁴ |
| `loi:aimants` | two magnets, attraction or repulsion by orientation |
| `loi:eau` | density of water around 4 degrees |
| `loi:gaz` | simulated gas, pressure counted collision by collision |
| `loi:gaz_premiere` | the same gas, with other seeds and other sizes |

The pendulum exists in both forms: `pendule` (the motion) and `loi:pendule` (the period).

## What it writes

In the output folder:

- `resultats.txt`: the text shown during the run, written as it goes. For each pass: what each web did (forms
  weighed, share of memory kept, threshold in use). Then, per system, the unified output.
- `<key>_modele1_ecarts.npz` (or `loi_<key>_modele1_ecarts.npz`): the raw gaps per new experiment, one array per
  output line, in % of the standard deviation of the predicted quantity. For a law, the file also holds the
  `hors_plage` mask of the new experiments drawn outside the tuning range.
- `cas_<name>.npz`: one file per case (one system, one draw), written as soon as the case stops: passes kept,
  threshold of the first pass, best threshold known afterwards, gaps of every line, forms read.

**The unified output.** Gap between prediction and measurement on new experiments, in % of the standard deviation of
the quantity: mean ± standard deviation across draws (`moyenne`), root mean square (`quadratique`), 90th and 99th
percentiles, worst experiment (`pire`), number of experiments beyond 200 %, and number of forms read by the
delivered rule (`formes gardées`).

| Line | What it is |
|---|---|
| `ne rien prévoir` | the system stays in its starting state (a law: the tuning mean) |
| `modèle 1, naïf` | the delivered rule, all passes summed |
| `passe 1 seule` | the rule of the first pass |
| `passe 1, à l'ancre (seuil x1)` | the first pass at the threshold as read, with neither threshold web nor optimiser |
| `repère : ... connu après coup` | the best of the eight thresholds, chosen by looking at the new experiments: a yardstick, not a result |

The burgundy-ruled tables of the paper are drawn from these files.

## Limits, stated in the output

- A continuous threshold is an index in the grid of eight thresholds, interpolated between two neighbours.
- A pass on the remainder is kept only if it does better than the earlier passes on the tuning set and if what it
  adds exceeds a numerical floor (variance of the addition > 1e-12 times that of the target); a case receives no
  more than twelve passes. These are three added rules: without the floor, a pass whose addition is zero at machine
  precision can be kept without end.
- The power laws and the gas are read in logarithm: each column is given as it is, with no family, angle or step.
  For the other laws, the step is given only up to sixteen instruments.
- A single set of readings is given to the experiment web (the instant, the previous reading, the readings of the
  run so far).
- All systems are simulated or set by their formula.

## Files

| File | Content |
|---|---|
| `systeme_final.py` | the entry point: the operator, the webs, the passes, the output |
| `outils.py` | settings, dictionaries of forms, chained prediction, statistics |
| `toile.py` | the web learned going forward on running sums, and its adaptive forgetting |
| `toile_base.py` | type and place of computation, correlation deducted from a threshold |
| `formes.py` | the automatic dictionary of forms |
| `sc_systemes.py` | the simulated dynamical systems and their readings |
| `sc_lois.py` | the laws read at one instant |
| `figures/` | the images on this page |

## License

Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0), see `LICENSE`.

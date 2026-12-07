# %% [markdown]
# # PROJET : Analyse de données · régression linéaire, ANOVA, khi-2
# Nom, prénom : BENHADDOU ANAS   Groupe : 1
# Bibliothèques : pandas, numpy, scipy, matplotlib, seaborn (statsmodels autorisé en option).
# Complétez les zones "# TODO". Commentez vos choix et interprétez TOUS vos résultats par écrit.
# %%
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
sns.set_theme(style="whitegrid")
ALPHA = 0.05

# %% PARTIE 0 : chargement et nettoyage (2 pts)
df = pd.read_csv("donnees_projet.csv")
# TODO 0.1 : dimensions, types, valeurs manquantes par variable
print(f"Dimension : {df.shape}")
print(df.dtypes)
print(df.isna().sum())
# TODO 0.2 : repérer une valeur aberrante dans heures_etude (describe, boxplot). Que faites-vous ? Justifiez.
print(df["heures_etude"].describe())
plt.boxplot(df["heures_etude"].dropna())
plt.title("Boxplot des heures d'étude")
plt.ylabel("Heures d'étude")
plt.grid()
plt.tight_layout()
plt.show()


print("Sur le CSV fourni, 95h est une valeur isolée. Je la conserve car une erreur de saisie n'est pas confirmée")

# TODO 0.3 : construire le tableau d'analyse "d" sans valeurs manquantes sur les variables utilisées
colonnes = [
    "heures_etude", "note_stat",
    "filiere", "logement",
    "assiduite", "sexe",
    "moyenne_bac", "reussite"
]

d = df.dropna(subset=colonnes).copy()
print(d)


# %% PARTIE 1 : analyse descriptive (2 pts)
# TODO 1.1 : moyenne, écart-type, min, max de moyenne_bac, heures_etude, note_stat
colonnes =["moyenne_bac","heures_etude","note_stat"]
print(d[colonnes].agg(["mean","std","min","max"]),"\n")


# TODO 1.2 : moyenne de note_stat par filière ; effectifs de chaque modalité qualitative
mean_note_stat = d.groupby("filiere")["note_stat"].mean()
print(round(mean_note_stat,2),"\n")

colonnes_qualitatives = ["filiere","sexe","logement","assiduite","reussite"]

for colonne in colonnes_qualitatives:
    print(f"\n Effectif de {colonne} : \n {d[colonne].value_counts().rename_axis(None)}")
# TODO 1.3 : 2 graphiques commentés (histogramme et boxplot par exemple)
fig ,axes = plt.subplots(1, 2, figsize = (10,5))

axes[0].hist(d["note_stat"],bins=20,color="black")
axes[0].set_title("HISTOGRAMME")
axes[0].set_xlabel("Note en statistique (/20)")
axes[0].set_ylabel("Effectif")
axes[1].boxplot(d["note_stat"])
axes[1].set_title("BOXPLOT")
axes[1].set_ylabel("Note en statistique (/20)")
plt.tight_layout()
axes[0].grid(True)
axes[1].grid(True)
plt.show()

# Sur le CSV fourni, les notes sont concentrées autour de 11/20 sur l'histogramme
# Le boxplot situe la médiane vers 11/20 et la moitié des notes entre environ 9 et 13/20

# %% PARTIE 2 : régression linéaire simple, note_stat ~ heures_etude (6 pts)
# TODO 2.1 : nuage de points. La relation semble-t-elle linéaire ?
x = d["heures_etude"]
y = d["note_stat"]

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(x, y, color="purple", alpha=0.5)

ax.set_title("Relation entre heures d'étude et note en statistique")
ax.set_xlabel("Heures d'étude par semaine")
ax.set_ylabel("Note en statistique")

plt.tight_layout()
plt.show()


# Sur le CSV fourni, le nuage montre une tendance croissante avec un point très isolé à 95h

# TODO 2.2 : coefficient de corrélation r et son test
r = np.corrcoef(x, y)[0, 1]

print(f"Le coefficient de Pearson calculé avec NumPy est r = {r:.2f}")

r_test, p_value = stats.pearsonr(x, y)

print(f"Le coefficient de Pearson calculé avec SciPy est r = {r_test:.2f}")
print(f"p-value = {p_value:.12f}")

if p_value <= ALPHA:
    print("On rejette H0 : la corrélation linéaire est statistiquement significative")
else:
    print("On ne rejette pas H0 : la corrélation linéaire n'est pas statistiquement significative")

# TODO 2.3 : estimer la droite (stats.linregress) ; écrire l'équation ; interpréter pente et ordonnée
resultat = stats.linregress(x,y)
a = resultat.slope
b = resultat.intercept
print(f"L'equation de regression est y_chapeau = {a:.3f}x + {b:.3f}","\n")
print(f"a : Pour chaque heure d'etude supplémentaire par semaine, le modèle prédit une variation de {a:.3f} points de la note en statistique","\n")
print(f"b : Notre modele donne une note statistique de {b:.3f}/20 pour un étudiant qui étudie 0 heure par semaine","\n")

# TODO 2.4 : R², p-value de la pente, intervalle de confiance de la pente
R2 = resultat.rvalue**2
R2_pourcentage = R2 * 100
print(f"Notre droite de regression explique {R2_pourcentage:.2f}% de la variabilité des notes observées ","\n")
print(f"p-value de la pente = {resultat.pvalue:.12f}")

ddl = len(x) - 2
t_critique = stats.t.ppf(1 - ALPHA / 2, ddl)

marge_erreur = t_critique * resultat.stderr
borne_inferieure = a - marge_erreur
borne_superieure = a + marge_erreur

print(
    f"Intervalle de confiance à 95% de la pente : "
    f"[{borne_inferieure:.3f} ; {borne_superieure:.3f}]"
)


# TODO 2.5 : retrouver pente et ordonnée "à la main" (formules du cours) et comparer
covariance = np.mean((x - x.mean())*(y - y.mean()))
variance_x = np.mean((x - x.mean())**2)
variance_y = np.mean((y - y.mean())**2)
a_main = covariance/variance_x
b_main = y.mean() - a_main * x.mean()
print(f"L'equation de regression à la main est y_chapeau_main = {a_main:.3f}x + {b_main:.3f}","\n")
if np.isclose(a,a_main) and np.isclose(b,b_main):
    print("la pente calculée à la main est presque egale à celle calculer par code","\n")
    print("l'ordonnée calculée à la main est presque egale à celle calculer par code","\n")
else :
    print("Les resultats calculés à la main sont differents de celles calculés en code","\n")

# TODO 2.6 : prédire la note pour 10 h d'étude par semaine ; peut-on prédire pour 40 h ? pourquoi ?
Yo = lambda x: a * x + b
print(f"La note predite pour 10h d'etude par semaine est : {Yo(10):.2f}/20","\n")
print(f"La note predite pour 40h d'etude par semaine est : {Yo(40):.2f}/20","\n")

if x.min() <= 40 <= x.max():
    print("40h appartient à l'intervalle de l'étude, donc c'est une interpolation")
    print("Sur le CSV fourni, 40h est entre 24,9h et 95h, loin des observations : la prédiction reste fragile")
else:
    print("40h n'appartient pas à l'intervalle de l'étude, donc c'est une extrapolation")
    print("la valeur sera moins fiable")
# TODO 2.7 : résidus : graphique résidus vs ajustées, QQ-plot, test de Shapiro ; conditions respectées ?

y_ajustees = a * x + b
residus = y - y_ajustees

plt.figure(figsize=(8, 5))
plt.scatter(y_ajustees, residus, color="blue", alpha=0.6)
plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Valeurs ajustées")
plt.ylabel("Résidus")
plt.title("Résidus en fonction des valeurs ajustées")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
stats.probplot(residus, dist="norm", plot=plt)

plt.title("QQ-plot des résidus")
plt.tight_layout()
plt.show()

W, p_shapiro = stats.shapiro(residus)

print(f"Statistique de Shapiro W = {W:.4f}")
print(f"p-value de Shapiro = {p_shapiro:.12f}")

if p_shapiro <= ALPHA:
    print("On rejette H0 : la normalité des résidus est remise en question")
else:
    print("On ne rejette pas H0 : la normalité des résidus reste plausible")

# Sur le CSV fourni, un grand résidu négatif est associé au point à 95h
# Le QQ-plot s'écarte de la droite dans la queue gauche, en accord avec le rejet de normalité
# Les conditions du modèle sont donc discutables, et les tests et IC sont à interpréter avec prudence

# BONUS 2.8 : régression multiple (heures_etude + moyenne_bac) avec scikit-learn ou statsmodels ; comparer les R²
# %% PARTIE 3 : ANOVA à un facteur, note_stat ~ filiere (5 pts)
donnees_anova = d[["filiere", "note_stat"]].dropna()
noms_filière = list(donnees_anova["filiere"].unique())

groupes = [
    donnees_anova.loc[
        donnees_anova["filiere"] == nom, "note_stat"
    ].to_numpy()
    for nom in noms_filière
]
# TODO 3.1 : H0 et H1 ; boxplot de la note par filière
print("H0 : les moyennes de note_stat sont égales dans les trois filières")
print("H1 : au moins une moyenne est différente")
ax = sns.boxplot(data=donnees_anova,
             x = "filiere",
             y = "note_stat")
ax.set_title("Notes en statistique selon la filière")
ax.set_xlabel("Filière")
ax.set_ylabel("Note en statistique (/20)")
ax.grid(True)
plt.tight_layout()
plt.show()

# TODO 3.2 : vérifier les conditions : normalité par groupe (Shapiro), égalité des variances (Levene)
print("\nTest de Shapiro")
for i in range(len(groupes)):
    W, p = stats.shapiro(groupes[i])
    print(f"{noms_filière[i]} : W = {W:.4f}, p-value = {p:.4f}")

    if p < ALPHA:
        print(f"Normalité rejetée pour {noms_filière[i]} ")
    else:
        print(f"Normalité non rejetée pour {noms_filière[i]} ")

print("\nTest de Levene")

stat_levene, p_levene = stats.levene(groupes[0],groupes[1],groupes[2])

print(f"Statistique = {stat_levene:.4f}")
print(f"p-value = {p_levene:.4f}")

if p_levene < ALPHA:
    print("Égalité des variances rejetée")
else:
    print("Égalité des variances non rejetée")
# TODO 3.3 : calculer SC_entre, SC_intra, CM, F, ddl à la main puis comparer avec stats.f_oneway
c = len(groupes)
N = sum(len(g) for g in groupes)
G = np.concatenate(groupes).mean()

SC_entre = sum(len(g) * (g.mean() - G)**2 for g in groupes)
SC_intra = sum(np.sum((g - g.mean())**2) for g in groupes)

ddl_entre = c - 1
ddl_intra = N - c

CM_entre = SC_entre / ddl_entre
CM_intra = SC_intra / ddl_intra

F_main = CM_entre / CM_intra

F_scipy, p_value = stats.f_oneway(*groupes)

print(f"SC entre = {SC_entre:.4f}")
print(f"SC intra = {SC_intra:.4f}")
print(f"ddl entre = {ddl_entre}")
print(f"ddl intra = {ddl_intra}")
print(f"CM entre = {CM_entre:.4f}")
print(f"CM intra = {CM_intra:.4f}")

print(f"F manuel = {F_main:.4f}")
print(f"F SciPy = {F_scipy:.4f}")
print(f"p-value = {p_value:.12f}")

print("F identiques :", np.isclose(F_main, F_scipy))

# TODO 3.4 : F critique (stats.f.ppf) ; décision par comparaison F / F critique ET par la p-value
F_critique = stats.f.ppf(1 - ALPHA, ddl_entre, ddl_intra)

print(f"F calculé = {F_main:.4f}")
print(f"F critique = {F_critique:.4f}")
print(f"p-value = {p_value:.12f}")

print("Méthode 1 : comparaison avec F critique\n")
if F_main > F_critique:
    print("On rejette H0 : au moins une moyenne est différente")
else:
    print("On ne rejette pas H0")

print("Méthode 2 : décision avec la p-value\n")
if p_value < ALPHA:
    print("On rejette H0 : au moins une moyenne est différente")
else:
    print("On ne rejette pas H0")
# TODO 3.5 : taille d'effet η² ; interprétation
SC_totale = SC_entre + SC_intra

eta2 = SC_entre / SC_totale

print(f"eta² = {eta2:.4f}")
print(f"Variabilité expliquée = {eta2 * 100:.2f} %")
# TODO 3.6 : comparaisons par paires (stats.tukey_hsd) : quelles filières diffèrent ?
resultat_tukey = stats.tukey_hsd(*groupes)
r_tukey = resultat_tukey.statistic
p_tukey = resultat_tukey.pvalue

differentes = []
for i in range(len(groupes)):
    for j in range(i + 1, len(groupes)):

        print(f"\n{noms_filière[i]} vs {noms_filière[j]}")
        print(f"Différence des moyennes = {r_tukey[i, j]:.4f}")
        print(f"p-value = {p_tukey[i, j]:.12f}")

        if p_tukey[i, j] < ALPHA:
            print("On rejette H0 : différence significative")
            differentes.append((noms_filière[i], noms_filière[j]))
        else:
            print("On ne rejette pas H0 : différence non significative")

print("\nPaires significativement différentes :", differentes)

# BONUS 3.7 : test non paramétrique (stats.kruskal) ; conclusion identique ?

# %% PARTIE 4 : khi-2 d'indépendance (5 pts)
# Deux couples à tester : (logement, assiduite) et (sexe, filiere)
# Pour CHAQUE couple :
couples = [
    ("logement", "assiduite"),
    ("sexe", "filiere")
]

conclusions_khi2 = []

for variable1, variable2 in couples:

    print(f"\nKHI-DEUX : {variable1} et {variable2}")

    # TODO 4.1 : H0, H1 ; tableau croisé observé (pd.crosstab)
    print(f"H0 : {variable1} et {variable2} sont indépendantes")
    print(f"H1 : {variable1} et {variable2} sont associées")

    tableau = pd.crosstab(d[variable1], d[variable2])

    print("\nEffectifs observés")
    print(tableau)

    O = tableau.to_numpy()
    total = O.sum()
    # TODO 4.2 : tableau des effectifs théoriques calculés avec la formule du cours (ligne x colonne / total)
    totaux_lignes = O.sum(axis=1)
    totaux_colonnes = O.sum(axis=0)

    E = np.outer(totaux_lignes, totaux_colonnes) / total

    tableau_theorique = pd.DataFrame(E, index=tableau.index, columns=tableau.columns)

    print(f"\nEffectifs théoriques : {variable1} et {variable2}")

    print(tableau_theorique.round(2))
    # TODO 4.3 : contribution de chaque cellule (O-E)²/E, puis le χ² total
    contributions = (O - E) ** 2 / E

    chi2_main = contributions.sum()

    tableau_contributions = pd.DataFrame(contributions, index=tableau.index, columns=tableau.columns)

    print("\nContributions de chaque cellule")
    print(tableau_contributions.round(4))
    print(f"\nKhi-deux manuel = {chi2_main:.4f}")
    # TODO 4.4 : ddl, χ² critique, p-value ; comparer avec stats.chi2_contingency

    lignes = O.shape[0]
    colonnes_tableau = O.shape[1]
    ddl_chi2 = (lignes - 1) * (colonnes_tableau - 1)

    chi2_critique = stats.chi2.ppf(1 - ALPHA, ddl_chi2)

    p_chi2_main = stats.chi2.sf(chi2_main, ddl_chi2)

    chi2_scipy, p_chi2, ddl_scipy, E_scipy = stats.chi2_contingency(tableau, correction=False)

    print(f"\nDegrés de liberté manuels = {ddl_chi2}")

    print(f"Degrés de liberté SciPy = {ddl_scipy}")

    print(f"Khi-deux critique = {chi2_critique:.4f}")

    print(f"Khi-deux manuel = {chi2_main:.4f}")

    print(f"Khi-deux SciPy = {chi2_scipy:.4f}")

    print(f"p-value manuelle = {p_chi2_main:.12f}")

    print(f"p-value SciPy = {p_chi2:.12f}")

    print("Statistiques identiques :", np.isclose(chi2_main, chi2_scipy))

    print("Effectifs théoriques identiques :", np.allclose(E, E_scipy))
    # TODO 4.5 : vérifier la condition E >= 5 ; décision ; conclusion en une phrase

    condition_effectifs = np.all(E >= 5)
    print("\nTous les effectifs théoriques sont au moins égaux à 5 :", condition_effectifs)

    print("----Méthode valeur critique : ") 
    if chi2_main >= chi2_critique:
        print("On rejette  H0")
    else:
        print("On ne rejette pas H0")

    print("----Méthode p-value : ")
    if p_chi2 <= ALPHA:
        print("On rejette  H0")
        conclusion_Verifié = f"Une association significative est détectée entre {variable1} et {variable2} au seuil de 5 %"
    else:
        print("On ne rejette pas H0")
        conclusion_NonVerifié = f"Aucune association significative n'est détectée entre {variable1} et {variable2} au seuil de 5 %"

    if not condition_effectifs:
        print("La condition des effectifs théoriques n'est pas respectée : la conclusion du test doit être discutée")
        conclusions_khi2.append(f"Pour {variable1} et {variable2}, la condition des effectifs théoriques n'est pas respectée")
    elif p_chi2 <= ALPHA:
        print(conclusion_Verifié)
        conclusions_khi2.append(conclusion_Verifié)
    else:
        print(conclusion_NonVerifié)
        conclusions_khi2.append(conclusion_NonVerifié)
    # TODO 4.6 : V de Cramér ; graphique en barres empilées en pourcentages

    V = np.sqrt(chi2_main / (total * min(lignes - 1, colonnes_tableau - 1)))
    print(f"\nV de Cramér = {V:.4f}")
    print("Le V de Cramér mesure l'intensité de l'association : plus il est proche de 1, plus l'association est forte")

    pourcentages = tableau.div(tableau.sum(axis=1), axis=0) * 100

    ax = pourcentages.plot(kind="bar", stacked=True, figsize=(9, 5))
    ax.set_title(f"Répartition de {variable2} selon {variable1}")

    ax.set_xlabel(variable1)
    ax.set_ylabel("Pourcentage dans chaque catégorie")
    ax.set_ylim(0, 100)
    ax.legend(title=variable2)

    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
# Question de réflexion : pourquoi un khi-2 significatif ne prouve-t-il pas une relation de cause à effet ?
print("\nUn khi-deux significatif indique une association statistique entre deux variables, " \
"   mais ne démontre pas que l'une cause l'autre : d'autres variables peuvent expliquer cette association")
# %% PARTIE 5 : synthèse (clarté, 0 pt ici, évalué dans le rapport)
# Rédigez dans le rapport une conclusion de 10 lignes reliant les trois méthodes.

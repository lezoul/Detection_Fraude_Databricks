# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Détection de fraude : règles statistiques, Isolation Forest et XGBoost (Optuna + MLflow)
# MAGIC
# MAGIC **But :** comparer trois approches sur les mêmes transactions de test, toutes suivies dans MLflow.
# MAGIC
# MAGIC | Méthode | Type | Principe |
# MAGIC |---|---|---|
# MAGIC | Z-Score + IQR | Règles | Montant très éloigné du profil du client ou extrême pour sa catégorie. Calculé en PySpark sur toutes les lignes |
# MAGIC | Isolation Forest | Non supervisé | Les points isolés en peu de coupures aléatoires sont des anomalies. N'utilise jamais `is_fraud` pour apprendre : utile quand on n'a pas d'historique de fraudes confirmées |
# MAGIC | XGBoost | Supervisé | Apprend à partir des fraudes déjà étiquetées. Classes très déséquilibrées (~0,5 % de fraudes) : compensées par `scale_pos_weight` |
# MAGIC
# MAGIC **Découpage temporel** (jamais aléatoire, pour ne pas apprendre du futur) :
# MAGIC
# MAGIC | Période | Rôle |
# MAGIC |---|---|
# MAGIC | Janvier à septembre 2019 | Entraînement pendant le réglage |
# MAGIC | Octobre à décembre 2019 | Validation : Optuna choisit les hyperparamètres et on choisit le champion |
# MAGIC | Toute l'année 2020 | Test final, utilisé une seule fois pour les chiffres du rapport |
# MAGIC
# MAGIC **Métrique de réglage :** rappel dans le top 5 % (part des fraudes trouvées en examinant les 5 % de transactions au
# MAGIC score le plus haut). C'est la question métier : avec une capacité d'analyse limitée, combien de fraudes attrape-t-on ?
# MAGIC
# MAGIC **Ressources (essai, CPU seulement) :** 30 essais Optuna au plus par modèle, 4 minutes au plus, et arrêt anticipé
# MAGIC si 5 essais de suite n'améliorent pas le meilleur score d'au moins 0,005 (après 10 essais d'exploration).
# MAGIC Le réglage utilise des sous-échantillons fixes ; l'entraînement final et l'évaluation utilisent toutes les données.

# COMMAND ----------

# MAGIC %pip install -q scikit-learn==1.7.2 mlflow==3.18.0 optuna==5.1.0 xgboost==3.4.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import mlflow
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

optuna.logging.set_verbosity(optuna.logging.WARNING)  # un résumé par essai suffit, pas de journal détaillé

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIENCE_MLFLOW)

gold = spark.table(table("transactions_enrichies"))


def metriques(vrai, alerte):
    """Précision, rappel, F1 et taux d'alerte à partir de deux tableaux de 0/1."""
    vrai, alerte = np.asarray(vrai).astype(int), np.asarray(alerte).astype(int)
    vp = int(((vrai == 1) & (alerte == 1)).sum())
    precision = vp / max(int(alerte.sum()), 1)
    rappel = vp / max(int(vrai.sum()), 1)
    f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0
    return {"precision": round(precision, 4), "rappel": round(rappel, 4), "f1": round(f1, 4),
            "taux_alerte": round(float(alerte.mean()), 4)}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Approche statistique distribuée : Z-Score et IQR

# COMMAND ----------

# Seuil IQR par catégorie, avec les quantiles exacts (percentile) pour des résultats reproductibles
seuils_iqr = (
    gold.groupBy("categorie")
    .agg(F.expr("percentile(montant, array(0.25, 0.75))").alias("q"))
    .select("categorie", F.col("q")[0].alias("q1"), F.col("q")[1].alias("q3"))
    .withColumn("iqr", F.col("q3") - F.col("q1"))
    .withColumn("seuil_iqr", F.round(F.col("q3") + K_IQR * F.col("iqr"), 2))
    .orderBy("categorie")
)
seuils_iqr.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table("seuils_iqr_categorie"))
display(seuils_iqr)

stat = (
    gold.join(F.broadcast(seuils_iqr.select("categorie", "seuil_iqr")), "categorie")
    .withColumn("alerte_zscore", (F.abs("zscore_client") > SEUIL_Z).cast("int"))
    .withColumn("alerte_iqr", (F.col("montant") > F.col("seuil_iqr")).cast("int"))
    .withColumn("alerte_stat", F.greatest("alerte_zscore", "alerte_iqr"))
)

comptes = stat.agg(
    F.count("*").alias("n"),
    F.sum("is_fraud").alias("fraudes"),
    F.sum("alerte_stat").alias("alertes"),
    F.sum(F.col("is_fraud") * F.col("alerte_stat")).alias("vrais_positifs"),
).first()
precision_stat = comptes["vrais_positifs"] / max(comptes["alertes"], 1)
rappel_stat = comptes["vrais_positifs"] / max(comptes["fraudes"], 1)
resultat_stat = {
    "precision": round(precision_stat, 4),
    "rappel": round(rappel_stat, 4),
    "f1": round(2 * precision_stat * rappel_stat / (precision_stat + rappel_stat), 4) if precision_stat + rappel_stat > 0 else 0.0,
    "taux_alerte": round(comptes["alertes"] / comptes["n"], 4),
}

with mlflow.start_run(run_name="statistique_zscore_iqr"):
    mlflow.log_params({"methode": "zscore_iqr", "seuil_z": SEUIL_Z, "k_iqr": K_IQR, "min_historique": MIN_HISTORIQUE})
    mlflow.log_metrics(resultat_stat)
print("Statistique :", resultat_stat)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Préparation des données d'apprentissage
# MAGIC
# MAGIC Toutes les transactions passent dans pandas, avec les variables en `float32` (environ 150 Mo pour 1,85 million de
# MAGIC lignes). L'alerte statistique de la partie 1 est jointe pour l'évaluer sur la même période de test que les modèles.

# COMMAND ----------

donnees = (
    stat
    .select(
        "trans_num", "ts_transaction",
        # Période calculée dans Spark (comparaison de dates sans souci de fuseau horaire côté pandas)
        F.when(F.col("ts_transaction") < "2019-10-01", "entrainement")
         .when(F.col("ts_transaction") < "2020-01-01", "validation")
         .otherwise("test").alias("periode"),
        *[F.col(c).cast("float").alias(c) for c in FEATURES],
        F.col("alerte_stat").cast("int"), F.col("is_fraud").cast("int"),
    )
    .toPandas()
    .sort_values(["ts_transaction", "trans_num"])   # ordre fixe : mêmes sous-échantillons à chaque exécution
    .reset_index(drop=True)
)
donnees[FEATURES] = donnees[FEATURES].fillna(0).astype("float32")

periode_entrainement = donnees["periode"] == "entrainement"
periode_validation = donnees["periode"] == "validation"
periode_test = donnees["periode"] == "test"

X_entr, y_entr = donnees.loc[periode_entrainement, FEATURES], donnees.loc[periode_entrainement, "is_fraud"]
X_val, y_val = donnees.loc[periode_validation, FEATURES], donnees.loc[periode_validation, "is_fraud"]
X_test, y_test = donnees.loc[periode_test, FEATURES], donnees.loc[periode_test, "is_fraud"]
X_2019 = donnees.loc[~periode_test, FEATURES]       # entraînement + validation, pour l'entraînement final
y_2019 = donnees.loc[~periode_test, "is_fraud"]

aleatoire = np.random.RandomState(GRAINE)

# Sous-échantillon de validation pour le réglage : 100 000 lignes tirées au hasard (proportion de fraudes conservée)
idx_val = aleatoire.choice(len(X_val), size=min(100_000, len(X_val)), replace=False)
X_val_reglage, y_val_reglage = X_val.iloc[idx_val], y_val.iloc[idx_val]

# Sous-échantillon d'entraînement pour XGBoost : toutes les fraudes + 20 % des transactions normales
garder = (y_entr == 1) | (aleatoire.rand(len(y_entr)) < 0.20)
X_entr_reglage, y_entr_reglage = X_entr[garder.values], y_entr[garder.values]

repartition = pd.DataFrame([
    {"jeu": "entraînement (janv.-sept. 2019)", "lignes": len(X_entr), "fraudes": int(y_entr.sum())},
    {"jeu": "validation (oct.-déc. 2019)", "lignes": len(X_val), "fraudes": int(y_val.sum())},
    {"jeu": "test (2020)", "lignes": len(X_test), "fraudes": int(y_test.sum())},
    {"jeu": "réglage XGBoost (sous-échantillon)", "lignes": len(X_entr_reglage), "fraudes": int(y_entr_reglage.sum())},
    {"jeu": "réglage validation (sous-échantillon)", "lignes": len(X_val_reglage), "fraudes": int(y_val_reglage.sum())},
])
display(repartition)

# COMMAND ----------


def rappel_top(vrai, score, part):
    """Part des fraudes présentes dans les `part` (ex. 0.05 = 5 %) transactions au score le plus élevé."""
    vrai = np.asarray(vrai).astype(int)
    k = max(1, int(len(score) * part))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(vrai[top].sum() / max(vrai.sum(), 1))


def evaluer(vrai, score):
    """Métriques de test communes aux deux modèles. L'alerte = 1 % des transactions au score le plus haut."""
    alerte = np.asarray(score) >= np.quantile(score, 0.99)
    m = metriques(vrai, alerte)
    m["rappel_top_1pct"] = round(rappel_top(vrai, score, 0.01), 4)
    m["rappel_top_5pct"] = round(rappel_top(vrai, score, 0.05), 4)
    m["pr_auc"] = round(float(average_precision_score(vrai, score)), 4)
    m["roc_auc"] = round(float(roc_auc_score(vrai, score)), 4)
    return m


class ScoreurFraude(mlflow.pyfunc.PythonModel):
    """
    Enveloppe commune aux deux modèles, enregistrée dans MLflow.
    score() renvoie toujours un score où « plus haut = plus suspect » : le notebook 05 fonctionne donc
    sans changement, que le champion soit Isolation Forest ou XGBoost.
    """

    def __init__(self, modele, type_modele, features):
        self.modele = modele
        self.type_modele = type_modele
        self.features = list(features)

    def score(self, X):
        X = X[self.features].fillna(0).astype("float32")
        if self.type_modele == "isolation_forest":
            return -self.modele.score_samples(X)          # score bas = anomalie, on inverse
        return self.modele.predict_proba(X)[:, 1]         # probabilité de fraude

    def predict(self, context, model_input, params=None):
        return pd.Series(self.score(model_input), name="score")


DEPENDANCES = ["scikit-learn==1.7.2", "xgboost==3.4.1", "mlflow==3.18.0", "pandas", "numpy"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Isolation Forest réglé par Optuna
# MAGIC
# MAGIC Optuna essaie des combinaisons d'hyperparamètres et s'oriente vers les zones prometteuses (algorithme TPE).
# MAGIC Chaque essai est un run MLflow imbriqué sous le run `optuna_isolation_forest`.
# MAGIC Isolation Forest est entraîné **sans étiquette** ; l'étiquette de validation sert seulement à noter l'essai.
# MAGIC
# MAGIC **Reproductibilité :** pas de limite de temps (elle ferait varier le nombre d'essais selon la vitesse de la machine).
# MAGIC L'étude s'arrête après 30 essais au plus, ou après 5 essais sans gain : avec la graine fixe de TPE, d'Isolation
# MAGIC Forest et de XGBoost, la même suite d'essais et les mêmes modèles sont obtenus à chaque exécution.

# COMMAND ----------

N_ESSAIS = 30            # essais au plus par modèle
NB_COEURS = 4            # nombre de cœurs fixe pour XGBoost : les sommes parallèles se font toujours dans le même ordre
PATIENCE = 5             # arrêt si 5 essais de suite n'améliorent pas le meilleur score...
GAIN_MINIMUM = 0.005     # ...d'au moins 0,5 point de rappel top 5 %
ESSAIS_MINIMUM = 10      # les 10 premiers essais de TPE explorent au hasard : l'arrêt ne s'applique qu'après


class ArretSansProgres:
    """Callback Optuna : arrête l'étude quand le meilleur score stagne pendant PATIENCE essais."""

    def __init__(self, patience, gain_minimum, essais_minimum):
        self.patience, self.gain_minimum, self.essais_minimum = patience, gain_minimum, essais_minimum
        self.meilleur, self.sans_progres = -np.inf, 0

    def __call__(self, etude, essai):
        if essai.value is not None and essai.value > self.meilleur + self.gain_minimum:
            self.meilleur, self.sans_progres = essai.value, 0
        else:
            self.sans_progres += 1
        if len(etude.trials) >= self.essais_minimum and self.sans_progres >= self.patience:
            print(f"Arrêt anticipé après {len(etude.trials)} essais : aucun gain ≥ {self.gain_minimum} depuis {self.patience} essais")
            etude.stop()



def objectif_iforest(essai):
    params = {
        "n_estimators": essai.suggest_int("n_estimators", 50, 300, step=50),
        "max_samples": essai.suggest_categorical("max_samples", [256, 512, 1024, 2048]),
        "max_features": essai.suggest_float("max_features", 0.5, 1.0),
    }
    with mlflow.start_run(run_name=f"iforest_essai_{essai.number:02d}", nested=True):
        modele = IsolationForest(contamination="auto", random_state=GRAINE, n_jobs=-1, **params).fit(X_entr)
        valeur = rappel_top(y_val_reglage, -modele.score_samples(X_val_reglage), 0.05)
        mlflow.log_params(params)
        mlflow.log_metric("val_rappel_top_5pct", valeur)
    return valeur


with mlflow.start_run(run_name="optuna_isolation_forest"):
    etude_if = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=GRAINE))
    etude_if.optimize(objectif_iforest, n_trials=N_ESSAIS,
                      callbacks=[ArretSansProgres(PATIENCE, GAIN_MINIMUM, ESSAIS_MINIMUM)])
    mlflow.log_params({f"meilleur_{k}": v for k, v in etude_if.best_params.items()})
    mlflow.log_metrics({"meilleur_val_rappel_top_5pct": etude_if.best_value, "nb_essais": len(etude_if.trials)})

print(f"Isolation Forest : {len(etude_if.trials)} essais | meilleur rappel top 5 % (validation) = {etude_if.best_value:.4f}")
print("Meilleurs hyperparamètres :", etude_if.best_params)
display(etude_if.trials_dataframe()[["number", "value", "params_n_estimators", "params_max_samples", "params_max_features", "duration"]]
        .sort_values("value", ascending=False).head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. XGBoost réglé par Optuna
# MAGIC
# MAGIC `tree_method="hist"` : version rapide sur CPU. `scale_pos_weight` = nombre de normales / nombre de fraudes : une
# MAGIC fraude manquée coûte autant que toutes les normales réunies. L'arrêt anticipé (`early_stopping_rounds`) coupe
# MAGIC l'entraînement quand la validation ne s'améliore plus, ce qui économise du calcul.

# COMMAND ----------


def ratio_classes(y):
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def objectif_xgb(essai):
    params = {
        "max_depth": essai.suggest_int("max_depth", 3, 8),
        "learning_rate": essai.suggest_float("learning_rate", 0.03, 0.3, log=True),
        "min_child_weight": essai.suggest_float("min_child_weight", 1.0, 10.0, log=True),
        "subsample": essai.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": essai.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": essai.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
    with mlflow.start_run(run_name=f"xgboost_essai_{essai.number:02d}", nested=True):
        modele = xgb.XGBClassifier(
            n_estimators=400, early_stopping_rounds=30, eval_metric="aucpr", tree_method="hist",
            scale_pos_weight=ratio_classes(y_entr_reglage), random_state=GRAINE, n_jobs=NB_COEURS, **params,
        )
        modele.fit(X_entr_reglage, y_entr_reglage, eval_set=[(X_val_reglage, y_val_reglage)], verbose=False)
        valeur = rappel_top(y_val_reglage, modele.predict_proba(X_val_reglage)[:, 1], 0.05)
        essai.set_user_attr("n_arbres", int(modele.best_iteration) + 1)
        mlflow.log_params({**params, "n_arbres": int(modele.best_iteration) + 1})
        mlflow.log_metric("val_rappel_top_5pct", valeur)
    return valeur


with mlflow.start_run(run_name="optuna_xgboost"):
    etude_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=GRAINE))
    etude_xgb.optimize(objectif_xgb, n_trials=N_ESSAIS,
                       callbacks=[ArretSansProgres(PATIENCE, GAIN_MINIMUM, ESSAIS_MINIMUM)])
    mlflow.log_params({f"meilleur_{k}": v for k, v in etude_xgb.best_params.items()})
    mlflow.log_metrics({"meilleur_val_rappel_top_5pct": etude_xgb.best_value, "nb_essais": len(etude_xgb.trials)})

print(f"XGBoost : {len(etude_xgb.trials)} essais | meilleur rappel top 5 % (validation) = {etude_xgb.best_value:.4f}")
print("Meilleurs hyperparamètres :", etude_xgb.best_params, "| arbres :", etude_xgb.best_trial.user_attrs["n_arbres"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Entraînement final sur toute l'année 2019 et évaluation sur 2020
# MAGIC
# MAGIC Chaque modèle est réentraîné avec ses meilleurs hyperparamètres sur **toutes** les transactions de 2019
# MAGIC (entraînement + validation), puis évalué **une seule fois** sur toutes les transactions de 2020.

# COMMAND ----------


def enregistrer_final(nom_run, modele, type_modele, params, valeur_validation):
    """Évalue sur 2020, enregistre le run MLflow avec le modèle enveloppé, renvoie le résumé."""
    scoreur = ScoreurFraude(modele, type_modele, FEATURES)
    score_test = scoreur.score(X_test)
    m = evaluer(y_test, score_test)
    with mlflow.start_run(run_name=nom_run) as run:
        mlflow.log_params({"methode": type_modele, **params})
        mlflow.log_metric("val_rappel_top_5pct", valeur_validation)
        mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
        exemple = X_test.head(5)
        mlflow.pyfunc.log_model(
            name="modele",
            python_model=scoreur,
            input_example=exemple,
            signature=infer_signature(exemple, scoreur.predict(None, exemple)),
            pip_requirements=DEPENDANCES,
        )
    print(nom_run, m)
    return {"run": nom_run, "run_id": run.info.run_id, "type_modele": type_modele,
            "val_rappel_top_5pct": round(valeur_validation, 4), **m}


params_if = etude_if.best_params
iforest_final = IsolationForest(contamination="auto", random_state=GRAINE, n_jobs=-1, **params_if).fit(X_2019)
resultat_if = enregistrer_final("isolation_forest_final", iforest_final, "isolation_forest", params_if, etude_if.best_value)

params_xgb = {**etude_xgb.best_params, "n_estimators": etude_xgb.best_trial.user_attrs["n_arbres"]}
xgb_final = xgb.XGBClassifier(
    eval_metric="aucpr", tree_method="hist", scale_pos_weight=ratio_classes(y_2019),
    random_state=GRAINE, n_jobs=NB_COEURS, **params_xgb,
).fit(X_2019, y_2019)
resultat_xgb = enregistrer_final("xgboost_final", xgb_final, "xgboost", params_xgb, etude_xgb.best_value)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Comparaison sur 2020 et choix du champion
# MAGIC
# MAGIC Le champion est choisi sur la **validation** (rappel top 5 %), pas sur le test, pour que les chiffres de test
# MAGIC restent une estimation honnête. Il est enregistré dans Unity Catalog avec l'alias `champion`, que lit le notebook 05.

# COMMAND ----------

score_stat_test = donnees.loc[periode_test, "alerte_stat"].values.astype(float)
resultat_stat_test = metriques(y_test, score_stat_test)

comparaison = pd.DataFrame([
    {"methode": "statistique_zscore_iqr", **resultat_stat_test},
    {k: v for k, v in resultat_if.items() if k not in ("run", "run_id", "type_modele")} | {"methode": "isolation_forest"},
    {k: v for k, v in resultat_xgb.items() if k not in ("run", "run_id", "type_modele")} | {"methode": "xgboost"},
]).set_index("methode")
display(comparaison.reset_index())

meilleur = max([resultat_if, resultat_xgb], key=lambda r: r["val_rappel_top_5pct"])
version = mlflow.register_model(f"runs:/{meilleur['run_id']}/modele", NOM_MODELE)
client = mlflow.MlflowClient()
client.set_registered_model_alias(NOM_MODELE, "champion", version.version)
client.set_model_version_tag(NOM_MODELE, version.version, "type_modele", meilleur["type_modele"])
print(f"Champion : {meilleur['run']} -> {NOM_MODELE} version {version.version}")

sauver_resultats("04_outliers", {
    "repartition": repartition.to_dict(orient="records"),
    "seuils_iqr": lignes_en_dict(seuils_iqr),
    "statistique_toutes_donnees": resultat_stat,
    "statistique_test_2020": resultat_stat_test,
    "optuna_isolation_forest": {"essais": len(etude_if.trials), "meilleurs_params": etude_if.best_params,
                                "val_rappel_top_5pct": round(etude_if.best_value, 4)},
    "optuna_xgboost": {"essais": len(etude_xgb.trials), "meilleurs_params": params_xgb,
                       "val_rappel_top_5pct": round(etude_xgb.best_value, 4)},
    "test_2020": comparaison.reset_index().to_dict(orient="records"),
    "champion": {"run": meilleur["run"], "type_modele": meilleur["type_modele"], "version": str(version.version)},
})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Interprétation : comparaison des méthodes sur 2020
# MAGIC
# MAGIC | Méthode | Alertes | Rappel | Précision | PR-AUC |
# MAGIC |---|---|---|---|---|
# MAGIC | Règles Z-Score / IQR | 2,97 % des transactions | 63,3 % | 10,2 % | sans objet |
# MAGIC | Isolation Forest | 1 % | 56,7 % | 27,1 % | 0,29 |
# MAGIC | XGBoost | 1 % | **92,5 %** | **44,2 %** | **0,89** |
# MAGIC
# MAGIC - **Règles statistiques** : simples et explicables, mais elles alertent 3 fois plus souvent que les modèles et
# MAGIC   9 alertes sur 10 sont de fausses alertes.
# MAGIC - **Isolation Forest** (non supervisé, n'utilise jamais l'étiquette) : avec 3 fois moins d'alertes, il est 2,7 fois
# MAGIC   plus précis que les règles. En élargissant au top 5 %, il retrouve 81 % des fraudes.
# MAGIC - **XGBoost** (supervisé) : en n'alertant que 1 % des transactions, il retrouve 92,5 % des fraudes de 2020
# MAGIC   (98,4 % au top 5 %), avec une ROC-AUC de 0,997. L'étiquette apporte un gain net quand on dispose de fraudes
# MAGIC   confirmées.
# MAGIC - **Champion : XGBoost**, choisi sur la validation d'octobre à décembre 2019 (rappel top 5 % de 0,989 contre 0,764),
# MAGIC   pas sur le test. Optuna s'est arrêté après 10 essais, car les essais suivants n'apportaient plus de gain
# MAGIC   significatif.
# MAGIC - Limite : XGBoost ne détecte que des fraudes qui ressemblent à celles déjà vues. Isolation Forest reste un bon
# MAGIC   complément pour repérer des comportements nouveaux.

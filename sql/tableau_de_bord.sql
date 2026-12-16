-- Tableau de bord AI/BI « Cockpit alertes fraude » : 3 datasets
-- Remplacez workspace par votre catalogue s'il est différent.

-- Dataset 1 : alertes  (compteurs, barres, liste des transactions suspectes ; filtres période, sévérité, catégorie)
SELECT
  date_tx,
  ts_transaction,
  cc_num,
  marchand,
  categorie,
  canal,
  montant,
  score_risque,
  niveau_risque,
  ordre_niveau,
  motif_principal,
  detail_motif,
  is_fraud
FROM workspace.projet3_fraude.alertes_fraude_gold;

-- Dataset 2 : kpi_quotidien  (taux d'anomalies dans le temps, volume total ; filtre période)
SELECT
  date_tx,
  nb_transactions,
  montant_total,
  nb_alertes,
  montant_alertes,
  taux_anomalie_pct,
  nb_critique,
  nb_eleve,
  nb_modere,
  nb_fraudes_reelles,
  nb_alertes_confirmees,
  precision_alertes_pct
FROM workspace.projet3_fraude.kpi_fraude_quotidien;

-- Dataset 3 : alertes_categorie_niveau  (barres empilées catégorie x niveau ; filtres période, sévérité, catégorie)
SELECT
  date_tx,
  categorie,
  niveau_risque,
  ordre_niveau,
  COUNT(*)              AS nb_alertes,
  ROUND(SUM(montant), 2) AS montant_alertes
FROM workspace.projet3_fraude.alertes_fraude_gold
GROUP BY date_tx, categorie, niveau_risque, ordre_niveau;

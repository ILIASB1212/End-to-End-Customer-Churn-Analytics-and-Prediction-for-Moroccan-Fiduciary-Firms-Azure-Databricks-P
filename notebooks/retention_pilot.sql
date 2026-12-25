-- Databricks notebook source
-- MAGIC %md
-- MAGIC # Fiduciary retention | Is extra outreach worth testing?
-- MAGIC Run all cells in order. Only temporary views are created. Each row represents a historical synthetic snapshot. These clients were observed on different dates.
-- MAGIC
-- MAGIC Change the assumptions below to stress-test the decision. The firm pays once for outreach. Each extra client retained is assumed to provide six additional months of fully collected fees, with unchanged service costs. This is a finite scenario. Estimating lifetime value would require retention history and actual costs.

-- COMMAND ----------

CREATE OR REPLACE TEMP VIEW fid_pilot_inputs AS
SELECT 150.0 AS hourly_cost_mad, 10 AS hours_per_month,
       150.0 AS outreach_cost_mad, 6 AS added_months,
       0.10 AS assumed_retention_lift;

-- COMMAND ----------

CREATE OR REPLACE TEMP VIEW fid_pilot_sample AS
SELECT client_id, snapshot_date, monthly_fee_mad, outstanding_balance_mad,
       churn_90d, late_payments_6m, complaints_6m
FROM fiduciary.silver.customer_churn
WHERE late_payments_6m >= 3 AND complaints_6m >= 2;

-- COMMAND ----------

-- Confirm one snapshot per client. The future outcome is only used for this historical check.
SELECT COUNT(*) AS snapshots, COUNT(DISTINCT client_id) AS clients,
       SUM(churn_90d) AS departures, ROUND(100.0 * AVG(churn_90d),2) AS churn_pct
FROM fid_pilot_sample;

-- COMMAND ----------

-- Compare staffing costs across the same snapshots before extra outreach.
WITH scenarios AS (SELECT 5 AS hours_used UNION ALL SELECT 10 UNION ALL SELECT 15)
SELECT hours_used, COUNT(*) AS clients,
       SUM(CASE WHEN monthly_fee_mad < hourly_cost_mad * hours_used THEN 1 ELSE 0 END) AS below_direct_cost,
       ROUND(SUM(monthly_fee_mad - hourly_cost_mad * hours_used),2) AS combined_contribution_mad
FROM fid_pilot_sample CROSS JOIN fid_pilot_inputs CROSS JOIN scenarios
GROUP BY hours_used ORDER BY hours_used;

-- COMMAND ----------

CREATE OR REPLACE TEMP VIEW fid_pilot_decisions AS
WITH margins AS (
  SELECT client_id, snapshot_date, monthly_fee_mad, outstanding_balance_mad,
         monthly_fee_mad - hourly_cost_mad * hours_per_month AS monthly_margin,
         added_months, assumed_retention_lift, outreach_cost_mad
  FROM fid_pilot_sample CROSS JOIN fid_pilot_inputs
), estimates AS (
  SELECT *, monthly_margin * added_months AS added_contribution_if_saved,
         monthly_margin * added_months * assumed_retention_lift - outreach_cost_mad AS net_mad
  FROM margins
)
SELECT *, CASE WHEN monthly_margin <= 0 THEN 'Review cost and service scope'
               WHEN net_mad > 0 THEN 'Test extra outreach'
               ELSE 'Use lower-cost follow-up' END AS proposed_action
FROM estimates;

-- COMMAND ----------

SELECT proposed_action, COUNT(*) AS clients, 
       ROUND(SUM(monthly_margin),2) AS combined_monthly_margin_mad,
       ROUND(SUM(outreach_cost_mad),2) AS cost_if_all_contacted_mad,
       ROUND(SUM(net_mad),2) AS scenario_net_if_all_contacted_mad,
       CASE WHEN SUM(added_contribution_if_saved) > 0 THEN
         ROUND(100.0 * SUM(outreach_cost_mad) / SUM(added_contribution_if_saved),2)
       END AS break_even_lift_percentage_points
FROM fid_pilot_decisions GROUP BY proposed_action ORDER BY clients DESC;

-- COMMAND ----------

-- Hold the pilot group fixed and vary the assumed improvement over usual service.
WITH lifts AS (SELECT 0 AS lift_pp UNION ALL SELECT 2 UNION ALL SELECT 5 UNION ALL SELECT 10)
SELECT lift_pp, COUNT(*) AS clients,
       ROUND(SUM(added_contribution_if_saved * lift_pp / 100.0 - outreach_cost_mad),2) AS scenario_net_mad
FROM fid_pilot_decisions CROSS JOIN lifts
WHERE proposed_action = 'Test extra outreach'
GROUP BY lift_pp ORDER BY lift_pp;

-- COMMAND ----------

SELECT client_id, snapshot_date, monthly_fee_mad, outstanding_balance_mad,
       ROUND(monthly_margin,2) AS monthly_margin_mad, proposed_action,
       ROUND(net_mad,2) AS scenario_net_from_extra_outreach_mad
FROM fid_pilot_decisions ORDER BY net_mad DESC, client_id;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC **Pilot design** | Continue resolving complaints for all clients. Randomly offer additional calls to a subset of future eligible clients. Compare 90-day retention, collections and actual staff costs against usual care. Track six months of collected margin to test the assumed benefit. Historical churn alone cannot measure the impact of calls.

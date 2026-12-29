# Chargeback & Dispute Signals SOP

## Overview
Chargebacks and friendly-fraud disputes are delayed loss indicators. A high fraud risk score does not guarantee a chargeback, and a low risk score does not prevent a legitimate cardholder dispute.

## Common Fraud-Related Dispute Patterns
- **Unauthorized card-not-present (CNP) purchases:** Sudden high-value or digital-goods transactions (`ProductCD` = `C`, `H`, `S`, `R`) with mismatched purchaser (`P_emaildomain`) and recipient (`R_emaildomain`) domains.
- **Billing address anomalies:** Missing or unfamiliar `addr1`/`addr2` values combined with elevated `C1–C14` velocity counters.
- **Repeat merchant targeting:** Multiple transactions sharing card attributes (`card1`, `card2`, `card6`) with rapidly increasing `TransactionAmt` just before a dispute spike.

## Investigator Checks
1. Compare transaction amount against the card's historical average and verify whether `C13`, `C14`, or `V317` appear among top SHAP risk drivers.
2. Check if the card has prior cleared or escalated cases in SQLite.
3. Separate **suspicious pre-dispute signals** from **confirmed chargeback fraud**—never claim a transaction is confirmed fraud without verified issuer or customer confirmation.

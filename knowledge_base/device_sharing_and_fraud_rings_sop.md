# Shared Device & Email Fraud Ring SOP

## Definition
Organized fraud rings reuse infrastructure—such as a single device fingerprint (`DeviceInfo`), billing region (`addr1`), or email domain (`P_emaildomain`, `R_emaildomain`)—across multiple stolen cards or synthetic accounts.

## Graph Cluster Signals
- **High shared-device cardinality:** A single `DeviceInfo` linked to 2+ distinct `card_key` accounts (`device_unique_cards >= 2`).
- **Unusual connected component size:** A transaction sitting inside a tight filtered component (excluding mega-hubs like `gmail.com` or `yahoo.com` with degree > 200) containing multiple flagged alerts.
- **Email domain mismatch:** Purchaser and recipient email domains differ across several linked transactions in the same cluster.

## Important False-Positive Nuance
Shared devices and email domains also occur legitimately in:
- Corporate offices, university dorms, and shared family laptops/tablets.
- Public libraries, cyber cafes, and popular consumer browsers (`Windows`, `iOS Device`, `gmail.com`).

## Investigator Checks
1. Inspect the 2-hop graph cluster summary: focus on *specific* rare `DeviceInfo` or `R_emaildomain` nodes rather than mega-hubs.
2. Review connected transactions' amounts, timestamps, and risk scores before escalating as a potential fraud ring.

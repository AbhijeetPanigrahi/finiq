# Card-Testing & Velocity Anomalies SOP

## Definition
Card testing occurs when fraudsters validate stolen card credentials using rapid, low-to-moderate value transactions before attempting larger purchases.

## Key Signals
- **High short-window count:** Multiple transactions on the same `card_key` within a narrow `TransactionDT` window (hours or same `txn_day`).
- **Round or fractional test amounts:** Small repeated amounts followed by a sharp jump in `TransactionAmt`.
- **Elevated count features:** High `C11`, `C13`, `C14` values or sudden spikes in `V258`/`V91` appearing in SHAP explanations.

## Recommended Action
1. Query recent related transactions for the same `card_key` using read-only SQL sorted by `TransactionDT`.
2. Distinguish legitimate burst buying (e.g., recurring transit, digital app renewals, travel booking) from automated card testing.
3. If velocity exceeds normal card history AND risk tier is `Medium` or `High`, recommend **Step-Up Authentication (3DS / OTP)** or temporary velocity hold rather than an immediate permanent block.

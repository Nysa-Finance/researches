# Introduction

# Lending Vault Optimizer

This folder contains the research and documentation related to the **Lending Vault Optimizer**, a quantitative and algorithmic engine developed by the Nysa Finance team.

The engine is designed to optimize an objective function based on two variables:

1. **APY Maximization**
2. **Minimization of Liquidity Stress Events** typically associated with RWA Markets.

The engine aims to identify the optimal allocation weights across Kamino Lending Markets, maximizing the average APY while minimizing Liquidity Stress risks.

Once the optimal allocation is identified, the engine generates a recommendation for an administrator. Following human verification and approval, the administrator executes the transaction to update the allocation weights across the selected markets.

## Methodology

The optimal portfolio is determined by solving the following objective function:

\[
\boxed{
\max_{\mathbf{w}}
\left[
\sum_i w_i APY_i
-
\lambda \sum_i w_i P(L_{i,t+24h} \leq 0)
\right]
}
\]

Subject to:

\[
\begin{cases}
\sum_i w_i = 1 \\
0 \leq w_i \leq C_i
\end{cases}
\]

Where:

- \(w_i\): Allocation weight assigned to the reserve.
- \(C_i\): Maximum allocation cap for the reserve.
- \(\lambda\): Liquidity risk penalty coefficient.
- \(P(L_{i,t+24h} \leq 0)\): Represents the probability that, over the following 24 hours, the available withdrawable liquidity of the reserve falls below the 70% threshold.

### Additional Hard Constraints

The allocation process is subject to two additional hard constraints:

- **Liquidity Threshold:** The engine does not allocate capital to reserves where the currently available liquidity is already at least 80% of the amount intended to be allocated.
- **Whitelisted Reserves Only:** Recommendations are generated exclusively for Kamino-whitelisted reserves.

### Implementation Workflow

Solving this optimization problem requires dividing the process into three main stages:

1. **Historical Data Extraction and Modeling** (`historical_data.py` and `events.py`)
2. **Parameter Configuration and Optimization** (`model.py`)
3. **Backtesting and Results Analysis** (`backtest_caps.py`)

## Results and Limitations

After running extensive simulations and backtests across millions of combinations of Lambda values and Maximum Deposit Caps, assuming an initial deposit capital of **$300,000**, we identified the following optimal configuration:

| Parameter | Optimal Value |
|---|---:|
| Lambda | 0.03 |
| Deposit Cap | 28% |

### Performance Results

This configuration generates the following results:

| Metric | Result |
|---|---:|
| Average Gross APY | 6.47% |
| Average Instantly Withdrawable Liquidity | 98.02% |
| Lowest Daily Average Liquidity | 68% |
| Predicted Risk | 5.85% |
| Observed Risk | 6.39% |

### Current Assessment and Limitations

At this stage, we consider the model suitable for generating allocation recommendations, which must subsequently undergo human verification before execution.

One of the main limitations of the current implementation is that it does not account for the Interest Rate Model (IRM) curves of individual reserves. Consequently, the actual **Net APY** may be lower than the estimated value, as changes in allocation weights and utilization can affect the realized supply rates.

Further iterations may incorporate IRM dynamics to improve the accuracy of APY projections and make the optimization process more representative of real market conditions.

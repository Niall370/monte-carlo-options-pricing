# Monte Carlo Options Pricing and Risk Analysis

A Python project investigating the use of Monte Carlo simulation to price financial derivatives and measure portfolio risk. The main focus is not just obtaining an option price, but understanding the accuracy of the estimate and how it can be improved without increasing the number of simulated paths.

The project covers European and arithmetic Asian options, variance reduction, numerical Greeks and short-horizon portfolio risk. All experiments use simulated data and fixed random seeds.

## 1. European option pricing

The underlying asset is modelled using geometric Brownian motion. Under the risk-neutral measure,

$$
dS_t=(r-q)S_t\,dt+\sigma S_t\,dW_t.
$$

Here, $r$ is the risk-free interest rate, $q$ is the continuous dividend yield, $\sigma$ is annualised volatility and $W_t$ is a Brownian motion.

The exact terminal solution is

$$
S_T=S_0\exp\left[\left(r-q-\frac{\sigma^2}{2}\right)T+\sigma\sqrt{T}Z\right],
\qquad Z\sim N(0,1).
$$

For a European call with strike $K$, the discounted payoff is $Y=e^{-rT}\max(S_T-K,0)$. Its price is estimated by simulating $N$ independent terminal prices and calculating

$$
\widehat{C}=\frac{1}{N}\sum_{i=1}^{N}Y_i,\qquad
\operatorname{SE}(\widehat{C})=\frac{s_Y}{\sqrt{N}}.
$$

An approximate 95% confidence interval is $\widehat{C}\pm1.96\operatorname{SE}(\widehat{C})$. Put prices are calculated using the payoff $\max(K-S_T,0)$.

Since an analytical solution exists for European options under this model, the Black–Scholes formula provides a benchmark for assessing simulation error:

$$
C=S_0e^{-qT}\Phi(d_1)-Ke^{-rT}\Phi(d_2),\qquad
d_1=\frac{\ln(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt{T}},
\quad d_2=d_1-\sigma\sqrt{T}.
$$

### Variance reduction

Two methods are implemented to reduce sampling error.

- **Antithetic variates:** for each normal draw $Z$, a second path is generated using $-Z$. Averaging the paired payoffs can reduce variance because the payoffs tend to be negatively correlated.
- **Control variates:** use a correlated variable $X$ with known expectation. For European options, $X=e^{-rT}S_T$ and $E[X]=S_0e^{-qT}$.

The control variate estimator is based on

$$
Y^{*}=Y-\beta(X-E[X]),\qquad
\beta^{*}=\frac{\operatorname{Cov}(Y,X)}{\operatorname{Var}(X)}.
$$

The coefficient is estimated using a separate pilot sample (10% of the total path budget), which is excluded from the final estimate. This avoids reusing data to fit the control coefficient and estimate the price. With antithetic sampling, each pair average is treated as one independent observation when calculating the standard error.

### Results

The main European experiment uses $S_0=K=100$, $T=1$, $r=4\%$, $q=0$ and $\sigma=20\%$.

| Method (100,000 paths) | Call price | Standard error |
|---|---:|---:|
| Black–Scholes | 9.9251 | — |
| Plain Monte Carlo | 10.0364 | 0.0459 |
| Antithetic | 9.9636 | 0.0334 |
| Control variate | 9.9266 | 0.0192 |
| Antithetic + control | 9.8991 | 0.0098 |

One simulation can be misleading: even the lowest-standard-error estimate can miss the analytical price. The comparison therefore uses 48 independent trials at each of four path budgets, calculating root mean squared error (RMSE) against Black–Scholes.

![Monte Carlo convergence and error comparison](outputs/convergence.png)

At 64,000 paths, combining both techniques reduces empirical RMSE from **0.0538 to 0.0109**, an improvement of approximately 80% at the same path budget. The convergence curves are consistent with the expected $O(N^{-1/2})$ sampling error rate.

The combined estimator's 95% intervals contained the analytical price in 45 of 48 trials at that budget. This is a finite-sample coverage check rather than proof of exact 95% coverage.

## 2. Arithmetic Asian options

An Asian option depends on the average asset price over several observation dates, so simulating the terminal price alone is not sufficient.

For an arithmetic-average call with $m$ equally spaced monitoring dates,

$$
A=\frac{1}{m}\sum_{j=1}^{m}S_{t_j},\qquad
C_A=e^{-rT}E_Q[\max(A-K,0)].
$$

The code simulates the price at each monitoring date using exact GBM increments, rather than an Euler approximation. The initial price is not included in the average.

The arithmetic average does not have a simple lognormal distribution. Instead, the geometric average is used as a control variate:

$$
G=\left(\prod_{j=1}^{m}S_{t_j}\right)^{1/m}.
$$

Since $\log G$ is a linear combination of normally distributed log prices, it is normal. For $t_j=jT/m$, its variance is

$$
\operatorname{Var}(\log G)=
\sigma^2T\frac{(m+1)(2m+1)}{6m^2}.
$$

This gives an analytical geometric Asian price, using the same monitoring dates, which can be used as the known control expectation.

![Asian option estimates and confidence intervals](outputs/asian_pricing.png)

Using 52 monitoring dates and 60,000 paths, the control variate estimate is **5.6046**, with a 95% confidence interval of **[5.6028, 5.6064]**. The estimated standard error falls from 0.03258 to 0.00092. The geometric and arithmetic payoffs are highly correlated in this example, which explains the large improvement. The squared standard-error ratio is approximately 1,256; it is a precision measure, not a measured runtime speedup.

## 3. Numerical Greeks

Greeks describe how an option's value changes with its inputs. Delta, gamma and vega are estimated using central finite differences and compared with analytical Black–Scholes Greeks.

For example, the delta estimate is

$$
\Delta\approx\frac{V(S_0+h)-V(S_0-h)}{2h}.
$$

The same normal draws are reused for the upward and downward perturbations (common random numbers). This reduces noise in the difference. Gamma uses the second central difference and vega uses a volatility bump. Standard errors are calculated from the pathwise differences; they do not capture finite-difference bias.

| Greek | Monte Carlo | Black–Scholes |
|---|---:|---:|
| Delta | 0.61814 | 0.61791 |
| Gamma | 0.01900 | 0.01907 |
| Vega | 38.02111 | 38.13878 |

Vega is reported per unit change in volatility (divide by 100 for a one-percentage-point change).

## 4. Portfolio risk

The risk experiment uses a hypothetical short-option portfolio on a single non-dividend-paying stock:

- Short 100 units of a call with strike 100.
- Short 60 units of a put with strike 95.
- Both mature in 6 months. Initial spot is 100 and annual volatility is 25%.

For risk measurement, 200,000 spot scenarios are simulated over a 10-trading-day horizon using a specified physical-measure drift of 6%, rather than the risk-neutral drift used for pricing. The drift is an assumption, not a forecast or fitted parameter.

Each scenario is fully repriced under Black–Scholes with the remaining time to maturity. Loss is defined as $L=-\mathrm{P\&L}$. Value at Risk (VaR) is the corresponding loss quantile, and Expected Shortfall (ES) averages the worst tail probability mass. ES captures the size of losses beyond VaR.

The portfolio has an initial delta of approximately -39.30, so buying 39.30 shares creates a static delta hedge. The stock position is financed at the risk-free rate and is not rebalanced during the horizon. Option P&L is the change in mark-to-market value; premium reinvestment is not modelled.

![Portfolio P&L and 99% tail risk](outputs/portfolio_risk.png)

| Strategy | 95% VaR | 95% ES | 99% VaR | 99% ES |
|---|---:|---:|---:|---:|
| Unhedged | 411.83 | 573.65 | 675.19 | 823.28 |
| Delta hedged | 122.80 | 194.22 | 237.14 | 308.80 |
| Hedged (Taylor approximation) | 122.60 | 200.76 | 246.53 | 332.62 |

All values are in currency units. The hedge reduces 99% VaR by about 65% in this experiment, but it does not remove gamma or vega risk.

The Taylor approximation includes delta, gamma and calendar-time theta:

$$
\Delta V\approx\Delta\,\Delta S+\frac12\Gamma(\Delta S)^2+\Theta\,\Delta t.
$$

The hedged approximation has a scenario-wise P&L RMSE of 8.59 relative to full repricing, and overestimates 99% ES by 23.81. This illustrates why local Greek approximations should be checked against full repricing, particularly in the tails.

### Stress testing

The portfolio is also repriced under simultaneous instantaneous spot and volatility shocks. These scenarios do not assume any probability distribution.

![Spot and volatility stress test](outputs/stress_test.png)

The negative gamma and vega exposures explain why substantial spot moves and volatility increases can still produce losses after delta hedging.

## 5. Running the project

Python 3.11 or newer is recommended. The experiments were tested with Python 3.12.

From the project directory:

```bash
python -m pip install -r requirements.txt
python run_analysis.py
python -m unittest discover -s tests -v
```

On Windows, if `python` is not recognised, try `py -3.12` instead (if Python 3.12 is installed).

To change the random seed and keep the original output files:

```bash
python run_analysis.py --seed 123 --output experiments/seed_123
```

The default seed is 2026. All figures and CSV files in `outputs/` are generated automatically by the analysis script. The numbers above report the default run.

For a quick individual pricing experiment:

```python
from pricing import Option, black_scholes, price_european

option = Option(spot=100, strike=110, maturity=0.5,
                rate=0.04, volatility=0.25, kind="call")

result = price_european(option, paths=100_000, seed=42,
                        method="antithetic_control")

print("Monte Carlo:", result.value)
print("Black-Scholes:", black_scholes(option))
print("95% CI:", result.confidence_interval)
```

## 6. Repository structure

```text
pricing.py         Black–Scholes, Monte Carlo estimators and Greeks
risk.py            Portfolio revaluation, scenario simulation, VaR and ES
run_analysis.py    Reproducible experiments and plotting
tests/             Analytical, numerical and risk validation (25 tests)
outputs/           Generated charts and CSV results
requirements.txt   Python dependencies
```

The tests cover known Black–Scholes prices, put-call parity, no-arbitrage bounds, numerical Greeks, risk-neutral expectations, antithetic standard errors, path budgets, Asian pricing identities and empirical tail-risk calculations.

## Limitations and further work

- GBM assumes constant volatility and continuous lognormal price dynamics. It cannot represent volatility clustering, jumps or implied volatility smiles.
- The model uses a hypothetical portfolio and parameter assumptions, not market-calibrated data or backtested risk forecasts.
- The static hedge ignores transaction costs and discrete rebalancing. The 10-day risk simulation holds volatility constant; volatility shocks are investigated separately.
- Monte Carlo confidence intervals describe sampling uncertainty under the assumed model, not uncertainty about the model itself. The 99% risk estimates are also finite-sample estimates.
- A natural extension would be to calibrate a stochastic volatility model, then compare its pricing and out-of-sample risk estimates with GBM.

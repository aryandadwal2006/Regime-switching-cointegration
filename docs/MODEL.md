# Model specification

## 1. Data-generating process

The first series is an integrated process:

\[
x_t = x_{t-1} + \mu_x + \eta_t,\qquad
\eta_t \sim \mathcal{N}(0,\sigma_x^2).
\]

The latent state \(s_t\) follows a finite-state Markov chain:

\[
P(s_t=j\mid s_{t-1}=i)=p_{ij}.
\]

The cointegrating residual follows a regime-dependent AR(1):

\[
z_t = \phi_{s_t}z_{t-1}+\epsilon_t,\qquad
\epsilon_t\mid s_t=k\sim\mathcal{N}(0,\sigma_k^2).
\]

The second observed series is:

\[
y_t = \alpha+\beta x_t+z_t.
\]

Every regime is constrained to \(|\phi_k|<1\). Under the stated finite-state, ergodic Markov-chain and finite-variance innovation assumptions, the switching residual has a stationary distribution. Consequently, \(x_t\) and \(y_t\) share a common stochastic trend and are cointegrated with vector \((1,-\beta)\).

This is a controlled model. It is not a claim that real asset pairs have constant hedge ratios or regime-switching AR(1) residuals.

## 2. Switching-AR hidden Markov model

Conditional on regime \(k\), the observation density is:

\[
f_k(z_t\mid z_{t-1}) =
\frac{1}{\sqrt{2\pi\sigma_k^2}}
\exp\left(
-\frac{(z_t-\phi_k z_{t-1})^2}{2\sigma_k^2}
\right).
\]

The implementation estimates regime-specific autoregressive coefficients, innovation standard deviations, the transition matrix, and initial regime probabilities.

The Baum-Welch algorithm alternates forward-backward inference and weighted maximum-likelihood updates. The transition matrix is row-stochastic and the AR coefficients are projected into the stationary interval. Regimes are ordered by \(\phi_k\) to make labels deterministic.

Filtered probabilities use observations only through time \(t\). Smoothed probabilities condition on the full sample and are descriptive, not valid real-time trading signals.

## 3. Cointegration tests

The Engle-Granger test uses the cointegration-specific MacKinnon p-values and critical values supplied by statsmodels. Its p-value must not be replaced with the ordinary ADF p-value from an estimated residual regression.

The Johansen implementation reports trace and maximum-eigenvalue statistics, with the 95% critical values. Results depend on deterministic-term and lag specifications.

## 4. Trading diagnostic

The threshold strategy uses a rolling spread z-score. Rolling means and standard deviations are shifted by one observation. A signal formed at time \(t\) is applied to the return from \(t\) to \(t+1\). Transaction costs are charged on changes in executed exposure.

This diagnostic omits exchange queue position, market impact, borrow constraints, funding, and capacity. It is not a production execution simulator.

# The idea

A model gives each observation $x$ a probability or density $f(x \mid \theta)$ that depends on a parameter $\theta$. The Fisher information $I(\theta)$ measures how much one observation says about $\theta$ on average, and it sets a floor under the variance of any unbiased estimate of $\theta$. You need the log-likelihood (the scene "Maximum likelihood") and the variance of an estimate.

# The mathematics

## The score

The score of an observation is the slope of its log-likelihood at the true value $\theta_0$:

$$ s(x) = \frac{\partial}{\partial\theta} \ln f(x \mid \theta) \Big|_{\theta = \theta_0} $$

If $s(x) > 0$, the observation is more probable under a slightly larger $\theta$: it pulls an estimate up. Over observations from the model the pulls balance, $\operatorname{E}[s(X)] = 0$: the average score is the slope of the total probability, 1 at every $\theta$, if slope and total can be swapped. Their variance is the Fisher information:

$$ I(\theta_0) = \operatorname{E}\big[s(X)^2\big] $$

Example: a coin with $p = 0.2$. A head has score $1/p = 5$, a tail $-1/(1 - p) = -1.25$. The average is $0.2 \times 5 - 0.8 \times 1.25 = 0$, and $I = 0.2 \times 25 + 0.8 \times 1.5625 = 6.25$, which is $1/(p(1 - p))$.

## Two faces of one number

The slope of $\operatorname{E}[s] = 0$ in $\theta$ gives the second face:

$$ I(\theta_0) = -\operatorname{E}\Big[\frac{\partial^2}{\partial\theta^2} \ln f(X \mid \theta)\Big] $$

the average downward curvature of the log-likelihood at the truth. A sharp peak: much information. For $n$ independent observations the log-likelihood $\ell$ is a sum, so its curvature at the truth averages $nI$. The curvature of the sample's own $\ell$ at its peak $\hat\theta$, the observed information $J = -\ell''(\hat\theta)$, estimates $nI$, and $1/\sqrt J$ the standard error.

Both identities can fail when the values $x$ can take depend on $\theta$: for the uniform from 0 to $\theta$ every score is $-1/\theta$, not 0 on average.

## The limit

If $\hat\theta$ is unbiased (its average over samples is $\theta$, whatever $\theta$ is), then

$$ \operatorname{Var}(\hat\theta) \ge \frac{1}{n I(\theta)} $$

when $\ln f$ is smooth in $\theta$ and the range of $x$ does not depend on $\theta$. The reason: an unbiased estimate must move with $\theta$, which makes its covariance with the total score exactly 1, and a covariance is at most the product of the two spreads. For a smooth enough model the maximum-likelihood estimate reaches the limit as $n$ grows: $\sqrt n\,(\hat\theta - \theta)$ tends to a bell of variance $1/I$. For a bell's centre the median's variance tends to $\pi/2$ times the limit; for a Cauchy's centre, to $\pi^2/8$ times it. For the uniform, where the conditions fail, $(n + 1)/n$ times the largest value has variance $\theta^2/(n(n + 2))$, which shrinks like $1/n^2$.

## Rulers and distances

In another parameter $\varphi$, the information is multiplied by the square of the rate of change:

$$ I_\varphi = I_\theta \left(\frac{d\theta}{d\varphi}\right)^2 $$

For the coin, in the log-odds $\eta = \ln(p/(1 - p))$ it is $p(1 - p)$, and in $\varphi = \arcsin\sqrt p$ it is 4 at every $p$. And $I$ is how fast neighbouring models grow apart: the Kullback–Leibler divergence from $\theta$ to $\theta + \delta$ is about $\tfrac12 I \delta^2$ for small $\delta$. For the coin at $p = 0.2$ and $\delta = 0.1$ it is 0.0257, against $\tfrac12 \times 6.25 \times 0.01 = 0.031$.

# In the picture

- The story: the model at the truth (green) and the observations (cyan); below, each one's score as an arrow, and the scores piled sideways, their mean and spread (yellow) against 0 and $\pm\sqrt I$ (green).
- Curvature: the log-likelihood $\ell$ (white) from its peak $\hat\theta$ (yellow), the parabola with curvature $J$ (orange); below, the averages of $s^2$ (cyan) and of the curvature (orange) coming to $I$.
- The limit: piles of $\sqrt n\,(\hat\theta - \theta)$ for each estimate against the bell of variance $1/I$ (green), and each variance divided by the limit.
- Rulers, distance, two unknowns: coins on three scales; the divergence against $\tfrac12 I\delta^2$; estimates of a bell's $(\mu, \sigma)$ in the ellipse of $I^{-1}$.

> Try first "the score balances at the truth", then "mean against median".

see: likelihood, estimators, expfamily, entropy

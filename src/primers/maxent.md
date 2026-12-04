# The idea

Suppose only a few facts are known about a random quantity, such as its range or average. Many distributions agree with them. The principle of maximum entropy picks the one with the largest entropy: the one that assumes nothing beyond the facts. This scene shows that its answer has one form, and that the named distributions are its answers. It builds on entropy and Lagrange multipliers.

# The mathematics

## Entropy

For chances $p_k$, the entropy in nats (natural logarithms) is

$$ H(p) = -\sum_k p_k \ln p_k $$

It is 0 when one outcome is certain, and largest when all are equally likely: $\ln 6 = 1.792$ for a die. For a density $f$ it is $-\int f \ln f \, dx$.

## One multiplier for each fact

Suppose the average of some function $T$ of the outcome is known: $\sum_k p_k T(k) = t$. At the highest point of $H$ among the chances that keep this and add up to 1, the slope of $H$ in each $p_k$, $-\ln p_k - 1$, is a combination of the constraints' slopes, 1 and $T(k)$ (the Lagrange condition). So $\ln p_k = c + \lambda T(k)$:

$$ p_k = \frac{e^{\lambda T(k)}}{Z}, \qquad Z = \sum_j e^{\lambda T(j)} $$

with the multiplier $\lambda$ set so that the average is $t$. With several facts there is one multiplier each, $p \propto e^{\lambda_1 T_1 + \lambda_2 T_2 + \cdots}$: the exponential family, with the facts as its statistics.

No other $q$ with the same average does better: $-\sum q_k \ln p_k = \ln Z - \lambda t$, as for $p$ itself, and that is $H(p)$. So

$$ H(p) - H(q) = \sum_k q_k \ln \frac{q_k}{p_k} = D(q \,\|\, p) \ge 0 $$

the Kullback–Leibler divergence, 0 only when $q = p$.

Example: a die whose average roll is 4.5, so $T(k) = k$. Then $\lambda = 0.371$, and each face is $e^{0.371} = 1.449$ times as likely as the one below it:

$$ p = (0.054,\ 0.079,\ 0.114,\ 0.165,\ 0.240,\ 0.347) $$

They add up to 1 and average 4.5 (to rounding); their entropy is 1.614 nats.

## The named laws

The same rule, for densities:

- a range, nothing else: $f$ constant, the uniform;
- $x \ge 0$ with a known mean: $f \propto e^{\lambda x}$, the exponential;
- a known $E[x]$ and $E[x^2]$: $e^{\lambda_1 x + \lambda_2 x^2}$, the normal;
- $x > 0$ with $E[x]$ and $E[\ln x]$: $x^{\lambda_1} e^{\lambda_2 x}$, the gamma;
- $0 < x < 1$ with $E[\ln x]$ and $E[\ln(1 - x)]$: $x^{\lambda_1} (1 - x)^{\lambda_2}$, the beta;
- a known $E[|x|]$: $e^{\lambda |x|}$, the Laplace;
- counts $0, 1, 2, \ldots$ with a known mean: $r^k$, the geometric.

## Why believe it: counting

Throw $n$ balls into six boxes. The shares $p_k$ come about in $n! / \prod_k (n p_k)!$ ways, roughly $e^{n H(p)}$. Among the throws whose average box number is 4.5, the shares of largest $H$ have overwhelmingly the most ways, so for large $n$ a kept throw nearly always looks like them. Such throws are rare: their chance shrinks roughly like $e^{-nD}$, with $D = \ln 6 - 1.614 = 0.178$.

## Units and the base

Measuring $x$ in units ten times smaller adds $\ln 10$ to every density's entropy, which changes no ranking; measuring in $\ln x$ can change the winner. So the rule needs a base $h$, what counts as knowing nothing: maximise $-\sum p \ln(p/h)$, and the answer is $p \propto h \, e^{\lambda \cdot T}$. For counts with $h = 1/k!$ and a known mean, that is the Poisson, not the geometric. The base is an assumption like the facts: the principle is a rule for choosing, not a law of nature. With energy as the statistic it is physics' Boltzmann distribution, $e^{-\beta E}$.

# In the picture

- Yellow: the distribution being climbed, and its entropy and log.
- Green: the answer; on the log chart, $c + \lambda \cdot T(x)$, a straight line for one statistic $T(x) = x$.
- Purple: the facts, pink while they are broken.
- Orange: rivals with the same facts, and their entropies.
- Counting: cyan, kept throws; yellow, their average.

> Try first "an average of 4.5": the dots of the log chart line up.

see: entropy, lagrange, expfamily, exponential

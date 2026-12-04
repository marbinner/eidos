# The idea

A die with three outcomes, not necessarily equally likely, is described by three chances that add up to 1: a categorical distribution. Roll it $n$ times and count each outcome, and the three counts together follow the multinomial distribution. A die can itself be chosen at random: a distribution over lists of chances is a Dirichlet. All three live in one picture, a triangle of lists of three chances. It builds on the binomial, and on priors and posteriors.

# The mathematics

## Three chances as a point

Write the chances $p_1, p_2, p_3$: each at least 0, and $p_1 + p_2 + p_3 = 1$. In a triangle with equal sides, the heights of any point inside above the three sides add up to the triangle's height. So exactly one point has height $p_i$ times the full height above the side facing corner $i$. Corner $i$ is outcome $i$ every time; the centre is a fair die. Other distances are not chances.

## The multinomial

Rolls are independent, so one order of rolls with counts $x_1, x_2, x_3$ has chance $p_1^{x_1} p_2^{x_2} p_3^{x_3}$; the fraction counts the orders:

$$ P(x_1, x_2, x_3) = \frac{n!}{x_1!\,x_2!\,x_3!}\, p_1^{x_1} p_2^{x_2} p_3^{x_3} $$

Example: 4 rolls of the die $(0.5, 0.3, 0.2)$. The counts $(2, 1, 1)$ come in $4!/(2!\,1!\,1!) = 12$ orders, each of chance $0.5^2 \times 0.3 \times 0.2 = 0.015$, so together $0.18$.

Each count alone is binomial$(n, p_i)$, with mean $n p_i$ and variance $n p_i (1 - p_i)$. Two counts share the rolls, and one roll cannot be both outcomes, so

$$ \operatorname{cov}(x_i, x_j) = -n p_i p_j \quad \text{for } i \ne j $$

Merging two outcomes gives a multinomial again, their chances added; with two left, the binomial.

## Pearson's sum and the bell

$$ X^2 = \sum_i \frac{(x_i - n p_i)^2}{n p_i} $$

Each squared miss has mean $n p_i (1 - p_i)$, so each term has mean $1 - p_i$, and $X^2$ has mean exactly $3 - 1 = 2$, whatever $n$ is. For many rolls the counts are close to a bell, and $X^2$ close to the chi-square curve with 2 degrees of freedom; in the triangle, the samples with $X^2 = c$ lie on an ellipse (when no chance is 0). The curve is an approximation: for 60 rolls of a fair die, summed over every table, the chance of $X^2 > 5.99$ is 5.4 %, not the curve's 5 %.

## The Dirichlet

A Dirichlet with numbers $\alpha_1, \alpha_2, \alpha_3 > 0$ has density

$$ f(p) \propto p_1^{\alpha_1 - 1} p_2^{\alpha_2 - 1} p_3^{\alpha_3 - 1} $$

Its mean is $\alpha_i / \alpha_0$, with $\alpha_0 = \alpha_1 + \alpha_2 + \alpha_3$; the larger $\alpha_0$, the more tightly it holds to that mean. All $\alpha_i = 1$ is flat, all large a peak, all below 1 piles the dice at the corners and edges. To draw one, divide three independent gamma numbers of shapes $\alpha_i$ and rate 1 by their sum. One chance alone is $\mathrm{Beta}(\alpha_i, \alpha_0 - \alpha_i)$.

## Updating a belief

Multiply a Dirichlet prior by the chance of the rolls, $p_1^{x_1} p_2^{x_2} p_3^{x_3}$, and the powers add: the posterior is Dirichlet$(\alpha_i + x_i)$. Its mean, $(\alpha_i + x_i)/(\alpha_0 + n)$, treats the prior as $\alpha_i$ imagined rolls of each outcome. In the scene, $\mathrm{Dir}(2, 2, 2)$ and the counts $(56, 25, 19)$ give $\mathrm{Dir}(58, 27, 21)$, with mean $(0.55, 0.25, 0.20)$.

# In the picture

- The green dot is the die; its dashed drops onto the sides are $p_1$, $p_2$, $p_3$.
- Cyan dots are samples of $n$ rolls at their shares $x_i / n$; pink ones have $X^2$ beyond the chi-square curve's 5 % point, outside the green ellipse.
- The charts: the newest sample's counts, means $n p_i$ in green; two counts against each other; one count against its binomial; $X^2$ against the orange chi-square curve.
- A Dirichlet: its density shaded, a green line holding 90 % of it, and dice drawn from it.
- A belief: the prior's 90 % line in purple, the posterior in yellow.

> Try first "a fair die, in pairs of faces": the first sample's shares wander in from a corner, then the cloud fills the green ellipse.

see: bernoulli, chisquare, beta, conjugate

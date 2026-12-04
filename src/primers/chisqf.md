# The idea

Square independent standard normal numbers and add them: the total follows the chi-square distribution. It is the squared length of a random point; its degrees of freedom count the directions that point can move in, which is why a sample's variance divides by $n - 1$. The $F$ distribution, of the ratio of two such sums, compares two estimates of one variance. You need only the normal distribution and Pythagoras.

# The mathematics

## A sum of squares

For independent standard normal numbers $Z_1, \ldots, Z_\nu$ (mean 0, variance 1),

$$ \chi^2_\nu = Z_1^2 + Z_2^2 + \cdots + Z_\nu^2 $$

has the chi-square distribution with $\nu$ degrees of freedom. Each square has mean 1 and variance $E[Z^4] - 1 = 3 - 1 = 2$, so the sum has mean $\nu$ and variance $2\nu$; its skewness is $\sqrt{8/\nu}$. It is the gamma with shape $\nu/2$ and rate $1/2$, and independent chi-squares add, their degrees adding. By Pythagoras the sum is the squared distance of the point $(Z_1, \ldots, Z_\nu)$ from the centre; for $\nu = 2$ it is exponential with mean 2.

## Why one degree is lost

Take $n$ independent values $x_i$ from a bell of mean $\mu$ and spread $\sigma$: $\sum (x_i - \mu)^2/\sigma^2$ is chi-square with $n$. From the sample's own mean $\bar x$ the sum is smaller:

$$ \sum (x_i - \mu)^2 = \sum (x_i - \bar x)^2 + n(\bar x - \mu)^2 $$

The distances $x_i - \bar x$ add up to 0, so their point lies in a flat space of $n - 1$ dimensions; the last piece is at right angles to it, along $(1, \ldots, 1)$, and the identity is Pythagoras. A standard normal point looks the same from every direction, so its shadow in a flat space of $d$ dimensions through the centre has a squared length that is chi-square with $d$, and shadows in perpendicular spaces are independent. So $(n - 1)s^2/\sigma^2 = \sum (x_i - \bar x)^2/\sigma^2$ is chi-square with $n - 1$.

Example: $x = (3, 5, 7)$, $\mu = 4$. From $\mu$: $1 + 1 + 9 = 11$. From $\bar x = 5$: $4 + 0 + 4 = 8$. The mean's piece: $3 \times 1^2 = 3$, and $8 + 3 = 11$.

With $q_{2.5}$ and $q_{97.5}$ the chi-square's points with 2.5 % below and above, $\sigma^2$ lies between $(n - 1)s^2/q_{97.5}$ and $(n - 1)s^2/q_{2.5}$ in 95 % of bell-shaped samples: for $n = 10$ and $s^2 = 2$, from $18/19.02 = 0.95$ to $18/2.70 = 6.67$.

## The $F$ ratio

$$ F = \frac{\chi^2_{d_1} / d_1}{\chi^2_{d_2} / d_2} $$

with the two chi-squares independent. Two samples from one bell give $s_1^2/s_2^2$ of this form, $\sigma^2$ cancelling: near 1, its spread set by $d_1$ and $d_2$. Turned over, $1/F$ is $F$ with $d_2$ and $d_1$. A $t$ with $\nu$ degrees of freedom, squared, is $F$ with 1 and $\nu$. As $d_2$ grows, $F$ tends to $\chi^2_{d_1}/d_1$.

## Exact, and only nearly

All of this needs bell-shaped data. For a shape with a fourth moment and excess kurtosis $\kappa$, $\operatorname{var}(s^2) = \sigma^4 \left(2/(n - 1) + \kappa/n\right)$: the $\kappa$ part shrinks no faster than the rest, so for $\kappa > 0$ the limits for $\sigma^2$ are too narrow for large $n$. A table's $\sum (O - E)^2/E$, and twice a difference of log-likelihoods, are close to chi-square when the hypothesis is true and every expected count is large.

# In the picture

- Cyan: the values and the pile; green: the exact curve and $\mu$; yellow: $\bar x$, $s^2$, the newest sum.
- A row lays one draw's squares end to end; measured from $\bar x$, the orange piece is $n(\bar x - \mu)^2$.
- For three values, the point in space; from $\bar x$ it drops into the plane $z_1 + z_2 + z_3 = 0$.
- Orange, for comparison: the chi-square with $n$, a bell, the limit of $F$.
- Under "close, not exact", purple is the chi-square a test uses, green the exact steps.

> Try first "one degree lost to the mean": the cloud flattens into the plane, and the pile moves under the curve with 2.

see: normal, gamma, studentt, anova

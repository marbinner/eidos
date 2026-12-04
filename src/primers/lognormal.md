# The idea

Some amounts grow by multiplying, like a stake that gains or loses a share of itself each round. Multiply many random factors, each a little above or below 1, and the product has a shape of its own, the log-normal distribution. The scene shows where this shape comes from, why its mean sits above its typical value, and what tells it from look-alikes. You need the normal distribution (the bell curve) and the logarithm.

# The mathematics

## Products become sums

Write a product of $n$ random factors as $X = F_1 F_2 \cdots F_n$. Its logarithm is a sum:

$$ \ln X = \ln F_1 + \ln F_2 + \cdots + \ln F_n $$

If the factors are many, independent, and none dominates, the central limit theorem makes this sum close to normal. So $\ln X$ is close to normal, with some mean $\mu$ and standard deviation $\sigma$, and approximately

$$ X = e^{\mu + \sigma Z} $$

with $Z$ standard normal. That is the log-normal distribution. Its $\mu$ and $\sigma$ belong to $\ln X$, not to $X$. On a logarithmic axis, where equal steps are equal factors, it is a bell; on an ordinary axis it leans, with a long tail to the right. It is never 0 or negative.

## Three centres

Since $e^x$ keeps the order of numbers, half of $X$ lies below $e^\mu$: that is the median. The peak of the density lies lower and the mean higher:

$$ \text{peak} = e^{\mu - \sigma^2}, \quad \text{median} = e^{\mu}, \quad \text{mean} = e^{\mu + \sigma^2/2} $$

The long tail pulls the mean up: the mean divided by the median is $e^{\sigma^2/2}$, which is 1.13 at $\sigma = 0.5$ and 7.39 at $\sigma = 2$. The spread works by factors: 95 % of the values lie between the median divided by $e^{1.96\sigma}$ and the median times $e^{1.96\sigma}$.

For example, with $\mu = 0$ and $\sigma = 1$: the median is $e^0 = 1$, the mean $e^{0.5} = 1.65$, the peak $e^{-1} = 0.37$, and 95 % of the values lie between $1/7.10 = 0.14$ and $7.10$.

## Mean against typical

A bet multiplies a stake by 1.5 or 0.6 each round, with equal chance. The average factor is $(1.5 + 0.6)/2 = 1.05$, so the mean stake after $t$ rounds is $1.05^t$, and it grows. But the factor whose logarithm is the average logarithm is $\sqrt{1.5 \times 0.6} = 0.949$, and after an even number of rounds $t$ the median stake is exactly $(\sqrt{1.5 \times 0.6})^t = 0.9^{t/2}$: it shrinks. After 100 rounds the mean is 131.5 and the median 0.0052. Two thirds of the mean comes from players with 70 wins or more, about 1 in 25 000, whom a crowd of 2 000 seldom contains.

The same trap waits in fitting: if a sample's logarithms have mean $m$ and standard deviation $s$, then $e^m$ estimates the median, not the mean, which needs $e^{m + s^2/2}$.

## Its arithmetic and its tail

Products of independent log-normal numbers, and powers and reciprocals, are log-normal, since their logarithms add or scale; sums are not. Every moment is finite, $E[X^k] = e^{k\mu + k^2\sigma^2/2}$, yet $E[e^{tX}]$ is infinite for every $t > 0$. The chance $P(X > x)$ falls, far out, faster than any power of $x$ and slower than any exponential: on logarithmic axes its curve bends down, but so slowly that over a moderate range it can pass for the straight line of a power law. For small $\sigma$, a gamma with the same mean and variance has nearly the same body and a much thinner tail.

# In the picture

- Cyan: simulated values: products, players, draws.
- Green: the distribution: its curve, mean, peak (a dot), median (dashed) and middle 95 % (shaded).
- Yellow: worked out from the simulated values: their average and median, the fitted $e^m$ and $e^{m + s^2/2}$.
- Orange: a distribution to compare with: the power law, the gamma. Blue: an exponential with the same mean.
- Buttons over the picture switch the view and the value axis, linear or logarithmic.

> Try first "multiply thirty factors", then "on a logarithmic axis", to see the leaning pile become a bell.

see: clt, normal, heavytails, gamma

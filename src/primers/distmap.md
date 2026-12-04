# The idea

The distributions of statistics are not a list of unrelated formulas: nearly every one is made from another by a simple operation. This scene draws them as a map: each box a distribution, each road a way to turn one into another, shown by draws made on the road itself. The roads tell you where a distribution comes from and why its formula looks as it does. You need to know what a distribution, its density and its cumulative curve are.

# The mathematics

## Six kinds of road

- A special case: one family with a parameter set. The gamma of shape $k$ and rate $\lambda$ has density $\lambda^k x^{k-1} e^{-\lambda x} / \Gamma(k)$ for $x > 0$; with $k = 1$ it is $\lambda e^{-\lambda x}$, the exponential.
- A sum, or a count, of independent copies. $n$ Bernoulli tries added give a binomial count; $k$ exponential waits added give a gamma; the squares of $\nu$ standard normal numbers added give a chi-square with $\nu$ degrees of freedom.
- A transformation: a function of one number or of two. If $Z$ is standard normal, $e^{\mu + \sigma Z}$ is log-normal; the ratio of two independent standard normal numbers is Cauchy.
- A limit: as a parameter grows, one law comes ever closer to another.
- A mixture: a parameter is itself drawn at random first. A Poisson count whose mean is drawn from a gamma is negative binomial.
- Conditioning: only draws that meet a condition are kept. Independent Poisson counts, kept when they add up to $n$, are multinomial.

Conventions: the geometric counts the tries up to and including the first success, the negative binomial the failures before the $r$-th success, and the gamma takes a rate $\lambda$ (many books use the scale $1/\lambda$).

## Why a road holds

Most roads follow from a line of algebra. If $U$ is uniform on 0 to 1, then $-\ln U$ is larger than $x$ exactly when $U$ is smaller than $e^{-x}$:

$$ P(-\ln U > x) = P(U < e^{-x}) = e^{-x}, $$

which is the exponential's chance of passing $x$. Two roads often say one thing from two sides. Events whose waits are independent exponentials of rate 1 come in a Poisson stream, and the second event comes by time 1 exactly when at least two events do. So the gamma of shape 2 is below 1 with chance

$$ 1 - P(N = 0) - P(N = 1) = 1 - e^{-1} - e^{-1} = 0.264, $$

with $N$ the Poisson count of mean 1. You can check it against the gamma's own cumulative curve, $1 - e^{-x}(1 + x)$ at $x = 1$.

## How close: the largest gap

Draws are compared with a law by the largest vertical distance between two cumulative curves,

$$ D = \max_x \, |F(x) - G(x)|. $$

No interval's chance differs between the two by more than $2D$. On an exact road the draws' $D$ is sampling error alone: for $n = 2000$ draws from a continuous law itself, $D$ passes $1.358/\sqrt{n} \approx 0.030$ only one time in twenty, and for a count it passes it less often. On a limit, $D$ between the two laws themselves shrinks as the parameter grows: the binomial $(n, 3/n)$ against the Poisson $(3)$ is 0.050 apart at $n = 10$ and 0.00045 at $n = 1000$, close to $0.45/n$; the binomial $(n, 0.3)$ against the normal of the same mean and variance, 0.15 and 0.016, close to $0.49/\sqrt{n}$.

# In the picture

- The map: boxes in five regions, each with a small green curve. A badge gives a road's kind: $=$ special case (dotted), $+$ sum, $g$ transformation, $\infty$ limit (dashed), $\sim$ mixture, $\mid$ conditioning.
- The strip: one draw being made by the road's operation.
- The main chart: the draws' histogram (cyan) under the law the road leads to (green), and on a limit the exact law of the draws (orange).
- Below: the cumulative curves with their largest gap (pink); on a limit, the exact gap at each value against the sampling line.

> Try "from a coin to the bell" and walk its four roads with the arrow over the map.

see: distributions, bernoulli, normal, mgf

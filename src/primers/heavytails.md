# The idea

For a bell, a value ten standard deviations from the middle has a chance of about $1.5 \times 10^{-23}$: in practice, never. For a heavy-tailed distribution the far values are rare, but not rare enough to be ignored: they decide the mean, the variance and what a sum looks like. The scene follows two of them, the Cauchy and the Pareto: what their tails do to averages, sums and shares of a total, and how a tail is estimated. It uses the mean, median and variance ("Mean, spread and shape") and running averages ("The law of large numbers").

# The mathematics

## The spinner and the Cauchy

A needle at distance 1 from a wall stops at an angle $\theta$ from the perpendicular, every angle between $-90^\circ$ and $90^\circ$ equally likely. Its line meets the wall at $x = \tan\theta$. Since $X \le x$ exactly when $\theta \le \arctan x$,

$$ P(X \le x) = \frac{1}{2} + \frac{\arctan x}{\pi}, \qquad f(x) = \frac{1}{\pi(1 + x^2)} $$

This is the Cauchy density. Its quartiles are $\pm 1$ (the angles $\pm 45^\circ$), and it looks like a bell, but angles near $\pm 90^\circ$ throw $x$ very far: $P(|X| > 8) = \tfrac{2}{\pi}\arctan\tfrac{1}{8} \approx 0.079$. A bell with the same quartiles has standard deviation $1/0.674 \approx 1.48$ and puts less than one value in ten million beyond 8.

It has no mean: far out $|x| f(x)$ is about $1/(\pi |x|)$, and the area under $1/x$ grows like $\ln x$ without end. The average of $n$ independent Cauchy numbers is a Cauchy number with the same quartiles: averaging a thousand tells no more than one. The median does settle: for large $n$ the middle half of the medians of $n$ draws is about $2.1/\sqrt{n}$ wide.

## The Pareto and its straight line

The Pareto from $x_m = 1$ has

$$ P(X > x) = x^{-\alpha} \quad \text{for } x \ge 1 $$

so $\log P(X > x) = -\alpha \log x$: on logarithmic axes, a straight line of slope $-\alpha$. Its mean is $\alpha/(\alpha - 1)$ if $\alpha > 1$, and does not exist otherwise; its variance is finite only if $\alpha > 2$.

Example: with $\alpha = 1.5$ the mean is $1.5/0.5 = 3$, the median $2^{1/1.5} \approx 1.59$, and $P(X > 100) = 100^{-1.5} = 0.001$. For the exponential of mean 1, $e^{-100} \approx 3.7 \times 10^{-44}$.

Given that $X > c \ge 1$, the chance of exceeding $x \ge c$ is $(x/c)^{-\alpha}$: a Pareto again, from $c$, with the same $\alpha$. So for $\alpha > 1$ the expected value given $X > c$ is $c\,\alpha/(\alpha - 1)$, and the further a value has gone, the further it is expected to go. An exponential of mean 1 is expected to go 1 further whatever it has passed; the size $|Z|$ of a bell number, less and less.

## A few hold most

For $\alpha > 1$, the largest share $p$ of the distribution's values holds $p^{1 - 1/\alpha}$ of its total. With $\alpha = 1.16$ the largest fifth holds $0.2^{0.14} \approx 0.80$ of it (in samples of 1 000, typically 0.72); for an exponential, $p(1 - \ln p)$, or 0.52.

The central limit theorem needs a finite variance, and the scene's sums for $\alpha = 1.5$ do not pile into a bell: they lean, with a long right tail.

## Estimating $\alpha$

For values $x_1, \dots, x_n$ above 1 the log-likelihood is $n \ln\alpha - (\alpha + 1)\sum \ln x_i$, largest at

$$ \hat\alpha = \frac{n}{\sum_{i=1}^{n} \ln x_i} $$

A line fitted through the sample's dots on logarithmic axes also gives an $\alpha$, with larger errors. And a straight-looking stretch is no proof of a power: a log-normal's tail can look nearly as straight.

# In the picture

- The needle, its hits falling into the bars (cyan), the Cauchy's density (green) and the bell with the same quartiles (purple).
- $P(X > x)$ on logarithmic axes; the green dot sets $\alpha$.
- Below them: running means (yellow) and medians (orange); in the sums, the largest value pink.

> Try first "the spinner", and watch the running mean jump each time a hit lands far out.

see: moments, lln, clt, lognormal

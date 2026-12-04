# The idea

Some events come one at a time and at random: the Poisson distribution is a common model for the clicks of a counter near a weak radioactive source, or for misprints in a long text. If such events come at a steady average rate, each unaware of the others, the number that fall in a stretch of time follows one law. The scene runs such a stream, cuts it into windows and counts each. It helps to know what a probability distribution, a mean and a variance are.

# The mathematics

## The formula

A stream has a rate $\lambda$: on average $\lambda$ events a unit of time. In a window of length $t$ the mean count is $\mu = \lambda t$, and the chance of exactly $k$ events is

$$ P(X = k) = e^{-\mu}\,\frac{\mu^k}{k!}, \qquad k = 0, 1, 2, \ldots $$

To see where it comes from, cut the window into $n$ thin slices, and let each slice hold an event with chance $\mu/n$, independently of the others. The count is then binomial:

$$ P(X = k) = \binom{n}{k} \left(\frac{\mu}{n}\right)^k \left(1 - \frac{\mu}{n}\right)^{n-k} $$

As the slices get finer, $\binom{n}{k}/n^k$ tends to $1/k!$, $(1 - \mu/n)^n$ to $e^{-\mu}$, and $(1 - \mu/n)^{-k}$ to 1, and the binomial becomes the Poisson.

## One number for the mean and the variance

The mean of the count is $\mu$, and so is its variance: the binomial's variance, $\mu(1 - \mu/n)$, rises to $\mu$ as $n$ grows. So the variance divided by the mean is 1, and over many windows a ratio far from 1 is a sign of another kind of stream.

The most likely count is the whole number at or just below $\mu$. When $\mu$ is whole, $\mu - 1$ and $\mu$ tie, since $P(X = \mu)/P(X = \mu - 1) = \mu/\mu = 1$. The chance of no event at all is $e^{-\mu}$. The lean (skewness) is $1/\sqrt{\mu}$: as $\mu$ grows the bars approach a bell with mean and variance $\mu$.

Example: with $\mu = 4$, the chance of none is $e^{-4} = 0.0183$, and $P(X = 3) = P(X = 4) = e^{-4} \times 4^4/4! = 0.195$.

## Adding, splitting, and why this law

- Two independent streams of rates $\lambda_1$ and $\lambda_2$ on one timeline are one stream of rate $\lambda_1 + \lambda_2$: their counts add to a Poisson count. Given the total $N$, the first count is binomial, $N$ tries with chance $\lambda_1/(\lambda_1 + \lambda_2)$.
- Keep each event with chance $q$, by a coin of its own: the kept events are a stream of rate $q\lambda$, the dropped ones of rate $(1 - q)\lambda$, and the two counts are independent. With a fixed number of events in a window they would be tied.
- The gaps between neighbouring events are exponential, with mean $1/\lambda$.

Why this law and no other: if the counts in windows that do not overlap are independent, the chances of a window's count depend on its length alone (a steady rate), and two events never come at the same instant (and finitely many come in any window), then the count must be Poisson. Each broken stream in the scene drops one condition. Clumps of events at one instant make the variance exceed the mean; a dead time after each event ties neighbouring windows together and makes it fall short; a drifting rate makes it exceed the mean again.

# In the picture

- The timeline: the first windows of the stream, each with its count; the white line is now.
- The green bars are $P(X = k)$ for the stream's $\mu$; the dashed line marks $\mu$ and the bracket one standard deviation, $\sqrt{\mu}$, on either side.
- The narrower cyan bars: the share of the 1000 windows with each count.
- Orange is a second stream (merged, dropped or broken), its marks the law its counts follow; the table sets the sample's mean, variance, their ratio and empty windows beside the law's.

> Try first "a great many tiny chances": the binomial's marks settle on the Poisson's bars as the slices get finer.

see: bernoulli, exponential, geometric, gamma

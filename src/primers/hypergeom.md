# The idea

An urn holds $N$ balls, $K$ of them marked. Draw $n$ of them one at a time without putting any back, and count the marked ones: that count is hypergeometric. Each draw changes what is left, so the draws are not independent, and the count is less spread out than the binomial count that putting each ball back would give. The same counting estimates the fish in a lake and tests a two-by-two table. It helps to know what a binomial count is.

# The mathematics

## Counting the ways

Write $\binom{a}{b}$ for the number of ways to choose $b$ things out of $a$, order not counting. Every set of $n$ balls is as likely to be drawn as every other, so the chance of exactly $k$ marked ones is the number of sets with $k$ marked (choose $k$ of the $K$ marked and $n - k$ of the $N - K$ others) over the number of sets:

$$ P(X = k) = \frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}} $$

Example: $N = 20$, $K = 8$, $n = 10$, $k = 4$. Then $\binom{8}{4} = 70$, $\binom{12}{6} = 924$ and $\binom{20}{10} = 184\,756$, so $P(X = 4) = 70 \times 924 / 184\,756 = 0.350$.

## Mean and spread

Taken on its own, each ball drawn is any of the $N$ with the same chance, so it is marked with chance $p = K/N$. Adding up over the $n$ draws, the mean count is $nK/N$, exactly as for the binomial.

The spread differs. After a marked ball comes out, fewer marked ones are left, so the next is a little less likely to be marked: the draws pull against each other. Working that through gives

$$ \operatorname{Var}(X) = n p (1 - p) \cdot \frac{N - n}{N - 1} $$

the binomial's variance times a factor of at most 1. With one ball drawn the factor is 1; with the whole urn drawn it is 0, since the count is then $K$ for certain. In the example the binomial's variance is $10 \times 0.4 \times 0.6 = 2.4$ and the factor $10/19$, giving 1.26. When the urn is much larger than the sample, the factor is near 1 and the two distributions are close.

## How many fish are in the lake?

Catch $K$ fish, mark them and let them go. Later catch $n$ and find $k$ marked. If the marked fish have mixed in and every fish is as likely to be caught, $k$ follows the formula above with the lake's size $N$ unknown. The likelihood of $N$ is that chance, seen as a function of $N$. Comparing neighbours,

$$ \frac{L(N)}{L(N - 1)} = \frac{(N - K)(N - n)}{N(N - K - n + k)} $$

is at least 1 exactly when $N \le Kn/k$, so the likelihood is largest at the whole number $\hat N$ at or just under $Kn/k$. With $K = 40$, $n = 40$ and $k = 3$, $\hat N = 533$. If $k = 0$ there is no peak: a bigger lake always makes a catch with no marked fish more likely. If marked fish avoid the net, $k$ tends to come out too small and $\hat N$ too large.

## Two-by-two tables

Eight cups of tea, four with the milk poured first; a taster names four as milk first. Sorted by truth and by her answer, the cups make a two-by-two table whose row and column totals are all 4, so one cell, how many she named rightly, settles the whole table. If she is only guessing, that number is hypergeometric with $N = 8$, $K = 4$, $n = 4$: all four right has chance $1/70$. Adding up the chances of the tables at least as lopsided as the one seen is Fisher's exact test.

# In the picture

- Red balls are the marked ones; each round's count flies into the pile.
- Green bars: the hypergeometric. Orange: the binomial. Cyan: the rounds drawn.
- The third chart shows the factor $(N - n)/(N - 1)$, the gap to the binomial, the likelihood of $N$, or the table.

> Try first "draw the whole lot": every round finds the same count, while the orange bars stay spread out.

see: bernoulli, likelihood, chisquare, multinomial

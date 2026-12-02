# The idea

A linear map moves every point of the plane at once, keeping $0$ in place and the lines of a square grid straight, parallel and evenly spaced. It is settled by where it sends two arrows, and those two landing places, side by side, are its matrix. This scene is a bench: set any matrix, and see what the map keeps, what it stretches, which lines stay put, and how it is undone. You need the span primer: walks along arrows.

# The mathematics

## The columns say where everything goes

Write $\hat\imath = (1, 0)$ and $\hat\jmath = (0, 1)$. Every point is a walk along them, $(x, y) = x\hat\imath + y\hat\jmath$, and a linear map keeps walks as walks: sums land on sums, and multiples on multiples. So

$$ A \begin{bmatrix} x \\ y \end{bmatrix} = x \, \textcolor{pink}{A\hat\imath} + y \, \textcolor{green}{A\hat\jmath} $$

The matrix has $A\hat\imath$ as its first column and $A\hat\jmath$ as its second. Example: the scene opens with $A\hat\imath = (1.2, 0.3)$, $A\hat\jmath = (0.8, 1.4)$ and $v = (-0.5, 1.5)$, so

$$ Av = -0.5 \times (1.2,\ 0.3) + 1.5 \times (0.8,\ 1.4) = (0.6,\ 1.95) $$

Any two arrows not along one line settle the map the same way.

## Areas: the determinant

The unit square lands on the parallelogram with sides $A\hat\imath$ and $A\hat\jmath$. Its area, negative when the plane is turned over, is the determinant:

$$ \det A = ad - bc \qquad \text{for} \qquad A = \begin{bmatrix} a & b \\ c & d \end{bmatrix} $$

Every shape's area is multiplied by $|\det A|$. Here $\det A = 1.44$.

## Stretches: singular values

The arrows of length 1, the unit circle, land on an ellipse. Its longest half-axis $\sigma_1$ is the most the map stretches any arrow, its shortest $\sigma_2$ the least: the singular values. The directions $v_1$ and $v_2$ that land on those half-axes are at right angles before the map too. So every map is a stretch along two lines at right angles, followed by a turn or a mirror:

$$ A = QS $$

with $S$ symmetric and $Q$ keeping lengths. Comparing areas, $\sigma_1 \sigma_2 = |\det A|$; here $1.883 \times 0.765 \approx 1.44$.

## Lines that stay put: eigenvectors

An eigenvector is an arrow $e$, not $0$, that stays on its own line: $Ae = \lambda e$. The eigenvalues $\lambda$ are the roots of

$$ \lambda^2 - (\tr A)\,\lambda + \det A = 0 $$

where $\tr A = a + d$. Two real roots give two such lines (the scene opens that way, with $1.8$ and $0.8$). A complex pair gives none: the map turns every direction. One root twice gives a single line as a rule, as for a shear.

## Kinds of map

A map is of a kind when its matrix satisfies an equation:

- $A^\top A = I$: lengths are kept. A rotation if $\det A = 1$, a reflection if $\det A = -1$.
- $A = A^\top$, symmetric: a scaling along two lines at right angles, with no turning.
- $A^2 = A$: a projection, dropping every point onto a line. $A^2 = I$: its own inverse.
- $\det A = 0$, singular: the plane is squashed onto a line; the rank, the dimension of where it lands, is 1.

The scene also says how far a matrix is from the nearest one of each kind: the root of the summed squares of the four differences.

## Undoing a map

If $\det A \ne 0$, exactly one input lands on each point, and the inverse takes it back:

$$ A^{-1} = \frac{1}{ad - bc} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix} $$

If $\det A = 0$, a whole line of inputs lands on $0$, and no input lands on a point off the line the plane is squashed onto.

# In the picture

- The pink and green arrows are $A\hat\imath$ and $A\hat\jmath$: drag their tips, or type numbers.
- The blue grid is the square grid after the map. The yellow shape carries its area, and turns red when the plane is turned over.
- The white dot is $v$, the arrow $Av$.
- The line over the picture says what the map does; the tags under it, what it keeps and the kinds it is of or near. Click one to go.
- "Show" turns layers on: stretch (purple), eigenvectors (orange), undo (cyan), flow (sand).
- In the panel: take the map apart by factors ($LU$, $QR$, eigenvectors), take a multiple of $I$ or $pp^\top$ off, or watch a theorem hold.

> Try first pressing "the identity" and dragging the green tip towards $(1, 1)$: it snaps onto a shear. The square leans but keeps its area, and only the $x$ axis stays on itself.

see: span, linmap3, compose, special

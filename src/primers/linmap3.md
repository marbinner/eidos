# The idea

This is the linear maps bench one dimension up. A $3 \times 3$ matrix moves every point of space, and its three columns say where: they are where the three steps along the axes land, and every other point follows. Set any matrix and see what the map keeps, stretches and leaves in place, and how it is undone. You need the primer on linear maps in the plane.

# The mathematics

## Three columns

Write $e_1$, $e_2$, $e_3$ for one step along $x$, $y$ and $z$. Every point is the walk $x e_1 + y e_2 + z e_3$, and a linear map keeps walks as walks, so

$$ A \begin{bmatrix} x \\ y \\ z \end{bmatrix} = x\,Ae_1 + y\,Ae_2 + z\,Ae_3 $$

The matrix $A$ has $Ae_1$, $Ae_2$ and $Ae_3$ as its three columns. The scene opens with

$$ A = \begin{bmatrix} 1.2 & 0.4 & 0.2 \\ 0.3 & 1 & 0.2 \\ 0 & 0.3 & 1.4 \end{bmatrix} $$

so the far corner $(1, 1, 1)$ of the cube lands on the sum of the columns, $(1.8, 1.5, 1.7)$.

## Volume: the determinant

The unit cube lands on the slanted box with the columns as edges. Its volume is $\det A$, negative when the map turns space inside out, as a mirror does. Every volume is multiplied by $|\det A|$. Here $\det A = 1.458$.

## Stretches: singular values

The arrows of length 1, the unit ball, land on a stretched ball, an ellipsoid, with three half-axes at right angles: the singular values $\sigma_1 \ge \sigma_2 \ge \sigma_3$. The directions $v_1$, $v_2$, $v_3$ that land on the half-axes are at right angles before the map too, so every map is a stretch along three lines at right angles followed by a map that keeps lengths:

$$ A = QS $$

Comparing volumes, $\sigma_1 \sigma_2 \sigma_3 = |\det A|$; here $1.679 \times 1.224 \times 0.710 \approx 1.46$.

## Lines and planes that stay put

An eigenvector is an arrow $e$, not $0$, that stays on its own line: $Ae = \lambda e$. The eigenvalues are the roots of a polynomial of degree 3 in $\lambda$, and such a polynomial always has a real root: every map of space keeps at least one line. The other two roots are real too, or a complex pair, which comes with a plane that the map sends onto itself and turns within itself. The matrix above has three real ones: $1.655$, $1.227$, $0.718$. A rotation is the plainest case: its axis is the line, with $\lambda = 1$, and the plane at right angles to it is turned.

## Kinds of map

- $A^\top A = I$: lengths are kept. A rotation about a line if $\det A = 1$.
- $A = A^\top$, symmetric: a scaling along three lines at right angles, with no turning.
- $A^2 = A$: a projection, dropping every point onto a plane or a line.
- $\det A = 0$, singular: space is squashed onto a plane, a line or a point, whose dimension is the rank.

The scene also says how far a matrix is from the nearest one of each kind.

## Undoing a map

If $\det A \ne 0$, exactly one input lands on each point, and the inverse $A^{-1}$ takes it back. If $\det A = 0$, a line of inputs or more lands on $0$. Example: make the third column the sum of the other two. Then $(1, 1, -1)$ lands on

$$ Ae_1 + Ae_2 - Ae_3 = (0, 0, 0) $$

as does every multiple of it: space is squashed onto the plane of the first two columns.

# In the picture

- The red, green and blue arrows are $Ae_1$, $Ae_2$, $Ae_3$. Drag their tips (they move in the plane that faces you), or type the numbers.
- The blue box is where the unit cube (the faint wire) lands, with its volume; pink when $\det A$ is negative.
- The white dot is $v$, the arrow $Av$.
- The line over the picture says what the map does; the tags under it, what it keeps and the kinds it is of or near. Click one to go.
- "Show" turns layers on: stretch (purple), eigenvectors (orange), undo (cyan), flow (sand).
- In the panel: take the map apart by factors ($LU$, $QR$, eigenvectors), take a multiple of $I$ or $pp^\top$ off it, or watch a theorem hold.

> Try first pressing "the identity", choosing "lengths" under "While dragging, keep", and dragging an arrow tip: every map you make is a rotation, the dashed orange line its axis.

see: linmap2, det, rotations, subspaces

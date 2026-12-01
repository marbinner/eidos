//! A small square matrix taken apart into simpler ones whose product it is: LU (with
//! rows exchanged only where a pivot is 0), LDU, QR, Cholesky's `L Lᵀ`, `L D Lᵀ`, and
//! the columns-times-rows factorisation CR. For the benches on linear maps, which
//! apply the factors one after another: so each factorisation comes as a list of
//! square factors in the order they are written, `A = F₀ F₁ ⋯`, the last applied first.
//!
//! A matrix is an array of its rows, of any size `N` (the benches use 2 and 3).
//!
//! What each list promises (its product is the matrix; each factor is of the kind it
//! is named for) is held by the tests at the foot, for matrices at random and for the
//! awkward ones: singular, with a zero where a pivot should be, not symmetric.

/// A square matrix: its rows.
pub type Sq<const N: usize> = [[f64; N]; N];

pub fn identity<const N: usize>() -> Sq<N> {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}

pub fn mul<const N: usize>(a: &Sq<N>, b: &Sq<N>) -> Sq<N> {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..N).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn transpose<const N: usize>(a: &Sq<N>) -> Sq<N> {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// The size of a matrix: the root of the sum of the squares of its entries.
pub fn size<const N: usize>(a: &Sq<N>) -> f64 {
    a.iter().flatten().map(|x| x * x).sum::<f64>().sqrt()
}

/// How far apart two matrices are: the size of their difference.
pub fn apart<const N: usize>(a: &Sq<N>, b: &Sq<N>) -> f64 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

/// The determinant, by elimination.
pub fn det<const N: usize>(a: &Sq<N>) -> f64 {
    let mut u = *a;
    let mut d = 1.0;
    for k in 0..N {
        let p = (k..N).max_by(|i, j| u[*i][k].abs().total_cmp(&u[*j][k].abs())).unwrap_or(k);
        if u[p][k] == 0.0 {
            return 0.0;
        }
        if p != k {
            u.swap(p, k);
            d = -d;
        }
        d *= u[k][k];
        for i in k + 1..N {
            let mult = u[i][k] / u[k][k];
            for j in k..N {
                u[i][j] -= mult * u[k][j];
            }
        }
    }
    d
}

/// The kind of simple matrix a factor is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// The identity with its rows in another order.
    Exchange,
    /// Lower triangular with ones on the diagonal.
    UnitLower,
    /// Upper triangular with ones on the diagonal.
    UnitUpper,
    Lower,
    Upper,
    Diagonal,
    /// Its columns are at right angles and of length 1.
    Orthogonal,
    /// The rows of CR, with rows of zeros under them to make it square.
    Rows,
    /// The columns of CR, with columns at right angles to them added to make it square.
    Columns,
}

/// A factor: the letter the formula calls it by (in TeX), what kind of matrix it is,
/// and the matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factor<const N: usize> {
    pub name: &'static str,
    pub what: What,
    pub m: Sq<N>,
}

/// The product of the factors, in the order they are written.
pub fn product<const N: usize>(factors: &[Factor<N>]) -> Sq<N> {
    factors.iter().fold(identity(), |p, f| mul(&p, &f.m))
}

/// Why a matrix has no factorisation of some kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum No {
    /// It is not symmetric, and the factorisation is of symmetric matrices.
    NotSymmetric,
    /// It is symmetric but not positive definite.
    NotPositive,
    /// A pivot is 0 where the factorisation must divide by it.
    ZeroPivot,
    /// It is the zero matrix.
    Zero,
}

/// What counts as zero beside a matrix: rounding.
fn tiny<const N: usize>(a: &Sq<N>) -> f64 {
    1e-10 * size(a).max(1.0)
}

/// How far a matrix may be from its transpose and still be taken for symmetric (the
/// benches hold their matrices to single precision, and call a matrix symmetric to
/// this tolerance).
pub const SYMMETRIC: f64 = 1e-4;

/// The matrix made exactly symmetric, if it is symmetric to within [`SYMMETRIC`].
fn symmetric<const N: usize>(a: &Sq<N>) -> Option<Sq<N>> {
    let t = transpose(a);
    (apart(a, &t) <= SYMMETRIC * size(a).max(1.0)).then(|| std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[i][j] + t[i][j]))))
}

/// Elimination: `P A = L U` with `L` lower triangular with ones on its diagonal and `U`
/// upper triangular. Rows are exchanged only where a pivot is 0 and an entry below it
/// is not (as by hand); a column that is 0 from the pivot down is passed over. Returns
/// the order of the rows (row `i` of `P A` is row `order[i]` of `A`), `L` and `U`.
fn eliminate<const N: usize>(a: &Sq<N>) -> ([usize; N], Sq<N>, Sq<N>) {
    let tiny = tiny(a);
    let (mut order, mut l, mut u) = (std::array::from_fn(|i| i), identity::<N>(), *a);
    for k in 0..N {
        if u[k][k].abs() <= tiny {
            let below = (k + 1..N).filter(|r| u[*r][k].abs() > tiny).max_by(|i, j| u[*i][k].abs().total_cmp(&u[*j][k].abs()));
            let Some(r) = below else {
                // (what rounding left in the column is nothing)
                for row in u.iter_mut().skip(k) {
                    row[k] = 0.0;
                }
                continue;
            };
            u.swap(k, r);
            order.swap(k, r);
            // (the multipliers found so far go with their rows)
            for j in 0..k {
                let kept = l[k][j];
                l[k][j] = l[r][j];
                l[r][j] = kept;
            }
        }
        for i in k + 1..N {
            let mult = u[i][k] / u[k][k];
            l[i][k] = mult;
            for j in k..N {
                u[i][j] -= mult * u[k][j];
            }
            u[i][k] = 0.0;
        }
    }
    (order, l, u)
}

/// The exchange of rows as a factor on the left of `L U`: `Pᵀ`, if any rows were
/// exchanged.
fn exchange<const N: usize>(order: [usize; N]) -> Option<Factor<N>> {
    // (row i of P A is row order[i] of A: P has a 1 at (i, order[i]), and Pᵀ at (order[i], i))
    let mut m = [[0.0; N]; N];
    for (i, from) in order.iter().enumerate() {
        m[*from][i] = 1.0;
    }
    (order != std::array::from_fn(|i| i)).then_some(Factor { name: r"P^\top", what: What::Exchange, m })
}

/// `A = L U`, or `A = Pᵀ L U` where rows had to be exchanged: there is always one.
pub fn lu<const N: usize>(a: &Sq<N>) -> Vec<Factor<N>> {
    let (order, l, u) = eliminate(a);
    exchange(order).into_iter().chain([Factor { name: "L", what: What::UnitLower, m: l }, Factor { name: "U", what: What::Upper, m: u }]).collect()
}

/// `A = L D U` (or `Pᵀ L D U`), with ones on the diagonals of both triangles and the
/// pivots in `D`: there is one when no pivot is 0.
pub fn ldu<const N: usize>(a: &Sq<N>) -> Result<Vec<Factor<N>>, No> {
    let (order, l, u) = eliminate(a);
    let tiny = tiny(a);
    if (0..N).any(|k| u[k][k].abs() <= tiny) {
        return Err(No::ZeroPivot);
    }
    let d: Sq<N> = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { u[i][i] } else { 0.0 }));
    let unit: Sq<N> = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { u[i][j] / u[i][i] }));
    Ok(exchange(order)
        .into_iter()
        .chain([
            Factor { name: "L", what: What::UnitLower, m: l },
            Factor { name: "D", what: What::Diagonal, m: d },
            Factor { name: "U", what: What::UnitUpper, m: unit },
        ])
        .collect())
}

/// A vector of length 1 at right angles to all of `others` (which are at right angles
/// to one another and of length 1, and fewer than `N`): the axis that stands furthest
/// out of their span, with what lies in the span taken off.
fn beside<const N: usize>(others: &[[f64; N]]) -> [f64; N] {
    let mut best = ([0.0; N], -1.0);
    for axis in 0..N {
        let mut v: [f64; N] = std::array::from_fn(|i| if i == axis { 1.0 } else { 0.0 });
        for q in others {
            let along: f64 = (0..N).map(|i| q[i] * v[i]).sum();
            for i in 0..N {
                v[i] -= along * q[i];
            }
        }
        let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length > best.1 {
            best = (v.map(|x| x / length.max(1e-300)), length);
        }
    }
    best.0
}

/// Columns at right angles and of length 1 from the columns of `a`, one after another
/// (Gram and Schmidt's way): returns them as the columns of `Q`, and `R` with
/// `A = Q R`. A column that lies in the span of those before it gives a 0 on the
/// diagonal of `R`, and `Q` gets a column at right angles to the rest in its place
/// (the last such one turned so that `Q` does not turn space inside out).
fn orthonormalise<const N: usize>(a: &Sq<N>) -> (Sq<N>, Sq<N>) {
    let tiny = tiny(a);
    let mut q: Vec<[f64; N]> = Vec::with_capacity(N);
    let mut r = [[0.0; N]; N];
    let mut free = Vec::new();
    for j in 0..N {
        let mut v: [f64; N] = std::array::from_fn(|i| a[i][j]);
        for (i, qi) in q.iter().enumerate() {
            let along: f64 = (0..N).map(|k| qi[k] * v[k]).sum();
            r[i][j] = along;
            for k in 0..N {
                v[k] -= along * qi[k];
            }
        }
        let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length > tiny.max(1e-9 * (0..N).map(|i| a[i][j] * a[i][j]).sum::<f64>().sqrt()) {
            r[j][j] = length;
            q.push(v.map(|x| x / length));
        } else {
            free.push(j);
            let column = beside(&q);
            q.push(column);
        }
    }
    let as_matrix = |q: &[[f64; N]]| -> Sq<N> { std::array::from_fn(|i| std::array::from_fn(|j| q[j][i])) };
    if let Some(j) = free.last() {
        if det(&as_matrix(&q)) < 0.0 {
            q[*j] = q[*j].map(|x| -x);
        }
    }
    (as_matrix(&q), r)
}

/// `A = Q R`: `Q` with columns at right angles and of length 1 (it keeps lengths), `R`
/// upper triangular with nothing negative on its diagonal. There is always one.
pub fn qr<const N: usize>(a: &Sq<N>) -> Vec<Factor<N>> {
    let (q, r) = orthonormalise(a);
    vec![Factor { name: "Q", what: What::Orthogonal, m: q }, Factor { name: "R", what: What::Upper, m: r }]
}

/// Cholesky's `A = L Lᵀ`, with `L` lower triangular and positive on its diagonal: for a
/// symmetric matrix that is positive definite, and for no other.
pub fn cholesky<const N: usize>(a: &Sq<N>) -> Result<Vec<Factor<N>>, No> {
    let a = symmetric(a).ok_or(No::NotSymmetric)?;
    let tiny = SYMMETRIC * size(&a).max(1.0);
    let mut l = [[0.0; N]; N];
    for j in 0..N {
        let pivot = a[j][j] - (0..j).map(|k| l[j][k] * l[j][k]).sum::<f64>();
        if pivot <= tiny {
            return Err(No::NotPositive);
        }
        l[j][j] = pivot.sqrt();
        for i in j + 1..N {
            l[i][j] = (a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>()) / l[j][j];
        }
    }
    Ok(vec![Factor { name: "L", what: What::Lower, m: l }, Factor { name: r"L^\top", what: What::Upper, m: transpose(&l) }])
}

/// `A = L D Lᵀ`, with ones on the diagonal of `L`: for a symmetric matrix none of whose
/// pivots (but perhaps the last) is 0.
pub fn ldlt<const N: usize>(a: &Sq<N>) -> Result<Vec<Factor<N>>, No> {
    let a = symmetric(a).ok_or(No::NotSymmetric)?;
    let tiny = tiny(&a);
    let (mut l, mut d) = (identity::<N>(), [[0.0; N]; N]);
    for j in 0..N {
        d[j][j] = a[j][j] - (0..j).map(|k| l[j][k] * l[j][k] * d[k][k]).sum::<f64>();
        if j + 1 < N && d[j][j].abs() <= tiny {
            return Err(No::ZeroPivot);
        }
        for i in j + 1..N {
            l[i][j] = (a[i][j] - (0..j).map(|k| l[i][k] * l[j][k] * d[k][k]).sum::<f64>()) / d[j][j];
        }
    }
    Ok(vec![
        Factor { name: "L", what: What::UnitLower, m: l },
        Factor { name: "D", what: What::Diagonal, m: d },
        Factor { name: r"L^\top", what: What::UnitUpper, m: transpose(&l) },
    ])
}

/// The reduced row echelon form of `a`, and which columns its pivots are in: a pivot
/// is taken where the largest entry of a column, from the current row down, is more
/// than `tiny`.
pub fn rref<const N: usize>(a: &Sq<N>, tiny: f64) -> (Sq<N>, Vec<usize>) {
    let mut r = *a;
    let mut pivots = Vec::new();
    for column in 0..N {
        let row = pivots.len();
        if row == N {
            break;
        }
        let p = (row..N).max_by(|i, j| r[*i][column].abs().total_cmp(&r[*j][column].abs())).unwrap_or(row);
        if r[p][column].abs() <= tiny {
            for line in r.iter_mut().skip(row) {
                line[column] = 0.0;
            }
            continue;
        }
        r.swap(p, row);
        let pivot = r[row][column];
        for x in r[row].iter_mut() {
            *x /= pivot;
        }
        for i in (0..N).filter(|i| *i != row) {
            let mult = r[i][column];
            for j in 0..N {
                r[i][j] -= mult * r[row][j];
            }
            r[i][column] = 0.0;
        }
        r[row][column] = 1.0;
        pivots.push(column);
    }
    (r, pivots)
}

/// Columns times rows, `A = C R`: `C` holds the columns of `A` that are not
/// combinations of the columns before them (as many as the rank, `r`), and `R` the
/// rows of the reduced row echelon form that are not 0: row `k` of `R` says how much of
/// each kept column makes each column of `A`.
///
/// To be applied one after the other, both are made square. `R` gets rows of zeros
/// under it: as a map it sends space onto its first `r` axes, a point's place there
/// being its `r` coordinates. `C` gets `N − r` columns added, of length 1 and at right
/// angles to its own (and such that it does not turn space inside out): it lays those
/// axes along the kept columns. The product is still `A`: the added columns meet only
/// the zeros. Returns the two factors, `C` first, and the rank. The zero matrix has no
/// columns to keep.
pub fn cr<const N: usize>(a: &Sq<N>) -> Result<(Vec<Factor<N>>, usize), No> {
    let (reduced, pivots) = rref(a, tiny(a) * 10.0);
    let rank = pivots.len();
    if rank == 0 {
        return Err(No::Zero);
    }
    let mut columns: Vec<[f64; N]> = pivots.iter().map(|j| std::array::from_fn(|i| a[i][*j])).collect();
    // what is at right angles to the kept columns: found beside them made square to one another
    let kept: Sq<N> = std::array::from_fn(|i| std::array::from_fn(|j| if j < rank { columns[j][i] } else { 0.0 }));
    let (q, _) = orthonormalise(&kept);
    for j in rank..N {
        columns.push(std::array::from_fn(|i| q[i][j]));
    }
    let as_matrix = |c: &[[f64; N]]| -> Sq<N> { std::array::from_fn(|i| std::array::from_fn(|j| c[j][i])) };
    if rank < N && det(&as_matrix(&columns)) < 0.0 {
        columns[N - 1] = columns[N - 1].map(|x| -x);
    }
    let rows: Sq<N> = std::array::from_fn(|i| if i < rank { reduced[i] } else { [0.0; N] });
    Ok((vec![Factor { name: "C", what: What::Columns, m: as_matrix(&columns) }, Factor { name: "R", what: What::Rows, m: rows }], rank))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::rng::Rng;

    fn random<const N: usize>(rng: &mut Rng, scale: f64) -> Sq<N> {
        std::array::from_fn(|_| std::array::from_fn(|_| rng.normal() as f64 * scale))
    }

    /// A matrix of rank `rank`: a sum of that many columns times rows.
    fn of_rank<const N: usize>(rng: &mut Rng, rank: usize) -> Sq<N> {
        let mut m = [[0.0; N]; N];
        for _ in 0..rank {
            let (c, r): ([f64; N], [f64; N]) = (std::array::from_fn(|_| rng.normal() as f64), std::array::from_fn(|_| rng.normal() as f64));
            for i in 0..N {
                for j in 0..N {
                    m[i][j] += c[i] * r[j];
                }
            }
        }
        m
    }

    /// A factor is of the kind it is named for.
    fn is<const N: usize>(f: &Factor<N>) -> bool {
        let m = &f.m;
        let all = |test: &dyn Fn(usize, usize) -> bool| (0..N).all(|i| (0..N).all(|j| test(i, j)));
        let (lower, upper) = (all(&|i, j| j <= i || m[i][j] == 0.0), all(&|i, j| j >= i || m[i][j] == 0.0));
        let ones = (0..N).all(|i| m[i][i] == 1.0);
        match f.what {
            What::Exchange => {
                all(&|i, j| m[i][j] == 0.0 || m[i][j] == 1.0) && (0..N).all(|i| m[i].iter().sum::<f64>() == 1.0 && (0..N).map(|k| m[k][i]).sum::<f64>() == 1.0)
            }
            What::UnitLower => lower && ones,
            What::UnitUpper => upper && ones,
            What::Lower => lower,
            What::Upper => upper,
            What::Diagonal => lower && upper,
            What::Orthogonal => apart(&mul(&transpose(m), m), &identity()) < 1e-9,
            What::Rows | What::Columns => true,
        }
    }

    fn holds<const N: usize>(a: &Sq<N>, factors: &[Factor<N>]) {
        let scale = factors.iter().map(|f| size(&f.m).max(1.0)).product::<f64>();
        assert!(apart(&product(factors), a) <= 1e-9 * scale, "the product is not the matrix: {a:?} {factors:?}");
        for f in factors {
            assert!(is(f), "{} is not {:?}: {:?}", f.name, f.what, f.m);
        }
    }

    fn every_kind<const N: usize>(seed: u64) {
        let mut rng = Rng::new(seed);
        let id = identity::<N>();
        for round in 0..400 {
            let a: Sq<N> = match round % 5 {
                0 => of_rank(&mut rng, N - 1),
                1 => {
                    // a zero where the first pivot should be
                    let mut a = random(&mut rng, 1.5);
                    a[0][0] = 0.0;
                    a
                }
                2 => of_rank(&mut rng, 1),
                _ => random(&mut rng, 1.5),
            };
            let full = det(&a).abs() > 1e-9;
            // LU: always; rows exchanged only where a pivot was 0
            let f = lu(&a);
            holds(&a, &f);
            assert!(f.len() == 2 || a[0][0] == 0.0 || !full || round % 5 == 0 || round % 5 == 2, "rows exchanged without need: {a:?}");
            // LDU: for every matrix with no pivot 0, and its triangles have ones
            match ldu(&a) {
                Ok(f) => {
                    holds(&a, &f);
                    assert!(full);
                }
                Err(no) => assert!(no == No::ZeroPivot && !full, "{a:?}"),
            }
            // QR: always; nothing negative on the diagonal of R, and Q keeps the side
            // of space it can (it turns it inside out only when A does)
            let f = qr(&a);
            holds(&a, &f);
            assert!((0..N).all(|i| f[1].m[i][i] >= 0.0));
            assert!(!full || det(&f[0].m) * det(&a) > 0.0);
            assert!(full || det(&f[0].m) > 0.0, "{a:?}");
            // Cholesky and L D Lᵀ: of AᵀA + I, which is symmetric and positive definite
            let mut gram = mul(&transpose(&a), &a);
            for (i, row) in gram.iter_mut().enumerate() {
                row[i] += 1.0;
            }
            let f = cholesky(&gram).expect("positive definite");
            holds(&gram, &f);
            assert!((0..N).all(|i| f[0].m[i][i] > 0.0) && f[1].m == transpose(&f[0].m));
            let f = ldlt(&gram).expect("positive definite");
            holds(&gram, &f);
            assert!((0..N).all(|i| f[1].m[i][i] > 0.0) && f[2].m == transpose(&f[0].m));
            // ... and of no matrix that is not symmetric
            let lopsided = apart(&a, &transpose(&a)) > 2.0 * SYMMETRIC * size(&a).max(1.0);
            assert!(!lopsided || (cholesky(&a) == Err(No::NotSymmetric) && ldlt(&a) == Err(No::NotSymmetric)));
            // minus a positive definite matrix is not one, but has its L D Lᵀ, with D negative
            let minus = gram.map(|row| row.map(|x| -x));
            assert_eq!(cholesky(&minus), Err(No::NotPositive));
            let f = ldlt(&minus).expect("no pivot is 0");
            holds(&minus, &f);
            assert!((0..N).all(|i| f[1].m[i][i] < 0.0));
            // CR: the kept columns are columns of A, as many as the rank; R is in
            // reduced row echelon form, with rows of zeros under it
            let (f, rank) = cr(&a).expect("not the zero matrix");
            holds(&a, &f);
            let wanted = match round % 5 {
                0 => N - 1,
                2 => 1,
                _ => N,
            };
            assert_eq!(rank, wanted, "{a:?}");
            let (c, r) = (&f[0].m, &f[1].m);
            assert!((rank..N).all(|i| r[i] == [0.0; N]));
            let (again, pivots) = rref(r, 1e-12);
            assert!(apart(&again, r) < 1e-12 && pivots.len() == rank);
            for (k, j) in pivots.iter().enumerate() {
                assert!((0..N).all(|i| c[i][k] == a[i][*j]), "column {k} of C is not column {j} of A");
            }
            // the columns added to C are of length 1, at right angles to the others,
            // and C does not turn space inside out
            for j in rank..N {
                let column: [f64; N] = std::array::from_fn(|i| c[i][j]);
                assert!((column.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-9);
                assert!((0..j).all(|k| (0..N).map(|i| c[i][k] * column[i]).sum::<f64>().abs() < 1e-9));
            }
            assert!(rank == N || det(c) > 0.0);
            assert!(rank < N || (apart(c, &a) == 0.0 && apart(r, &id) < 1e-9));
        }
        // the plain cases
        assert_eq!(lu(&id), vec![Factor { name: "L", what: What::UnitLower, m: id }, Factor { name: "U", what: What::Upper, m: id }]);
        assert_eq!(qr(&id)[0].m, id);
        assert_eq!(cr(&[[0.0; N]; N]), Err(No::Zero));
        holds(&[[0.0; N]; N], &lu(&[[0.0; N]; N]));
        holds(&[[0.0; N]; N], &qr(&[[0.0; N]; N]));
        assert_eq!(qr(&[[0.0; N]; N])[0].m, id);
        assert_eq!(cholesky(&[[0.0; N]; N]), Err(No::NotPositive));
    }

    #[test]
    fn every_factorisation_multiplies_back_to_the_matrix() {
        every_kind::<2>(5);
        every_kind::<3>(6);
        every_kind::<4>(7);
    }

    /// Worked by hand: the factors of matrices small enough to check on paper.
    #[test]
    fn the_factors_of_matrices_worked_by_hand() {
        // 2 1 / 6 8 = (1 0 / 3 1)(2 1 / 0 5)
        let f = lu(&[[2.0, 1.0], [6.0, 8.0]]);
        assert_eq!((f[0].m, f[1].m), ([[1.0, 0.0], [3.0, 1.0]], [[2.0, 1.0], [0.0, 5.0]]));
        let f = ldu(&[[2.0, 1.0], [6.0, 8.0]]).unwrap();
        assert_eq!((f[1].m, f[2].m), ([[2.0, 0.0], [0.0, 5.0]], [[1.0, 0.5], [0.0, 1.0]]));
        // a zero pivot: the rows are exchanged, and Pᵀ undoes it
        let f = lu(&[[0.0, 1.0], [2.0, 3.0]]);
        assert_eq!(f.len(), 3);
        assert_eq!((f[0].m, f[1].m, f[2].m), ([[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[2.0, 3.0], [0.0, 1.0]]));
        // 4 2 / 2 5 = (2 0 / 1 2)(2 1 / 0 2)
        let f = cholesky(&[[4.0, 2.0], [2.0, 5.0]]).unwrap();
        assert_eq!(f[0].m, [[2.0, 0.0], [1.0, 2.0]]);
        let f = ldlt(&[[4.0, 2.0], [2.0, 5.0]]).unwrap();
        assert_eq!((f[0].m, f[1].m), ([[1.0, 0.0], [0.5, 1.0]], [[4.0, 0.0], [0.0, 4.0]]));
        assert_eq!(cholesky(&[[1.0, 2.0], [2.0, 1.0]]), Err(No::NotPositive));
        assert_eq!(cholesky(&[[1.0, 2.0], [0.0, 1.0]]), Err(No::NotSymmetric));
        assert_eq!(ldlt(&[[0.0, 1.0], [1.0, 0.0]]), Err(No::ZeroPivot));
        // 3 4 / 4 -3 has columns at right angles already: Q is it over 5, R is 5 I
        let f = qr(&[[3.0, 4.0], [4.0, -3.0]]);
        assert!(apart(&f[0].m, &[[0.6, 0.8], [0.8, -0.6]]) < 1e-12 && apart(&f[1].m, &[[5.0, 0.0], [0.0, 5.0]]) < 1e-12);
        // columns times rows: 1 2 3 / 2 4 6 / 1 2 4 keeps columns 1 and 3
        let a = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 2.0, 4.0]];
        let (f, rank) = cr(&a).unwrap();
        assert_eq!(rank, 2);
        assert!(apart(&f[1].m, &[[1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]) < 1e-12);
        assert!((0..3).all(|i| f[0].m[i][0] == a[i][0] && f[0].m[i][1] == a[i][2]));
        assert!((det(&[[2.0, 1.0], [6.0, 8.0]]) - 10.0).abs() < 1e-12 && (det(&a)).abs() < 1e-12);
    }
}

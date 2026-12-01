//! Theorems, each as a picture of the map on the bench: chosen from a list in the
//! panel, one at a time, a theorem draws what it says on the planes or on a chart, with
//! the numbers of the map as it stands. The visitor changes the map and sees the
//! theorem go on holding.
//!
//! What a theorem says is held by a test here (or, for the chart of where the
//! eigenvalues can be, in `linalg::spectrum`) for matrices at random: nothing is drawn
//! on the strength of the theorem's name alone.
//!
//! To add one: a variant of [`Which`], an entry in [`GROUPS`], an arm in [`draw`],
//! [`numbers`] and [`key`], and a test of what it says.
//!
//! A theorem with a condition (a symmetric matrix, one with every entry positive) says
//! so when the map on the bench does not meet it, draws what the map does instead, and
//! has a button that takes the map to one it speaks of ([`Ask`]).

use super::eigen::{dashed_in, path_in};
use super::*;
use crate::scenes::linalg::spectrum::{self, Bound, Spectrum};

/// The colour of what a theorem draws, and a second tone for a second thing beside it.
const THEOREM: Color = bench::THEOREM;
const OTHER_TONE: Color = bench::THEOREM_OTHER;

/// The theorems there are pictures of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Gershgorin,
    Ring,
    Rectangle,
    CayleyHamilton,
    Hadamard,
    Transpose,
    Cramer,
    RankNullity,
    Spectral,
    Perron,
}

/// A theorem as the panel lists it.
pub struct Theorem {
    pub which: Which,
    /// What the list calls it.
    pub name: &'static str,
    /// What it says, as a formula.
    pub says: &'static str,
    /// What the picture of it shows, and what to try.
    pub look: &'static str,
    /// Why it is so, in a few sentences: for the foot of the panel.
    pub why: &'static str,
}

/// The theorems, in the groups the list shows them in.
pub const GROUPS: &[(&str, &[Theorem])] = &[
    (
        "where the eigenvalues can be",
        &[
            Theorem {
                which: Which::Gershgorin,
                name: "Gershgorin's circles",
                says: r"|\lambda - a_{ii}| \le \sum_{j \ne i} |a_{ij}| \quad \text{for some row } i",
                look: "The chart draws a disc for each row of $A$: centred on the row's diagonal entry, as wide as the sizes of its other entries add up to. Every eigenvalue (a dot) lies in a disc. Change an entry off the diagonal and a disc grows or shrinks; discs that stand apart hold one eigenvalue each.",
                why: r"Take an eigenvector $x$ and its largest component, $x_i$. Row $i$ of $Ax = \lambda x$ reads $(\lambda - a_{ii})\,x_i = \sum_{j \ne i} a_{ij}\,x_j$, and no $x_j$ is larger in size than $x_i$: so $|\lambda - a_{ii}|$ is at most the sum of the $|a_{ij}|$. The columns give discs too, since $A^\top$ has the same eigenvalues.",
            },
            Theorem {
                which: Which::Ring,
                name: "eigenvalues between the singular values",
                says: r"\sigma_{\min} \le |\lambda| \le \sigma_{\max}",
                look: "The chart draws the circles whose radii are the least and the greatest singular value of $A$. Every eigenvalue lies in the ring between them. For a symmetric matrix the eigenvalues lie on the circles themselves.",
                why: r"An eigenvector is stretched by exactly $|\lambda|$, and no arrow is stretched by more than $\sigma_{\max}$ or by less than $\sigma_{\min}$. (For a complex pair the eigenvector is complex, and the same holds of it.)",
            },
            Theorem {
                which: Which::Rectangle,
                name: "the rectangle of the two parts",
                says: r"\lambda_{\min}(S) \le \operatorname{Re} \lambda \le \lambda_{\max}(S), \qquad |\operatorname{Im} \lambda| \le \rho(K)",
                look: r"Write $A = S + K$, its symmetric part plus its skew-symmetric part. The chart draws the rectangle that reaches across from the least to the greatest eigenvalue of $S$, and up and down by the size of the eigenvalues of $K$. Every eigenvalue of $A$ lies in it. A symmetric $A$ flattens it onto the real line.",
                why: r"For an eigenvector $x$ of length 1 (complex, if need be), $\lambda = x^* A x = x^* S x + x^* K x$. The first term is real and lies between the least and the greatest eigenvalue of $S$; the second is imaginary and no larger in size than the largest eigenvalue of $K$. This is Bendixson's and Hirsch's theorem.",
            },
        ],
    ),
    (
        "the matrix in its own equation",
        &[Theorem {
            which: Which::CayleyHamilton,
            name: "Cayley–Hamilton",
            says: r"A^2 - (\tr A)\,A + (\det A)\,I = 0",
            look: r"The eigenvalues are the roots of $\lambda^2 - (\tr A)\,\lambda + \det A$, and $A$ itself satisfies the same equation. So for every arrow $v$, $A^2v = (\tr A)\,Av - (\det A)\,v$: the picture goes along $Av$ by $\tr A$ and then along $v$ by $-\det A$, and ends on $A^2v$. Drag $v$, or change the map: the path always closes.",
            why: r"For an eigenvector $x$, the left side sends $x$ to $(\lambda^2 - (\tr A)\,\lambda + \det A)\,x = 0$, as $\lambda$ is a root. With two eigenvector lines that settles every arrow. A complex pair has complex eigenvectors, which do as well; and a matrix with one eigenvector line is as close as one likes to matrices with two, while the left side changes without a jump.",
        }],
    ),
    (
        "areas and determinants",
        &[
            Theorem {
            which: Which::Hadamard,
            name: "Hadamard's inequality",
            says: r"|\det A| \le |A\hat\imath|\,|A\hat\jmath|",
            look: r"The parallelogram on the columns (filled) and the rectangle with sides as long as the columns (outlined) stand on the same base, $A\hat\imath$. The parallelogram is never the taller: its top (dashed) is as high as $A\hat\jmath$ reaches above the base, and that is never more than the length of $A\hat\jmath$. Swing $A\hat\jmath$ round to a right angle (the dashed arc, or the button) and the two are one.",
            why: r"A parallelogram's area is its base times its height. Over the base $A\hat\imath$ the height is the part of $A\hat\jmath$ at right angles to $A\hat\imath$, never longer than $A\hat\jmath$ itself: so $|\det A| \le |A\hat\imath|\,|A\hat\jmath|$, equal exactly when that part is the whole of $A\hat\jmath$. In numbers, $(\det A)^2 + (A\hat\imath \cdot A\hat\jmath)^2 = |A\hat\imath|^2\,|A\hat\jmath|^2$. In $n$ dimensions the same holds of the box on $n$ columns: its volume is at most the product of their lengths.",
            },
            Theorem {
                which: Which::Transpose,
                name: "the transpose's determinant",
                says: r"\det A^\top = \det A",
                look: r"On the plane before the map, the rows of $A$ as arrows ($r_1$ and $r_2$, the columns of $A^\top$) and the parallelogram on them; on the plane after it, the parallelogram on the columns. Whatever the map, the two have the same area, and the small curved arrows at $0$ go the same way round: the same side is up. A symmetric matrix makes the two one and the same.",
                why: r"In numbers both areas are $a_{11}a_{22} - a_{12}a_{21}$: the rows hold the four entries the columns hold, and the area takes them in the same way. In any dimension, the idea: an invertible $A$ is a product of shears, swaps of two axes and scalings of one axis, each with the same determinant as its transpose, and $(BC)^\top = C^\top B^\top$ multiplies the same determinants in the other order (a singular $A$ and its transpose both have determinant $0$). The eigenvalues follow, as $\det(A^\top - \lambda I) = \det(A - \lambda I)$; and so do the singular values, the roots of the eigenvalues of $A^\top A$ and of $AA^\top$, which are the same.",
            },
            Theorem {
                which: Which::Cramer,
                name: "Cramer's rule",
                says: r"x_1 = \frac{\det[\,b \;\; A\hat\jmath\,]}{\det A}, \qquad x_2 = \frac{\det[\,A\hat\imath \;\; b\,]}{\det A}",
                look: r"Drag the target $b$ (the orchid dot). The orchid parallelogram stands on $b$ and $A\hat\jmath$, the teal one on $A\hat\imath$ and $b$: each area over $\det A$ is a coordinate of the input $x$ that lands on $b$. The path goes $x_1$ times along $A\hat\imath$, then $x_2$ times along $A\hat\jmath$, and ends on $b$; before the map, the dot $x$. Bring the columns onto one line and the rule has nothing to divide by.",
                why: r"Write $b = x_1 A\hat\imath + x_2 A\hat\jmath$. The parallelogram on $b$ and $A\hat\jmath$ keeps its area while $b$ slides along $A\hat\jmath$, as under a shear; slid back by $x_2 A\hat\jmath$ it stands on $x_1 A\hat\imath$ and $A\hat\jmath$, and that is $x_1$ times the parallelogram on the columns. So $\det[\,b \;\; A\hat\jmath\,] = x_1 \det A$, and in the same way $\det[\,A\hat\imath \;\; b\,] = x_2 \det A$. With $\det A = 0$ there is nothing to divide by: the map reaches no more than a line, and $b$ is on it (a whole line of answers, or every input) or off it (none).",
            },
        ],
    ),
    (
        "what the map reaches, and what it loses",
        &[Theorem {
            which: Which::RankNullity,
            name: "rank and nullity: the four subspaces",
            says: r"\rank A + \dim \ker A = 2, \qquad \ker A \perp \text{the rows}, \qquad \ker A^\top \perp \text{the columns}",
            look: r"Before the map: the rows of $A$ as arrows (teal), and the inputs it sends to $0$, its null space (orchid), at right angles to every row. After it: what the map reaches, its column space (teal), and at right angles to that what $A^\top$ sends to $0$ (orchid). A map that squashes the plane onto a line shows all four as lines; one of rank 2 sends only $0$ to $0$ and reaches everything, and the button goes to the nearest map of rank 1.",
            why: r"$Ax$ is the pair of dot products of the rows with $x$, so $Ax = 0$ exactly when $x$ is at right angles to every row. The rows span as many dimensions as the columns do, the rank, and the inputs at right angles to them fill the rest of the plane: so the two dimensions add up to 2. Said of $A^\top$, whose rows are the columns of $A$, the same puts what $A^\top$ sends to $0$ at right angles to the column space.",
        }],
    ),
    (
        "lines that stay put",
        &[
            Theorem {
            which: Which::Spectral,
            name: "the spectral theorem",
            says: r"A^\top = A \;\Rightarrow\; \lambda_1, \lambda_2 \text{ real}, \quad e_1 \perp e_2",
            look: r"The lines through $0$ that the map keeps (its eigenvector lines), and the angle between them. For a symmetric matrix it is a right angle: the map stretches along two lines at right angles. Make the matrix less symmetric and the lines close up, until they meet and are gone (a complex pair); the teal lines are those of its symmetric part, $(A + A^\top)/2$, where the button goes.",
            why: r"For a symmetric $A$, $(\tr A)^2 - 4\det A = (a_{11} - a_{22})^2 + 4a_{12}^2$ is never negative: the eigenvalues are real. If $Ax = \lambda x$ and $Ay = \mu y$ with $\lambda \ne \mu$, then $\lambda\,(x \cdot y) = Ax \cdot y = x \cdot Ay = \mu\,(x \cdot y)$, as $A^\top = A$; so $x \cdot y = 0$. The other way round, a map that stretches along two lines at right angles is symmetric: so for a map with two eigenvector lines, being symmetric and having them at right angles are one and the same. In $n$ dimensions the same holds: $n$ real eigenvalues, with eigenvectors at right angles to one another.",
        },
        Theorem {
            which: Which::Perron,
            name: "Perron–Frobenius",
            says: r"\text{every } a_{ij} > 0 \;\Rightarrow\; \lambda_1 > |\lambda_2|, \qquad e_1 \text{ in } Q, \qquad A^kQ \to \text{the line of } e_1",
            look: r"$Q$ is the quarter of the plane where both coordinates are positive. A map with every entry positive sends it into itself, onto the narrower wedge $AQ$ between its columns; again, onto $A^2Q$ inside that; and so on, the wedges closing in on one line, that of the eigenvalue of largest size: the only eigenvector line through $Q$. Make an entry $0$ or negative and the theorem says nothing: the picture still shows what the map does.",
            why: r"With every entry positive, $A$ sends $Q$ into itself, so each wedge lies inside the one before; in the end each is $|\lambda_2| / \lambda_1$ times as wide as the last, closing on the line of the larger eigenvalue. Here $\lambda_{1,2} = \tfrac12 \left(a_{11} + a_{22} \pm \sqrt{(a_{11} - a_{22})^2 + 4a_{12}a_{21}}\right)$, and the root is real and larger than $|a_{11} - a_{22}|$: that puts $e_1 = (a_{12}, \lambda_1 - a_{11})$ in $Q$ and $e_2 = (a_{12}, \lambda_2 - a_{11})$ outside it, while $\lambda_1 + \lambda_2 = a_{11} + a_{22} > 0$ makes $\lambda_1 > |\lambda_2|$. With entries $0$ but none negative a weaker form holds: the size of the largest eigenvalue is itself an eigenvalue, with an eigenvector whose components are not negative.",
        }],
    ),
];

/// Every theorem, in the order of the list.
fn all() -> impl Iterator<Item = &'static Theorem> {
    GROUPS.iter().flat_map(|g| g.1.iter())
}

fn entry(which: Which) -> &'static Theorem {
    all().find(|t| t.which == which).expect("every theorem is in the list")
}

#[derive(Clone, Copy, Debug)]
pub struct State {
    /// The theorem on the picture, if one is.
    pub which: Option<Which>,
    /// Gershgorin's discs: 0 by rows, 1 by columns, 2 both.
    pub discs: usize,
    /// A change of the map a button has asked for, to be made once the picture shows
    /// the map itself (the panel has no map to hand: `draw` makes it).
    pub ask: Option<Ask>,
    /// Cramer's rule: the target $b$ of $Ax = b$, on the plane after the map.
    pub target: Vec2,
    /// The spectral theorem: the eigenvector lines as last drawn, so that each stays
    /// in its place from frame to frame (an eigenvector is settled only up to its sign).
    pub slots: Option<[DVec2; 2]>,
}

impl Default for State {
    fn default() -> Self {
        State { which: None, discs: 0, ask: None, target: Vec2::new(1.5, 1.5), slots: None }
    }
}

/// A change of the map that a theorem's button asks for: to the equality case, or to a
/// map the theorem speaks of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// Hadamard: $A\hat\jmath$ swung round to a right angle to $A\hat\imath$.
    RightAngle,
    /// Rank and nullity: the nearest map of rank 1.
    RankOne,
    /// The spectral theorem: the symmetric part, the nearest symmetric map.
    Symmetric,
    /// Perron–Frobenius: the nearest map with every entry at least [`LEAST`].
    Positive,
}

const DISCS: [bench::Control; 3] = [
    ("by rows", "A disc for each row: centred on its diagonal entry, as wide as the sizes of the row's other entries add up to."),
    ("by columns", r"A disc for each column instead: $A^\top$ has the same eigenvalues as $A$."),
    ("both", "Both sorts of disc at once. Every eigenvalue lies in a disc of each sort, so in the part the two sorts share."),
];

/// The theorems' buttons: what each says, and what it does.
const SQUARE: bench::Control = (
    r"swing $A\hat\jmath$ to a right angle",
    r"Turns $A\hat\jmath$ about $0$ until it stands at a right angle to $A\hat\imath$, on the side it was on and as long as it was: the parallelogram becomes the rectangle, and the inequality an equality.",
);

const RANK_ONE: bench::Control = (
    "the nearest map of rank 1",
    r"Goes to the map of rank 1 nearest to this one: it keeps the most stretched direction and squashes the other, $\sigma_2$ away. Then the null space is a line, and so are the other three.",
);

const SYMMETRIC: bench::Control = (
    "go to its symmetric part",
    r"Goes to $(A + A^\top)/2$, the symmetric matrix nearest to this one: the entries off the diagonal are both set to their mean. Its eigenvector lines (teal) are at right angles.",
);

const POSITIVE: bench::Control = (
    r"every entry at least $0.1$",
    r"Raises every entry below $0.1$ to $0.1$ and leaves the others as they are: the nearest map whose entries are all at least $0.1$, one the theorem speaks of.",
);

/// The theorems' buttons: whose each is, what it says and does, and what it asks for.
const BUTTONS: [(Which, bench::Control, Ask); 4] =
    [(Which::Hadamard, SQUARE, Ask::RightAngle), (Which::RankNullity, RANK_ONE, Ask::RankOne), (Which::Spectral, SYMMETRIC, Ask::Symmetric), (Which::Perron, POSITIVE, Ask::Positive)];

/// A button that says what it does on being hovered over. True when it is pressed.
fn button(ui: &mut egui::Ui, (label, does): bench::Control) -> bool {
    let response = ui.button(ui::label_text(ui, label, 12.5, None, false));
    ui::hover(response, does).clicked()
}

/// The map a button asks for, made from the map `m` as it stands; none where there is
/// nothing to be had, or where it is not one the scene can hold.
fn asked(ask: Ask, m: DMat2) -> Option<DMat2> {
    let to = match ask {
        Ask::RankOne => Kind2::Singular.nearest(m),
        Ask::Symmetric => (m + m.transpose()) * 0.5,
        Ask::Positive => DMat2::from_cols_array(&m.to_cols_array().map(|e| e.max(LEAST))),
        Ask::RightAngle => {
            let h = hadamard(m)?;
            // (with $A\hat\imath$ at 0 the columns are square to each other already)
            (h.base == m.x_axis).then(|| DMat2::from_cols(m.x_axis, h.up * m.y_axis.length()))?
        }
    };
    (to.is_finite() && to.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX as f64)).then_some(to)
}

/// The theorem needs the input $v$ on the picture.
pub fn needs_v(state: &State) -> bool {
    matches!(state.which, Some(Which::CayleyHamilton))
}

/// The list of theorems, the buttons that step through it, and for the one chosen
/// what it says, what its picture shows and its own choices.
pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    let groups: Vec<(&str, Vec<&str>)> = GROUPS.iter().map(|(heading, theorems)| (*heading, theorems.iter().map(|t| t.name).collect())).collect();
    let shown = state.which.map_or("a theorem to see ...", |w| entry(w).name);
    if let Some((g, e)) = bench::dropdown(ui, "theorems", shown, &groups) {
        state.which = Some(GROUPS[g].1[e].which);
    }
    let order: Vec<Which> = all().map(|t| t.which).collect();
    let at = state.which.and_then(|w| order.iter().position(|o| *o == w));
    match ui::buttons(ui, &["none", "the one before", "the next"]) {
        Some(0) => state.which = None,
        Some(1) => state.which = Some(order[at.map_or(order.len() - 1, |k| (k + order.len() - 1) % order.len())]),
        Some(2) => state.which = Some(order[at.map_or(0, |k| (k + 1) % order.len())]),
        _ => {}
    }
    let Some(which) = state.which else { return };
    let theorem = entry(which);
    ui::equation(ui, theorem.says);
    if which == Which::Gershgorin {
        bench::choice(ui, &DISCS, &mut state.discs);
    }
    for (_, control, ask) in BUTTONS.iter().filter(|b| b.0 == which) {
        if button(ui, *control) {
            state.ask = Some(*ask);
        }
    }
    ui::note(ui, theorem.look);
}

pub fn about(ui: &mut egui::Ui) {
    ui::term(ui, "Theorems:", "the list holds theorems that can be seen on the picture, one at a time. Choose one and it draws what it says, with the numbers of the map as it stands; change the map, and watch it go on holding. The buttons under the list step through it, and \"none\" takes the theorem off the picture.");
    bench::about(ui, &DISCS);
    let buttons: Vec<bench::Control> = BUTTONS.iter().map(|b| b.1).collect();
    bench::about(ui, &buttons);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let Some(which) = state.which else { return Vec::new() };
    match which {
        Which::Gershgorin => {
            let mut key = vec![(THEOREM, "orchid, on the chart: Gershgorin's discs, one for each row (or column)".to_string())];
            if state.discs == 2 {
                key.push((bench::THEOREM_OTHER, "teal: the discs of the columns".to_string()));
            }
            key.push((EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string()));
            key
        }
        Which::Ring => vec![
            (THEOREM, "orchid, on the chart: the ring between the circles of the least and the greatest singular value".to_string()),
            (EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string()),
        ],
        Which::Rectangle => vec![
            (THEOREM, "orchid, on the chart: the rectangle of the symmetric and the skew-symmetric part".to_string()),
            (EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string()),
        ],
        Which::CayleyHamilton => vec![(THEOREM, r"orchid: the path along $Av$ by $\tr A$ and then along $v$ by $-\det A$, and the arrow $A^2v$ it ends on".to_string())],
        Which::Hadamard => vec![
            (THEOREM, r"orchid, filled: the parallelogram on the columns $A\hat\imath$ and $A\hat\jmath$, of area $|\det A|$".to_string()),
            (THEOREM, r"orchid, outlined: the rectangle on $A\hat\imath$ as tall as $A\hat\jmath$ is long, of area $|A\hat\imath|\,|A\hat\jmath|$; dashed across it, the parallelogram's height".to_string()),
            (THEOREM, r"the dashed arc: the way $A\hat\jmath$ would swing to stand at a right angle to $A\hat\imath$, where the two shapes are one".to_string()),
        ],
        Which::Transpose => vec![
            (THEOREM, r"orchid, on the plane before the map: the rows of $A$ as arrows, $r_1$ and $r_2$ (the columns of $A^\top$), and the parallelogram on them, of area $\det A^\top$".to_string()),
            (OTHER_TONE, r"teal: the parallelogram on the columns $A\hat\imath$ and $A\hat\jmath$, of area $\det A$".to_string()),
            (THEOREM, r"the small curved arrows at $0$: the way round from $r_1$ to $r_2$ (orchid) and from $A\hat\imath$ to $A\hat\jmath$ (teal), the same way for both".to_string()),
        ],
        Which::Cramer => vec![
            (THEOREM, r"the orchid dot $b$: the target, to drag; orchid, the parallelogram on $b$ and $A\hat\jmath$, of area $\det[\,b \;\; A\hat\jmath\,] = x_1 \det A$".to_string()),
            (OTHER_TONE, r"teal: the parallelogram on $A\hat\imath$ and $b$, of area $\det[\,A\hat\imath \;\; b\,] = x_2 \det A$".to_string()),
            (THEOREM, r"the path to $b$: $x_1$ times $A\hat\imath$ (orchid), then $x_2$ times $A\hat\jmath$ (teal); before the map, the dot $x = (x_1, x_2)$ and the same two steps along the axes".to_string()),
            (THEOREM, r"when $\det A = 0$, dashed: the line the map reaches, and (when $b$ is on it) the line of inputs that land on $b$".to_string()),
        ],
        Which::RankNullity => vec![
            (OTHER_TONE, r"teal, before the map: the rows of $A$ as arrows, $r_1$ and $r_2$, and (on a squashed plane) the line they lie on, the row space; after it, what the map reaches, the column space".to_string()),
            (THEOREM, r"orchid, dashed: before the map, the inputs sent to $0$ (the null space); after it, what $A^\top$ sends to $0$. The small squares mark the right angles".to_string()),
        ],
        Which::Spectral => vec![
            (THEOREM, r"orchid: the eigenvector lines of $A$, and the angle between them (a small square: a right angle)".to_string()),
            (OTHER_TONE, r"teal, dashed, when $A$ is not symmetric: the eigenvector lines of its symmetric part, $(A + A^\top)/2$, at right angles".to_string()),
        ],
        Which::Perron => vec![
            (THEOREM, r"orchid, faint, before the map: $Q$, the quarter where both coordinates are positive; after it, the wedges $AQ$, $A^2Q$, ... up to $A^6Q$, each between where the map sends the edges of the one before, the colour deepening where they lie on one another".to_string()),
            (THEOREM, r"the strong orchid line, when every entry is positive: the eigenvector line of $\lambda_1$, which the wedges close in on".to_string()),
        ],
    }
}

/// Why the theorem on the picture is so.
pub fn words(state: &State, ui: &mut egui::Ui) {
    if let Some(which) = state.which {
        let theorem = entry(which);
        ui::term(ui, &format!("Why it is so ({}):", theorem.name), theorem.why);
        for (term, meaning) in terms(which) {
            ui::term(ui, term, meaning);
        }
    }
}

/// The words a theorem's texts use that the rest of the panel does not define.
fn terms(which: Which) -> &'static [(&'static str, &'static str)] {
    match which {
        Which::Perron => &[("Positive quarter:", r"the arrows whose two coordinates are both positive (or $0$): the quarter of the plane between the positive $x$ axis and the positive $y$ axis, $Q$.")],
        Which::RankNullity => &[
            ("Nullity:", r"the number of dimensions of the null space, $\dim \ker A$: 0 if only $0$ is sent to $0$, 1 if a line is, 2 if everything is."),
            ("The four subspaces:", r"the null space and the row space, before the map; the column space and the null space of $A^\top$, after it. Each pair at right angles."),
        ],
        _ => &[],
    }
}

/// A number with its sign set apart, to follow another term: "+ 2.05" or "− 2.05".
fn signed(x: f64, decimals: usize) -> String {
    format!("{} {}", if x < 0.0 { "-" } else { "+" }, num(x.abs(), decimals))
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts2, v: DVec2) {
    let Some(which) = state.which else { return };
    let m = facts.m;
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let s = Spectrum::of2(facts);
            let eigen = match facts.eigen {
                Eigen2::Pair { re, im } => format!(r"${} \pm {}\,i$", num(re, 3), num(im, 3)),
                _ => format!("${}$, ${}$", num(s.eigen[0].0, 3), num(s.eigen[1].0, 3)),
            };
            ui::readout(ui, "the eigenvalues", eigen);
            match which {
                Which::Gershgorin => {
                    for (by_columns, sort) in [(false, "row"), (true, "column")] {
                        if state.discs == 2 || (state.discs == 1) == by_columns {
                            for (i, (c, r)) in s.discs(by_columns).iter().enumerate() {
                                ui::readout(ui, &format!("disc of {sort} ${}$: centre, radius", i + 1), format!("${}$, ${}$", num(*c, 3), num(*r, 3)));
                            }
                        }
                    }
                }
                Which::Ring => {
                    ui::readout(ui, r"$\sigma_{\min}$, $\sigma_{\max}$", format!("${}$, ${}$", num(s.sigma[1], 3), num(s.sigma[0], 3)));
                    ui::readout(ui, r"$|\lambda|$", format!("${}$, ${}$", num(s.eigen[0].0.hypot(s.eigen[0].1), 3), num(s.eigen[1].0.hypot(s.eigen[1].1), 3)));
                }
                _ => {
                    ui::readout(ui, "least, greatest eigenvalue of the symmetric part", format!("${}$, ${}$", num(s.sym[0], 3), num(s.sym[1], 3)));
                    ui::readout(ui, "eigenvalues of the skew-symmetric part", format!(r"$\pm {}\,i$", num(s.skew, 3)));
                }
            }
        }
        Which::CayleyHamilton => {
            let left = m * m - m * facts.trace + DMat2::IDENTITY * facts.det;
            let rows = |n: DMat2| bmatrix(&[[n.x_axis.x, n.y_axis.x], [n.x_axis.y, n.y_axis.y]], 2);
            ui::equation(ui, &format!(r"A^2 - (\tr A)\,A + (\det A)\,I = {} - {}\,{} {}\,{}", rows(m * m), num(facts.trace, 2), rows(m), signed(facts.det, 2), rows(DMat2::IDENTITY)));
            ui::readout(ui, "the largest entry of that sum, in size", format!("${}$", num(left.to_cols_array().iter().fold(0.0f64, |a, e| a.max(e.abs())), 6)));
            let [_, along, end] = cayley_path(m, v);
            ui::readout(ui, r"$(\tr A)\,Av$", format!("${}$", tuple(&[along.x, along.y], 2)));
            ui::readout(ui, r"$A^2v$, where the path ends", format!("${}$", tuple(&[end.x, end.y], 2)));
        }
        Which::Hadamard => {
            let (a1, a2) = (m.x_axis, m.y_axis);
            ui::readout(ui, r"$|A\hat\imath|$, $|A\hat\jmath|$", format!("${}, {}$", num(a1.length(), 3), num(a2.length(), 3)));
            ui::readout_colored(ui, r"the rectangle: $|A\hat\imath|\,|A\hat\jmath|$", format!("${}$", num(a1.length() * a2.length(), 3)), THEOREM);
            ui::readout_colored(ui, r"the parallelogram: $|\det A|$", format!("${}$", num(facts.det.abs(), 3)), THEOREM);
            match hadamard(m) {
                Some(h) if !h.zero_column => {
                    ui::readout(ui, "the share of the rectangle it fills", format!("${}$", num(h.share(), 4)));
                    ui::readout(ui, "the angle between the columns", format!("{:.2}°", h.angle.to_degrees()));
                    ui::readout(ui, r"$A\hat\imath \cdot A\hat\jmath$", format!("${}$", num(a1.dot(a2), 3)));
                    ui::note(
                        ui,
                        if h.square {
                            "The columns stand at right angles: the parallelogram is the rectangle, and the two areas are equal."
                        } else {
                            r"The share is the sine of the angle between the columns: less than 1 unless they stand at right angles. Equal or not, $(\det A)^2 + (A\hat\imath \cdot A\hat\jmath)^2 = |A\hat\imath|^2\,|A\hat\jmath|^2$."
                        },
                    );
                }
                _ => ui::note(ui, "A column is $0$: both areas are $0$, and the two sides are equal."),
            }
        }
        Which::Transpose => {
            let [r1, r2] = rows_of(m);
            let (c1, c2) = (m.x_axis, m.y_axis);
            let t = Facts2::of(m.transpose());
            ui::readout_colored(ui, r"$\det A^\top$, on the rows", format!("${}$", num(r1.perp_dot(r2), 3)), THEOREM);
            ui::readout_colored(ui, r"$\det A$, on the columns", format!("${}$", num(c1.perp_dot(c2), 3)), OTHER_TONE);
            ui::readout(ui, r"from $r_1$ to $r_2$", way_round(turn_between(r1, r2)));
            ui::readout(ui, r"from $A\hat\imath$ to $A\hat\jmath$", way_round(turn_between(c1, c2)));
            ui::readout(ui, "eigenvalues of $A$", eigen_words(facts));
            ui::readout(ui, r"eigenvalues of $A^\top$", eigen_words(&t));
            ui::readout(ui, "singular values of $A$", format!("${}, {}$", num(facts.sigma[0], 3), num(facts.sigma[1], 3)));
            ui::readout(ui, r"singular values of $A^\top$", format!("${}, {}$", num(t.sigma[0], 3), num(t.sigma[1], 3)));
            ui::note(ui, r"Each worked out from its own matrix: the same eigenvalues, and the same singular values.");
            if let (Eigen2::Two { v: e, .. }, Eigen2::Two { v: et, .. }) = (facts.eigen, t.eigen) {
                ui::readout(ui, "eigenvector lines of $A$", format!("{}, {}", line_degrees(e[0]), line_degrees(e[1])));
                ui::readout(ui, r"eigenvector lines of $A^\top$", format!("{}, {}", line_degrees(et[0]), line_degrees(et[1])));
                ui::note(ui, r"The eigenvector lines are another matter: the line of $A^\top$ for each eigenvalue stands at right angles to the line of $A$ for the other. So the two pairs are one and the same only when the lines of $A$ are at right angles to each other.");
            }
        }
        Which::Cramer => {
            let b = state.target.as_dvec2();
            let (det, over, solved) = cramer(facts, b);
            ui::readout(ui, "$b$", format!("${}$", tuple(&[b.x, b.y], 3)));
            ui::readout_colored(ui, r"$\det[\,b \;\; A\hat\jmath\,]$", format!("${}$", num(over[0], 3)), THEOREM);
            ui::readout_colored(ui, r"$\det[\,A\hat\imath \;\; b\,]$", format!("${}$", num(over[1], 3)), OTHER_TONE);
            ui::readout(ui, r"$\det A$", format!("${}$", num(det, 3)));
            match solved {
                Solved::One(x) => {
                    ui::readout(ui, "$x = (x_1, x_2)$", format!("${}$", tuple(&[x.x, x.y], 3)));
                    let back = m * x;
                    ui::readout(ui, "$Ax$", format!("${}$", tuple(&[back.x, back.y], 3)));
                }
                Solved::Line { through, along } => {
                    ui::readout(ui, "the shortest input landing on $b$", format!("${}$", tuple(&[through.x, through.y], 3)));
                    ui::note(ui, &format!("and so does that input plus any multiple of ${}$: the line of inputs drawn dashed before the map.", tuple(&[along.x, along.y], 3)));
                }
                Solved::Every => ui::note(ui, "Every input lands on $0$, which is $b$."),
                Solved::Nothing => ui::note(ui, "No input lands on $b$: the map does not reach it."),
            }
        }
        Which::RankNullity => {
            let nullity = 2 - facts.rank;
            ui::readout(ui, r"$\rank A$, $\dim \ker A$, their sum", format!("${}, {}, {}$", facts.rank, nullity, facts.rank + nullity));
            let [r1, r2] = rows_of(m);
            let (v, u) = (facts.v(), facts.u());
            match facts.rank {
                1 => {
                    ui::readout_colored(ui, "the null space: the line at", line_degrees(v[1]), THEOREM);
                    ui::readout(ui, r"$r_1 \cdot e$, $r_2 \cdot e$ for $e$ along it", format!("${}, {}$", num(r1.dot(v[1]), 3), num(r2.dot(v[1]), 3)));
                    ui::readout_colored(ui, "the row space: the line at", line_degrees(v[0]), OTHER_TONE);
                    ui::readout_colored(ui, "the column space: the line at", line_degrees(u[0]), OTHER_TONE);
                    ui::readout_colored(ui, r"what $A^\top$ sends to $0$: the line at", line_degrees(u[1]), THEOREM);
                    ui::note(ui, "Each pair at right angles: 90° apart, before the map and after it.");
                }
                2 => {
                    ui::note(ui, "Only $0$ is sent to $0$, and the map reaches the whole plane: the row space and the column space are the whole plane too.");
                    ui::readout(ui, r"the nearest map of rank 1 is away by $\sigma_2$", format!("${}$", num(facts.sigma[1], 3)));
                }
                _ => ui::note(ui, "Every input is sent to $0$; the map reaches only $0$, and $A^\top$ too sends everything to $0$."),
            }
        }
        Which::Spectral => {
            ui::readout(ui, "eigenvalues", eigen_words(facts));
            match facts.eigen {
                Eigen2::Two { v, .. } => ui::readout_colored(ui, "angle between the eigenvector lines", format!("{:.2}°", lines_apart(v[0], v[1]).to_degrees()), THEOREM),
                Eigen2::One { .. } => ui::note(ui, "One eigenvector line: the two have met."),
                Eigen2::Every { .. } => ui::note(ui, "Every line stays put."),
                Eigen2::Pair { .. } => ui::note(ui, "No line stays put: a complex pair."),
            }
            ui::readout(ui, r"$a_{12} - a_{21}$", format!("${}$", num_sig(m.y_axis.x - m.x_axis.y, 3)));
            ui::readout(ui, r"away from the nearest symmetric matrix, $(A + A^\top)/2$", format!("${}$", num(Kind2::Symmetric.off(m), 3)));
            if let Eigen2::Two { .. } = facts.eigen {
                ui::note(ui, "The cosine of the angle between the lines, from the entries:");
                ui::equation(ui, &format!(r"\frac{{|a_{{21}} - a_{{12}}|}}{{\sqrt{{(a_{{11}} - a_{{22}})^2 + (a_{{12}} + a_{{21}})^2}}}} = {}", num(lines_cosine(m), 4)));
                ui::note(ui, "It is 0, a right angle, exactly when $a_{12} = a_{21}$: two eigenvector lines at right angles mean a symmetric matrix, and the other way round.");
            }
        }
        Which::Perron => {
            let entries = not_positive(m);
            if entries.is_empty() {
                ui::note(ui, "Every entry is positive.");
            } else {
                ui::readout(ui, "not positive", entries.join(", "));
            }
            ui::readout(ui, "eigenvalues", eigen_words(facts));
            if let Some((l1, l2, e)) = perron(m) {
                ui::readout_colored(ui, r"$\lambda_1$, and $|\lambda_2| / \lambda_1$", format!("${}, {}$", num(l1, 3), num(l2.abs() / l1, 3)), THEOREM);
                let p = e / (e.x + e.y);
                ui::readout(ui, "its eigenvector, scaled to add up to 1", format!("${}$", tuple(&[p.x, p.y], 3)));
            }
            let angles: Vec<String> = wedges(m, TIMES).iter().map(|[a, b]| format!("{:.1}°", a.perp_dot(*b).abs().atan2(a.dot(*b)).to_degrees())).collect();
            ui::readout(ui, "how wide $AQ$, $A^2Q$, ... are", angles.join(", "));
        }
    }
}

/// The eigenvalues, as the panel lists them.
fn eigen_words(facts: &Facts2) -> String {
    match facts.eigen {
        Eigen2::Two { l, .. } => format!("${}, {}$", num(l[0], 3), num(l[1], 3)),
        Eigen2::One { l, .. } | Eigen2::Every { l } => format!("${}$ twice", num(l, 3)),
        Eigen2::Pair { re, im } => format!(r"${} \pm {}\,i$", num(re, 3), num(im, 3)),
    }
}

/// The angle of a line through 0, in degrees from 0 up to 180.
fn line_degrees(d: DVec2) -> String {
    format!("{:.1}°", d.y.atan2(d.x).to_degrees().rem_euclid(180.0))
}

// ----- Hadamard's inequality -------------------------------------------------------------

/// What Hadamard's inequality draws: the parallelogram on the columns and the rectangle
/// with sides as long as they are, standing on the same base.
#[derive(Clone, Copy, Debug)]
struct Hadamard {
    /// The column both stand on ($A\hat\imath$, unless that is 0) and the other.
    base: DVec2,
    other: DVec2,
    /// The unit arrow at right angles to the base, on the other column's side.
    up: DVec2,
    /// The parallelogram's height over the base; the rectangle's is the other's length.
    height: f64,
    /// The angle between the columns (0 to π), and their two areas.
    angle: f64,
    area: f64,
    bound: f64,
    /// The columns stand at right angles, or a column is 0: the two areas are equal.
    square: bool,
    zero_column: bool,
}

impl Hadamard {
    /// The share of the rectangle the parallelogram fills: the sine of the angle.
    fn share(&self) -> f64 {
        if self.bound > 0.0 {
            self.area / self.bound
        } else {
            1.0
        }
    }
}

/// The two shapes of Hadamard's inequality for the map `m`; none for the zero map.
fn hadamard(m: DMat2) -> Option<Hadamard> {
    let (a1, a2) = (m.x_axis, m.y_axis);
    let small = maps::TOL * maps::size(m).max(1.0);
    let (base, other) = if a1.length() > small {
        (a1, a2)
    } else if a2.length() > small {
        (a2, a1)
    } else {
        return None;
    };
    let cross = base.perp_dot(other);
    let up = maps::J * base.normalize() * if cross < 0.0 { -1.0 } else { 1.0 };
    let zero_column = a1.length() <= small || a2.length() <= small;
    let angle = a1.perp_dot(a2).abs().atan2(a1.dot(a2));
    // (at right angles to the precision the kinds are told by: the share then differs
    // from 1 by less than a hundred-millionth)
    let square = zero_column || a1.dot(a2).abs() <= maps::TOL * a1.length() * a2.length();
    Some(Hadamard { base, other, up, height: cross.abs() / base.length(), angle, area: m.determinant().abs(), bound: a1.length() * a2.length(), square, zero_column })
}

/// The inequality with this map's numbers, as the picture names the two shapes: an
/// equality when the columns stand at right angles (or one is 0).
fn hadamard_words(h: &Hadamard) -> String {
    // (the same words either way but for the sign between, so that the name keeps its
    // width and its place as the columns pass through a right angle; and "=" only
    // between numbers that are written alike, which two equal to a hundred-millionth
    // need not be)
    let (area, bound) = (num(h.area, 2), num(h.bound, 2));
    let relation = if h.square && area == bound { "=" } else { r"\le" };
    format!(r"$|\det A| = {area} {relation} {bound} = |A\hat\imath|\,|A\hat\jmath|$")
}

/// The arc from `from` round to `to` about 0 (the short way), at the radius of `from`:
/// `n` + 1 points.
fn arc(from: DVec2, to: DVec2, n: usize) -> Vec<Vec2> {
    let turn = from.perp_dot(to).atan2(from.dot(to));
    (0..=n).map(|i| (maps::turn(turn * i as f64 / n as f64) * from).as_vec2()).collect()
}

fn draw_hadamard(f: &mut Frame, cx: &mut Cx) {
    let (out, split, wpp) = (cx.lay.out, cx.lay.split, cx.lay.wpp);
    let m = cx.facts.m;
    let (a1, a2) = (m.x_axis.as_vec2(), m.y_axis.as_vec2());
    // the parallelogram on the columns, filled, its two far sides drawn
    out.fill(f, &[Vec2::ZERO, a1, a1 + a2, a2], THEOREM.a(0.14));
    segment(f, &out, split, a1, a1 + a2, 1.4, THEOREM.a(0.75));
    segment(f, &out, split, a2, a1 + a2, 1.4, THEOREM.a(0.75));
    let shown = hadamard(m);
    let corner = |h: &Hadamard| h.base + h.up * h.other.length();
    if let Some(h) = &shown {
        let (base, up, tall) = (h.base.as_vec2(), h.up.as_vec2(), h.other.length() as f32);
        let top = up * tall;
        // the rectangle as tall as the other column is long, and the parallelogram's
        // height across it
        out.fill(f, &[Vec2::ZERO, base, base + top, top], THEOREM.a(0.05));
        segment(f, &out, split, base, base + top, 2.0, THEOREM);
        segment(f, &out, split, top, base + top, 2.0, THEOREM);
        segment(f, &out, split, Vec2::ZERO, top, 2.0, THEOREM);
        let level = up * h.height as f32;
        dashed(f, &out, split, level, base + level, 1.4, THEOREM.a(0.9));
        // the way the other column would swing to stand at a right angle
        dashed_in(f, &out, DASHED_CURVES, split, &arc(h.other, h.up * h.other.length(), 48), 1.3, THEOREM.a(0.8));
        for (p, q) in [(base, base + top), (top, base + top), (Vec2::ZERO, top)] {
            cx.busy(f, Plane::Out, p, q);
        }
        let marked = if h.square && !h.zero_column { THEOREM } else { Color::CLEAR };
        right_angle(f, &out, split, Vec2::ZERO, base, up, 13.0 * wpp, marked);
        // The two areas, side by side, at the rectangle's far corner. (Two names, one
        // for each shape, would meet there whenever the columns are nearly square,
        // the parallelogram's far corner coming up to the rectangle's.)
        let far = corner(h).as_vec2();
        cx.name(Plane::Out, ("hadamard", 0u32), far, hadamard_words(h), 13.0, THEOREM.mix(pal::WHITE, 0.25), far);
    }
    let here = hadamard_here(shown.as_ref());
    cx.plaque(f, ("Hadamard's inequality", THEOREM), &[(HADAMARD_SAYS, pal::TEXT), (&here, pal::TEXT)]);
}

/// What the plaque says of Hadamard's inequality, and of this map.
const HADAMARD_SAYS: &str = r"$|\det A| \le |A\hat\imath|\,|A\hat\jmath|$: the parallelogram on the columns is no larger than the rectangle with sides as long as they are.";

fn hadamard_here(shown: Option<&Hadamard>) -> String {
    match shown {
        Some(h) if h.zero_column => "Here a column is $0$: both sides are $0$.".to_string(),
        Some(h) if h.square && num(h.area, 2) == num(h.bound, 2) => format!(r"Here $|\det A| = |A\hat\imath|\,|A\hat\jmath| = {}$: the columns stand at right angles.", num(h.bound, 2)),
        Some(h) => format!(
            r"Here $|\det A| = {} \le {} = |A\hat\imath|\,|A\hat\jmath|$: the parallelogram fills ${}$ of the rectangle, the sine of the angle between the columns, {:.1}°.",
            num(h.area, 2),
            num(h.bound, 2),
            num(h.share(), 3),
            h.angle.to_degrees()
        ),
        None => "Here both columns are $0$, and so are both sides.".to_string(),
    }
}

// ----- the transpose's determinant ---------------------------------------------------------

/// The rows of `m` as arrows: the columns of its transpose.
fn rows_of(m: DMat2) -> [DVec2; 2] {
    [DVec2::new(m.x_axis.x, m.y_axis.x), DVec2::new(m.x_axis.y, m.y_axis.y)]
}

/// The way round from the first of two arrows to the second, the short way: the angle,
/// anticlockwise positive (0 for arrows along one line, or where one of them is 0).
fn turn_between(a: DVec2, b: DVec2) -> f64 {
    let s = a.perp_dot(b);
    if s == 0.0 {
        0.0
    } else {
        s.atan2(a.dot(b))
    }
}

/// Which way round a pair of arrows goes, in words.
fn way_round(turn: f64) -> &'static str {
    if turn > 0.0 {
        "anticlockwise"
    } else if turn < 0.0 {
        "clockwise"
    } else {
        "neither: along one line"
    }
}

/// How many points the small curved arrows at 0 are drawn with.
const TURN_POINTS: usize = 24;

/// A small curved arrow at 0 from the direction of `a` round to that of `b`, the short
/// way, `radius` (plane units) out: always as many points, unseen where the two lie
/// along one line.
#[allow(clippy::too_many_arguments)]
fn turn_mark(f: &mut Frame, pane: &Pane, split: bool, a: DVec2, b: DVec2, radius: f32, color: Color) {
    let turn = turn_between(a, b);
    let from = a.try_normalize().unwrap_or(DVec2::X) * radius as f64;
    let points: Vec<Vec2> = (0..=TURN_POINTS).map(|i| (maps::turn(turn * i as f64 / TURN_POINTS as f64) * from).as_vec2()).collect();
    path_in(f, pane, CURVES, split, &points, 1.8, if turn == 0.0 { Color::CLEAR } else { color });
    if turn != 0.0 {
        let n = points.len();
        head(f, pane, points[n - 1], points[n - 1] - points[n - 3], radius * 0.3, color);
    }
}

/// A filled arrowhead with its tip at `at`, pointing along `dir`, `size` (plane units)
/// long. (Filled triangles are not followed from frame to frame: one that comes and
/// goes puts nothing else out of its place.)
fn head(f: &mut Frame, pane: &Pane, at: Vec2, dir: Vec2, size: f32, color: Color) {
    let Some(d) = dir.try_normalize() else { return };
    if !pane.sees(at) {
        return;
    }
    let side = Vec2::new(-d.y, d.x) * size * 0.42;
    let base = at - d * size;
    f.dl.tris_alpha.tri(pane.at(at), pane.at(base + side), pane.at(base - side), color);
}

/// A parallelogram on two arrows from 0: filled, with its two far sides drawn (the
/// arrows themselves are drawn by whoever owns them).
#[allow(clippy::too_many_arguments)]
fn parallelogram(f: &mut Frame, pane: &Pane, split: bool, a: Vec2, b: Vec2, fill: f32, width: f32, color: Color) {
    pane.fill(f, &[Vec2::ZERO, a, a + b, b], color.a(fill));
    segment(f, pane, split, a, a + b, width, color.a(0.8));
    segment(f, pane, split, b, a + b, width, color.a(0.8));
}

/// Where a name goes beyond the far corner of a parallelogram from 0: away from 0.
fn outwards(p: Vec2) -> Vec2 {
    if p.length_squared() > 1e-12 {
        p
    } else {
        Vec2::new(1.0, -1.0)
    }
}

fn draw_transpose(f: &mut Frame, cx: &mut Cx) {
    let (inp, out, split, wpp) = (cx.lay.inp, cx.lay.out, cx.lay.split, cx.lay.wpp);
    let m = cx.facts.m;
    let [r1, r2] = rows_of(m);
    let (c1, c2) = (m.x_axis, m.y_axis);
    // (the two numbers are the same products in the same order: equal to the last bit)
    let det = c1.perp_dot(c2);
    // the rows and their parallelogram, before the map; the columns', after it
    let (p1, p2) = (r1.as_vec2(), r2.as_vec2());
    parallelogram(f, &inp, split, p1, p2, 0.16, 1.4, THEOREM);
    parallelogram(f, &out, split, c1.as_vec2(), c2.as_vec2(), 0.1, 1.6, OTHER_TONE);
    for (k, (p, name)) in [(p1, "$r_1$"), (p2, "$r_2$")].into_iter().enumerate() {
        cx.arrow(f, Plane::In, p, 2.6, THEOREM);
        // (not named where it is no arrow, nor on a column's tip, whose own name is
        // there: a symmetric matrix's rows are its columns)
        let on_a_column = !split && [c1, c2].iter().any(|c| (c.as_vec2() - p).length() < 24.0 * wpp);
        if p.length() > 6.0 * wpp && !on_a_column {
            cx.name(Plane::In, ("row", k), p, name, 15.0, THEOREM, outwards(p));
        }
    }
    // which way round each pair goes (the columns' a little further out, to be told
    // apart where the planes lie on top of each other)
    turn_mark(f, &inp, split, r1, r2, 32.0 * wpp, THEOREM.mix(pal::WHITE, 0.45));
    turn_mark(f, &out, split, c1, c2, 46.0 * wpp, OTHER_TONE);
    // the two areas, at the far corners (in one name where the planes lie on top of
    // each other and the corners close together, as for a matrix nearly symmetric)
    let (rows_far, cols_far) = (p1 + p2, (c1 + c2).as_vec2());
    if cx.facts.rank == 0 {
        // (no parallelograms to name: the plaque and the panel say both are 0)
    } else if !split && (rows_far - cols_far).length() < 90.0 * wpp {
        cx.name(Plane::Out, ("transpose", 0u32), cols_far, format!(r"$\det A^\top = \det A = {}$", num(det, 2)), 13.0, THEOREM.mix(OTHER_TONE, 0.5), outwards(cols_far));
    } else {
        cx.name(Plane::In, ("transpose", 0u32), rows_far, format!(r"$\det A^\top = {}$", num(det, 2)), 13.0, THEOREM, outwards(rows_far));
        cx.name(Plane::Out, ("transpose", 1u32), cols_far, format!(r"$\det A = {}$", num(det, 2)), 13.0, OTHER_TONE, outwards(cols_far));
    }
    let here = transpose_here(&cx.facts);
    cx.plaque(f, ("The transpose's determinant", THEOREM), &[(TRANSPOSE_SAYS, pal::TEXT), (&here, pal::TEXT)]);
}

/// What the plaque says of the transpose's determinant, and of this map.
const TRANSPOSE_SAYS: &str = r"$\det A^\top = \det A$: the parallelogram on the rows of $A$ has the area of the one on its columns, and the same side up.";

fn transpose_here(facts: &Facts2) -> String {
    match facts.rank {
        2 => format!("Here both are ${}$, and both pairs go round {}.", num(facts.det, 2), way_round(facts.det)),
        1 => "Here both are $0$: the rows lie along one line, and so do the columns.".to_string(),
        _ => "Here both are $0$: every entry is $0$.".to_string(),
    }
}

// ----- Cramer's rule -------------------------------------------------------------------

/// The handle of the target b (the theorems' handles are 70 to 79).
const TARGET: u32 = 70;

/// What becomes of the equation A x = b.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Solved {
    /// One answer (det A is not 0).
    One(DVec2),
    /// A whole line of them: `through` (the shortest) plus any multiple of `along`.
    Line { through: DVec2, along: DVec2 },
    /// Every input (A is 0, and so is b).
    Every,
    /// None: b is off what the map reaches.
    Nothing,
}

/// How far from what the map reaches (as a share of b's size, or of 1) b may be and
/// still count as on it: the target is drawn onto it from a few pixels off.
const ON: f64 = 1e-5;

/// Cramer's rule for the map of `facts` and the target `b`: det A, the two areas over
/// it, det[b Aĵ] and det[Aî b], and what becomes of A x = b.
fn cramer(facts: &Facts2, b: DVec2) -> (f64, [f64; 2], Solved) {
    let m = facts.m;
    let (a1, a2) = (m.x_axis, m.y_axis);
    let det = a1.perp_dot(a2);
    let over = [b.perp_dot(a2), a1.perp_dot(b)];
    let near = ON * b.length().max(1.0);
    let solved = match facts.rank {
        2 => Solved::One(DVec2::new(over[0] / det, over[1] / det)),
        1 => {
            let (u, v) = (facts.u()[0], facts.v());
            let reach = u * u.dot(b);
            if (reach - b).length() <= near {
                Solved::Line { through: v[0] * (u.dot(b) / facts.sigma[0]), along: v[1] }
            } else {
                Solved::Nothing
            }
        }
        _ if b.length() <= near => Solved::Every,
        _ => Solved::Nothing,
    };
    (det, over, solved)
}

/// Where a target dragged to `b` goes: onto the line the map reaches (or onto 0, for
/// the zero map) if it is within `reach` of it, where the equation has answers.
fn snapped(facts: &Facts2, b: Vec2, reach: f32) -> Vec2 {
    match facts.rank {
        1 => {
            let u = facts.u()[0].as_vec2();
            let on = u * u.dot(b);
            if (on - b).length() <= reach {
                on
            } else {
                b
            }
        }
        0 if b.length() <= reach => Vec2::ZERO,
        _ => b,
    }
}

fn draw_cramer(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (inp, out, split, wpp) = (cx.lay.inp, cx.lay.out, cx.lay.split, cx.lay.wpp);
    let facts = cx.facts;
    // the target, dragged (while the picture shows the map itself) onto what the map
    // reaches when it comes within a few pixels of it
    let mut b = state.target;
    if cx.settled {
        if out.drag(f, TARGET, &mut b, THEOREM) {
            state.target = snapped(&facts, b, 7.0 * wpp);
        }
    } else {
        out.dot(f, b, 12.0, THEOREM);
    }
    let b = state.target;
    let (det, over, solved) = cramer(&facts, b.as_dvec2());
    let (a1, a2) = (facts.m.x_axis.as_vec2(), facts.m.y_axis.as_vec2());
    // the two parallelograms whose areas are the numerators, and b itself
    parallelogram(f, &out, split, b, a2, 0.13, 1.3, THEOREM);
    parallelogram(f, &out, split, a1, b, 0.13, 1.3, OTHER_TONE);
    segment(f, &out, split, Vec2::ZERO, b, 1.6, THEOREM.mix(pal::WHITE, 0.3));
    cx.busy(f, Plane::Out, Vec2::ZERO, b);
    cx.name(Plane::Out, ("cramer", 0u32), b, "$b$", 15.0, THEOREM.mix(pal::WHITE, 0.3), outwards(b));
    if facts.rank > 0 {
        let names = [format!(r"$\det[\,b \;\; A\hat\jmath\,] = {}$", num(over[0], 2)), format!(r"$\det[\,A\hat\imath \;\; b\,] = {}$", num(over[1], 2))];
        for (k, (corner, color)) in [(b + a2, THEOREM), (a1 + b, OTHER_TONE)].into_iter().enumerate() {
            cx.name(Plane::Out, ("cramer", 1 + k as u32), corner, names[k].as_str(), 13.0, color, outwards(corner));
        }
    }
    // the path to b, x₁ along Aî and x₂ along Aĵ, and x itself before the map (drawn
    // unseen where there is no one answer: as many lines in every frame)
    let x = if let Solved::One(x) = solved { x.as_vec2() } else { Vec2::ZERO };
    let seen = matches!(solved, Solved::One(_)) && x.is_finite();
    let tone = |c: Color| if seen { c } else { Color::CLEAR };
    let leg = a1 * x.x;
    segment(f, &out, split, Vec2::ZERO, leg, 2.6, tone(THEOREM));
    segment(f, &out, split, leg, b, 2.6, tone(OTHER_TONE));
    dashed(f, &inp, split, Vec2::ZERO, Vec2::new(x.x, 0.0), 1.4, tone(THEOREM.a(0.8)));
    dashed(f, &inp, split, Vec2::new(x.x, 0.0), x, 1.4, tone(OTHER_TONE.a(0.8)));
    if seen {
        head(f, &out, leg, leg, 9.0 * wpp, THEOREM);
        head(f, &out, b, b - leg, 9.0 * wpp, OTHER_TONE);
        cx.busy(f, Plane::Out, Vec2::ZERO, leg);
        cx.busy(f, Plane::Out, leg, b);
        let across = |d: Vec2| Vec2::new(-d.y, d.x);
        cx.name(Plane::Out, ("cramer", 3u32), leg * 0.5, r"$x_1 A\hat\imath$", 13.0, THEOREM, across(leg));
        cx.name(Plane::Out, ("cramer", 4u32), (leg + b) * 0.5, r"$x_2 A\hat\jmath$", 13.0, OTHER_TONE, across(b - leg));
        inp.dot(f, x, 9.0, THEOREM.mix(pal::WHITE, 0.3));
        cx.name(Plane::In, ("cramer", 5u32), x, "$x$", 15.0, THEOREM.mix(pal::WHITE, 0.3), outwards(x));
    }
    // with det A = 0: what the map reaches, and the answers, if there are any
    let reached = facts.u()[0].as_vec2();
    let across = (out.max - out.min).length();
    dashed(f, &out, split, -reached * across, reached * across, 1.4, if facts.rank == 1 { THEOREM.a(0.8) } else { Color::CLEAR });
    let (through, along) = if let Solved::Line { through, along } = solved { (through.as_vec2(), along.as_vec2()) } else { (Vec2::ZERO, Vec2::X) };
    let line = matches!(solved, Solved::Line { .. });
    dashed(f, &inp, split, through - along * across, through + along * across, 1.6, if line { THEOREM } else { Color::CLEAR });
    let quiet = Vec2::new(1.0, -1.0);
    match solved {
        Solved::One(_) => {}
        Solved::Line { .. } => {
            cx.busy(f, Plane::In, through - along * across, through + along * across);
            cx.name(Plane::In, ("cramer", 6u32), through + along * (160.0 * wpp), "every input on this line lands on $b$", 12.5, THEOREM, Vec2::new(-along.y, along.x));
        }
        Solved::Every => cx.name(Plane::Out, ("cramer", 6u32), quiet * (90.0 * wpp), "every input lands on $b = 0$", 12.5, THEOREM, quiet),
        Solved::Nothing => {
            // (on the side of b away from what the map reaches)
            let reach = if facts.rank == 1 { reached * reached.dot(b) } else { Vec2::ZERO };
            let away = if (b - reach).length_squared() > 1e-12 { b - reach } else { Vec2::new(1.0, 1.0) };
            cx.name(Plane::Out, ("cramer", 6u32), b, "no input lands on $b$", 12.5, THEOREM, away);
        }
    }
    if facts.rank == 1 {
        cx.busy(f, Plane::Out, -reached * across, reached * across);
    }
    let here = cramer_here(facts.rank, det, over, solved);
    cx.plaque(f, ("Cramer's rule", THEOREM), &[(CRAMER_SAYS, pal::TEXT), (&here, pal::TEXT)]);
}

/// What the plaque says of Cramer's rule, and of this map and target.
const CRAMER_SAYS: &str = r"$x_1 = \det[\,b \;\; A\hat\jmath\,] / \det A$ and $x_2 = \det[\,A\hat\imath \;\; b\,] / \det A$: the answer to $Ax = b$, as areas over the area on the columns.";

fn cramer_here(rank: usize, det: f64, over: [f64; 2], solved: Solved) -> String {
    match solved {
        // (to three figures: with entries near 100 an answer can be a few thousandths)
        Solved::One(x) => format!(
            r"Here $x_1 = {} / {} = {}$ and $x_2 = {} / {} = {}$.",
            num_sig(over[0], 3),
            num_sig(det, 3),
            num_sig(x.x, 3),
            num_sig(over[1], 3),
            num_sig(det, 3),
            num_sig(x.y, 3)
        ),
        Solved::Line { .. } => r"Here $\det A = 0$: there is nothing to divide by. $b$ is on the line the map reaches, both areas are $0$, and a whole line of inputs lands on $b$.".to_string(),
        Solved::Every => r"Here every entry is $0$: every input lands on $0$, which is $b$.".to_string(),
        Solved::Nothing if rank == 0 => r"Here every entry is $0$: every input lands on $0$, and none on $b$.".to_string(),
        Solved::Nothing => r"Here $\det A = 0$: there is nothing to divide by, and $b$ is off the line the map reaches, so no input lands on it.".to_string(),
    }
}

// ----- rank and nullity: the four subspaces ------------------------------------------------

/// A point well along a line through 0 (`d`, a unit arrow, `along` plane units out) on
/// whichever side of 0 is nearer the middle of what the plane shows: where a name of
/// the line is in sight.
fn along_line(pane: &Pane, d: Vec2, along: f32) -> Vec2 {
    let middle = (pane.min + pane.max) * 0.5;
    if (d * along - middle).length() <= (-d * along - middle).length() {
        d * along
    } else {
        -d * along
    }
}

fn draw_ranks(f: &mut Frame, cx: &mut Cx) {
    let (inp, out, split, wpp) = (cx.lay.inp, cx.lay.out, cx.lay.split, cx.lay.wpp);
    let facts = cx.facts;
    let m = facts.m;
    let [r1, r2] = rows_of(m);
    let (c1, c2) = (m.x_axis.as_vec2(), m.y_axis.as_vec2());
    let (v, u) = (facts.v(), facts.u());
    // (on a squashed plane: the row space and the null space before the map, the column
    // space and the null space of the transpose after it)
    let (rows_line, kernel, reached, left) = (v[0].as_vec2(), v[1].as_vec2(), u[0].as_vec2(), u[1].as_vec2());
    let across = (inp.max - inp.min).length().max((out.max - out.min).length());
    // the rows as arrows, before the map
    for (k, (r, name)) in [(r1.as_vec2(), "$r_1$"), (r2.as_vec2(), "$r_2$")].into_iter().enumerate() {
        cx.arrow(f, Plane::In, r, 2.4, OTHER_TONE);
        let on_a_column = !split && [c1, c2].iter().any(|c| (*c - r).length() < 24.0 * wpp);
        if r.length() > 6.0 * wpp && !on_a_column {
            cx.name(Plane::In, ("rank row", k), r, name, 15.0, OTHER_TONE, outwards(r));
        }
    }
    // the four lines of a squashed plane, drawn in every frame (unseen otherwise), each
    // pair with the right angle between them marked
    let line = facts.rank == 1;
    let tone = |c: Color| if line { c } else { Color::CLEAR };
    segment(f, &inp, split, -rows_line * across, rows_line * across, 1.3, tone(OTHER_TONE.a(0.7)));
    dashed(f, &inp, split, -kernel * across, kernel * across, 2.2, tone(THEOREM));
    segment(f, &out, split, -reached * across, reached * across, 1.8, tone(OTHER_TONE.a(0.85)));
    dashed(f, &out, split, -left * across, left * across, 1.6, tone(THEOREM.a(0.85)));
    let mark = 14.0 * wpp;
    right_angle(f, &inp, split, Vec2::ZERO, rows_line, kernel, mark, tone(THEOREM.mix(pal::WHITE, 0.3)));
    right_angle(f, &out, split, Vec2::ZERO, reached, left, mark * 1.6, tone(OTHER_TONE.mix(pal::WHITE, 0.3)));
    let far = 190.0 * wpp;
    let side = |d: Vec2| Vec2::new(-d.y, d.x);
    match facts.rank {
        1 => {
            for (plane, d) in [(Plane::In, rows_line), (Plane::In, kernel), (Plane::Out, reached), (Plane::Out, left)] {
                cx.busy(f, plane, -d * across, d * across);
            }
            cx.name(Plane::In, ("rank", 0u32), along_line(&inp, kernel, far), "sent to $0$: the null space", 12.5, THEOREM, side(kernel));
            cx.name(Plane::In, ("rank", 1u32), along_line(&inp, rows_line, far * 1.2), "the rows' line: the row space", 12.5, OTHER_TONE, side(rows_line));
            cx.name(Plane::Out, ("rank", 2u32), along_line(&out, reached, far * 1.4), "reached: the column space", 12.5, OTHER_TONE, -side(reached));
            cx.name(Plane::Out, ("rank", 3u32), along_line(&out, left, far * 0.9), r"sent to $0$ by $A^\top$", 12.5, THEOREM, -side(left));
        }
        2 => {
            inp.dot(f, Vec2::ZERO, 10.0, THEOREM);
            let quiet = Vec2::new(1.0, -1.0);
            cx.name(Plane::In, ("rank", 0u32), Vec2::ZERO, "only $0$ is sent to $0$", 12.5, THEOREM, quiet);
            cx.name(Plane::Out, ("rank", 2u32), quiet.normalize() * far, "the map reaches the whole plane", 12.5, OTHER_TONE, quiet);
        }
        _ => {
            inp.fill(f, &[inp.min, Vec2::new(inp.max.x, inp.min.y), inp.max, Vec2::new(inp.min.x, inp.max.y)], THEOREM.a(0.06));
            out.dot(f, Vec2::ZERO, 10.0, OTHER_TONE);
            let quiet = Vec2::new(1.0, -1.0);
            cx.name(Plane::In, ("rank", 0u32), quiet.normalize() * far, "every input is sent to $0$", 12.5, THEOREM, quiet);
            cx.name(Plane::Out, ("rank", 2u32), Vec2::ZERO, "the map reaches only $0$", 12.5, OTHER_TONE, -quiet);
        }
    }
    let here = ranks_here(&facts);
    cx.plaque(f, ("Rank and nullity", THEOREM), &[(RANKS_SAYS, pal::TEXT), (&here, pal::TEXT)]);
}

/// What the plaque says of rank and nullity, and of this map.
const RANKS_SAYS: &str = r"$\rank A + \dim \ker A = 2$: what the map reaches and what it sends to $0$ share out the plane's two dimensions. The inputs sent to $0$ are those at right angles to every row; what is reached is at right angles to what $A^\top$ sends to $0$.";

fn ranks_here(facts: &Facts2) -> String {
    match facts.rank {
        2 => format!(
            r"Here $2 + 0 = 2$: only $0$ is sent to $0$, and the map reaches the whole plane. There is little to see: the nearest map of rank 1 is ${}$ away (the button).",
            num(facts.sigma[1], 2)
        ),
        1 => format!(
            r"Here $1 + 1 = 2$: the inputs along the line at {} are sent to $0$, at right angles to the rows, and the map reaches the line at {}.",
            line_degrees(facts.v()[1]),
            line_degrees(facts.u()[0])
        ),
        _ => r"Here $0 + 2 = 2$: every input is sent to $0$, and the map reaches only $0$.".to_string(),
    }
}

// ----- the spectral theorem ---------------------------------------------------------------

/// The angle (radians, 0 to a right angle) between the lines through 0 along `a` and `b`.
fn lines_apart(a: DVec2, b: DVec2) -> f64 {
    a.perp_dot(b).abs().atan2(a.dot(b).abs())
}

/// The cosine of the angle between the eigenvector lines of a matrix that has two, from
/// its entries alone: $|a_{21} - a_{12}| / \sqrt{(a_{11} - a_{22})^2 + (a_{12} + a_{21})^2}$.
fn lines_cosine(m: DMat2) -> f64 {
    let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
    (c - b).abs() / ((a - d).powi(2) + (b + c).powi(2)).sqrt()
}

/// Is the map symmetric, for the spectral theorem's picture: symmetric to the precision
/// the kinds are told by, and with two eigenvector lines or every line. (A matrix
/// within that precision of being symmetric and of having its eigenvalue twice may be
/// found to have one line: it is taken to be what it is found to be.)
fn spectral_symmetric(facts: &Facts2) -> bool {
    facts.is(Kind2::Symmetric) && matches!(facts.eigen, Eigen2::Two { .. } | Eigen2::Every { .. })
}

fn draw_spectral(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (out, split, wpp) = (cx.lay.out, cx.lay.split, cx.lay.wpp);
    let facts = cx.facts;
    let symmetric = spectral_symmetric(&facts);
    let across = (out.max - out.min).length();
    // this map's eigenvector lines, each kept in its place from frame to frame
    let lines = match facts.eigen {
        Eigen2::Two { v, .. } => {
            let (_, dirs) = super::eigen::follow(state.slots, v);
            state.slots = Some(dirs);
            Some(dirs)
        }
        _ => {
            state.slots = None;
            None
        }
    };
    let one = if let Eigen2::One { v, .. } = facts.eigen { Some(v) } else { None };
    // (every line in every frame, unseen where there is none)
    let tone = |on: bool, c: Color| if on { c } else { Color::CLEAR };
    let [e0, e1] = lines.unwrap_or([DVec2::X, DVec2::Y]).map(|e| e.as_vec2());
    for e in [e0, e1] {
        segment(f, &out, split, -e * across, e * across, 1.7, tone(lines.is_some(), THEOREM.a(0.8)));
    }
    let e = one.unwrap_or(DVec2::X).as_vec2();
    segment(f, &out, split, -e * across, e * across, 1.7, tone(one.is_some(), THEOREM.a(0.8)));
    // the symmetric part's lines, where the button goes: at right angles always
    let (sym, _) = facts.sym_skew();
    let sym_lines = if let Eigen2::Two { v, .. } = Facts2::of(sym).eigen { Some(v) } else { None };
    let teal = sym_lines.is_some() && !symmetric;
    for s in sym_lines.unwrap_or([DVec2::X, DVec2::Y]) {
        let s = s.as_vec2();
        dashed(f, &out, split, -s * across, s * across, 1.3, tone(teal, OTHER_TONE.a(0.7)));
    }
    // the angle between the two lines: its arc the short way, or the mark of a right angle
    let e1 = if e0.dot(e1) < 0.0 { -e1 } else { e1 };
    let radius = 60.0 * wpp;
    let swing = arc(e0.as_dvec2() * radius as f64, e1.as_dvec2(), 32);
    path_in(f, &out, CURVES, split, &swing, 2.2, tone(lines.is_some() && !symmetric, THEOREM));
    right_angle(f, &out, split, Vec2::ZERO, e0, e1, 16.0 * wpp, tone(lines.is_some() && symmetric, THEOREM));
    let quiet = Vec2::new(1.0, -1.0).normalize();
    match (lines, one) {
        (Some([a, b]), _) => {
            for e in [e0, e1] {
                cx.busy(f, Plane::Out, -e * across, e * across);
            }
            let mid = (e0 + e1).normalize_or(e0) * radius;
            let words = if symmetric { "90°: at right angles".to_string() } else { format!("{:.1}°", lines_apart(a, b).to_degrees()) };
            cx.name(Plane::Out, ("spectral", 0u32), mid, words, 13.0, THEOREM.mix(pal::WHITE, 0.3), mid);
        }
        (None, Some(_)) => {
            cx.busy(f, Plane::Out, -e * across, e * across);
            // (along the line on the side away from the columns, where their names are)
            let away = if e.dot(cx.a.x_axis + cx.a.y_axis) > 0.0 { -e } else { e };
            cx.name(Plane::Out, ("spectral", 0u32), away * (190.0 * wpp), "one line: the two have met", 12.5, THEOREM, Vec2::new(-e.y, e.x));
        }
        _ => {
            let words = if let Eigen2::Every { .. } = facts.eigen { "every line stays put: any two at right angles will do" } else { "no line stays put: a complex pair" };
            cx.name(Plane::Out, ("spectral", 0u32), quiet * (120.0 * wpp), words, 12.5, THEOREM, quiet);
        }
    }
    let here = spectral_here(&facts);
    cx.plaque(f, ("The spectral theorem", THEOREM), &[(SPECTRAL_SAYS, pal::TEXT), (&here, pal::TEXT)]);
}

/// What the plaque says of the spectral theorem, and of this map.
const SPECTRAL_SAYS: &str = r"A symmetric matrix has real eigenvalues and eigenvector lines at right angles: it stretches the plane along two lines at right angles, by $\lambda_1$ along one and $\lambda_2$ along the other.";

fn spectral_here(facts: &Facts2) -> String {
    let m = facts.m;
    let skew = format!(r"$a_{{12}} - a_{{21}} = {}$", num_sig(m.y_axis.x - m.x_axis.y, 3));
    match (spectral_symmetric(facts), facts.eigen) {
        (true, Eigen2::Two { l, .. }) => format!(r"Here $A$ is symmetric: it stretches by ${}$ and by ${}$, along lines at right angles.", num(l[0], 2), num(l[1], 2)),
        (true, _) => r"Here $A$ is a multiple of the identity: every line stays put, and any two at right angles will do.".to_string(),
        (false, Eigen2::Two { v, .. }) => format!("Here {skew}: not symmetric, and the lines meet at {:.1}°. Teal: the lines of its symmetric part.", lines_apart(v[0], v[1]).to_degrees()),
        (false, Eigen2::One { .. }) => format!("Here {skew}: not symmetric, and its two lines have met in one. Teal: the lines of its symmetric part."),
        (false, _) => format!("Here {skew}: not symmetric, and no line stays put: the eigenvalues are a complex pair. Teal: the lines of its symmetric part."),
    }
}

// ----- Perron–Frobenius ------------------------------------------------------------------

/// How many times the picture applies the map to the positive quarter.
const TIMES: usize = 6;
/// The least an entry is set to by the button: the nearest map with every entry at
/// least this.
const LEAST: f64 = 0.1;

/// The wedges $AQ$, $A^2Q$, …, up to `times`: each as the unit arrows along its two
/// edges, where $A^k\hat\imath$ and $A^k\hat\jmath$ point (the wedge is every sum of
/// the two with weights not negative). They stop where an edge lands on 0.
fn wedges(m: DMat2, times: usize) -> Vec<[DVec2; 2]> {
    let mut edges = [DVec2::X, DVec2::Y];
    let mut out = Vec::with_capacity(times);
    for _ in 0..times {
        // (each edge kept of length 1: the wedge is the same, and nothing overflows)
        match ((m * edges[0]).try_normalize(), (m * edges[1]).try_normalize()) {
            (Some(a), Some(b)) => {
                edges = [a, b];
                out.push(edges);
            }
            _ => break,
        }
    }
    out
}

/// The entries of `m` that are not positive, as the plaque names them.
fn not_positive(m: DMat2) -> Vec<String> {
    let entries = [("11", m.x_axis.x), ("12", m.y_axis.x), ("21", m.x_axis.y), ("22", m.y_axis.y)];
    entries.iter().filter(|(_, e)| e.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)).map(|(at, e)| format!("$a_{{{at}}} = {}$", num(*e, 2))).collect()
}

/// For a map with every entry positive: its largest eigenvalue, the other, and the
/// eigenvector of the largest with both components positive (of length 1).
fn perron(m: DMat2) -> Option<(f64, f64, DVec2)> {
    if !m.to_cols_array().iter().all(|e| *e > 0.0) {
        return None;
    }
    let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
    // (the roots worked out here, not taken from the kinds' tolerance: with every
    // entry positive the discriminant is above (a − d)² and the roots are apart)
    let root = ((a - d).powi(2) + 4.0 * b * c).sqrt();
    let (l1, l2) = (0.5 * (a + d + root), 0.5 * (a + d - root));
    let e = DVec2::new(b, l1 - a).try_normalize()?;
    Some((l1, l2, e))
}

/// The point `want` (plane units) out from 0 along the unit arrow `d`, or nearer, so
/// as to be well inside what the plane shows (on a narrow plane, a name placed at a
/// fixed distance would be off it, or under what lies over the picture).
fn within(pane: &Pane, d: Vec2, want: f32) -> Vec2 {
    let edge = |lo: f32, hi: f32, step: f32| if step > 1e-6 { hi / step } else if step < -1e-6 { lo / step } else { f32::MAX };
    let room = edge(pane.min.x, pane.max.x, d.x).min(edge(pane.min.y, pane.max.y, d.y)).max(0.0);
    d * want.min(0.6 * room)
}

/// A filled wedge of a plane from 0 between the unit arrows `a` and `b` (the short way
/// round), `reach` out.
fn wedge_fill(f: &mut Frame, pane: &Pane, a: DVec2, b: DVec2, reach: f32, color: Color) {
    let turn = a.perp_dot(b).atan2(a.dot(b));
    // (a wedge of half a turn or more is no wedge: the edges point opposite ways)
    if turn.abs() > std::f64::consts::PI - 1e-3 {
        return;
    }
    const ROUND: usize = 24;
    let corners: Vec<Vec2> = std::iter::once(Vec2::ZERO).chain((0..=ROUND).map(|i| (maps::turn(turn * i as f64 / ROUND as f64) * a).as_vec2() * reach)).collect();
    pane.fill(f, &corners, color);
}

fn draw_perron(f: &mut Frame, cx: &mut Cx) {
    let (inp, out, split, wpp) = (cx.lay.inp, cx.lay.out, cx.lay.split, cx.lay.wpp);
    let m = cx.facts.m;
    let reach = (out.max - out.min).length().max((inp.max - inp.min).length());
    // the positive quarter, before the map
    let (x, y) = (Vec2::X * reach, Vec2::Y * reach);
    inp.fill(f, &[Vec2::ZERO, x, x + y, y], THEOREM.a(0.07));
    segment(f, &inp, split, Vec2::ZERO, x, 1.4, THEOREM.a(0.55));
    segment(f, &inp, split, Vec2::ZERO, y, 1.4, THEOREM.a(0.55));
    // AQ, A²Q, ...: each filled faintly, so that where they lie on one another the
    // colour deepens; their edges stronger as they go
    let shown = wedges(m, TIMES);
    // (Q named near one of its edges: on a plane of its own the lower, and on the
    // planes on top of each other the one further from where AQ lies)
    let near_x = Vec2::from_angle(10f32.to_radians());
    let near_y = Vec2::from_angle(80f32.to_radians());
    let named_at = match shown.first().and_then(|[a, b]| (*a + *b).try_normalize()) {
        Some(middle) if !split && middle.as_vec2().dot(near_x) > middle.as_vec2().dot(near_y) => near_y,
        _ => near_x,
    };
    cx.name(Plane::In, ("perron", 0u32), within(&inp, named_at, 330.0 * wpp), "$Q$: the positive quarter", 12.5, THEOREM.mix(pal::WHITE, 0.3), Vec2::new(named_at.y, -named_at.x));
    for k in 0..TIMES {
        let (a, b, seen) = shown.get(k).map_or((DVec2::X, DVec2::Y, false), |w| (w[0], w[1], true));
        if seen {
            wedge_fill(f, &out, a, b, reach, THEOREM.a(0.08));
        }
        let color = if seen { THEOREM.a(0.3 + 0.1 * k as f32) } else { Color::CLEAR };
        segment(f, &out, split, Vec2::ZERO, a.as_vec2() * reach, 1.2, color);
        segment(f, &out, split, Vec2::ZERO, b.as_vec2() * reach, 1.2, color);
    }
    if let Some([a, b]) = shown.first() {
        if let Some(middle) = (*a + *b).try_normalize() {
            let at = within(&out, middle.as_vec2(), 380.0 * wpp);
            cx.name(Plane::Out, ("perron", 1u32), at, "$AQ$", 14.0, THEOREM.mix(pal::WHITE, 0.3), Vec2::new(-middle.y as f32, middle.x as f32));
        }
    }
    // the line the wedges close on, when the theorem speaks of this map
    let line = perron(m);
    let e = line.map_or(Vec2::X, |(_, _, e)| e.as_vec2());
    segment(f, &out, split, -e * reach, e * reach, 2.6, if line.is_some() { THEOREM } else { Color::CLEAR });
    match line {
        Some((l1, _, _)) => {
            cx.busy(f, Plane::Out, -e * reach, e * reach);
            // (named on its other half, through the negative quarter, where no wedge is)
            cx.name(Plane::Out, ("perron", 2u32), within(&out, -e, 170.0 * wpp), format!(r"$\lambda_1 = {}$: the wedges close on this line", num(l1, 2)), 12.5, THEOREM.mix(pal::WHITE, 0.3), Vec2::new(e.y, -e.x));
        }
        None => {
            let at = Vec2::new(1.0, -1.0).normalize() * (150.0 * wpp);
            cx.name(Plane::Out, ("perron", 2u32), at, "an entry is not positive: the theorem says nothing", 12.5, THEOREM, Vec2::new(1.0, -1.0));
        }
    }
    let here = perron_here(m);
    cx.plaque(f, ("Perron–Frobenius", THEOREM), &[(PERRON_SAYS, pal::TEXT), (&here, pal::TEXT)]);
}

/// What the plaque says of Perron and Frobenius's theorem, and of this map.
const PERRON_SAYS: &str = r"If every entry of $A$ is positive, its eigenvalue of largest size, $\lambda_1$, is positive and not repeated, and its eigenvector line runs through $Q$, the only one that does. $A$, again and again, turns every arrow of $Q$ towards that line.";

fn perron_here(m: DMat2) -> String {
    match perron(m) {
        Some((l1, l2, _)) => format!(
            r"Here $\lambda_1 = {}$ and $\lambda_2 = {}$: in the end each wedge is $|\lambda_2| / \lambda_1 = {}$ times as wide as the one before.",
            num(l1, 2),
            num(l2, 2),
            num(l2.abs() / l1, 3)
        ),
        None => {
            let entries = not_positive(m);
            let verb = if entries.len() == 1 { "is" } else { "are" };
            format!("Here {} {verb} not positive: the theorem says nothing of this map. Drawn: what it does to $Q$ all the same.", entries.join(", "))
        }
    }
}

// ----- drawing in batches of this file's own ----------------------------------------------

/// The batches this file draws its lines in, of the kinds 13 to 19 the scene keeps for
/// it (see `eigen::own`): a line that may leave the picture, or a curve whose number of
/// points changes, would otherwise put every point after it out of its place, which
/// `eidos motion` sees as a jump. Straight lines go two points each, every frame, solid
/// ones in 13 and dashed ones in 14; curves of a fixed number of points (`path_in`) in
/// 15; dashed curves, whose dashes are as many as their length asks, in 16 to 19, one
/// a batch.
const SOLID: u8 = 13;
const DASHED: u8 = 14;
const CURVES: u8 = 15;
const DASHED_CURVES: u8 = 16;
/// Dashed lines, as the scene's other dashes are.
const DASH: LineStyle = LineStyle { width_scale: 1.0, intensity: 1.0, depth_bias: 2e-4, fade_power: 0.0, dash: 9.0, duty: 0.55, taper: 0.0, tint: [1.0; 4] };

fn dashed_batch<'b>(f: &'b mut Frame<'_>, k: u8) -> &'b mut crate::gfx::draw::LineBatch {
    f.dl.lines_with(LineKind::Blend, LineStyle { fade_power: 200.0 + k as f32, ..DASH })
}

/// Make every batch of this file's own in this frame, drawn in or not (a batch left
/// empty for a frame is let go, and comes back after all the others).
fn hold(f: &mut Frame) {
    super::eigen::hold(f, SOLID..SOLID + 1);
    super::eigen::hold(f, CURVES..CURVES + 1);
    super::eigen::hold(f, DASHED_CURVES..DASHED_CURVES + 4);
    let corner = f.hud(Vec2::ZERO);
    dashed_batch(f, DASHED).segment(corner, corner, 1.0, Color::CLEAR);
}

/// A straight line of a plane, as two points in every frame (unseen, at the corner,
/// when it is out of sight): with the planes on top of each other it is drawn whole
/// and the edge of the picture cuts it; side by side it is cut at its plane's edge.
#[allow(clippy::too_many_arguments)]
fn line_in(f: &mut Frame, pane: &Pane, dashed: bool, split: bool, a: Vec2, b: Vec2, width: f32, color: Color) {
    let (from, to, color) = match (split, pane.cut(a, b)) {
        (false, _) if a.is_finite() && b.is_finite() => (pane.at(a), pane.at(b), color),
        (true, Some((p, q))) => (pane.at(p), pane.at(q), color),
        _ => (pane.at(pane.min), pane.at(pane.min), Color::CLEAR),
    };
    let batch = if dashed { dashed_batch(f, DASHED) } else { super::eigen::own(f, SOLID) };
    batch.segment(from, to, width, color);
}

fn segment(f: &mut Frame, pane: &Pane, split: bool, a: Vec2, b: Vec2, width: f32, color: Color) {
    line_in(f, pane, false, split, a, b, width, color);
}

fn dashed(f: &mut Frame, pane: &Pane, split: bool, a: Vec2, b: Vec2, width: f32, color: Color) {
    line_in(f, pane, true, split, a, b, width, color);
}

/// The mark of a right angle at `at` between the directions `d1` and `d2`: a small
/// square `size` (plane units) on a side, drawn in every frame (in `Color::CLEAR`
/// where there is none to mark).
#[allow(clippy::too_many_arguments)]
fn right_angle(f: &mut Frame, pane: &Pane, split: bool, at: Vec2, d1: Vec2, d2: Vec2, size: f32, color: Color) {
    let (d1, d2, color) = match (d1.try_normalize(), d2.try_normalize()) {
        (Some(d1), Some(d2)) => (d1, d2, color),
        _ => (Vec2::X, Vec2::Y, Color::CLEAR),
    };
    let (p, q) = (at + d1 * size, at + d2 * size);
    segment(f, pane, split, p, p + d2 * size, 1.5, color);
    segment(f, pane, split, q, q + d1 * size, 1.5, color);
}

/// The corners of the path Cayley–Hamilton lays for `v`: from 0, along `A v` by the
/// trace, then along `v` by minus the determinant. It ends on `A² v`.
fn cayley_path(m: DMat2, v: DVec2) -> [DVec2; 3] {
    let (trace, det) = (m.x_axis.x + m.y_axis.y, m.determinant());
    let along = m * v * trace;
    [DVec2::ZERO, along, along - v * det]
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let Some(which) = state.which else {
        state.ask = None;
        return;
    };
    hold(f);
    // a button's request, made once the picture shows the map itself
    if let (Some(ask), true) = (state.ask, cx.settled) {
        state.ask = None;
        if let Some(to) = asked(ask, cx.facts.m) {
            cx.wish = Some(to.as_mat2());
        }
    }
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let bound = match which {
                Which::Ring => Bound::Ring,
                Which::Rectangle => Bound::Rectangle,
                _ => [Bound::Rows, Bound::Columns, Bound::Both][state.discs.min(2)],
            };
            let height = if f.view_size().x < 700.0 { 214.0 } else { 250.0 };
            let Some(rect) = eigen::chart_room(f, cx, Vec2::new(300.0, height)) else { return };
            spectrum::draw(f, rect, &Spectrum::of2(&cx.facts), bound, THEOREM, bench::THEOREM_OTHER, EIGEN.mix(pal::WHITE, 0.45));
        }
        Which::CayleyHamilton => cayley(f, cx),
        Which::Hadamard => draw_hadamard(f, cx),
        Which::Transpose => draw_transpose(f, cx),
        Which::Cramer => draw_cramer(state, f, cx),
        Which::RankNullity => draw_ranks(f, cx),
        Which::Spectral => draw_spectral(state, f, cx),
        Which::Perron => draw_perron(f, cx),
    }
}

/// Cayley–Hamilton on the plane after the map: the path along `A v` and then along
/// `v`, and `A² v`, on which it ends.
fn cayley(f: &mut Frame, cx: &mut Cx) {
    let facts = cx.facts;
    let (m, v) = (facts.m, cx.v.as_dvec2());
    let [_, along, end] = cayley_path(m, v).map(|p| p.as_vec2());
    let out = cx.lay.out;
    if along.is_finite() && end.is_finite() {
        out.line(f, Vec2::ZERO, along, 2.2, THEOREM.a(0.6));
        out.arrow(f, along, end, 2.2, THEOREM.a(0.85));
        cx.busy(f, Plane::Out, Vec2::ZERO, along);
        cx.busy(f, Plane::Out, along, end);
        cx.arrow(f, Plane::Out, end, 3.0, THEOREM);
        out.dot(f, along, 5.5, THEOREM.a(0.85));
        cx.name(Plane::Out, ("theorem", 0u32), along, r"$(\tr A)\,Av$", 13.0, THEOREM, along);
        cx.name(Plane::Out, ("theorem", 1u32), (along + end) * 0.5, r"$-(\det A)\,v$", 13.0, THEOREM, along - end);
        cx.name(Plane::Out, ("theorem", 2u32), end, "$A^2v$", 15.0, THEOREM, end);
    }
    let here = format!(r"Here $A^2v = {}\,Av {}\,v$, whatever $v$ is: drag it.", num(facts.trace, 2), signed(-facts.det, 2));
    cx.plaque(f, ("Cayley–Hamilton", THEOREM), &[(r"$A^2 - (\tr A)\,A + (\det A)\,I = 0$: a matrix satisfies its own characteristic equation.", pal::TEXT), (&here, pal::TEXT)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The path of Cayley–Hamilton ends on A² v, for every map and every v: which is
    /// the theorem.
    #[test]
    fn the_path_ends_on_the_map_applied_twice() {
        let mut rng = Rng::new(41);
        for _ in 0..500 {
            let m = DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 2.0));
            let v = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0;
            let [start, along, end] = cayley_path(m, v);
            assert!(start == DVec2::ZERO && (end - m * (m * v)).length() < 1e-10 * (1.0 + maps::size(m).powi(2) * v.length()), "{m} {v}");
            // the first leg lies along A v, the second along v
            assert!(along.perp_dot(m * v).abs() < 1e-9 * (1.0 + along.length() * (m * v).length()) && (end - along).perp_dot(v).abs() < 1e-9 * (1.0 + (end - along).length() * v.length()));
            // and the matrix satisfies its own equation
            let left = m * m - m * (m.x_axis.x + m.y_axis.y) + DMat2::IDENTITY * m.determinant();
            assert!(maps::size(left) < 1e-10 * (1.0 + maps::size(m).powi(2)));
        }
    }

    /// Every theorem of the list has its words set as they should be, and no two have
    /// one name.
    #[test]
    fn the_list_is_fit_to_show() {
        let theorems: Vec<&Theorem> = all().collect();
        for (i, t) in theorems.iter().enumerate() {
            assert!(theorems[..i].iter().all(|o| o.name != t.name && o.which != t.which), "{}", t.name);
            assert_eq!(entry(t.which).name, t.name);
            let formula = format!("${}$", t.says);
            for text in [t.name, formula.as_str(), t.look, t.why] {
                assert!(crate::typeset::inspect(text).error.is_none(), "{text}");
            }
            for text in [t.name, t.look, t.why] {
                let found = crate::headless::mathlint::lint("linmap2", text);
                assert!(found.is_empty(), "{text}: {} finding(s)", found.len());
            }
            // the key and the numbers have something to say of each
            let state = State { which: Some(t.which), discs: 2, ..Default::default() };
            assert!(!key(&state).is_empty());
            for (_, text) in key(&state) {
                fit_to_show(&text);
            }
        }
        for (_, (label, does), _) in BUTTONS {
            fit_to_show(label);
            fit_to_show(does);
        }
        assert_eq!(signed(-2.0, 1), "- 2.0");
        assert_eq!(signed(0.25, 2), "+ 0.25");
    }

    /// A text set as it should be: its markup parses, and the lint finds nothing.
    fn fit_to_show(text: &str) {
        assert!(crate::typeset::inspect(text).error.is_none(), "{text}");
        let found = crate::headless::mathlint::lint("linmap2", text);
        assert!(found.is_empty(), "{text}: {} finding(s)", found.len());
    }

    fn random(rng: &mut Rng, spread: f64) -> DMat2 {
        DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * spread))
    }

    /// Matrices to try a theorem on: at random, of every size from small to the
    /// largest the scene allows, and the awkward ones (0, multiples of the identity,
    /// a column 0, columns along one line, entries of 100).
    fn awkward(rng: &mut Rng) -> Vec<DMat2> {
        let mut all: Vec<DMat2> = (0..600).map(|i| random(rng, [0.02, 1.3, 8.0, 40.0][i % 4])).collect();
        all.extend([
            DMat2::ZERO,
            DMat2::IDENTITY,
            DMat2::IDENTITY * -2.5,
            maps::rows(0.0, 1.0, 0.0, 0.0),
            maps::rows(1.0, 0.0, 0.0, 0.0),
            maps::rows(0.0, 0.0, 0.0, 3.0),
            maps::rows(1.0, 2.0, 2.0, 4.0),
            maps::rows(1.0, 1.0, 0.0, 1.0),
            maps::rows(0.0, -1.0, 1.0, 0.0),
            maps::rows(100.0, 100.0, 100.0, 100.0),
            maps::rows(100.0, -100.0, 100.0, 100.0),
            maps::rows(-100.0, 0.0, 0.0, 100.0),
            maps::rows(1.5, -0.5, 0.5, 1.2),
        ]);
        for kind in [Kind2::Singular, Kind2::Symmetric, Kind2::Rotation, Kind2::Defective, Kind2::Shear, Kind2::Angles] {
            all.extend((0..40).map(|_| kind.nearest(random(rng, 1.5))));
        }
        all
    }

    /// The transpose's determinant, from the definitions: the parallelogram on the rows
    /// has the signed area of the one on the columns (so the same side up, and the two
    /// curved arrows turn the same way); the transpose's eigenvalues and singular
    /// values, worked out from it alone, are the matrix's; and what the panel says of
    /// the eigenvector lines: the transpose's line for each eigenvalue is at right
    /// angles to the matrix's line for the other, so the two pairs are one only for a
    /// symmetric matrix (whose rows are its columns).
    #[test]
    fn the_transpose_has_the_same_determinant() {
        let mut rng = Rng::new(62);
        let mut differ = 0;
        for m in awkward(&mut rng) {
            let [r1, r2] = rows_of(m);
            assert!(r1 == DVec2::new(m.col(0).x, m.col(1).x) && r2 == m.transpose().col(1));
            let scale = maps::size(m).max(1.0);
            let (rows, cols) = (r1.perp_dot(r2), m.x_axis.perp_dot(m.y_axis));
            assert!(rows == cols && (cols - m.determinant()).abs() < 1e-12 * scale * scale && (m.transpose().determinant() - cols).abs() < 1e-12 * scale * scale, "{m}");
            let (tr, tc) = (turn_between(r1, r2), turn_between(m.x_axis, m.y_axis));
            assert!(tr.signum() == tc.signum() && (tr == 0.0) == (tc == 0.0) && (tc == 0.0 || tc.signum() == cols.signum()), "{m}");
            assert_eq!(way_round(tr), way_round(tc));
            let (a, t) = (Facts2::of(m), Facts2::of(m.transpose()));
            assert!((a.sigma[0] - t.sigma[0]).abs() < 1e-9 * scale && (a.sigma[1] - t.sigma[1]).abs() < 1e-9 * scale, "{m}");
            match (a.eigen, t.eigen) {
                (Eigen2::Two { l, v: e }, Eigen2::Two { l: lt, v: et }) => {
                    assert!((l[0] - lt[0]).abs() < 1e-9 * scale && (l[1] - lt[1]).abs() < 1e-9 * scale, "{m}");
                    // the transpose's line for one eigenvalue: at right angles to A's for the other
                    let tol = 1e-6 / (l[0] - l[1]).abs().min(1.0);
                    assert!(et[0].dot(e[1]).abs() < tol && et[1].dot(e[0]).abs() < tol, "{m}");
                    // and its own eigenvectors, worked out afresh
                    assert!((m.transpose() * et[0] - et[0] * lt[0]).length() < 1e-8 * scale);
                    let same = et[0].perp_dot(e[0]).abs() < 1e-6 && et[1].perp_dot(e[1]).abs() < 1e-6;
                    assert_eq!(same, Kind2::Symmetric.is(m) || e[0].dot(e[1]).abs() < 1e-6, "{m}");
                    differ += (!same) as usize;
                }
                (Eigen2::Pair { re, im }, Eigen2::Pair { re: rt, im: it }) => assert!((re - rt).abs() < 1e-9 * scale && (im - it).abs() < 1e-9 * scale),
                (Eigen2::One { l, .. }, Eigen2::One { l: lt, .. }) | (Eigen2::Every { l }, Eigen2::Every { l: lt }) => assert!((l - lt).abs() < 1e-9 * scale),
                (x, y) => panic!("{m}: {x:?} and {y:?}"),
            }
            assert_eq!(eigen_words(&a), eigen_words(&t), "{m}");
            fit_to_show(&eigen_words(&a));
            fit_to_show(&transpose_here(&a));
            // a symmetric matrix: the rows are the columns, the two parallelograms one
            if Kind2::Symmetric.is(m) && m.x_axis.y == m.y_axis.x {
                assert!(r1 == m.x_axis && r2 == m.y_axis);
            }
        }
        assert!(differ > 100, "{differ}");
        fit_to_show(TRANSPOSE_SAYS);
        assert_eq!(transpose_here(&Facts2::of(maps::rows(1.5, 1.0, 0.3, 1.2))), "Here both are $1.50$, and both pairs go round anticlockwise.");
        assert!(transpose_here(&Facts2::of(maps::rows(0.5, 1.5, 1.2, 0.3))).ends_with("clockwise.") && transpose_here(&Facts2::of(maps::rows(0.5, 1.5, 1.2, 0.3))).contains("−1.65"));
        assert_eq!(way_round(0.0), "neither: along one line");
    }

    /// Cramer's rule, from the definitions: where det A is not 0 the coordinates are the
    /// two areas over det A, and x lands on b, the path x₁ Aî then x₂ Aĵ ending on it;
    /// each area is x times det A (the shear that slides b along a column keeps it).
    /// Where det A is 0: b on the line the map reaches gives both areas 0 and a line of
    /// inputs, all landing on b; b off it gives an area other than 0 and no input; the
    /// zero map gives both areas 0 whatever b is, and every input only for b = 0. A
    /// target dragged near the line is put on it.
    #[test]
    fn cramer_the_coordinates_are_areas_over_the_determinant() {
        let mut rng = Rng::new(63);
        let mut seen = [0; 4];
        for m in awkward(&mut rng) {
            let facts = Facts2::of(m);
            let scale = maps::size(m).max(1.0);
            let (a1, a2) = (m.x_axis, m.y_axis);
            for k in 0..4 {
                let b = match k {
                    0 => DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0,
                    1 => DVec2::ZERO,
                    // on the line the map reaches
                    _ => facts.u()[0] * rng.normal() as f64 * 2.0,
                };
                let (det, over, solved) = cramer(&facts, b);
                assert!((det - m.determinant()).abs() < 1e-12 * scale * scale);
                assert!((over[0] - DMat2::from_cols(b, a2).determinant()).abs() < 1e-12 * scale * scale && (over[1] - DMat2::from_cols(a1, b).determinant()).abs() < 1e-12 * scale * scale);
                fit_to_show(&cramer_here(facts.rank, det, over, solved));
                match solved {
                    Solved::One(x) => {
                        seen[0] += 1;
                        assert_eq!(facts.rank, 2);
                        let inverse = m.inverse() * b;
                        assert!((x - inverse).length() < 1e-9 * (1.0 + inverse.length()) * facts.condition(), "{m} {b}");
                        // the path ends on b
                        assert!((a1 * x.x + a2 * x.y - b).length() < 1e-9 * scale * (1.0 + b.length()) * facts.condition());
                        // sliding b back along Aĵ by x₂ Aĵ keeps the area: x₁ times the columns'
                        let slid = DMat2::from_cols(b - a2 * x.y, a2).determinant();
                        assert!((slid - over[0]).abs() < 1e-9 * scale * scale * (1.0 + b.length()) * facts.condition() && (over[0] - x.x * det).abs() < 1e-9 * scale * scale * (1.0 + b.length()));
                        assert!((DMat2::from_cols(a1, b - a1 * x.x).determinant() - over[1]).abs() < 1e-9 * scale * scale * (1.0 + b.length()) * facts.condition());
                    }
                    Solved::Line { through, along } => {
                        seen[1] += 1;
                        assert!(facts.rank == 1 && (along.length() - 1.0).abs() < 1e-9);
                        let small = 1e-6 * scale * scale * (1.0 + b.length());
                        assert!(over[0].abs() < small && over[1].abs() < small, "{m} {b}");
                        for t in [-3.0, 0.0, 1.5] {
                            assert!((m * (through + along * t) - b).length() < 1e-4 * scale * (1.0 + b.length()), "{m} {b}");
                        }
                        // the shortest: at right angles to the line of answers
                        assert!(through.dot(along).abs() < 1e-9 * (1.0 + through.length()));
                    }
                    Solved::Every => {
                        seen[2] += 1;
                        assert!(facts.rank == 0 && b.length() < 1e-4);
                    }
                    Solved::Nothing => {
                        seen[3] += 1;
                        assert!(facts.rank < 2);
                        if facts.rank == 1 {
                            // an area other than 0: as large as the longer column times b's
                            // distance from the line the map reaches
                            let u = facts.u()[0];
                            let off = (b - u * u.dot(b)).length();
                            let longer = a1.length().max(a2.length());
                            assert!(off > 1e-5 && (over[0].abs().max(over[1].abs()) - longer * off).abs() < 1e-4 * scale * (1.0 + off), "{m} {b}");
                        } else {
                            assert!(b.length() > 1e-6 && over[0].abs() < 1e-6 && over[1].abs() < 1e-6);
                        }
                    }
                }
            }
            // a target dragged within reach of the line the map reaches is put on it
            let b = Vec2::new(rng.normal(), rng.normal()) * 2.0;
            let put = snapped(&facts, b, 0.05);
            match facts.rank {
                1 => {
                    let u = facts.u()[0].as_vec2();
                    let off = (b - u * u.dot(b)).length();
                    assert!(if off <= 0.05 { matches!(cramer(&facts, put.as_dvec2()).2, Solved::Line { .. }) } else { put == b }, "{m} {b}");
                }
                0 => assert!(put == b || put == Vec2::ZERO),
                _ => assert_eq!(put, b),
            }
        }
        assert!(seen[0] > 1000 && seen[1] > 50 && seen[2] >= 1 && seen[3] > 20, "{seen:?}");
        fit_to_show(CRAMER_SAYS);
        // the bench's own map and target: x = (1.24, 0.732)
        let (_, _, solved) = cramer(&Facts2::of(maps::rows(1.5, -0.5, 0.5, 1.2)), DVec2::new(1.5, 1.5));
        assert!(matches!(solved, Solved::One(x) if (x - DVec2::new(2.55, 1.5) / 2.05).length() < 1e-12));
        assert_eq!(State::default().target, Vec2::new(1.5, 1.5));
    }

    /// Rank and nullity, from the definitions: Ax is the pair of the rows' dot products
    /// with x, so it is 0 exactly for x at right angles to both rows; the null space the
    /// picture draws is sent to 0 and is at right angles to the rows, and nothing off it
    /// is sent to 0; the column space holds both columns, and what the transpose sends
    /// to 0 is at right angles to it; the dimensions add up to 2 (each counted from the
    /// map itself); and the button's map has rank 1 (or 0) and is σ₂ away, as the plaque
    /// says.
    #[test]
    fn rank_and_nullity_share_out_the_plane() {
        let mut rng = Rng::new(64);
        let mut seen = [0; 3];
        for m in awkward(&mut rng) {
            let facts = Facts2::of(m);
            let scale = maps::size(m).max(1.0);
            let tol = maps::TOL * scale;
            let [r1, r2] = rows_of(m);
            let (v, u) = (facts.v(), facts.u());
            for _ in 0..10 {
                let x = DVec2::new(rng.normal() as f64, rng.normal() as f64);
                assert!(((m * x).length_squared() - r1.dot(x).powi(2) - r2.dot(x).powi(2)).abs() < 1e-9 * scale * scale);
            }
            // the dimension of what is sent to 0, counted from the map: how many of two
            // directions at right angles (the least stretched first) it sends to 0
            let nullity = [v[1], v[0]].iter().take_while(|d| (m * **d).length() <= tol).count();
            assert_eq!(facts.rank + nullity, 2, "{m}");
            seen[facts.rank] += 1;
            fit_to_show(&ranks_here(&facts));
            match facts.rank {
                1 => {
                    // sent to 0, at right angles to the rows; along the rows' line, not
                    assert!((m * v[1]).length() <= tol && r1.dot(v[1]).abs() <= tol && r2.dot(v[1]).abs() <= tol, "{m}");
                    assert!((m * v[0]).length() > tol && r1.perp_dot(v[0]).abs() <= tol && r2.perp_dot(v[0]).abs() <= tol, "{m}");
                    // the columns on the line reached; the transpose sends what is at right angles to it to 0
                    assert!(m.x_axis.perp_dot(u[0]).abs() <= tol && m.y_axis.perp_dot(u[0]).abs() <= tol && (m.transpose() * u[1]).length() <= tol, "{m}");
                    assert!(v[0].dot(v[1]).abs() < 1e-12 && u[0].dot(u[1]).abs() < 1e-12);
                }
                2 => {
                    // only 0 is sent to 0: every arrow at least σ₂ times as long
                    for _ in 0..10 {
                        let x = DVec2::new(rng.normal() as f64, rng.normal() as f64);
                        assert!((m * x).length() >= facts.sigma[1] * x.length() * (1.0 - 1e-9) && facts.sigma[1] > tol);
                    }
                    let near = Kind2::Singular.nearest(m);
                    assert!(Facts2::of(near).rank < 2 && (maps::apart(m, near) - facts.sigma[1]).abs() < 1e-9 * scale, "{m}");
                    // (it keeps the most stretched direction, and sends the other to 0)
                    assert!((near * v[0] - m * v[0]).length() < 1e-9 * scale && (near * v[1]).length() < 1e-9 * scale, "{m}");
                    // the button asks for it, unless it has an entry the scene cannot hold
                    let fits = near.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX as f64);
                    assert_eq!(asked(Ask::RankOne, m), fits.then_some(near), "{m}");
                }
                _ => assert!(maps::size(m) <= tol * 2.0),
            }
        }
        assert!(seen.iter().all(|n| *n > 0) && seen[1] > 40, "{seen:?}");
        fit_to_show(RANKS_SAYS);
        for (term, meaning) in terms(Which::RankNullity) {
            fit_to_show(term);
            fit_to_show(meaning);
        }
    }

    /// The spectral theorem, from the definitions: a symmetric matrix has real
    /// eigenvalues (its discriminant is a sum of squares) and, with two eigenvector
    /// lines, lines at right angles; the cosine of the angle between the lines of any
    /// matrix with two is what the panel works out from the entries, so the angle is a
    /// right angle exactly when the matrix is symmetric; a stretch along two lines at
    /// right angles is symmetric; the arc drawn spans the angle; the button's map is
    /// the nearest symmetric one.
    #[test]
    fn the_spectral_theorem_and_its_converse() {
        let mut rng = Rng::new(65);
        let (mut symmetric, mut two) = (0, 0);
        let mut all = awkward(&mut rng);
        // stretches along two lines at right angles, by any amounts
        all.extend((0..100).map(|_| maps::turn(rng.normal() as f64) * DMat2::from_diagonal(DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0) * maps::turn(rng.normal() as f64).transpose()));
        for m in all {
            let facts = Facts2::of(m);
            let scale = maps::size(m).max(1.0);
            let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
            fit_to_show(&spectral_here(&facts));
            if facts.is(Kind2::Symmetric) {
                symmetric += 1;
                // (A + Aᵀ)/2 for this A: its discriminant, a sum of squares
                let s = (m + m.transpose()) * 0.5;
                let (sa, sb, sd) = (s.x_axis.x, s.y_axis.x, s.y_axis.y);
                assert!((((sa + sd).powi(2) - 4.0 * s.determinant()) - ((sa - sd).powi(2) + 4.0 * sb * sb)).abs() < 1e-9 * scale * scale);
                assert!(!matches!(facts.eigen, Eigen2::Pair { .. }), "{m}");
            }
            if let Eigen2::Two { v, .. } = facts.eigen {
                two += 1;
                let cos = (v[0].dot(v[1])).abs();
                assert!((lines_cosine(m) - cos).abs() < 1e-6, "{m}: {} {cos}", lines_cosine(m));
                assert!((lines_apart(v[0], v[1]).cos() - cos).abs() < 1e-9);
                // a right angle exactly when symmetric (to the precision of the kinds)
                if spectral_symmetric(&facts) {
                    assert!(cos < 2e-4, "{m}: {cos}");
                } else {
                    assert!((b - c).abs() > 1e-4 * scale && cos > 0.0, "{m}");
                }
                // the arc: from one line round to the other, as far as the angle between them
                let (e0, e1) = (v[0], if v[0].dot(v[1]) < 0.0 { -v[1] } else { v[1] });
                let swing = arc(e0 * 2.0, e1, 32);
                let turned = swing[0].as_dvec2().perp_dot(swing[32].as_dvec2()).abs().atan2(swing[0].as_dvec2().dot(swing[32].as_dvec2()));
                assert!((turned - lines_apart(v[0], v[1])).abs() < 1e-5 && (swing[32].as_dvec2().normalize() - e1).length() < 1e-5);
            }
            // the button (for a map the scene can hold): symmetric, the nearest such, by |a₁₂ − a₂₁|/√2
            if m.to_cols_array().iter().any(|e| e.abs() > ENTRY_MAX as f64) {
                continue;
            }
            let to = asked(Ask::Symmetric, m).unwrap();
            assert!(to.x_axis.y == to.y_axis.x && (maps::apart(m, to) - (b - c).abs() / 2f64.sqrt()).abs() < 1e-12 * scale && (maps::apart(m, to) - Kind2::Symmetric.off(m)).abs() < 1e-9 * scale);
            assert!(a == to.x_axis.x && d == to.y_axis.y);
        }
        assert!(symmetric > 50 && two > 300, "{symmetric} {two}");
        // a matrix with real eigenvalues and lines at right angles is symmetric
        for _ in 0..200 {
            let q = maps::turn(rng.normal() as f64 * 3.0);
            let m = q * DMat2::from_diagonal(DVec2::new(rng.normal() as f64, rng.normal() as f64)) * q.transpose();
            assert!((m.x_axis.y - m.y_axis.x).abs() < 1e-12);
        }
        fit_to_show(SPECTRAL_SAYS);
    }

    /// Perron and Frobenius's theorem, from the definitions, for maps with every entry
    /// positive (of every size up to the scene's largest): the eigenvalue of largest
    /// size is positive, real and larger in size than the other; its eigenvector has
    /// both components positive and the other's have opposite signs; each wedge AᵏQ
    /// lies inside the one before and holds that line, and in the end each is |λ₂|/λ₁
    /// times as wide as the last. The weaker form the words give for entries 0 but none
    /// negative; the words naming the entries that are not positive; and the button.
    #[test]
    fn perron_frobenius_the_wedges_close_on_one_line() {
        let mut rng = Rng::new(66);
        let mut closing = 0;
        for i in 0..800 {
            let spread = [0.3, 1.5, 10.0, 60.0][i % 4];
            let m = DMat2::from_cols_array(&std::array::from_fn(|_| (rng.normal() as f64).abs() * spread + 1e-3));
            let facts = Facts2::of(m);
            let scale = maps::size(m).max(1.0);
            let (l1, l2, e) = perron(m).unwrap();
            assert!(not_positive(m).is_empty());
            // real, the larger positive and larger in size, and they are the matrix's
            assert!(l1 > 0.0 && l1 > l2.abs() && (l1 + l2 - m.x_axis.x - m.y_axis.y).abs() < 1e-9 * scale && (l1 * l2 - m.determinant()).abs() < 1e-9 * scale * scale, "{m}");
            match facts.eigen {
                Eigen2::Two { l, .. } => assert!((l[0] - l1).abs() < 1e-9 * scale && (l[1] - l2).abs() < 1e-9 * scale),
                other => panic!("{m}: {other:?}"),
            }
            // its eigenvector in Q, the other's components of opposite signs
            assert!(e.x > 0.0 && e.y > 0.0 && (m * e - e * l1).length() < 1e-9 * scale, "{m}");
            let other = DVec2::new(m.y_axis.x, l2 - m.x_axis.x);
            assert!(other.x * other.y < 0.0 && (m * other - other * l2).length() < 1e-8 * scale * other.length().max(1.0), "{m}");
            // the wedges: each inside the one before, narrower, holding the line
            let inside = |p: DVec2, [a, b]: [DVec2; 2]| a.perp_dot(p) * a.perp_dot(b) >= -1e-12 && p.perp_dot(b) * a.perp_dot(b) >= -1e-12;
            let width = |[a, b]: [DVec2; 2]| a.perp_dot(b).abs().atan2(a.dot(b));
            let all = wedges(m, 40);
            assert_eq!(all.len(), 40);
            let mut last = [DVec2::X, DVec2::Y];
            for w in &all {
                assert!(inside(w[0], last) && inside(w[1], last) && inside(e, *w), "{m}");
                assert!(width(*w) <= width(last) + 1e-12);
                last = *w;
            }
            // in the end, |λ₂|/λ₁ times as wide as the last (where still wide enough to measure)
            let r = l2.abs() / l1;
            if r < 0.7 && r > 0.05 {
                let k = (1..40).take_while(|k| width(all[*k]) > 1e-9).last().unwrap_or(0);
                if k >= 8 {
                    closing += 1;
                    let ratio = width(all[k]) / width(all[k - 1]);
                    assert!((ratio - r).abs() < 0.02 * r.max(0.1), "{m}: {ratio} {r}");
                }
            }
            fit_to_show(&perron_here(m));
        }
        assert!(closing > 100, "{closing}");
        // entries 0 but none negative: the size of the largest eigenvalue is an
        // eigenvalue, with an eigenvector whose components are not negative
        for i in 0..400 {
            let mut entries: [f64; 4] = std::array::from_fn(|_| (rng.normal() as f64).abs() * 2.0);
            entries[i % 4] = 0.0;
            if i % 3 == 0 {
                entries[(i / 4) % 4] = 0.0;
            }
            let m = DMat2::from_cols_array(&entries);
            assert!(perron(m).is_none() && !not_positive(m).is_empty());
            let (a, b, c, d) = (m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y);
            // the roots, real: the discriminant is (a − d)² + 4bc, not negative; the
            // larger is the larger in size, as their sum a + d is not negative
            let root = ((a - d).powi(2) + 4.0 * b * c).sqrt();
            let (l1, l2) = (0.5 * (a + d + root), 0.5 * (a + d - root));
            assert!(l1 >= l2.abs() && (l1 * l2 - m.determinant()).abs() < 1e-9 * (1.0 + l1 * l1), "{m}");
            let x = [DVec2::new(b, l1 - a), DVec2::new(l1 - d, c), DVec2::X, DVec2::Y].into_iter().find(|x| x.length() > 1e-9 && (m * *x - *x * l1).length() < 1e-9 * (1.0 + l1) * x.length()).unwrap();
            let x = if x.x + x.y < 0.0 { -x } else { x };
            assert!(x.x >= -1e-12 && x.y >= -1e-12, "{m}: {x}");
        }
        // the words for entries that are not positive, and the button
        let m = maps::rows(1.5, -0.5, 0.5, 1.2);
        assert_eq!(not_positive(m), vec!["$a_{12} = −0.50$".to_string()]);
        assert!(perron_here(m).starts_with("Here $a_{12} = −0.50$ is not positive"));
        assert!(perron_here(maps::rows(0.0, -1.0, 1.0, 0.0)).contains(" are not positive"));
        fit_to_show(&perron_here(m));
        fit_to_show(PERRON_SAYS);
        for (term, meaning) in terms(Which::Perron) {
            fit_to_show(term);
            fit_to_show(meaning);
        }
        let mut rng = Rng::new(67);
        for _ in 0..200 {
            let m = random(&mut rng, 1.5);
            let to = asked(Ask::Positive, m).unwrap();
            assert!(to.to_cols_array().iter().all(|e| *e >= LEAST) && perron(to).is_some());
            // nothing with every entry at least 0.1 is nearer
            for _ in 0..20 {
                let other = DMat2::from_cols_array(&std::array::from_fn(|_| LEAST + (rng.normal() as f64).abs()));
                assert!(maps::apart(m, other) >= maps::apart(m, to) - 1e-12);
            }
        }
    }

    /// Hadamard's inequality, from the definitions: the area on the columns is at most
    /// the product of their lengths, with equality exactly when they stand at right
    /// angles (or one is 0); the share filled is the sine of the angle between them.
    /// And what is drawn: the rectangle stands on a column, at right angles to it, as
    /// tall as the other column is long; the parallelogram's top is at its height over
    /// that base, which is never more; the arc runs from the other column round to the
    /// rectangle's side; the button gives a map with the columns at right angles.
    #[test]
    fn hadamard_the_parallelogram_fits_the_rectangle() {
        let mut rng = Rng::new(61);
        let (mut square, mut not) = (0, 0);
        let mut all = awkward(&mut rng);
        // columns at right angles, of any lengths, either side up
        all.extend((0..100).map(|i| {
            let a1 = DVec2::new(rng.normal() as f64, rng.normal() as f64) * 2.0;
            DMat2::from_cols(a1, maps::J * a1 * (rng.normal() as f64) * if i % 2 == 0 { 1.0 } else { 0.1 })
        }));
        for m in all {
            let (a1, a2) = (m.x_axis, m.y_axis);
            let scale = maps::size(m).max(1.0).powi(2);
            let (area, bound) = (m.determinant().abs(), a1.length() * a2.length());
            assert!(area <= bound + 1e-12 * scale, "{m}");
            // (det A)² + (Aî · Aĵ)² = |Aî|² |Aĵ|²
            assert!((m.determinant().powi(2) + a1.dot(a2).powi(2) - bound * bound).abs() < 1e-10 * scale * scale, "{m}");
            let Some(h) = hadamard(m) else {
                assert!(maps::size(m) < 1e-3, "{m}");
                continue;
            };
            assert!((h.area - area).abs() < 1e-12 * scale && (h.bound - bound).abs() < 1e-12 * scale);
            // the share is the sine of the angle between the columns
            if !h.zero_column {
                assert!((h.share() - h.angle.sin()).abs() < 1e-9, "{m}");
                let cos = a1.dot(a2) / bound;
                assert!((h.angle.cos() - cos).abs() < 1e-9);
            }
            // equality exactly at right angles
            if h.square {
                square += 1;
                assert!(h.share() > 1.0 - 1e-8 || h.zero_column, "{m}");
                assert!(h.zero_column || a1.dot(a2).abs() <= 1e-4 * bound);
            } else {
                not += 1;
                assert!(h.share() < 1.0 && a1.dot(a2).abs() > 1e-4 * bound * 0.999, "{m}");
            }
            // the rectangle: on the base, at right angles to it, on the other's side
            assert!(h.base == a1 || h.base == a2);
            assert!(h.up.dot(h.base).abs() < 1e-9 * h.base.length() && (h.up.length() - 1.0).abs() < 1e-12 && h.up.dot(h.other) >= -1e-12 * scale);
            // the parallelogram's top at its height, never above the rectangle's
            assert!((h.other.dot(h.up) - h.height).abs() < 1e-9 * scale && h.height <= h.other.length() * (1.0 + 1e-12));
            assert!((h.base.length() * h.height - area).abs() < 1e-9 * scale, "{m}");
            // the arc: from the other column to the rectangle's side, at its length
            let swing = arc(h.other, h.up * h.other.length(), 48);
            let length = h.other.length() as f32;
            assert!((swing[0] - h.other.as_vec2()).length() < 1e-4 * length.max(1.0) && (swing[48] - (h.up * h.other.length()).as_vec2()).length() < 1e-3 * length.max(1.0));
            assert!(swing.iter().all(|p| (p.length() - length).abs() < 1e-4 * length.max(1.0)));
            // the button: the columns at right angles, Aĵ as long as it was, the same side up
            if let Some(to) = asked(Ask::RightAngle, m) {
                let t = hadamard(to).unwrap();
                assert!(t.square && (to.y_axis.length() - a2.length()).abs() < 1e-9 * scale && to.x_axis == a1 && to.determinant() * m.determinant() >= 0.0, "{m}: {to}");
                assert!((to.determinant().abs() - bound).abs() < 1e-9 * scale);
            }
        }
        assert!(square > 100 && not > 400, "{square} {not}");
        assert!(hadamard(DMat2::ZERO).is_none() && asked(Ask::RightAngle, DMat2::ZERO).is_none());
        // the words on the picture: an equality only at right angles, and set as they should be
        fit_to_show(HADAMARD_SAYS);
        fit_to_show(&hadamard_here(None));
        for m in [maps::rows(1.5, 1.0, 0.3, 1.2), maps::rows(2.0, 0.0, 0.0, 0.5), maps::rows(0.0, 1.2, 0.0, 0.8), maps::rows(1.0, 2.0, 0.5, 1.0)] {
            let h = hadamard(m).unwrap();
            fit_to_show(&hadamard_words(&h));
            fit_to_show(&hadamard_here(Some(&h)));
            assert_eq!(hadamard_words(&h).contains(r"\le"), !h.square, "{m}");
        }
        // (the shear-like map: 1.50 ≤ 2.39, at 38.9°)
        let h = hadamard(maps::rows(1.5, 1.0, 0.3, 1.2)).unwrap();
        assert!(hadamard_here(Some(&h)).contains("38.9°") && hadamard_words(&h).contains("1.50") && hadamard_words(&h).contains("2.39"));
    }
}

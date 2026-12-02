//! Theorems, each as a picture of the map on the bench: chosen from a list in the
//! panel, one at a time, a theorem draws what it says in space or on a chart, with
//! the numbers of the map as it stands. The visitor changes the map and sees the
//! theorem go on holding.
//!
//! What a theorem says is held by a test here (or, for the chart of where the
//! eigenvalues can be, in `linalg::spectrum`) for matrices at random: nothing is drawn
//! on the strength of the theorem's name alone.
//!
//! To add one: a variant of [`Which`], an entry in [`GROUPS`], an arm in [`draw`],
//! [`numbers`] and [`key`], and a test of what it says.

use super::*;
use crate::scenes::linalg::spectrum::{self, Bound, Spectrum};
use crate::scenes::stats::plot;

/// The colour of what a theorem draws, and lighter and fainter shades of it.
const THEOREM: Color = bench::THEOREM;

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
    Rank,
    Spectral,
    Perron,
    Line,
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
                look: "The chart draws a disc for each row of $A$: centred on the row's diagonal entry, as wide as the sizes of its other entries add up to. Every eigenvalue (a dot) lies in a disc. Change an entry off the diagonal and a disc grows or shrinks; discs that stand apart from the rest hold as many eigenvalues as there are discs among them.",
                why: r"Take an eigenvector $x$ and its largest component, $x_i$. Row $i$ of $Ax = \lambda x$ reads $(\lambda - a_{ii})\,x_i = \sum_{j \ne i} a_{ij}\,x_j$, and no $x_j$ is larger in size than $x_i$: so $|\lambda - a_{ii}|$ is at most the sum of the $|a_{ij}|$. The columns give discs too, since $A^\top$ has the same eigenvalues.",
            },
            Theorem {
                which: Which::Ring,
                name: "eigenvalues between the singular values",
                says: r"\sigma_{\min} \le |\lambda| \le \sigma_{\max}",
                look: "The chart draws the circles whose radii are the least and the greatest singular value of $A$. Every eigenvalue lies in the ring between them. For a symmetric matrix the greatest and the least of the eigenvalues, in size, lie on the circles themselves.",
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
            says: r"A^3 - (\tr A)\,A^2 + c_2\,A - (\det A)\,I = 0",
            look: r"The eigenvalues are the roots of $\lambda^3 - (\tr A)\,\lambda^2 + c_2\,\lambda - \det A$, where $c_2$ is the three $2 \times 2$ determinants along the diagonal of $A$, added; and $A$ itself satisfies the same equation. So for every arrow $v$, $A^3v = (\det A)\,v - c_2\,Av + (\tr A)\,A^2v$: the path goes along $v$, then along $Av$, then along $A^2v$, by those three numbers, and ends on $A^3v$. Drag $v$, or change the map: the path always ends there.",
            why: r"For an eigenvector $x$, the left side sends $x$ to $(\lambda^3 - (\tr A)\,\lambda^2 + c_2\,\lambda - \det A)\,x = 0$, as $\lambda$ is a root. A map with three different eigenvalues has three eigenvectors that every arrow is made of (complex ones, for a complex pair, which do as well), so the left side sends every arrow to $0$. Every other map is as close as one likes to such maps, and the left side changes without a jump as the map does: so it is $0$ for them too.",
        }],
    ),
    (
        "volumes",
        &[Theorem {
            which: Which::Hadamard,
            name: "Hadamard's inequality",
            says: r"|\det A| \le |Ae_1|\,|Ae_2|\,|Ae_3|",
            look: r"The solid on the columns $Ae_1$, $Ae_2$, $Ae_3$ (its edges teal) has the volume $|\det A|$. Turn each column upright, keeping its length (the orchid arcs), and they make the orchid brick, whose volume is the product of the three lengths: never less than the solid's. Drag a column: the two volumes are equal only when the columns are at right angles to one another, or one of them is $0$.",
            why: r"The solid's volume is its base times its height. The base, the parallelogram on $Ae_1$ and $Ae_2$, is $|Ae_1|$ times the height of $Ae_2$ above the line of $Ae_1$, which is at most $|Ae_2|$; the solid's height, that of $Ae_3$ above the base, is at most $|Ae_3|$. A column is as high as it is long only when it stands at right angles to what is under it. (The rows give the same: $\det A^\top = \det A$.)",
        },
        Theorem {
            which: Which::Transpose,
            name: "the transpose has the same determinant",
            says: r"\det A^\top = \det A",
            look: r"The rows of $A$, $r_1$, $r_2$, $r_3$, are other arrows than its columns, and the solid on them (orchid, beside the one on the columns, whose edges are teal) has another shape. But it has the same volume, and it is the same way round: positive or negative together. Change the map and watch the two volumes stay equal; squash space flat, and both solids go flat at once.",
            why: r"The determinant is a sum of six products, each taking one entry from every row and every column, with a sign. Turning $A$ over makes each of them one of the products for $A^\top$, with the same sign, so the two sums are the same sum. So $A^\top$ has the same eigenvalues as $A$ ($\det(A^\top - \lambda I) = \det(A - \lambda I)$), and the same singular values, since $A^\top A$ and $AA^\top$ have the same eigenvalues.",
        },
        Theorem {
            which: Which::Cramer,
            name: "Cramer's rule",
            says: r"x_k = \frac{\det A_k}{\det A}, \quad A_k = A \text{ with column } k \text{ replaced by } b",
            look: r"Drag the orchid dot $b$. The input $x$ that lands on it has $x_k = \det A_k / \det A$: the orchid solid, on the columns with column $k$ replaced by $b$ (choose $k$ below), has $x_k$ times the volume of the solid on the columns (teal edges). The two share a face, and $b$ stands $x_k$ times as high above it as column $k$ does (the dashed drops). The path from $0$ along the columns, by $x_1$, $x_2$ and $x_3$, ends on $b$.",
            why: r"Both solids stand on the face of the two columns that are kept, and a volume is its base times its height. As $b = x_1 Ae_1 + x_2 Ae_2 + x_3 Ae_3$, and moving along the two kept columns does not change a height above their face, $b$ stands as high as $x_k Ae_k$ does: $x_k$ times as high as $Ae_k$. So $\det A_k = x_k \det A$. Where $\det A = 0$ there is nothing to divide by: the columns lie in a plane, and $b$ is reached by a whole line (or plane) of inputs, or by none.",
        },
        ],
    ),
    (
        "what is lost and what is reached",
        &[Theorem {
            which: Which::Rank,
            name: "rank and nullity: the four spaces",
            says: r"\rank A + \dim \ker A = 3, \quad \ker A \perp \text{the rows}, \quad \text{what is reached} \perp \ker A^\top",
            look: r"In space before the map: the rows of $A$, what they span (orchid) and what the map sends to $0$ (teal), at right angles to every row. In space after it: what the map reaches, which the columns span (orchid), and at right angles to it what $A^\top$ sends to $0$ (teal). The dimensions of what is reached and what is lost add up to 3. For a map that loses nothing there is little to see: the button below goes to the nearest map of rank 2, and from there to the nearest of rank 1.",
            why: r"Coordinate $i$ of $Ax$ is row $i$'s dot product with $x$, so $Ax = 0$ says exactly that $x$ is at right angles to every row; and the same said of $A^\top$, whose rows are the columns of $A$, puts what $A^\top$ sends to $0$ at right angles to the columns, so to all they reach. The rows span as many dimensions as the columns do (the rank), and what is at right angles to the rows makes up the rest of the 3.",
        }],
    ),
    (
        "lines that stay put",
        &[Theorem {
            which: Which::Spectral,
            name: "the spectral theorem",
            says: r"A = A^\top \implies A = \lambda_1 e_1 e_1^\top + \lambda_2 e_2 e_2^\top + \lambda_3 e_3 e_3^\top, \quad e_i \perp e_j",
            look: r"A symmetric matrix has three real eigenvalues, and eigenvector lines at right angles to one another (orchid; the white squares mark the right angles). Where an eigenvalue is repeated there is a whole plane of eigenvectors, and two lines at right angles can be chosen in it (dashed). For a map that is not symmetric the picture marks the angles its eigenvector lines do make, or the plane of a complex pair: try a shear, or a turn, and then the button below, which goes to the symmetric part.",
            why: r"For a symmetric $A$, $Ax \cdot y = x \cdot Ay$ for any two arrows. If $Ax = \lambda x$ and $Ay = \mu y$, that reads $\lambda\, x \cdot y = \mu\, x \cdot y$: so where $\lambda \ne \mu$, $x \cdot y = 0$. The same with complex arrows shows that $\lambda$ is real. And the map sends the plane at right angles to an eigenvector into itself ($Ax \cdot e = x \cdot Ae = 0$), where the same can be said again: so even a repeated eigenvalue leaves three lines at right angles.",
        },
        Theorem {
            which: Which::Perron,
            name: "Perron–Frobenius",
            says: r"\text{every } a_{ij} > 0 \implies \lambda_1 > |\lambda_2|,\ |\lambda_3|, \quad Ae = \lambda_1 e \text{ with every } e_i > 0",
            look: r"The faint orchid triangle is the octant of arrows with every number positive, cut by the plane through $2e_1$, $2e_2$ and $2e_3$. A map with every entry positive sends the octant into itself: the next triangle is where it goes, cut by the same plane, the next where it goes again, each inside the last. They close in on one point, on the eigenvector of the largest eigenvalue (the orchid line), towards which the map turns every arrow of the octant. Make an entry $0$ or less and the theorem says nothing: the picture then shows where the map sends the octant once.",
            why: r"Arrows with every number positive are sent to arrows with every number positive, so the triangle is sent inside itself, and again inside that; and each time it shrinks by at least a fixed share, in a measure of distance suited to the octant. So the triangles close in on one point, whose line the map keeps: an eigenvector with every number positive. That is the idea of it; that its eigenvalue is larger in size than the other two, and not repeated, takes more.",
        },
        Theorem {
            which: Which::Line,
            name: "a line that stays put",
            says: r"\det(A - xI) = 0 \text{ for a real } x = \lambda, \text{ so } Ae = \lambda e \text{ for an arrow } e \ne 0",
            look: r"The chart plots $\det(A - xI)$ against $x$: a polynomial of degree 3 that begins with $-x^3$, so it is positive far to the left, negative far to the right, and must cross $0$ in between. Where it does (the dots) is a real eigenvalue $\lambda$, and $A - \lambda I$ squashes space, sending a whole line to $0$: the line the map keeps in place (orchid), each of its points scaled by $\lambda$. Try a turn: the line kept is its axis. The plane has no such theorem: a quarter turn of the plane keeps no line.",
            why: r"A real polynomial of odd degree takes both signs, far enough out on either side, and goes from one to the other without a jump, so it is $0$ somewhere in between. At such an $x = \lambda$, $\det(A - \lambda I) = 0$: the map $A - \lambda I$ squashes space, so it sends some arrow $e$ other than $0$ to $0$, and that says $Ae = \lambda e$. In the plane the polynomial has degree 2, which need not be $0$ anywhere: a quarter turn has $x^2 + 1$. For a turn of space the line kept is the axis it turns about (Euler's theorem on rotations).",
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
    /// Cramer's rule: the target b (a point of space after the map), and the column
    /// replaced by it (from 0).
    pub b: Vec3,
    pub column: usize,
    /// A map asked for by a button in the panel, made in the next frame in which the
    /// picture shows the map itself (the panel has no map to work it out from).
    pub asked: Option<Asked>,
    /// The rank of the map last drawn (for what the panel's buttons say), and whether it
    /// was symmetric.
    pub rank: usize,
    pub symmetric: bool,
    /// Whether every entry of the map last drawn was positive.
    pub positive: bool,
    /// The arrows along the lines drawn last frame (unused places 0), each pointing the
    /// way it was drawn: see [`steady`].
    pub drawn: [DVec3; 6],
}

/// A map a button asks for, worked out from the map as it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asked {
    /// The nearest map of this rank.
    Rank(usize),
    /// The symmetric part, (A + Aᵀ)/2: the nearest symmetric map.
    Symmetric,
    /// Every entry below [`RAISED`] raised to it: the nearest map with every entry at
    /// least that.
    Positive,
}

impl Asked {
    /// The map asked for, from the map of `facts`.
    fn of(self, facts: &Facts3) -> DMat3 {
        match self {
            Asked::Rank(r) => nearest_of_rank(facts, r),
            Asked::Symmetric => (facts.m + facts.m.transpose()) * 0.5,
            Asked::Positive => DMat3::from_cols_array(&facts.m.to_cols_array().map(|e| e.max(RAISED))),
        }
    }
}

impl Default for State {
    fn default() -> Self {
        // (b is where the opening map sends (−0.4, 0.8, 0.5); the third column, which the
        // opening map leaves nearly upright over the other two, is the one replaced)
        State { which: None, discs: 0, b: Vec3::new(-0.06, 0.78, 0.94), column: 2, asked: None, rank: 3, symmetric: false, positive: false, drawn: [DVec3::ZERO; 6] }
    }
}

const DISCS: [bench::Control; 3] = [
    ("by rows", "A disc for each row: centred on its diagonal entry, as wide as the sizes of the row's other entries add up to."),
    ("by columns", r"A disc for each column instead: $A^\top$ has the same eigenvalues as $A$."),
    ("both", "Both sorts of disc at once. Every eigenvalue lies in a disc of each sort, so in the part the two sorts share."),
];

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
    match which {
        Which::Gershgorin => {
            bench::choice(ui, &DISCS, &mut state.discs);
        }
        Which::Cramer => {
            bench::choice(ui, &CRAMER, &mut state.column);
        }
        _ => {}
    }
    // a button that goes to a map the theorem does speak of (or has more to show of)
    let offer = match which {
        Which::Spectral if !state.symmetric => Some((SYMMETRIC_BUTTON, Asked::Symmetric)),
        Which::Perron if !state.positive => Some((POSITIVE_BUTTON, Asked::Positive)),
        Which::Rank if (2..=3).contains(&state.rank) => Some((RANK_BUTTONS[state.rank - 2], Asked::Rank(state.rank - 1))),
        _ => None,
    };
    if let Some((label, asked)) = offer {
        if ui::buttons(ui, &[label]).is_some() {
            state.asked = Some(asked);
        }
    }
    ui::note(ui, theorem.look);
}

pub fn about(ui: &mut egui::Ui) {
    ui::term(ui, "Theorems:", "the list holds theorems that can be seen on the picture, one at a time. Choose one and it draws what it says, with the numbers of the map as it stands; change the map, and watch it go on holding. The buttons under the list step through it, and \"none\" takes the theorem off the picture.");
    bench::about(ui, &DISCS);
    bench::about(ui, &CRAMER);
    ui::term(ui, "Raise every entry:", r"for Perron and Frobenius's theorem, a button that raises every entry of the matrix below $0.05$ to $0.05$: the nearest map with every entry at least $0.05$, of which the theorem speaks.");
    ui::term(ui, "Its symmetric part:", r"for the spectral theorem, a button that takes a map that is not symmetric to $(A + A^\top)/2$, the nearest symmetric map.");
    ui::term(ui, "The nearest map of rank 2 (or 1):", r"for the theorem of the four spaces, a button that takes the map to the nearest map that squashes space onto a plane (or, from there, onto a line): its least singular value (or two least) set to $0$, the rest of it as it was.");
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let Some(which) = state.which else { return Vec::new() };
    let dots = (EIGEN, "the dots on the chart: the eigenvalues, as points of the complex plane".to_string());
    match which {
        Which::Gershgorin => {
            let mut key = vec![(THEOREM, "orchid, on the chart: Gershgorin's discs, one for each row (or column)".to_string())];
            if state.discs == 2 {
                key.push((bench::THEOREM_OTHER, "teal: the discs of the columns".to_string()));
            }
            key.push(dots);
            key
        }
        Which::Ring => vec![(THEOREM, "orchid, on the chart: the ring between the circles of the least and the greatest singular value".to_string()), dots],
        Which::Rectangle => vec![(THEOREM, "orchid, on the chart: the rectangle of the symmetric and the skew-symmetric part".to_string()), dots],
        Which::CayleyHamilton => vec![
            (CAYLEY[3], r"orchid: the arrows $A^2v$ and, boldest, $A^3v$; pale orchid and teal, the theorem's own $v$ and $Av$ (on the white ones, unless the figure is drawn smaller)".to_string()),
            (CAYLEY[2], r"the path from $0$ along $v$ (pale), then along $Av$ (teal), then along $A^2v$ (orchid), each leg in the tone of the arrow it runs along, which is set down dashed where the leg starts: it ends on $A^3v$".to_string()),
        ],
        Which::Hadamard => vec![
            (bench::THEOREM_OTHER, r"teal edges: the solid on the columns $Ae_1$, $Ae_2$, $Ae_3$, of volume $|\det A|$".to_string()),
            (THEOREM, r"orchid: the brick whose edges are as long as the columns, at right angles, of volume $|Ae_1|\,|Ae_2|\,|Ae_3|$; the arcs turn $Ae_2$ and $Ae_3$ upright onto its edges. Dashed: how high $Ae_2$ stands above the line of $Ae_1$, and $Ae_3$ above the plane of the other two".to_string()),
        ],
        Which::Cramer => vec![
            (THEOREM, r"the orchid dot $b$, to drag, and the input $x$ that lands on it; the path from $0$ along the columns by $x_1$, $x_2$, $x_3$ that ends on $b$ (the leg along the column replaced, brighter)".to_string()),
            (THEOREM, r"orchid: the solid on the columns with the one chosen replaced by $b$, of volume $\det A_k$; teal edges: the solid on the columns, of volume $\det A$. Dashed: how high $b$ and the column replaced stand above the face the two share".to_string()),
        ],
        Which::Perron => vec![
            (THEOREM, r"faint orchid: the octant of arrows with every number positive, as the triangle where it meets the plane through $2e_1$, $2e_2$, $2e_3$; orchid, inside it, where $A$, $A^2$, ... send it, cut by the same plane, each inside the last".to_string()),
            (THEOREM, r"the orchid line: the eigenvector of the largest eigenvalue, $\lambda_1$, on which the triangles close in".to_string()),
            (bench::THEOREM_OTHER, "teal, when an entry is not positive: where the map sends the octant's triangle, once".to_string()),
        ],
        Which::Line => vec![
            (THEOREM, r"orchid: the lines the map keeps in place, each of its points scaled by its $\lambda$ (an orchid sheet: a plane every line of which is kept)".to_string()),
            (THEOREM, r"the chart: $\det(A - xI)$ against $x$, positive far to the left and negative far to the right; the dots, where it is $0$, are the real eigenvalues".to_string()),
        ],
        Which::Spectral => vec![
            (THEOREM, r"orchid: the eigenvector lines (dashed: lines chosen in a plane of eigenvectors, the orchid sheet); the white squares mark right angles, and the arcs the angles between lines that are not at right angles, each with its size".to_string()),
            (bench::THEOREM_OTHER, "teal sheet: the plane a complex pair of eigenvalues keeps, which holds no eigenvector line; the arc marks the angle the eigenvector line makes with it".to_string()),
        ],
        Which::Rank => vec![
            (THEOREM, r"orchid: in space before the map, the rows $r_1$, $r_2$, $r_3$ and what they span; in space after it, what the map reaches, which the columns span".to_string()),
            (bench::THEOREM_OTHER, r"teal: what the map sends to $0$ (at right angles to every row), and what $A^\top$ sends to $0$ (at right angles to all that is reached); the small squares mark the right angles".to_string()),
        ],
        Which::Transpose => vec![
            (bench::THEOREM_OTHER, r"teal edges: the solid on the columns $Ae_1$, $Ae_2$, $Ae_3$, of volume $\det A$".to_string()),
            (THEOREM, r"orchid: the rows of $A$ as arrows, $r_1$, $r_2$, $r_3$, and the solid on them, of volume $\det A^\top$: set beside the other, from a $0$ of its own (side by side, in space before the map; on a narrow picture, over the other)".to_string()),
        ],
    }
}

/// Why the theorem on the picture is so.
pub fn words(state: &State, ui: &mut egui::Ui) {
    if let Some(which) = state.which {
        let theorem = entry(which);
        ui::term(ui, &format!("Why it is so ({}):", theorem.name), theorem.why);
    }
}

/// An eigenvalue as the panel writes it: a real one as a number, one of a pair with
/// its imaginary part.
fn complex((re, im): (f64, f64)) -> String {
    if im == 0.0 {
        format!("${}$", num(re, 3))
    } else {
        format!(r"${} {} {}\,i$", num(re, 3), if im < 0.0 { "-" } else { "+" }, num(im.abs(), 3))
    }
}

/// A number to go on the picture: two decimals while it is small, three significant
/// figures from 100 up (where two decimals would be digits no one reads).
fn amount(x: f64) -> String {
    if x.abs() < 100.0 {
        num(x, 2)
    } else {
        num_sig(x, 3)
    }
}

/// The same with its sign set apart, to follow another term: "+ 2.05" or "− 2.05".
fn signed_amount(x: f64) -> String {
    format!("{} {}", if x < 0.0 { "-" } else { "+" }, amount(x.abs()))
}

/// A point of space, written.
fn point(p: DVec3, decimals: usize) -> String {
    format!("${}$", tuple(&[p.x, p.y, p.z], decimals))
}

/// The largest entry of a matrix, in size.
fn largest(m: DMat3) -> f64 {
    m.to_cols_array().iter().fold(0.0f64, |a, e| a.max(e.abs()))
}

pub fn numbers(state: &State, ui: &mut egui::Ui, facts: &Facts3, v: DVec3) {
    let Some(which) = state.which else { return };
    let m = facts.m;
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let s = Spectrum::of3(facts);
            ui::readout(ui, "the eigenvalues", s.eigen.iter().map(|z| complex(*z)).collect::<Vec<_>>().join(", "));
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
                    ui::readout(ui, r"$|\lambda|$", s.eigen.iter().map(|z| format!("${}$", num(z.0.hypot(z.1), 3))).collect::<Vec<_>>().join(", "));
                }
                _ => {
                    ui::readout(ui, "least, greatest eigenvalue of the symmetric part", format!("${}$, ${}$", num(s.sym[0], 3), num(s.sym[1], 3)));
                    ui::readout(ui, "eigenvalues of the skew-symmetric part", format!(r"$0$, $\pm {}\,i$", num(s.skew, 3)));
                }
            }
        }
        Which::CayleyHamilton => {
            let ch = Cayley::of(m, v);
            let [t, c, d] = ch.coefficients;
            ui::readout(ui, r"$\tr A$, $c_2$, $\det A$", format!("${}$, ${}$, ${}$", num(t, 3), num(c, 3), num(d, 3)));
            ui::note(ui, r"$c_2$ is the three $2 \times 2$ determinants along the diagonal, added: the sum of the eigenvalues taken two at a time.");
            ui::readout(ui, r"the largest entry of $A^3 - (\tr A)\,A^2 + c_2\,A - (\det A)\,I$, in size", format!("${}$", num(largest(ch.left(m)), 6)));
            ui::equation(ui, &cayley_sum(t, c, d));
            ui::readout(ui, r"$A^3v$", point(ch.arrows[3], 2));
            ui::readout(ui, "where the path ends", point(ch.corners[3], 2));
            ui::note(ui, "Where the path would reach out of sight, the picture draws it smaller, and the theorem's own copies of $v$ and $Av$ with it (the plaque on the picture says by how much).");
        }
        Which::Hadamard => {
            let u = Upright::of(m);
            let lengths = u.lengths();
            ui::readout(ui, r"$|Ae_1|$, $|Ae_2|$, $|Ae_3|$", format!("${}$, ${}$, ${}$", num(lengths[0], 3), num(lengths[1], 3), num(lengths[2], 3)));
            ui::readout(ui, r"the solid: $|\det A|$", format!("${}$", num(facts.det.abs(), 3)));
            ui::readout(ui, r"the brick: $|Ae_1|\,|Ae_2|\,|Ae_3|$", format!("${}$", num(u.brick(), 3)));
            ui::readout(ui, "the solid's share of the brick", u.share().map_or("none: a column is $0$".to_string(), |r| format!("${}$", num(r, 3))));
            ui::readout(ui, r"height of $Ae_2$ above the line of $Ae_1$", format!("${}$", num(u.heights[1], 3)));
            ui::readout(ui, r"height of $Ae_3$ above the plane of $Ae_1$, $Ae_2$", format!("${}$", num(u.heights[2], 3)));
            let angle = |i: usize, j: usize| between(m.col(i), m.col(j)).map_or("none".to_string(), |a| format!("{a:.1}°"));
            ui::readout(ui, "angles between the columns: 1 and 2, 1 and 3, 2 and 3", format!("{}, {}, {}", angle(0, 1), angle(0, 2), angle(1, 2)));
            let rows = Upright::of(m.transpose());
            ui::readout(ui, r"and by the rows: $|r_1|\,|r_2|\,|r_3|$", format!("${}$", num(rows.brick(), 3)));
            ui::note(ui, r"The rows $r_1$, $r_2$, $r_3$ of $A$ make a solid of the same volume ($\det A^\top = \det A$), so $|\det A|$ is at most the product of their lengths too.");
        }
        Which::Cramer => {
            let b = state.b.as_dvec3();
            let c = Cramer::of(facts, b);
            for k in 0..3 {
                let value = match c.x {
                    Some(x) => format!("${} / {} = {}$", num(c.dets[k], 3), num(c.det, 3), num(x[k], 3)),
                    None => format!(r"${} / 0$: no number", num(c.dets[k], 3)),
                };
                ui::readout(ui, &format!(r"$x_{} = \det A_{} / \det A$", k + 1, k + 1), value);
            }
            ui::readout(ui, "$b$", point(b, 3));
            match c.x {
                Some(x) => {
                    ui::readout(ui, "$x$", point(x, 3));
                    ui::readout(ui, "$Ax$, worked out", point(m * x, 3));
                }
                None => ui::note(ui, &cramer_case(facts, b)),
            }
        }
        Which::Perron => {
            let s = Spectrum::of3(facts);
            ui::readout(ui, "the eigenvalues", s.eigen.iter().map(|z| complex(*z)).collect::<Vec<_>>().join(", "));
            ui::readout(ui, "their sizes", s.eigen.iter().map(|z| format!("${}$", num(z.0.hypot(z.1), 3))).collect::<Vec<_>>().join(", "));
            match Perron::of(facts, TIMES) {
                Some(p) => {
                    ui::readout(ui, r"the eigenvector of $\lambda_1$, its numbers adding up to 1", point(p.vector, 3));
                    ui::readout(ui, "how wide each triangle is", p.triangles.iter().map(|t| format!("${}$", num(width(t), 3))).collect::<Vec<_>>().join(", "));
                    ui::note(ui, "Each triangle lies inside the one before, and they close in on the eigenvector: the faster, the smaller the other eigenvalues are beside the largest.");
                }
                None => ui::note(ui, &perron_case(facts)),
            }
        }
        Which::Line => {
            let (t, c, d) = (facts.trace, c2(m), facts.det);
            ui::equation(ui, &format!(r"\det(A - xI) = -x^3 {}\,x^2 {}\,x {}", signed_amount(t), signed_amount(-c), signed_amount(d)));
            let roots: Vec<String> = facts.eigen.real.iter().map(|r| format!("${}${}", num(r.l, 3), eigen_times(r.times))).collect();
            ui::readout(ui, "where it is $0$: the real eigenvalues", roots.join(", "));
            if let Some(p) = facts.eigen.pair {
                ui::readout(ui, "and a complex pair, off the real line", format!(r"${} \pm {}\,i$", num(p.re, 3), num(p.im, 3)));
            }
            let kept = Kept::of(facts);
            for (e, l) in &kept.lines {
                ui::readout(ui, &format!(r"kept, with $\lambda = {}$: the line along", num(*l, 3)), point(*e, 2));
            }
            for (plane, l) in &kept.planes {
                ui::readout(ui, &format!(r"kept, with $\lambda = {}$: every line of the plane at right angles to", num(*l, 3)), point(plane[0].cross(plane[1]), 2));
            }
            if let Some(l) = kept.every {
                ui::readout(ui, "kept: every line, with", format!(r"$\lambda = {}$", num(l, 3)));
            }
            ui::note(ui, r"In the plane, a quarter turn has $\det(A - xI) = x^2 + 1$, which is never $0$: it keeps no line. In space the polynomial has degree 3, and some line is always kept.");
        }
        Which::Spectral => {
            let lines = Lines::of(facts);
            let s = Spectrum::of3(facts);
            ui::readout(ui, "the eigenvalues", s.eigen.iter().map(|z| complex(*z)).collect::<Vec<_>>().join(", "));
            let skew = Kind3::Symmetric.off(m);
            ui::readout(ui, "symmetric", if lines.symmetric { r"yes: $A = A^\top$".to_string() } else { format!(r"no: $(A + A^\top)/2$ is ${}$ away", num(skew, 3)) });
            let marks = lines.angles();
            if !marks.is_empty() {
                ui::readout(ui, "the angles marked", marks.iter().map(|m| format!("{:.1}°", m.2)).collect::<Vec<_>>().join(", "));
            }
            if lines.symmetric {
                let arrows: Vec<DVec3> = lines.lines.iter().map(|l| l.0).collect();
                let most = (0..arrows.len()).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| arrows[i].dot(arrows[j]).abs()).fold(0.0f64, f64::max);
                ui::readout(ui, r"largest $|e_i \cdot e_j|$ of arrows along the lines", format!("${}$", num(most, 6)));
            }
            ui::note(ui, &spectral_case(&lines));
        }
        Which::Rank => {
            let r = facts.rank;
            ui::readout(ui, "rank, and nullity (what is lost)", format!("${r}$, ${}$", 3 - r));
            let direction = |d: DVec3| point(d, 2);
            match r {
                2 => {
                    ui::readout(ui, "the rows span the plane at right angles to", direction(facts.v.col(2)));
                    ui::readout(ui, "sent to $0$: the line along", direction(facts.v.col(2)));
                    ui::readout(ui, "reached: the plane at right angles to", direction(facts.u.col(2)));
                    ui::readout(ui, r"sent to $0$ by $A^\top$: the line along", direction(facts.u.col(2)));
                }
                1 => {
                    ui::readout(ui, "the rows lie on the line along", direction(facts.v.col(0)));
                    ui::readout(ui, "sent to $0$: the plane at right angles to", direction(facts.v.col(0)));
                    ui::readout(ui, "reached: the line along", direction(facts.u.col(0)));
                    ui::readout(ui, r"sent to $0$ by $A^\top$: the plane at right angles to", direction(facts.u.col(0)));
                }
                _ => ui::note(ui, &rank_case(r)),
            }
            if (1..3).contains(&r) {
                let four = Four::of(facts);
                let across = |a: &[DVec3], b: &[DVec3]| a.iter().flat_map(|x| b.iter().map(move |y| x.dot(*y).abs())).fold(0.0f64, f64::max);
                let rows: Vec<DVec3> = (0..3).map(|i| m.row(i)).collect();
                let columns: Vec<DVec3> = (0..3).map(|j| m.col(j)).collect();
                ui::readout(ui, r"largest $|r_i \cdot n|$, $n$ of length 1 sent to $0$", format!("${}$", num(across(&rows, &four.null), 6)));
                ui::readout(ui, r"largest $|Ae_j \cdot n|$, $n$ of length 1 sent to $0$ by $A^\top$", format!("${}$", num(across(&columns, &four.left), 6)));
            }
            let s = facts.sigma;
            ui::readout(ui, "how far the nearest map of rank 2 is", format!("${}$", num(s[2], 3)));
            ui::readout(ui, "how far the nearest map of rank 1 is", format!("${}$", num(s[1].hypot(s[2]), 3)));
            ui::note(ui, r"(The nearest map of a lower rank keeps the larger singular values and sets the rest to $0$; it is as far away as the root of the summed squares of those set to $0$.)");
        }
        Which::Transpose => {
            let t = m.transpose();
            ui::readout(ui, r"$\det A$, from the columns", format!("${}$", num(triple(m), 4)));
            ui::readout(ui, r"$\det A^\top$, from the rows", format!("${}$", num(triple(t), 4)));
            let (of_a, of_t) = (Spectrum::of3(facts), Spectrum::of3(&Facts3::of(t)));
            let listed = |s: &Spectrum| s.eigen.iter().map(|z| complex(*z)).collect::<Vec<_>>().join(", ");
            ui::readout(ui, "the eigenvalues of $A$", listed(&of_a));
            ui::readout(ui, r"the eigenvalues of $A^\top$", listed(&of_t));
            let sigma = |m: DMat3| {
                let s = Facts3::of(m).sigma;
                format!("${}$, ${}$, ${}$", num(s[0], 3), num(s[1], 3), num(s[2], 3))
            };
            ui::readout(ui, "the singular values of $A$", sigma(m));
            ui::readout(ui, r"the singular values of $A^\top$", sigma(t));
            ui::note(ui, r"Each worked out for itself, from $A$ and from $A^\top$: the eigenvalues are the same, and so are the singular values, though the eigenvectors and the singular directions are not.");
        }
    }
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    // a map a button asked for, once the picture shows the map itself
    if let Some(asked) = state.asked {
        if cx.settled {
            cx.wish = Some(asked.of(&cx.facts).as_mat3());
            state.asked = None;
        }
    }
    // (the rank of the map itself, not of one on the way to it)
    if cx.settled {
        state.rank = cx.facts.rank;
        state.symmetric = cx.facts.is(Kind3::Symmetric);
        state.positive = not_positive(cx.facts.m).is_empty();
    }
    let Some(which) = state.which else { return };
    // (the batches of this file's own, made in every frame a theorem is on, used or not)
    eigen::hold(f, OWN..OWN + BATCHES);
    match which {
        Which::Gershgorin | Which::Ring | Which::Rectangle => {
            let bound = match which {
                Which::Ring => Bound::Ring,
                Which::Rectangle => Bound::Rectangle,
                _ => [Bound::Rows, Bound::Columns, Bound::Both][state.discs.min(2)],
            };
            let narrow = f.view_size().x < 700.0;
            // (on a narrow picture with the two spaces one above the other, the chart
            // would hide the half of space after the map it lies over)
            if narrow && cx.split {
                return;
            }
            let Some(rect) = cx.chart(f, "where", Vec2::new(300.0, if narrow { 214.0 } else { 250.0 })) else { return };
            spectrum::draw(f, rect, &Spectrum::of3(&cx.facts), bound, THEOREM, bench::THEOREM_OTHER, EIGEN.mix(pal::WHITE, 0.45));
        }
        Which::CayleyHamilton => draw_cayley(f, cx),
        Which::Hadamard => draw_hadamard(f, cx),
        Which::Transpose => draw_transpose(f, cx),
        Which::Cramer => draw_cramer(state, f, cx),
        Which::Rank => draw_rank(state, f, cx),
        Which::Spectral => draw_spectral(state, f, cx),
        Which::Perron => draw_perron(f, cx),
        Which::Line => draw_line(state, f, cx),
    }
}

// ----- what the pictures share --------------------------------------------------------------

/// The part of the picture that space after the map takes (its half, side by side), less
/// what is written along the top and the bottom (on a picture with room for a plaque,
/// most of the plaque's height) and a margin: its top-left and bottom-right corners, in
/// logical pixels.
fn region(f: &Frame, cx: &Cx) -> (Vec2, Vec2) {
    let view = f.view_size();
    let plaque = view.x * 0.45 - 28.0 >= 230.0 && view.y >= 420.0;
    let (top, bottom) = (f.top_inset + 150.0, view.y - if plaque { 130.0 } else { 40.0 });
    let (lo, hi) = if !cx.split {
        (Vec2::new(0.0, top), Vec2::new(view.x, bottom))
    } else if view.y > view.x * 1.15 {
        (Vec2::new(0.0, (top + view.y) * 0.5), Vec2::new(view.x, bottom))
    } else {
        (Vec2::new(view.x * 0.5, top), Vec2::new(view.x, bottom))
    };
    (lo + Vec2::splat(12.0), hi - Vec2::splat(12.0))
}

/// The share (at most 1) a figure of space after the map is drawn at, about 0, for all of
/// it to be in sight: the figure's points are `points`, and all of them must land within
/// the part of the picture [`region`] gives as the view stands. (Points close to the eye
/// are spread wider on the picture, so this is measured on the picture.)
fn fit_in_sight(f: &Frame, cx: &Cx, points: &[DVec3]) -> f64 {
    let (lo, hi) = region(f, cx);
    let inside = |s: f64| {
        points.iter().all(|p| {
            let q = (*p * s).as_vec3();
            q.is_finite() && on_screen(f, cx.now.at(q)).is_some_and(|x| x.cmpge(lo).all() && x.cmple(hi).all())
        })
    };
    let extent = points.iter().map(|p| p.length()).fold(0.0, f64::max);
    let pixel = (f.cam.world_per_px(cx.now.at(Vec3::ZERO)) * f.px) as f64;
    // (no smaller than the share that keeps the figure within a few pixels of 0)
    largest_share(inside, (3.0 * pixel / extent).min(1.0))
}

/// The largest share up to 1 for which `inside` holds, by halving in proportion between
/// `least` and 1: `inside` is to hold of every share below one for which it holds.
/// `least` itself where nothing larger will do (or nothing at all does).
fn largest_share(inside: impl Fn(f64) -> bool, least: f64) -> f64 {
    if inside(1.0) {
        return 1.0;
    }
    let usable = least.is_finite() && least > 0.0;
    if !(usable && least < 1.0 && inside(least)) {
        return if usable { least.min(1.0) } else { 1.0 };
    }
    let (mut low, mut high) = (least, 1.0f64);
    for _ in 0..30 {
        let mid = (low * high).sqrt();
        if inside(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

/// Arrows along lines through 0 (or in planes), each turned to point the way the nearest
/// of the arrows drawn in the frame before did (`drawn`, which is then set to these). The
/// arithmetic settles a line's arrow only up to its sign, and may turn it round from one
/// frame to the next (`maps3::forward` does, where two of its numbers pass each other in
/// size): a name or a mark set on one side of 0 would hop to the other.
fn steady(drawn: &mut [DVec3; 6], arrows: &[DVec3]) -> Vec<DVec3> {
    let before: Vec<DVec3> = drawn.iter().copied().filter(|d| *d != DVec3::ZERO).collect();
    let out: Vec<DVec3> = arrows
        .iter()
        .map(|a| match before.iter().max_by(|p, q| a.dot(**p).abs().total_cmp(&a.dot(**q).abs())) {
            Some(p) if a.dot(*p) < -1e-6 => -*a,
            _ => *a,
        })
        .collect();
    *drawn = [DVec3::ZERO; 6];
    for (k, a) in out.iter().take(6).enumerate() {
        drawn[k] = *a;
    }
    out
}

// ----- Cayley–Hamilton ------------------------------------------------------------------------

/// The sum of the three 2 × 2 determinants along the diagonal of `m`: the middle number
/// of its characteristic polynomial λ³ − (tr A) λ² + c₂ λ − det A.
fn c2(m: DMat3) -> f64 {
    let a = m.to_cols_array_2d();
    // (a[j][i] is the entry in row i, column j)
    let minor = |i: usize, j: usize| a[i][i] * a[j][j] - a[j][i] * a[i][j];
    minor(0, 1) + minor(0, 2) + minor(1, 2)
}

/// Cayley–Hamilton for one arrow v: v, Av, A²v and A³v, and the corners of the path that
/// goes from 0 along v by det A, then along Av by −c₂, then along A²v by tr A, and so
/// ends on A³v. (In that order the path keeps closer to 0 than the other way round,
/// where its first leg, tr A times A²v, is often its longest by far: so it can be
/// drawn larger.)
#[derive(Clone, Copy, Debug)]
struct Cayley {
    arrows: [DVec3; 4],
    corners: [DVec3; 4],
    /// tr A, c₂, det A.
    coefficients: [f64; 3],
}

impl Cayley {
    fn of(m: DMat3, v: DVec3) -> Cayley {
        let (t, c, d) = (m.x_axis.x + m.y_axis.y + m.z_axis.z, c2(m), m.determinant());
        let av = m * v;
        let a2v = m * av;
        let a3v = m * a2v;
        let first = v * d;
        let second = first - av * c;
        Cayley { arrows: [v, av, a2v, a3v], corners: [DVec3::ZERO, first, second, second + a2v * t], coefficients: [t, c, d] }
    }

    /// The matrix the theorem says is 0: A³ − (tr A) A² + c₂ A − (det A) I.
    fn left(&self, m: DMat3) -> DMat3 {
        let [t, c, d] = self.coefficients;
        m * m * m - m * m * t + m * c - DMat3::IDENTITY * d
    }

    /// Every point the figure reaches.
    fn points(&self) -> Vec<DVec3> {
        self.arrows.iter().chain(&self.corners).copied().collect()
    }
}

/// The tones of Cayley–Hamilton's figure: for v, Av and A²v, each with the leg that runs
/// along it, and for A³v. (Av's leg runs back along the others more often than not: it
/// is teal, to be told from them.)
const CAYLEY: [Color; 4] = [Color::hex(0xF3C4FB), bench::THEOREM_OTHER, Color::hex(0xD457EE), THEOREM];

/// What the plaque and the panel say the path is: A³v as the path makes it up, with this
/// map's numbers.
fn cayley_sum(t: f64, c: f64, d: f64) -> String {
    format!(r"A^3v = {}\,v {}\,Av {}\,A^2v", amount(d), signed_amount(-c), signed_amount(t))
}

/// Cayley–Hamilton in space after the map: v, Av, A²v and A³v, and the path along v, Av
/// and A²v that ends on A³v, drawn smaller where it would reach out of sight.
fn draw_cayley(f: &mut Frame, cx: &mut Cx) {
    let now = cx.now;
    let ch = Cayley::of(cx.facts.m, cx.v.as_dvec3());
    let s = fit_in_sight(f, cx, &ch.points());
    let arrows = ch.arrows.map(|p| (p * s).as_vec3());
    let corners = ch.corners.map(|p| (p * s).as_vec3());
    let [t, c, d] = ch.coefficients;
    if arrows.iter().chain(&corners).all(|p| p.is_finite()) {
        // the arrows: the theorem's own v and Av thin (under the scene's white ones,
        // unless the figure is drawn smaller than they are), A²v, and A³v boldest
        for (k, width) in [(0, 1.6), (1, 1.6), (2, 2.4)] {
            cx.arrow(f, now, arrows[k], width, CAYLEY[k].a(0.85));
        }
        // the legs, each in the tone of the arrow it runs along, and at each turn that
        // arrow set down, dashed, to show the leg runs along it
        for k in 0..3 {
            let (from, to) = (corners[k], corners[k + 1]);
            now.arrow(f, from, to, 2.4, CAYLEY[k]);
            cx.busy(f, now, from, to);
            if k > 0 {
                now.dashed(f, from, from + arrows[k], 1.3, CAYLEY[k].a(0.7));
                now.dot(f, from, 5.5, CAYLEY[k]);
            }
        }
        cx.arrow(f, now, arrows[3], 3.2, CAYLEY[3]);
        let legs = [format!(r"${}\,v$", amount(d)), format!(r"${}\,Av$", amount(-c)), format!(r"${}\,A^2v$", amount(t))];
        for (k, leg) in legs.into_iter().enumerate() {
            cx.name(("cayley leg", k), now, (corners[k] + corners[k + 1]) * 0.5, leg, 13.0, CAYLEY[k]);
        }
        cx.name(("cayley", 2u32), now, arrows[2], "$A^2v$", 14.0, CAYLEY[2]);
        cx.name(("cayley", 3u32), now, arrows[3], "$A^3v$", 15.0, CAYLEY[3]);
        if cx.split || s < 1.0 {
            // (space after the map stands apart from v, or the figure is drawn smaller
            // than the scene's own v and Av: the theorem's are named too)
            cx.name(("cayley", 0u32), now, arrows[0], "$v$", 13.0, CAYLEY[0]);
            cx.name(("cayley", 1u32), now, arrows[1], "$Av$", 13.0, CAYLEY[1]);
        }
    }
    let here = format!(r"Here ${}$, whatever $v$ is: drag it.", cayley_sum(t, c, d));
    let mut lines: Vec<(String, Color)> = vec![
        (r"$A^3 - (\tr A)\,A^2 + c_2\,A - (\det A)\,I = 0$, with $c_2$ the three $2 \times 2$ determinants along the diagonal of $A$, added.".to_string(), pal::TEXT),
        (here, pal::TEXT),
    ];
    if ch.arrows[0].length() < 1e-9 {
        lines.push((r"With $v = 0$ every arrow of it is $0$: drag $v$ away from $0$.".to_string(), pal::DIM));
    } else if s < 1.0 {
        lines.push((format!(r"Drawn at ${}$ of its size, $v$ and $Av$ with it, to fit the picture.", num_sig(s, 2)), pal::DIM));
    }
    let lines: Vec<(&str, Color)> = lines.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("Cayley–Hamilton", THEOREM), &lines);
}

// ----- Hadamard's inequality -------------------------------------------------------------------

/// The angle between two arrows, in degrees (none if either is 0).
fn between(a: DVec3, b: DVec3) -> Option<f64> {
    (a.length() * b.length() > 1e-12).then(|| a.angle_between(b).to_degrees())
}

/// The columns of a matrix turned upright, each keeping its length: the first stays, the
/// second is turned within the plane of the first two until it stands at right angles
/// to the first, and the third until it stands at right angles to both. They make the
/// brick of Hadamard's inequality.
#[derive(Clone, Copy, Debug)]
struct Upright {
    columns: [DVec3; 3],
    /// Three arrows of length 1 at right angles, the brick's edges' directions: the
    /// first along the first column, the second in the plane of the first two columns,
    /// on the second's side, the third on the third's side of that plane.
    frame: [DVec3; 3],
    /// The first column's length, how high the second stands above the line of the
    /// first, and how high the third above the plane of the first two: their product is
    /// |det A|.
    heights: [f64; 3],
}

impl Upright {
    fn of(m: DMat3) -> Upright {
        let columns = [m.x_axis, m.y_axis, m.z_axis];
        let tiny = 1e-12 * maps3::size(m).max(1e-300);
        // (where a column is 0, or lies along those before it, the next one there is
        // gives the direction, and failing that any)
        let first = columns.iter().find_map(|c| (c.length() > tiny).then(|| c.normalize())).unwrap_or(DVec3::X);
        let across = |c: DVec3| c - first * c.dot(first);
        let second = [columns[1], columns[2]].iter().map(|c| across(*c)).find_map(|p| (p.length() > tiny).then(|| p.normalize())).unwrap_or_else(|| first.any_orthonormal_vector());
        let normal = first.cross(second);
        // (on the third column's side of the plane; where it lies in the plane, as near
        // as rounding goes, always the same side)
        let third = if columns[2].dot(normal) < -1e-12 * maps3::size(m).max(1e-300).powi(1) { -normal } else { normal };
        let heights = [columns[0].length(), across(columns[1]).length(), columns[2].dot(normal).abs()];
        Upright { columns, frame: [first, second, third], heights }
    }

    fn lengths(&self) -> [f64; 3] {
        self.columns.map(|c| c.length())
    }

    /// The brick's edges: each column's length along the frame.
    fn edges(&self) -> [DVec3; 3] {
        let l = self.lengths();
        [self.frame[0] * l[0], self.frame[1] * l[1], self.frame[2] * l[2]]
    }

    /// The brick's volume: the product of the columns' lengths.
    fn brick(&self) -> f64 {
        self.lengths().iter().product()
    }

    /// The solid's volume as a share of the brick's (none if a column is 0).
    fn share(&self) -> Option<f64> {
        let brick = self.brick();
        (brick > 0.0).then(|| (self.heights.iter().product::<f64>() / brick).min(1.0))
    }

    /// The arc that turns column `k` upright about 0, keeping its length: `n + 1` points
    /// from the column's tip to the brick's edge's. (The column is never more than a
    /// quarter turn from upright, being on the side of the frame's arrow: so the points
    /// part of the way from the one to the other, made as long as the column, are on
    /// the arc.)
    fn arc(&self, k: usize, n: usize) -> Vec<DVec3> {
        let (column, edge) = (self.columns[k], self.edges()[k]);
        let length = column.length();
        let from = if length > 0.0 { column / length } else { self.frame[k] };
        (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                if i == n {
                    edge
                } else {
                    (from * (1.0 - t) + self.frame[k] * t).normalize_or(from) * length
                }
            })
            .collect()
    }
}

/// The batches of lines of this file's own (see `eigen::own`), 13 to 19: Hadamard's
/// two arcs in the first two.
const OWN: u8 = 13;
const BATCHES: u8 = 7;

/// Hadamard's inequality in space after the map: the solid on the columns (its edges),
/// the brick of the columns turned upright, the arcs they turn by, and how high each
/// stands.
fn draw_hadamard(f: &mut Frame, cx: &mut Cx) {
    let now = cx.now;
    let m = cx.facts.m;
    let u = Upright::of(m);
    let brick = DMat3::from_cols(u.edges()[0], u.edges()[1], u.edges()[2]).as_mat3();
    let a = m.as_mat3();
    if brick.is_finite() && a.is_finite() {
        shaded_solid(f, now.at(Vec3::ZERO), brick.x_axis, brick.y_axis, brick.z_axis, THEOREM, 0.3);
        for (p, q) in CUBE_EDGES {
            now.line(f, brick * Vec3::from(p), brick * Vec3::from(q), 1.6, THEOREM.a(0.9));
            now.line(f, a * Vec3::from(p), a * Vec3::from(q), 1.3, bench::THEOREM_OTHER.a(0.85));
        }
        for (p, q) in CUBE_EDGES {
            cx.busy(f, now, brick * Vec3::from(p), brick * Vec3::from(q));
        }
        // the second and third columns turned upright, and how high each stands
        for k in 1..3 {
            let arc: Vec<Vec3> = u.arc(k, 32).iter().map(|p| p.as_vec3()).collect();
            eigen::own_path(f, OWN + k as u8 - 1, now, &arc, 1.6, THEOREM.mix(pal::WHITE, 0.3));
        }
        let (c, frame) = (u.columns.map(|c| c.as_vec3()), u.frame.map(|e| e.as_vec3()));
        let foot2 = frame[0] * c[1].dot(frame[0]);
        let foot3 = c[2] - frame[2] * c[2].dot(frame[2]);
        now.dashed(f, foot2, c[1], 1.3, THEOREM.mix(pal::WHITE, 0.3));
        now.dashed(f, foot3, c[2], 1.3, THEOREM.mix(pal::WHITE, 0.3));
        let far = brick * Vec3::ONE;
        cx.name("brick", now, far, format!(r"the brick: ${}$", amount(u.brick())), 13.0, THEOREM);
        // (where there is an arc to speak of)
        let arc = u.arc(2, 32);
        if (arc[0] - arc[32]).length() > 0.15 {
            cx.name("upright", now, arc[16].as_vec3(), "turned upright", 12.0, THEOREM.mix(pal::WHITE, 0.3));
        }
    }
    let lengths = u.lengths();
    let mut lines: Vec<(String, Color)> = vec![(
        r"$|\det A| \le |Ae_1|\,|Ae_2|\,|Ae_3|$: the solid on the columns has at most the volume of the brick whose edges are as long.".to_string(),
        pal::TEXT,
    )];
    lines.push((
        format!(r"Here ${} \le {} \cdot {} \cdot {} = {}$.", amount(m.determinant().abs()), amount(lengths[0]), amount(lengths[1]), amount(lengths[2]), amount(u.brick())),
        pal::TEXT,
    ));
    lines.push((hadamard_case(&u, cx.facts.rank), pal::DIM));
    let lines: Vec<(&str, Color)> = lines.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("Hadamard's inequality", THEOREM), &lines);
}

/// What the plaque says of the case the map is in, of rank `rank`.
fn hadamard_case(u: &Upright, rank: usize) -> String {
    match u.share() {
        None => "A column is $0$: the solid and the brick are both flat, of volume $0$.".to_string(),
        Some(r) if r >= EQUAL => "The columns are at right angles to one another: the solid is the brick, and the two volumes are equal.".to_string(),
        Some(_) if rank < 3 => format!("The columns lie {}: the solid is flat, of volume $0$.", if rank == 2 { "in one plane" } else { "on one line" }),
        Some(r) => format!("The solid has ${}$ of the brick's volume: its columns lean.", num(r, 3)),
    }
}

/// A share of the brick at least this large is the brick's (to the three decimals the
/// plaque writes).
const EQUAL: f64 = 0.9995;

// ----- the transpose's determinant --------------------------------------------------------------

/// The volume of the solid on the columns of `m`, counted negative if they are the other
/// way round from e₁, e₂, e₃: the first column's dot product with the cross product of
/// the other two.
fn triple(m: DMat3) -> f64 {
    m.x_axis.dot(m.y_axis.cross(m.z_axis))
}

/// The corners of the unit cube.
const CORNERS: [[f32; 3]; 8] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.], [0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]];

/// How far apart on the picture (logical pixels) the solid on the rows is set from the
/// one on the columns.
const GAP: f32 = 46.0;

/// The tones of the three rows.
const ROWS: [Color; 3] = [Color::hex(0xF3B4FB), THEOREM, Color::hex(0xC74AE6)];

/// Where a figure of space before the map (the rows of the map, what it sends to 0) is
/// drawn. With the two spaces side by side, in space before the map. Otherwise, on a
/// wide picture, in a copy of space after the map set to the left of the figure there
/// (`here`, points of space after the map), on the picture, so that the figure through
/// the points `there` is [`GAP`] pixels clear of it (so it moves as the view turns, as
/// the two spaces side by side do); on a narrow one (a phone's), which has no room
/// beside it, on top of it.
fn beside(f: &Frame, cx: &Cx, here: &[Vec3], there: &[Vec3]) -> Space {
    if cx.split || f.view_size().x < 700.0 {
        return if cx.split { cx.was } else { cx.now };
    }
    let now = cx.now;
    // (how far a figure reaches on the picture, left and right)
    let across = |points: &[Vec3]| -> Option<(f32, f32)> {
        let xs: Vec<f32> = points.iter().filter_map(|p| on_screen(f, now.at(*p))).map(|p| p.x).collect();
        (!xs.is_empty() && xs.len() == points.len()).then(|| (xs.iter().copied().fold(f32::MAX, f32::min), xs.iter().copied().fold(f32::MIN, f32::max)))
    };
    let wpp = f.cam.world_per_px(now.at(Vec3::ZERO)) * f.px;
    let pixels = match (across(here), across(there)) {
        (Some((left, _)), Some((_, right))) => right - left + GAP,
        _ => 300.0,
    };
    let shift = now.shift - f.cam.right * (pixels * wpp);
    Space { shift: if shift.is_finite() { shift } else { now.shift }, ..now }
}

/// Where a figure of space before the map that reaches out in every direction is drawn
/// (the four spaces, whose lines and sheets run every way): as [`beside`] has it, but on
/// a wide picture with one space the copy's 0 is put a fixed share of the way across the
/// picture, level with the 0 of space after the map, wherever the figures reach. (Set
/// beside a figure whose lines may point at the eye, it would be pushed out of sight.)
fn aside(f: &Frame, cx: &Cx) -> Space {
    if cx.split || f.view_size().x < 700.0 {
        return if cx.split { cx.was } else { cx.now };
    }
    let now = cx.now;
    let wpp = f.cam.world_per_px(now.at(Vec3::ZERO)) * f.px;
    let pixels = on_screen(f, now.at(Vec3::ZERO)).map_or(300.0, |o| o.x - 0.2 * f.view_size().x);
    let shift = now.shift - f.cam.right * (pixels * wpp);
    Space { shift: if shift.is_finite() { shift } else { now.shift }, ..now }
}

/// The corners of the solid on the columns of `m`.
fn corners(m: Mat3) -> Vec<Vec3> {
    CORNERS.iter().map(|c| m * Vec3::from(*c)).collect()
}

/// A point at the top of the solid of `m` in `space`, as the picture shows it: where its
/// name goes, above it. (The corners weighed by how near each is to the highest on the
/// picture, so that the point moves without a jump as two corners pass each other in
/// height: a name kept at one corner would hop to the other.)
fn top_corner(f: &Frame, space: Space, m: Mat3) -> Vec3 {
    let corners: Vec<(Vec3, f32)> = CORNERS.iter().map(|c| m * Vec3::from(*c)).filter_map(|p| on_screen(f, space.at(p)).map(|s| (p, s.y))).collect();
    let top = corners.iter().map(|c| c.1).fold(f32::MAX, f32::min);
    let weights: Vec<f32> = corners.iter().map(|c| (-(c.1 - top) / 12.0).exp()).collect();
    let total: f32 = weights.iter().sum();
    let point = corners.iter().zip(&weights).map(|(c, w)| c.0 * *w).sum::<Vec3>() / total;
    if point.is_finite() {
        point
    } else {
        m * Vec3::ONE
    }
}

/// The transpose's determinant: the solid on the columns (its edges), and beside it the
/// rows as arrows with the solid on them.
fn draw_transpose(f: &mut Frame, cx: &mut Cx) {
    let (now, m) = (cx.now, cx.facts.m);
    let (a, t) = (m.as_mat3(), m.transpose().as_mat3());
    if a.is_finite() && t.is_finite() {
        // (the rows are arrows that inputs are measured against: side by side, in space
        // before the map)
        let space = beside(f, cx, &corners(a), &corners(t));
        for (p, q) in CUBE_EDGES {
            now.line(f, a * Vec3::from(p), a * Vec3::from(q), 1.4, bench::THEOREM_OTHER.a(0.9));
            space.line(f, t * Vec3::from(p), t * Vec3::from(q), 1.5, THEOREM.a(0.9));
        }
        // (fainter where it lies over the other)
        shaded_solid(f, space.at(Vec3::ZERO), t.x_axis, t.y_axis, t.z_axis, THEOREM, if space == now { 0.25 } else { 0.55 });
        for (p, q) in CUBE_EDGES {
            cx.busy(f, space, t * Vec3::from(p), t * Vec3::from(q));
        }
        if space != now {
            space.dot(f, Vec3::ZERO, 6.0, THEOREM.mix(pal::WHITE, 0.5));
        }
        for k in 0..3 {
            let r = m.row(k).as_vec3();
            cx.arrow(f, space, r, 2.6, ROWS[k]);
            cx.name(("row", k), space, r, format!("$r_{}$", k + 1), 15.0, ROWS[k]);
        }
        // (named where there is a solid to name: everything at 0 needs no names)
        if cx.facts.rank > 0 {
            cx.name("rows' solid", space, top_corner(f, space, t), format!(r"the rows: $\det A^\top = {}$", amount(triple(m.transpose()))), 13.0, THEOREM);
            cx.name("columns' solid", now, a * Vec3::ONE, format!(r"the columns: $\det A = {}$", amount(triple(m))), 13.0, bench::THEOREM_OTHER);
        }
    }
    let lines = [
        (r"$\det A^\top = \det A$: the solid on the rows of $A$ has the volume of the solid on its columns, and is the same way round.".to_string(), pal::TEXT),
        (transpose_case(triple(m), triple(m.transpose()), cx.facts.rank), pal::TEXT),
    ];
    let lines: Vec<(&str, Color)> = lines.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("The transpose has the same determinant", THEOREM), &lines);
}

/// What the plaque says of the two volumes, worked out from the columns and from the
/// rows, for a map of rank `rank`.
fn transpose_case(columns: f64, rows: f64, rank: usize) -> String {
    let both = format!(r"Here $\det A = {}$ and $\det A^\top = {}$", amount(columns), amount(rows));
    match rank {
        3 if columns > 0.0 => format!("{both}: both the same way round as $e_1$, $e_2$, $e_3$."),
        3 => format!("{both}: both the other way round from $e_1$, $e_2$, $e_3$."),
        2 => format!("{both}: both solids are flat, as the rows lie in a plane exactly when the columns do."),
        1 => format!("{both}: both solids are flat, as the rows lie on a line exactly when the columns do."),
        _ => format!("{both}: every entry is $0$."),
    }
}

// ----- Cramer's rule -----------------------------------------------------------------------------

/// The matrix `m` with column `k` replaced by `b`.
fn replaced(m: DMat3, k: usize, b: DVec3) -> DMat3 {
    let mut c = [m.x_axis, m.y_axis, m.z_axis];
    c[k.min(2)] = b;
    DMat3::from_cols(c[0], c[1], c[2])
}

/// The point of the space the columns of a map span nearest to `b`: `b` itself when the
/// map reaches it.
fn onto_columns(facts: &Facts3, b: DVec3) -> DVec3 {
    (0..facts.rank).fold(DVec3::ZERO, |p, k| p + facts.u.col(k) * facts.u.col(k).dot(b))
}

/// The shortest input that lands on the point the map reaches nearest to `b`.
fn shortest_input(facts: &Facts3, b: DVec3) -> DVec3 {
    (0..facts.rank).fold(DVec3::ZERO, |x, k| x + facts.v.col(k) * (facts.u.col(k).dot(b) / facts.sigma[k]))
}

/// Does the map reach `b` (to rounding)?
fn reached(facts: &Facts3, b: DVec3) -> bool {
    (onto_columns(facts, b) - b).length() <= 1e-6 * b.length().max(1.0)
}

/// Cramer's rule for A x = b: det A, the three determinants with a column replaced by
/// b, and the answer where there is one to divide by (a map of rank 3).
#[derive(Clone, Copy, Debug)]
struct Cramer {
    det: f64,
    dets: [f64; 3],
    x: Option<DVec3>,
}

impl Cramer {
    fn of(facts: &Facts3, b: DVec3) -> Cramer {
        let m = facts.m;
        let det = triple(m);
        let dets = [0, 1, 2].map(|k| triple(replaced(m, k, b)));
        Cramer { det, dets, x: (facts.rank == 3 && det != 0.0).then(|| DVec3::from_array(dets) / det) }
    }
}

/// Is the point `p` of a space in sight on the picture? (A name is not written for a
/// point out of sight: as the map comes close to squashing space, the answer to Ax = b
/// races away.)
fn in_sight(f: &Frame, space: Space, p: Vec3) -> bool {
    let view = f.view_size();
    on_screen(f, space.at(p)).is_some_and(|s| s.x >= 0.0 && s.y >= 0.0 && s.x <= view.x && s.y <= view.y)
}

/// The handle of the target b.
const TARGET: u32 = 70;

/// How far from b's place on the picture (logical pixels) the nearest point the map
/// reaches may be for b to be put on it while it is dragged (where the map does not reach
/// all of space, a b dragged freely would all but never be reached).
const SNAP: f32 = 8.0;

/// The choice of the column replaced by b.
const CRAMER: [bench::Control; 3] = [
    ("replace column 1", r"The orchid solid on $b$, $Ae_2$ and $Ae_3$: its volume is $\det A_1$, which is $x_1$ times $\det A$."),
    ("column 2", r"The orchid solid on $Ae_1$, $b$ and $Ae_3$: its volume is $\det A_2$, which is $x_2$ times $\det A$."),
    ("column 3", r"The orchid solid on $Ae_1$, $Ae_2$ and $b$: its volume is $\det A_3$, which is $x_3$ times $\det A$."),
];

/// Cramer's rule in space after the map: the target b to drag, the solid on the columns
/// (its edges) and the one with a column replaced by b, how high the two stand above the
/// face they share, the path along the columns that ends on b, and in space before the
/// map the input x that lands on it.
fn draw_cramer(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let (was, now) = (cx.was, cx.now);
    let facts = cx.facts.clone();
    let m = facts.m;
    let k = state.column.min(2);
    // the target: dragged, and put on what the map reaches when it comes within a few
    // pixels of it there
    if cx.settled {
        let mut b = state.b;
        if now.drag(f, TARGET, &mut b, THEOREM) && b.is_finite() {
            let b = b.max(Vec3::splat(-ENTRY_MAX)).min(Vec3::splat(ENTRY_MAX));
            let to = onto_columns(&facts, b.as_dvec3()).as_vec3();
            let close = facts.rank < 3 && matches!((on_screen(f, now.at(b)), on_screen(f, now.at(to))), (Some(p), Some(q)) if (p - q).length() <= SNAP);
            state.b = if close { to } else { b };
        }
    } else {
        now.dot(f, state.b, 9.0, THEOREM);
    }
    let b = state.b;
    let bd = b.as_dvec3();
    let c = Cramer::of(&facts, bd);
    let (a, swapped) = (m.as_mat3(), replaced(m, k, bd).as_mat3());
    if a.is_finite() && swapped.is_finite() {
        shaded_solid(f, now.at(Vec3::ZERO), swapped.x_axis, swapped.y_axis, swapped.z_axis, THEOREM, 0.5);
        for (p, q) in CUBE_EDGES {
            now.line(f, a * Vec3::from(p), a * Vec3::from(q), 1.4, bench::THEOREM_OTHER.a(0.9));
            now.line(f, swapped * Vec3::from(p), swapped * Vec3::from(q), 1.5, THEOREM.a(0.9));
        }
        // how high column k and b stand above the face of the two kept columns
        let kept = [(k + 1) % 3, (k + 2) % 3].map(|j| m.col(j));
        if let Some(n) = kept[0].cross(kept[1]).try_normalize() {
            let drop = |p: DVec3| (p - n * n.dot(p)).as_vec3();
            now.dashed(f, m.col(k).as_vec3(), drop(m.col(k)), 1.4, bench::THEOREM_OTHER);
            now.dashed(f, b, drop(bd), 1.4, THEOREM.mix(pal::WHITE, 0.3));
        }
        // the path along the columns: by x, or (where there is no x) by the shortest input
        // that lands on b, if any does
        let path = match c.x {
            Some(x) => Some(x),
            None => reached(&facts, bd).then(|| shortest_input(&facts, bd)),
        };
        if let Some(x) = path {
            let mut at = DVec3::ZERO;
            for j in 0..3 {
                let next = at + m.col(j) * x[j];
                let width = if j == k { 2.6 } else { 1.8 };
                let tone = if j == k { THEOREM } else { THEOREM.mix(pal::WHITE, 0.45) };
                now.arrow(f, at.as_vec3(), next.as_vec3(), width, tone);
                cx.busy(f, now, at.as_vec3(), next.as_vec3());
                let middle = ((at + next) * 0.5).as_vec3();
                if in_sight(f, now, middle) {
                    cx.name(("cramer leg", j), now, middle, format!(r"${}\,Ae_{}$", amount(x[j]), j + 1), 12.5, tone);
                }
                at = next;
            }
            let xf = x.as_vec3();
            was.dashed(f, Vec3::ZERO, xf, 1.3, THEOREM.a(0.7));
            was.dot(f, xf, 8.0, THEOREM.mix(pal::WHITE, 0.3));
            if in_sight(f, was, xf) {
                cx.name("cramer x", was, xf, "$x$", 15.0, THEOREM.mix(pal::WHITE, 0.3));
            }
        } else {
            // b is not reached: the nearest point that is
            let near = onto_columns(&facts, bd).as_vec3();
            now.dashed(f, b, near, 1.3, THEOREM.a(0.8));
            now.dot(f, near, 6.0, THEOREM.a(0.8));
        }
        cx.name("cramer b", now, b, "$b$", 16.0, THEOREM);
        cx.name("cramer solid", now, top_corner(f, now, swapped), format!(r"$\det A_{} = {}$", k + 1, amount(c.dets[k])), 13.0, THEOREM);
        cx.name("columns' solid", now, a * Vec3::ONE, format!(r"$\det A = {}$", amount(c.det)), 13.0, bench::THEOREM_OTHER);
    }
    let mut lines = vec![(r"$x_k = \det A_k / \det A$, with $A_k$ the matrix $A$ with column $k$ replaced by $b$: the answer to $Ax = b$ as a ratio of volumes.".to_string(), pal::TEXT)];
    match c.x {
        Some(x) => {
            lines.push((
                format!(r"Here $x_{} = {} / {} = {}$: $b$ stands $x_{}$ times as high as $Ae_{}$ above the face the two solids share.", k + 1, amount(c.dets[k]), amount(c.det), amount(x[k]), k + 1, k + 1),
                pal::TEXT,
            ));
            lines.push((format!(r"$b = {}\,Ae_1 {}\,Ae_2 {}\,Ae_3$.", amount(x.x), signed_amount(x.y), signed_amount(x.z)), pal::TEXT));
        }
        None => lines.push((cramer_case(&facts, bd), pal::TEXT)),
    }
    let lines: Vec<(&str, Color)> = lines.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("Cramer's rule", THEOREM), &lines);
}

/// What is said where $\det A = 0$: where the columns lie, and whether b is reached.
fn cramer_case(facts: &Facts3, b: DVec3) -> String {
    let lie = match facts.rank {
        2 => "lie in a plane",
        1 => "lie on a line",
        _ => "are all $0$",
    };
    let first = format!(r"$\det A = 0$: the columns {lie}, and the rule has nothing to divide by.");
    let second = match (facts.rank, reached(facts, b)) {
        (0, true) => r"$b$ is $0$, on which every input lands.".to_string(),
        (0, false) => "Nothing lands on $b$: every input lands on $0$.".to_string(),
        (rank, true) => format!("$b$ lies {} too: a whole {} of inputs lands on it (the path is that of the shortest).", if rank == 2 { "in that plane" } else { "on that line" }, if rank == 2 { "line" } else { "plane" }),
        (rank, false) => format!("$b$ does not lie {}: no input lands on it.", if rank == 2 { "in that plane" } else { "on that line" }),
    };
    format!("{first} {second}")
}

// ----- rank and nullity: the four spaces ------------------------------------------------------

/// What the buttons for the nearest map of a lower rank say (rank 1, rank 2).
const RANK_BUTTONS: [&str; 2] = ["go to the nearest map of rank 1", "go to the nearest map of rank 2"];

/// The four spaces of a map: what the rows span and what is sent to 0 (in space before
/// the map), and what is reached, which the columns span, and what is at right angles
/// to it, which Aᵀ sends to 0 (in space after it). Each as arrows of length 1 at right
/// angles that span it: the first and the third `rank` of them, the others the rest of 3.
#[derive(Clone, Debug)]
struct Four {
    rank: usize,
    rows: Vec<DVec3>,
    null: Vec<DVec3>,
    columns: Vec<DVec3>,
    left: Vec<DVec3>,
}

impl Four {
    /// The same spaces with their arrows pointing as those drawn before (see [`steady`]).
    fn steadied(mut self, drawn: &mut [DVec3; 6]) -> Four {
        let all: Vec<DVec3> = self.rows.iter().chain(&self.null).chain(&self.columns).chain(&self.left).copied().collect();
        let mut turned = steady(drawn, &all).into_iter();
        for d in self.rows.iter_mut().chain(self.null.iter_mut()).chain(self.columns.iter_mut()).chain(self.left.iter_mut()) {
            *d = turned.next().unwrap_or(*d);
        }
        self
    }

    fn of(facts: &Facts3) -> Four {
        let r = facts.rank.min(3);
        let (v, u) = (facts.v, facts.u);
        Four { rank: r, rows: (0..r).map(|k| v.col(k)).collect(), null: (r..3).map(|k| v.col(k)).collect(), columns: (0..r).map(|k| u.col(k)).collect(), left: (r..3).map(|k| u.col(k)).collect() }
    }
}

/// The map of rank at most `rank` nearest to the map of `facts`: its singular values from
/// the `rank`th on set to 0, the rest of it as it was. (No map of that rank is nearer:
/// it is as far as the root of the summed squares of the singular values set to 0.)
fn nearest_of_rank(facts: &Facts3, rank: usize) -> DMat3 {
    (0..rank.min(3)).fold(DMat3::ZERO, |m, k| m + maps3::outer(facts.u.col(k) * facts.sigma[k], facts.v.col(k)))
}

/// How far a line or a sheet of the four spaces reaches from 0 (world units).
const SPAN: f32 = 1.3;

/// A space through 0 spanned by `basis`: a line, or a sheet with a few lines across it.
fn draw_span(f: &mut Frame, cx: &mut Cx, space: Space, basis: &[DVec3], color: Color) {
    match basis {
        [d] => {
            let d = d.as_vec3() * SPAN;
            space.line(f, -d, d, 2.2, color);
            cx.busy(f, space, -d, d);
        }
        [a, b] => {
            let [a, b] = maps3::plane_frame(*a, *b).map(|e| e.as_vec3());
            space.plane(f, Vec3::ZERO, a, b, SPAN, color);
        }
        _ => {}
    }
}

/// The small square that marks the right angle at 0 between the arrows `a` and `b` (of
/// length 1), `size` long a side.
fn right_angle(f: &mut Frame, space: Space, a: Vec3, b: Vec3, size: f32, color: Color) {
    space.path(f, [a * size, (a + b) * size, b * size], 1.4, color);
}

/// Where a name for a space through 0 spanned by `basis` goes: out along its line, or
/// out into its sheet.
fn span_spot(basis: &[DVec3]) -> Vec3 {
    match basis {
        [d] => d.as_vec3() * SPAN,
        [a, b] => (a.as_vec3() + b.as_vec3()) * (SPAN * 0.75),
        _ => Vec3::ZERO,
    }
}

/// What the plaque says of the four spaces of a map of rank `rank`.
fn rank_case(rank: usize) -> String {
    match rank {
        3 => r"Here $3 + 0 = 3$: the rows span all of space, only $0$ is sent to $0$, and every point is reached; there is little to see. The panel's button goes to the nearest map of rank 2.".to_string(),
        2 => r"Here $2 + 1 = 3$: the rows span a plane, and the line at right angles to it is sent to $0$. The columns span the plane reached; the line at right angles to it is what $A^\top$ sends to $0$.".to_string(),
        1 => r"Here $1 + 2 = 3$: the rows lie on a line, and the plane at right angles to it is sent to $0$. The columns lie on the line reached; the plane at right angles to it is what $A^\top$ sends to $0$.".to_string(),
        _ => r"Here $0 + 3 = 3$: every arrow is sent to $0$, and $0$ is all that is reached.".to_string(),
    }
}

/// Rank and nullity: in space before the map the rows, what they span and what is sent
/// to 0; in space after it what is reached and what is at right angles to that.
fn draw_rank(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let now = cx.now;
    let facts = cx.facts.clone();
    let four = Four::of(&facts).steadied(&mut state.drawn);
    let m = facts.m;
    let rows: Vec<Vec3> = (0..3).map(|i| m.row(i).as_vec3()).collect();
    let columns: Vec<Vec3> = (0..3).map(|j| m.col(j).as_vec3()).collect();
    if rows.iter().chain(&columns).all(|p| p.is_finite()) {
        let was = aside(f, cx);
        let light = THEOREM.mix(pal::WHITE, 0.3);
        for (space, span, other) in [(was, &four.rows, &four.null), (now, &four.columns, &four.left)] {
            draw_span(f, cx, space, span, THEOREM);
            draw_span(f, cx, space, other, bench::THEOREM_OTHER);
            // the right angles between the two: one square for each arrow of the plane
            for a in other.iter() {
                for b in span.iter() {
                    right_angle(f, space, a.as_vec3(), b.as_vec3(), 0.4, pal::WHITE.a(0.9));
                }
            }
        }
        for (i, r) in rows.iter().enumerate() {
            cx.arrow(f, was, *r, 2.4, ROWS[i]);
            if r.length() > 1e-6 {
                cx.name(("rank row", i), was, *r, format!("$r_{}$", i + 1), 14.0, ROWS[i]);
            }
        }
        if was != now {
            was.dot(f, Vec3::ZERO, 6.0, light);
            cx.name("rank before", was, -span_spot(&four.null).normalize_or(Vec3::Z) * 0.3 - Vec3::Z * 0.6, "space before the map", 12.0, pal::DIM);
        }
        let (row_words, null_words, reach_words, left_words) = match four.rank {
            2 => ("the rows span this plane", "sent to $0$: at right angles to every row", "reached: the plane of the columns", r"at right angles to all that is reached: sent to $0$ by $A^\top$"),
            1 => ("the rows lie on this line", "sent to $0$: at right angles to every row", "reached: the line of the columns", r"at right angles to all that is reached: sent to $0$ by $A^\top$"),
            _ => ("", "", "", ""),
        };
        if !row_words.is_empty() {
            cx.name("rank rows", was, span_spot(&four.rows), row_words, 12.5, light);
            cx.name("rank null", was, span_spot(&four.null), null_words, 12.5, bench::THEOREM_OTHER);
            cx.name("rank reached", now, span_spot(&four.columns), reach_words, 12.5, light);
            cx.name("rank left", now, span_spot(&four.left), left_words, 12.5, bench::THEOREM_OTHER);
        }
    }
    let lines = [
        (r"$\rank A + \dim \ker A = 3$: what is sent to $0$ is at right angles to every row, and what is reached is at right angles to what $A^\top$ sends to $0$.".to_string(), pal::TEXT),
        (rank_case(facts.rank), pal::TEXT),
    ];
    let lines: Vec<(&str, Color)> = lines.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("Rank and nullity", THEOREM), &lines);
}

// ----- the spectral theorem ---------------------------------------------------------------------

/// The eigenvector lines and planes of a map, as the spectral theorem's picture draws
/// them. For a symmetric map they come from the arithmetic of symmetric matrices, which
/// gives three arrows at right angles exactly; for any other, from the map's own facts.
#[derive(Clone, Debug)]
struct Lines {
    symmetric: bool,
    /// The eigenvector lines, each with its eigenvalue, and whether it is chosen in a
    /// plane of eigenvectors (any line of which would do) rather than settled by the map.
    lines: Vec<(DVec3, f64, bool)>,
    /// The planes of eigenvectors (two arrows of length 1 at right angles in each), each
    /// with its eigenvalue.
    planes: Vec<([DVec3; 2], f64)>,
    /// Every arrow is an eigenvector, with this eigenvalue.
    every: Option<f64>,
    /// A complex pair: its real and imaginary part, and the plane it keeps.
    pair: Option<maps3::Pair3>,
    /// A root repeated more times than it has directions of eigenvectors.
    defective: bool,
}

impl Lines {
    /// The same lines and planes with their arrows pointing as those drawn before (see
    /// [`steady`]).
    fn steadied(mut self, drawn: &mut [DVec3; 6]) -> Lines {
        let mut all: Vec<DVec3> = self.lines.iter().map(|l| l.0).collect();
        all.extend(self.planes.iter().flat_map(|p| p.0));
        if let Some(p) = self.pair {
            all.extend(p.plane);
        }
        let mut turned = steady(drawn, &all).into_iter();
        for line in &mut self.lines {
            line.0 = turned.next().unwrap_or(line.0);
        }
        for plane in &mut self.planes {
            for e in &mut plane.0 {
                *e = turned.next().unwrap_or(*e);
            }
        }
        if let Some(p) = &mut self.pair {
            for e in &mut p.plane {
                *e = turned.next().unwrap_or(*e);
            }
        }
        self
    }

    fn of(facts: &Facts3) -> Lines {
        let m = facts.m;
        let mut out = Lines { symmetric: facts.is(Kind3::Symmetric), lines: Vec::new(), planes: Vec::new(), every: None, pair: None, defective: false };
        if out.symmetric {
            let (l, e) = maps3::eig_sym((m + m.transpose()) * 0.5);
            // (eigenvalues as good as equal are one, as the facts have them)
            let same = |a: f64, b: f64| (a - b).abs() <= 3.0 * crate::math::maps::TOL * maps3::size(m).max(1.0);
            if same(l[0], l[2]) {
                out.every = Some((l[0] + l[1] + l[2]) / 3.0);
            } else if same(l[0], l[1]) || same(l[1], l[2]) {
                let (two, one) = if same(l[0], l[1]) { ([0, 1], 2) } else { ([1, 2], 0) };
                let value = (l[two[0]] + l[two[1]]) * 0.5;
                out.planes.push(([e[two[0]], e[two[1]]], value));
                out.lines.push((e[one], l[one], false));
                out.lines.extend(two.map(|k| (e[k], value, true)));
            } else {
                out.lines.extend((0..3).map(|k| (e[k], l[k], false)));
            }
            return out;
        }
        for r in &facts.eigen.real {
            match r.along.as_slice() {
                [d] => out.lines.push((*d, r.l, false)),
                [a, b] => {
                    out.planes.push(([*a, *b], r.l));
                    out.lines.extend([(*a, r.l, true), (*b, r.l, true)]);
                }
                _ => out.every = Some(r.l),
            }
            out.defective |= r.along.len() < r.times;
        }
        out.pair = facts.eigen.pair;
        out
    }

    /// The angles the picture marks: between every two lines the map settles; between
    /// the two lines chosen in a plane of eigenvectors; and between each line the map
    /// settles and a plane (of eigenvectors, or of a complex pair). Each as the two arrows
    /// of length 1 it is marked between (the second turned, if need be, to make the angle
    /// at most a right angle; for a plane, the line's shadow in it) and the angle in
    /// degrees.
    fn angles(&self) -> Vec<(DVec3, DVec3, f64)> {
        let mut out = Vec::new();
        let settled: Vec<DVec3> = self.lines.iter().filter(|l| !l.2).map(|l| l.0).collect();
        for (j, a) in settled.iter().enumerate() {
            for b in &settled[..j] {
                // (turned only where the angle is clearly more than a right angle: lines at
                // right angles, as a symmetric map's are, would otherwise have their mark
                // turned to and fro by the rounding of a dot product that is all but 0)
                let b = if a.dot(*b) < -1e-9 { -*b } else { *b };
                out.push((b, *a, line_angle(*a, b)));
            }
        }
        let planes = self.planes.iter().map(|p| (p.0, true)).chain(self.pair.map(|p| (p.plane, false)));
        for (plane, chosen) in planes {
            let normal = plane[0].cross(plane[1]).normalize_or_zero();
            if chosen {
                out.push((plane[0], plane[1], line_angle(plane[0], plane[1])));
            }
            for a in &settled {
                // (a line at right angles to the plane, or all but, has no shadow in it to
                // speak of: any arrow of the plane will do)
                let part = *a - normal * normal.dot(*a);
                let shadow = if part.length() > 1e-6 { part.normalize() } else { plane[0] };
                out.push((*a, shadow, line_plane_angle(*a, normal)));
            }
        }
        out
    }
}

/// An angle between two lines through 0, in degrees, from 0 to 90.
fn line_angle(a: DVec3, b: DVec3) -> f64 {
    (a.dot(b) / (a.length() * b.length())).abs().min(1.0).acos().to_degrees()
}

/// The angle between a line and a plane through 0 (the plane given by an arrow at right
/// angles to it), in degrees, from 0 to 90.
fn line_plane_angle(a: DVec3, normal: DVec3) -> f64 {
    90.0 - line_angle(a, normal)
}

/// An angle that is a right angle, to the tenth of a degree the picture writes.
fn right(angle: f64) -> bool {
    (angle - 90.0).abs() < 0.05
}

/// What the button that goes to the symmetric part says.
const SYMMETRIC_BUTTON: &str = r"go to its symmetric part, $(A + A^\top)/2$";

/// The radius of the marks of the angles (world units), and how far the lines are drawn
/// either way from 0.
const MARK: f32 = 0.65;
const LONG: f32 = 1.7;

/// What the plaque says of the map's eigenvector lines.
fn spectral_case(lines: &Lines) -> String {
    let marks = lines.angles();
    let listed = marks.iter().map(|m| format!("{:.1}°", m.2)).collect::<Vec<_>>();
    let listed = match listed.as_slice() {
        [a] => a.clone(),
        [a, b] => format!("{a} and {b}"),
        [a, b, c] => format!("{a}, {b} and {c}"),
        _ => listed.join(", "),
    };
    if lines.symmetric {
        return match (lines.every, lines.planes.first()) {
            (Some(l), _) => format!(r"Here $A = A^\top = {}\,I$: every arrow is an eigenvector, and any three lines at right angles will do.", amount(l)),
            (None, Some((_, l))) => format!(r"Here $A = A^\top$, and $\lambda = {}$ twice: a whole plane of eigenvectors, at right angles to the third line, in which two lines at right angles are chosen (dashed).", amount(*l)),
            _ => format!(r"Here $A = A^\top$: its three eigenvector lines meet at {listed}."),
        };
    }
    let what = if let Some(p) = lines.pair {
        format!(r"Two of its eigenvalues are a complex pair, ${} \pm {}\,i$: there is one eigenvector line, at {listed} to the plane the pair keeps (teal).", amount(p.re), amount(p.im))
    } else if lines.defective {
        "A root is repeated with too few directions of eigenvectors for it: no three eigenvector lines can be had that do not lie in one plane.".to_string()
    } else if let Some(l) = lines.every {
        format!(r"Every arrow is an eigenvector, with $\lambda = {}$.", amount(l))
    } else if !lines.planes.is_empty() {
        format!("Its eigenvector line meets its plane of eigenvectors at {listed}.")
    } else {
        format!("Its eigenvector lines meet at {listed}.")
    };
    format!("Here $A$ is not symmetric, and the theorem says nothing of it. {what}")
}

/// The spectral theorem in space after the map (in both spaces, side by side: a line kept
/// is the same line in each): the eigenvector lines, the planes of eigenvectors and of a
/// complex pair, and the angles between them, marked and measured.
fn draw_spectral(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let now = cx.now;
    let facts = cx.facts.clone();
    let lines = Lines::of(&facts).steadied(&mut state.drawn);
    let both: Vec<Space> = if cx.split { vec![cx.was, now] } else { vec![now] };
    for (d, _, chosen) in &lines.lines {
        let d = d.as_vec3() * LONG;
        for space in &both {
            if *chosen {
                space.dashed(f, -d, d, 1.8, THEOREM);
            } else {
                space.line(f, -d, d, 2.2, THEOREM);
            }
        }
        cx.busy(f, now, -d, d);
    }
    for (plane, _) in &lines.planes {
        let [a, b] = maps3::plane_frame(plane[0], plane[1]).map(|e| e.as_vec3());
        for space in &both {
            space.plane(f, Vec3::ZERO, a, b, LONG * 0.8, THEOREM);
        }
    }
    if let Some(p) = lines.pair {
        let [a, b] = p.plane.map(|e| e.as_vec3());
        for space in &both {
            space.plane(f, Vec3::ZERO, a, b, LONG * 0.8, bench::THEOREM_OTHER);
        }
    }
    // the angles: a square for a right angle, an arc for any other, each with its size
    let light = THEOREM.mix(pal::WHITE, 0.45);
    for (k, (a, b, degrees)) in lines.angles().into_iter().take(4).enumerate() {
        let (a, b) = (a.as_vec3(), b.as_vec3());
        let (points, spot) = if right(degrees) {
            (vec![a * MARK, (a + b) * MARK, b * MARK], (a + b) * (MARK * 1.15))
        } else {
            ((0..=20).map(|i| a.lerp(b, i as f32 / 20.0).normalize_or(a) * MARK).collect(), (a + b).normalize_or(a) * MARK * 1.25)
        };
        eigen::own_path(f, OWN + 2 + k as u8, now, &points, 1.6, if right(degrees) { pal::WHITE.a(0.9) } else { light });
        cx.name(("spectral angle", k), now, spot, format!("{degrees:.1}°"), 12.5, light);
    }
    if let Some(l) = lines.every {
        cx.name("spectral every", now, Vec3::new(1.0, -1.0, 1.0).normalize() * LONG, format!(r"every arrow: $\lambda = {}$", amount(l)), 12.5, light);
    }
    let lines_said = [
        (r"A symmetric matrix ($A = A^\top$) has three real eigenvalues, and eigenvector lines at right angles to one another.".to_string(), pal::TEXT),
        (spectral_case(&lines), pal::TEXT),
    ];
    let said: Vec<(&str, Color)> = lines_said.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("The spectral theorem", THEOREM), &said);
}

// ----- Perron–Frobenius ---------------------------------------------------------------------------

/// How many times the picture applies the map to the octant.
const TIMES: usize = 8;

/// How far out along the axes the plane that cuts the octant (and where the map sends
/// it) is drawn: through these multiples of e₁, e₂, e₃. (Through e₁, e₂, e₃ themselves
/// its triangles are small, and lie among the columns and the unit cube.)
const CUT: f32 = 2.0;

/// What the panel's button raises every entry below it to, to make every entry positive.
const RAISED: f64 = 0.05;

/// What the button that makes every entry positive says.
const POSITIVE_BUTTON: &str = r"raise every entry to at least $0.05$";

/// The entries of `m` that are not above 0, as (row, column, value), from 0.
fn not_positive(m: DMat3) -> Vec<(usize, usize, f64)> {
    (0..3).flat_map(|i| (0..3).map(move |j| (i, j, m.col(j)[i]))).filter(|e| e.2.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)).collect()
}

/// An arrow of the octant scaled to lie on the plane through e₁, e₂ and e₃ (its numbers
/// adding up to 1).
fn cut(p: DVec3) -> DVec3 {
    p / (p.x + p.y + p.z)
}

/// Perron–Frobenius for a map with every entry positive: where Aᵏ sends the octant, cut
/// by the plane through e₁, e₂, e₃ (the triangle of the columns of Aᵏ, each scaled to
/// lie on it), for k from 0 to `times`; and the largest eigenvalue, with its eigenvector
/// scaled the same way.
#[derive(Clone, Debug)]
struct Perron {
    triangles: Vec<[DVec3; 3]>,
    value: f64,
    vector: DVec3,
}

impl Perron {
    fn of(facts: &Facts3, times: usize) -> Option<Perron> {
        let m = facts.m;
        if !not_positive(m).is_empty() {
            return None;
        }
        let mut power = DMat3::IDENTITY;
        let mut triangles = Vec::with_capacity(times + 1);
        for _ in 0..=times {
            triangles.push([cut(power.x_axis), cut(power.y_axis), cut(power.z_axis)]);
            // (scaled as it goes, so that the powers of a large map stay numbers)
            power = m * power;
            power = power * (1.0 / maps3::size(power).max(1e-300));
        }
        let top = facts.eigen.real.first()?;
        let vector = cut(*top.along.first()?);
        (vector.is_finite() && triangles.iter().flatten().all(|p| p.is_finite())).then_some(Perron { triangles, value: top.l, vector })
    }
}

/// How wide a triangle is: its longest side.
fn width(t: &[DVec3; 3]) -> f64 {
    (t[0] - t[1]).length().max((t[1] - t[2]).length()).max((t[2] - t[0]).length())
}

/// An entry of the matrix, as the plaque writes it.
fn entry_named((i, j, v): (usize, usize, f64)) -> String {
    format!("$a_{{{}{}}} = {}$", i + 1, j + 1, amount(v))
}

/// Things listed: "a", "a and b", "a, b and c".
fn listed(things: &[String]) -> String {
    match things {
        [] => String::new(),
        [a] => a.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// What the plaque says of the map's entries and of what the theorem says of it.
fn perron_case(facts: &Facts3) -> String {
    let m = facts.m;
    let bad = not_positive(m);
    if bad.is_empty() {
        let s = Spectrum::of3(facts);
        let mut sizes: Vec<f64> = s.eigen.iter().map(|z| z.0.hypot(z.1)).collect();
        sizes.sort_by(|a, b| b.total_cmp(a));
        let vector = Perron::of(facts, 0).map_or(DVec3::ZERO, |p| p.vector);
        return format!(
            r"Here every entry is positive: $\lambda_1 = {}$, and the other two are ${}$ and ${}$ in size. Its eigenvector, its numbers adding up to 1, is ${}$.",
            amount(facts.eigen.real.first().map_or(0.0, |r| r.l)),
            amount(sizes[1]),
            amount(sizes[2]),
            tuple(&[vector.x, vector.y, vector.z], 2)
        );
    }
    let shown: Vec<String> = bad.iter().take(4).map(|e| entry_named(*e)).collect();
    let more = if bad.len() > 4 { format!(" (and {} more)", bad.len() - 4) } else { String::new() };
    let verb = if bad.len() == 1 { "is" } else { "are" };
    let does = if bad.iter().any(|e| e.2 < 0.0) {
        "It sends part of the octant out of it: the teal triangle is where the octant's triangle goes."
    } else {
        "It sends the octant into itself, but a column with a $0$ in it lands on the octant's edge."
    };
    format!("Here {}{more} {verb} not positive, and the theorem says nothing of this map. {does} The panel's button raises every entry below $0.05$ to $0.05$.", listed(&shown))
}

/// Perron and Frobenius in space after the map: the octant's triangle, the triangles of
/// where the map sends it again and again, and the eigenvector line they close in on;
/// or, for a map with an entry not positive, where it sends the triangle once.
fn draw_perron(f: &mut Frame, cx: &mut Cx) {
    let (was, now) = (cx.was, cx.now);
    let facts = cx.facts.clone();
    let light = THEOREM.mix(pal::WHITE, 0.4);
    // the octant, as the triangle where it meets the plane through 2e₁, 2e₂, 2e₃
    let corners = [Vec3::X * CUT, Vec3::Y * CUT, Vec3::Z * CUT];
    was.path(f, [corners[0], corners[1], corners[2], corners[0]], 1.4, light.a(0.7));
    f.dl.tris_alpha.tri(was.at(corners[0]), was.at(corners[1]), was.at(corners[2]), THEOREM.a(0.06));
    for c in corners {
        was.dashed(f, Vec3::ZERO, c, 1.0, light.a(0.45));
    }
    cx.name("perron octant", was, corners[2], r"the octant, cut by the plane through $2e_1$, $2e_2$, $2e_3$", 12.0, light);
    match Perron::of(&facts, TIMES) {
        Some(p) => {
            let batch = eigen::own(f, OWN + 2);
            for (k, t) in p.triangles.iter().enumerate().skip(1) {
                let ink = 0.35 + 0.6 * k as f32 / TIMES as f32;
                batch.brk();
                for q in [t[0], t[1], t[2], t[0]] {
                    batch.push(now.at(q.as_vec3() * CUT), 1.8, THEOREM.a(ink));
                }
            }
            batch.brk();
            let first = p.triangles[1].map(|q| q.as_vec3() * CUT);
            f.dl.tris_alpha.tri(now.at(first[0]), now.at(first[1]), now.at(first[2]), THEOREM.a(0.08));
            let e = p.vector.as_vec3() * CUT;
            let along = e.normalize_or(Vec3::ONE.normalize());
            now.line(f, -along * 0.6, along * 3.2, 2.2, THEOREM);
            cx.busy(f, now, -along * 0.6, along * 3.2);
            now.dot(f, e, 7.0, THEOREM);
            cx.name("perron again", now, first[0], r"where $A$, $A^2$, $A^3$, ... send it", 12.0, THEOREM);
            cx.name("perron line", now, along * 3.2, format!(r"$\lambda_1 = {}$: the line they close in on", amount(p.value)), 12.5, THEOREM);
        }
        None => {
            let m = facts.m;
            let image = [m.x_axis, m.y_axis, m.z_axis].map(|c| c.as_vec3() * CUT);
            if image.iter().all(|p| p.is_finite()) {
                eigen::own_path(f, OWN + 3, now, &[image[0], image[1], image[2], image[0]], 1.8, bench::THEOREM_OTHER);
                f.dl.tris_alpha.tri(now.at(image[0]), now.at(image[1]), now.at(image[2]), bench::THEOREM_OTHER.a(0.08));
                cx.name("perron once", now, (image[0] + image[1] + image[2]) / 3.0, "where the map sends the triangle", 12.0, bench::THEOREM_OTHER);
            }
        }
    }
    let lines = [
        (r"If every entry of $A$ is positive, its eigenvalue of largest size, $\lambda_1$, is positive and not repeated, its eigenvector can be taken with every number positive, and applying $A$ again and again turns every arrow of the octant towards it.".to_string(), pal::TEXT),
        (perron_case(&facts), pal::TEXT),
    ];
    let said: Vec<(&str, Color)> = lines.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("Perron and Frobenius", THEOREM), &said);
}

// ----- a line that stays put ---------------------------------------------------------------------

/// det(A − xI) = −x³ + (tr A) x² − c₂ x + det A, at x.
fn char_poly(t: f64, c: f64, d: f64, x: f64) -> f64 {
    ((t - x) * x - c) * x + d
}

/// The window of x the chart shows: about the real roots and the real part of a complex
/// pair, half as wide again either side, and at least 1 either way of its middle. A
/// function of the roots with no jump in it (two real roots that meet and part as a
/// pair meet at the pair's real part).
fn poly_window(facts: &Facts3) -> [f64; 2] {
    let mut at: Vec<f64> = facts.eigen.real.iter().map(|r| r.l).collect();
    if let Some(p) = facts.eigen.pair {
        at.push(p.re);
    }
    let (lo, hi) = (at.iter().copied().fold(f64::MAX, f64::min), at.iter().copied().fold(f64::MIN, f64::max));
    if !(lo.is_finite() && hi.is_finite()) {
        return [-2.0, 2.0];
    }
    let (mid, half) = ((lo + hi) * 0.5, ((hi - lo) * 0.75).max(1.0));
    [mid - half, mid + half]
}

/// How far the lines kept are drawn either way from 0 (world units).
const KEPT: f32 = 2.7;

/// How many points the chart's curve is drawn with.
const CURVE: usize = 161;

/// The batches of the chart's dots (`plot::dot_batch`): their dark rims and the dots.
const ROOT_RIMS: u8 = 28;
const ROOT_DOTS: u8 = 29;

/// The chart's curve: `CURVE` points of det(A − xI) across the window, and how far up and
/// down the chart reaches (a little beyond the curve, so that none of it is cut).
fn poly_curve(facts: &Facts3) -> (Vec<(f64, f64)>, f64) {
    let (t, c, d) = (facts.trace, c2(facts.m), facts.det);
    let [lo, hi] = poly_window(facts);
    let points: Vec<(f64, f64)> = (0..CURVE).map(|i| lo + (hi - lo) * i as f64 / (CURVE - 1) as f64).map(|x| (x, char_poly(t, c, d, x))).collect();
    let top = points.iter().map(|p| p.1.abs()).fold(0.0, f64::max);
    (points, (top * 1.12).max(1e-6))
}

/// The lines the map keeps, as the picture draws them: each line with its eigenvalue;
/// each plane of eigenvectors (every line of it kept); and whether every line is kept,
/// with the eigenvalue.
struct Kept {
    lines: Vec<(DVec3, f64)>,
    planes: Vec<([DVec3; 2], f64)>,
    every: Option<f64>,
}

impl Kept {
    fn of(facts: &Facts3) -> Kept {
        let mut kept = Kept { lines: Vec::new(), planes: Vec::new(), every: None };
        for r in &facts.eigen.real {
            match r.along.as_slice() {
                [e] => kept.lines.push((*e, r.l)),
                [a, b] => kept.planes.push(([*a, *b], r.l)),
                _ => kept.every = Some(r.l),
            }
        }
        kept
    }
}

/// "(twice)" and so on, for a root repeated.
fn eigen_times(n: usize) -> &'static str {
    match n {
        1 => "",
        2 => " (twice)",
        _ => " (three times)",
    }
}

/// What the plaque says of the roots and the lines kept.
fn line_case(facts: &Facts3) -> String {
    let roots: Vec<String> = facts.eigen.real.iter().map(|r| format!("${}${}", amount(r.l), eigen_times(r.times))).collect();
    let kept = Kept::of(facts);
    let lines = kept.lines.len();
    let what = if kept.every.is_some() {
        "every line is kept".to_string()
    } else if !kept.planes.is_empty() {
        format!("a plane every line of which is kept{}", if lines > 0 { ", and one line more" } else { "" })
    } else {
        ["one line is kept", "two lines are kept", "three lines are kept"][lines.max(1).min(3) - 1].to_string()
    };
    let pair = facts.eigen.pair.map_or(String::new(), |p| format!(r" The other two roots are a complex pair, ${} \pm {}\,i$, off the real line.", amount(p.re), amount(p.im)));
    let axis = if facts.is(Kind3::Rotation) && !facts.is(Kind3::Identity) { " The map turns space, and the line kept is the axis it turns about: every point of it stays where it is." } else { "" };
    format!("Here it is $0$ at {}: {what}.{pair}{axis}", listed(&roots))
}

/// A line that stays put: the chart of det(A − xI) with its real roots marked, and in
/// space the lines the map keeps.
fn draw_line(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    let now = cx.now;
    let facts = cx.facts.clone();
    let mut kept = Kept::of(&facts);
    let arrows = steady(&mut state.drawn, &kept.lines.iter().map(|l| l.0).collect::<Vec<_>>());
    for (line, arrow) in kept.lines.iter_mut().zip(arrows) {
        line.0 = arrow;
    }
    let both: Vec<Space> = if cx.split { vec![cx.was, now] } else { vec![now] };
    let light = THEOREM.mix(pal::WHITE, 0.4);
    for (k, (e, l)) in kept.lines.iter().enumerate() {
        // (out past where the eigenvector layer keeps names off its own line, so that
        // this line's name has a clear side to go on)
        let d = e.as_vec3() * KEPT;
        for space in &both {
            space.line(f, -d, d, 2.4, THEOREM);
        }
        cx.busy(f, now, -d, d);
        let rotation = facts.is(Kind3::Rotation) && !facts.is(Kind3::Identity);
        let name = if rotation { "the axis: kept, every point of it in place".to_string() } else { format!(r"kept: $\lambda = {}$", amount(*l)) };
        cx.name(("line kept", k), now, d, name, 12.5, light);
    }
    for (k, (plane, l)) in kept.planes.iter().enumerate() {
        let [a, b] = maps3::plane_frame(plane[0], plane[1]).map(|e| e.as_vec3());
        for space in &both {
            space.plane(f, Vec3::ZERO, a, b, LONG * 0.8, THEOREM);
        }
        cx.name(("plane kept", k), now, (a + b) * LONG * 0.6, format!(r"every line in it kept: $\lambda = {}$", amount(*l)), 12.5, light);
    }
    if let Some(l) = kept.every {
        cx.name("every kept", now, Vec3::new(1.0, -1.0, 1.0).normalize() * LONG, format!(r"every line kept: $\lambda = {}$", amount(l)), 12.5, light);
    }
    draw_poly_chart(f, cx, &facts);
    let said = [
        (r"$\det(A - xI)$ has degree 3: positive far to the left, negative far to the right, so $0$ somewhere in between, at a real eigenvalue $\lambda$, whose line the map keeps.".to_string(), pal::TEXT),
        (line_case(&facts), pal::TEXT),
    ];
    let said: Vec<(&str, Color)> = said.iter().map(|(t, c)| (t.as_str(), *c)).collect();
    cx.plaque(f, ("A line that stays put", THEOREM), &said);
}

/// The chart of det(A − xI) against x, with its real roots marked.
fn draw_poly_chart(f: &mut Frame, cx: &mut Cx, facts: &Facts3) {
    let narrow = f.view_size().x < 700.0;
    // (on a narrow picture with the two spaces one above the other, the chart would hide
    // the half of space after the map it lies over)
    if narrow && cx.split {
        return;
    }
    let Some((min, max)) = cx.chart(f, "poly", Vec2::new(300.0, if narrow { 200.0 } else { 236.0 })) else { return };
    hud_panel(f, min, max);
    let rect = (min + Vec2::new(46.0, 50.0), max - Vec2::new(14.0, 40.0));
    let (points, top) = poly_curve(facts);
    let [lo, hi] = poly_window(facts);
    let chart = plot::Plot::new(rect, [lo, hi], [-top, top]);
    f.text_px(min + Vec2::new(10.0, 8.0), r"$\det(A - xI)$ against $x$", 12.0, pal::TEXT, Align2::LEFT_TOP);
    let room = max.x - min.x - 20.0;
    let says = ["positive far to the left, negative far to the right", "positive left, negative right"];
    let said = says.iter().find(|t| f.text_size(t, 11.0).x <= room).unwrap_or(&says[1]);
    f.text_px(min + Vec2::new(10.0, 25.0), *said, 11.0, THEOREM.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.x_axis(f, "$x$", 10.5);
    chart.y_axis(f, "", 10.5);
    chart.hline(f, plot::MARKS, 0.0, 1.0, pal::DIM, false);
    chart.path(f, plot::CURVES, points, 2.0, THEOREM);
    // the real roots: where the curve crosses (or touches) 0
    for r in &facts.eigen.real {
        let at = chart.at(r.l, 0.0);
        if !at.is_finite() {
            continue;
        }
        let p = f.hud(at);
        plot::dot_batch(f, ROOT_RIMS).push(p, 12.0, Color::hex(0x0D111B));
        plot::dot_batch(f, ROOT_DOTS).push(p, 8.0, THEOREM.mix(pal::WHITE, 0.3));
    }
    if let Some(p) = facts.eigen.pair {
        let text = format!(r"and ${} \pm {}\,i$, off the line", amount(p.re), amount(p.im));
        if f.text_size(&text, 10.5).x <= room - 40.0 {
            chart.text(f, chart.x[1], chart.y[1], Vec2::new(-4.0, 2.0), &text, 10.5, pal::DIM, Align2::RIGHT_TOP);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::{rows, size};

    fn random(rng: &mut Rng, spread: f64) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * spread))
    }

    fn arrow(rng: &mut Rng) -> DVec3 {
        DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64)
    }

    /// Matrices at random of every size the scene allows, and the awkward ones: the
    /// zero matrix, multiples of the identity, maps that squash space onto a plane or a
    /// line, columns on top of each other, a turn, a shear, maps with a root repeated
    /// and too few eigenvectors for it, entries near 100.
    fn matrices(seed: u64, n: usize) -> Vec<DMat3> {
        let mut rng = Rng::new(seed);
        let mut out: Vec<DMat3> = (0..n).map(|i| random(&mut rng, [0.3, 1.2, 4.0, 40.0][i % 4])).collect();
        let d = |a: f64, b: f64, c: f64| DMat3::from_diagonal(DVec3::new(a, b, c));
        out.extend([
            DMat3::ZERO,
            DMat3::IDENTITY,
            DMat3::IDENTITY * -2.5,
            d(2.0, 2.0, 5.0),
            d(1.0, 1.0, 0.0),
            maps3::outer(DVec3::new(1.0, -2.0, 0.5), DVec3::new(0.3, 0.1, 2.0)),
            DMat3::from_cols(DVec3::new(1.0, 2.0, 3.0), DVec3::new(1.0, 2.0, 3.0), DVec3::new(0.0, 1.0, -1.0)),
            maps3::turn(DVec3::new(1.0, 2.0, 2.0).normalize(), 1.1),
            rows([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            rows([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]]),
            rows([[100.0, -100.0, 99.0], [-98.0, 100.0, 100.0], [100.0, 97.0, -100.0]]),
            DMat3::from_cols_array(&[100.0; 9]),
            LinearMap3::create().m.as_dmat3(),
        ]);
        for kind in [Kind3::Singular, Kind3::Rotation, Kind3::Symmetric, Kind3::Skew, Kind3::Shear, Kind3::Projection] {
            out.extend((0..6).map(|_| kind.nearest(random(&mut rng, 1.5))));
        }
        out
    }

    /// Cayley–Hamilton, for every map and every arrow: the path ends on A³ v, its legs
    /// run along A² v, A v and v, and the matrix satisfies its own equation. And c₂ is
    /// what the panel says it is: the eigenvalues taken two at a time, added.
    #[test]
    fn cayley_hamilton_holds_for_every_map_and_every_arrow() {
        let mut rng = Rng::new(301);
        for m in matrices(302, 600) {
            let scale = size(m).max(1.0);
            for k in 0..4 {
                let v = if k == 0 { DVec3::ZERO } else { arrow(&mut rng) * [0.1, 1.0, 3.0][k - 1] };
                let ch = Cayley::of(m, v);
                let reach = scale.powi(3) * v.length().max(1e-300);
                assert!(ch.corners[0] == DVec3::ZERO && (ch.corners[3] - ch.arrows[3]).length() <= 1e-12 * reach, "{m} {v}: {:?}", ch.corners);
                assert!(ch.arrows[3] == m * (m * (m * v)));
                let legs = [(ch.corners[1], ch.arrows[0]), (ch.corners[2] - ch.corners[1], ch.arrows[1]), (ch.corners[3] - ch.corners[2], ch.arrows[2])];
                for (leg, along) in legs {
                    assert!(leg.cross(along).length() <= 1e-12 * (1.0 + leg.length() * along.length()), "{m} {v}");
                }
                // drawn smaller to fit, it reaches no further than the room it is given,
                // and it is drawn no smaller than it need be
                let extent = ch.points().iter().map(|p| p.length()).fold(0.0, f64::max);
                for room in [0.5, 3.0, 1e3] {
                    let inside = |s: f64| ch.points().iter().all(|p| (*p * s).length() <= room);
                    let s = largest_share(inside, (1e-3 / extent).min(1.0));
                    assert!(s > 0.0 && s <= 1.0 && (s == 1.0 || extent == 0.0 || (s * extent - room).abs() <= 1e-6 * room), "{m} {v}: {s}");
                    assert!(inside(s), "{m} {v}");
                }
            }
            let ch = Cayley::of(m, DVec3::X);
            assert!(largest(ch.left(m)) <= 1e-11 * scale.powi(3), "{m}: {}", ch.left(m));
            // c₂: the eigenvalues two at a time, added (λ₁λ₂ + λ₁λ₃ + λ₂λ₃, with a
            // complex pair re ± i im giving |λ|² + 2 re λ₁)
            let facts = Facts3::of(m);
            let ls: Vec<f64> = facts.eigen.real.iter().flat_map(|r| std::iter::repeat_n(r.l, r.times)).collect();
            let pairs = match facts.eigen.pair {
                Some(p) => p.re * p.re + p.im * p.im + 2.0 * p.re * ls[0],
                None => ls[0] * ls[1] + ls[0] * ls[2] + ls[1] * ls[2],
            };
            assert!((pairs - c2(m)).abs() <= 1e-6 * scale * scale, "{m}: {pairs} {}", c2(m));
        }
        // (where nothing will do, the least share given; where that is not a number, 1)
        assert!(largest_share(|_| false, 0.25) == 0.25 && largest_share(|_| false, f64::NAN) == 1.0 && largest_share(|s| s <= 0.5, 1e-6) <= 0.5);
    }

    /// Hadamard's inequality for every map, and its equality case: the solid on the
    /// columns has at most the brick's volume, and as a share of it no more than the sine
    /// of the angle between any two columns (so it is the whole only for columns at right
    /// angles, or a column 0). The brick: edges as long as the columns, at right angles,
    /// the same way round as the solid; the heights' product is |det A|, each height at
    /// most its column's length; the arcs keep the length and end on the brick's edges.
    #[test]
    fn hadamard_holds_and_is_equal_only_for_columns_at_right_angles() {
        let mut rng = Rng::new(303);
        let mut maps = matrices(304, 600);
        // columns at right angles, of any lengths (one of them 0, too)
        for i in 0..60 {
            let q = Kind3::Lengths.nearest(random(&mut rng, 1.0));
            let d = DVec3::new(rng.normal() as f64 * 2.0, rng.normal() as f64, if i % 10 == 0 { 0.0 } else { rng.normal() as f64 * 3.0 });
            maps.push(q * DMat3::from_diagonal(d));
        }
        let (mut leaning, mut upright) = (0, 0);
        for m in maps {
            let u = Upright::of(m);
            let rank = Facts3::of(m).rank;
            let scale = maps3::size(m).max(1.0);
            let det = m.determinant().abs();
            assert!(det <= u.brick() * (1.0 + 1e-9) + 1e-12 * scale.powi(3), "{m}");
            assert!((u.heights.iter().product::<f64>() - det).abs() <= 1e-9 * scale.powi(3), "{m}: {:?}", u.heights);
            let lengths = u.lengths();
            assert!(u.heights[0] == lengths[0] && u.heights[1] <= lengths[1] * (1.0 + 1e-12) && u.heights[2] <= lengths[2] * (1.0 + 1e-12));
            for j in 0..3 {
                assert!((u.frame[j].length() - 1.0).abs() < 1e-9 && (u.edges()[j].length() - lengths[j]).abs() <= 1e-9 * scale);
                for k in 0..j {
                    assert!(u.frame[j].dot(u.frame[k]).abs() < 1e-9, "{m}");
                }
            }
            // the brick is the same way round as the solid
            if det > 1e-9 * scale.powi(3) {
                assert!(DMat3::from_cols(u.frame[0], u.frame[1], u.frame[2]).determinant() * m.determinant() > 0.0, "{m}");
            }
            for k in 1..3 {
                let arc = u.arc(k, 32);
                assert!((arc[0] - m.col(k)).length() <= 1e-9 * scale && (arc[32] - u.edges()[k]).length() <= 1e-9 * scale, "{m}");
                assert!(arc.iter().all(|p| (p.length() - lengths[k]).abs() <= 1e-9 * scale), "{m}");
            }
            if let Some(r) = u.share() {
                // no more than the sine of the angle between any two columns
                for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                    let sine = m.col(i).cross(m.col(j)).length() / (lengths[i] * lengths[j]);
                    assert!(r <= sine + 1e-9, "{m}: {r} > {sine}");
                }
                let lean = [(0, 1), (0, 2), (1, 2)].iter().map(|(i, j)| (m.col(*i).dot(m.col(*j)) / (lengths[*i] * lengths[*j])).abs()).fold(0.0, f64::max);
                if lean < 1e-9 {
                    upright += 1;
                    assert!(r >= EQUAL && hadamard_case(&u, rank).contains("right angles"), "{m}");
                } else if lean > 0.05 {
                    // (so, leaning by more than about 3°, it is less than the whole, and said to be)
                    leaning += 1;
                    assert!(r < EQUAL && !hadamard_case(&u, rank).contains("right angles"), "{m}: {r}");
                }
                // flat exactly when the map squashes space
                assert_eq!(hadamard_case(&u, rank).contains("flat"), rank < 3, "{m}");
            } else {
                assert!(lengths.contains(&0.0) && det == 0.0 && hadamard_case(&u, rank).contains("is $0$"), "{m}");
            }
            assert!(crate::typeset::inspect(&hadamard_case(&u, rank)).error.is_none());
        }
        assert!(leaning > 400 && upright > 40, "{leaning} {upright}");
        // the rows give the same bound, the solid on them having the same volume
        for m in matrices(305, 100) {
            let rows = Upright::of(m.transpose());
            assert!(m.determinant().abs() <= rows.brick() * (1.0 + 1e-9) + 1e-12, "{m}");
        }
        assert_eq!(between(DVec3::X, DVec3::ZERO), None);
        assert!((between(DVec3::X, DVec3::new(1.0, 1.0, 0.0)).unwrap() - 45.0).abs() < 1e-9);
    }

    /// The transpose: the solid on the rows has the volume of the one on the columns,
    /// and the same sign; the rows lie in a plane (or on a line) exactly when the columns
    /// do; and what the numbers say: the same characteristic polynomial, eigenvalues and
    /// singular values.
    #[test]
    fn the_transpose_has_the_same_determinant_eigenvalues_and_singular_values() {
        let mut signs = [0, 0];
        for m in matrices(306, 600) {
            let t = m.transpose();
            let scale = maps3::size(m).max(1.0);
            let (columns, rows) = (triple(m), triple(t));
            assert!((columns - rows).abs() <= 1e-12 * scale.powi(3) && (columns - m.determinant()).abs() <= 1e-12 * scale.powi(3), "{m}");
            let (fm, ft) = (Facts3::of(m), Facts3::of(t));
            assert_eq!(fm.rank, ft.rank, "{m}");
            if fm.rank == 3 {
                assert!(columns.signum() == rows.signum(), "{m}");
                signs[(columns < 0.0) as usize] += 1;
                let said = transpose_case(columns, rows, 3);
                assert!(said.contains(if columns > 0.0 { "the same way round" } else { "the other way round" }), "{said}");
            }
            assert!((fm.trace - ft.trace).abs() <= 1e-12 * scale && (c2(m) - c2(t)).abs() <= 1e-12 * scale * scale);
            for k in 0..3 {
                assert!((fm.sigma[k] - ft.sigma[k]).abs() <= 1e-9 * scale, "{m}");
            }
            // each eigenvalue of A is one of A transposed's (repeated roots move most under
            // rounding: by its cube root)
            let (a, b) = (Spectrum::of3(&fm).eigen, Spectrum::of3(&ft).eigen);
            let mut unused: Vec<(f64, f64)> = b.clone();
            for z in &a {
                let (k, gap) = unused.iter().enumerate().map(|(k, w)| (k, (z.0 - w.0).hypot(z.1 - w.1))).min_by(|p, q| p.1.total_cmp(&q.1)).unwrap();
                assert!(gap <= 1e-4 * scale, "{m}: {a:?} {b:?}");
                unused.remove(k);
            }
            assert!(crate::typeset::inspect(&transpose_case(columns, rows, fm.rank)).error.is_none());
        }
        assert!(signs[0] > 100 && signs[1] > 100, "{signs:?}");
    }

    /// Cramer's rule: the ratios of volumes are the answer to A x = b; b stands x_k times
    /// as high as column k above the face of the other two; and where det A = 0, what is
    /// said of b is so: reached by a whole line (or plane) of inputs, the shortest of
    /// which the path takes, or by none, and then a replaced determinant is not 0 for a
    /// map of rank 2.
    #[test]
    fn cramers_rule_gives_the_answer_as_ratios_of_volumes() {
        let mut rng = Rng::new(307);
        let (mut solved, mut on, mut off) = (0, 0, 0);
        for m in matrices(308, 600) {
            let facts = Facts3::of(m);
            let scale = maps3::size(m).max(1.0);
            for _ in 0..3 {
                let b = arrow(&mut rng) * 1.5;
                let c = Cramer::of(&facts, b);
                match c.x {
                    Some(x) => {
                        solved += 1;
                        let kappa = facts.condition();
                        assert!((m * x - b).length() <= 1e-9 * kappa * scale * (1.0 + x.length()), "{m} {b}: {x}");
                        for k in 0..3 {
                            let kept = [(k + 1) % 3, (k + 2) % 3].map(|j| m.col(j));
                            let n = kept[0].cross(kept[1]);
                            assert!((n.dot(b) - x[k] * n.dot(m.col(k))).abs() <= 1e-9 * kappa * scale.powi(3) * (1.0 + x.length()), "{m}");
                            assert!((c.dets[k] - x[k] * c.det).abs() <= 1e-9 * scale.powi(3) * (1.0 + x.length()));
                        }
                    }
                    None => {
                        assert!(facts.rank < 3 && c.det.abs() <= 1e-3 * scale.powi(3), "{m}");
                        // b put on what the map reaches: reached, by the shortest input and by
                        // it plus anything sent to 0; every replaced determinant is 0
                        let onto = onto_columns(&facts, b);
                        assert!(reached(&facts, onto) && cramer_case(&facts, onto).contains("whole") == (facts.rank > 0), "{m}");
                        let x = shortest_input(&facts, onto);
                        assert!((m * x - onto).length() <= 1e-6 * scale * (1.0 + x.length()), "{m}");
                        for j in facts.rank..3 {
                            let other = x + facts.v.col(j) * 1.3;
                            assert!((m * other - onto).length() <= 1e-6 * scale * (1.0 + other.length()) && other.length() >= x.length());
                        }
                        let along = Cramer::of(&facts, onto);
                        assert!(along.dets.iter().all(|d| d.abs() <= 1e-6 * scale.powi(3) * (1.0 + b.length())), "{m}: {:?}", along.dets);
                        on += 1;
                        // b off it: none lands on it (it is nearer the point reached than
                        // anything landed on), and for rank 2 a replaced determinant is not 0
                        if !reached(&facts, b) {
                            off += 1;
                            assert!(cramer_case(&facts, b).contains(if facts.rank == 0 { "Nothing lands" } else { "no input lands" }), "{m}");
                            for _ in 0..10 {
                                assert!((m * arrow(&mut rng) - b).length() >= (onto - b).length() - 1e-9);
                            }
                            if facts.rank == 2 {
                                let most = c.dets.iter().fold(0.0f64, |a, d| a.max(d.abs()));
                                assert!(most > 1e-9 * (onto - b).length(), "{m} {b}: {:?}", c.dets);
                            }
                        }
                    }
                }
                assert!(crate::typeset::inspect(&cramer_case(&facts, b)).error.is_none());
            }
        }
        assert!(solved > 1000 && on > 50 && off > 50, "{solved} {on} {off}");
        // the opening b is where the opening map sends (−0.4, 0.8, 0.5)
        let opening = Facts3::of(LinearMap3::create().m.as_dmat3());
        let x = Cramer::of(&opening, State::default().b.as_dvec3()).x.unwrap();
        assert!((x - DVec3::new(-0.4, 0.8, 0.5)).length() < 0.01, "{x}");
        for (label, says) in CRAMER {
            assert!(crate::typeset::inspect(label).error.is_none() && crate::typeset::inspect(says).error.is_none());
        }
    }

    /// The four spaces: what is sent to 0 is at right angles to every row (and is all
    /// that is), what is reached is spanned by the columns and at right angles to what
    /// Aᵀ sends to 0; the dimensions add up to 3. And the nearest map of a lower rank:
    /// of that rank, as far as the panel says, and no map of that rank nearer.
    #[test]
    fn the_four_spaces_are_at_right_angles_and_add_up() {
        let mut rng = Rng::new(309);
        let mut maps = matrices(310, 300);
        for _ in 0..100 {
            let any = random(&mut rng, 1.3);
            maps.push(Kind3::Singular.nearest(any));
            maps.push(maps3::outer(arrow(&mut rng), arrow(&mut rng)));
        }
        let mut ranks = [0; 4];
        for m in maps {
            let facts = Facts3::of(m);
            let four = Four::of(&facts);
            let scale = maps3::size(m).max(1.0);
            let r = four.rank;
            ranks[r] += 1;
            assert!(four.rows.len() == r && four.columns.len() == r && four.null.len() == 3 - r && four.left.len() == 3 - r);
            for n in &four.null {
                assert!((m * *n).length() <= 1e-3 * scale && (0..3).all(|i| m.row(i).dot(*n).abs() <= 1e-3 * scale), "{m}");
            }
            for n in &four.left {
                assert!((m.transpose() * *n).length() <= 1e-3 * scale && (0..3).all(|j| m.col(j).dot(*n).abs() <= 1e-3 * scale), "{m}");
            }
            // the rows lie in what is said to be their span, the columns in what is reached
            let off = |p: DVec3, basis: &[DVec3]| (p - basis.iter().fold(DVec3::ZERO, |s, e| s + *e * e.dot(p))).length();
            for i in 0..3 {
                assert!(off(m.row(i), &four.rows) <= 1e-3 * scale && off(m.col(i), &four.columns) <= 1e-3 * scale, "{m}");
            }
            // what is reached: every Ax lies in it; and anything at right angles to every
            // row is sent to 0
            let x = arrow(&mut rng);
            assert!(off(m * x, &four.columns) <= 1e-3 * scale * x.length().max(1.0));
            let all: Vec<DVec3> = four.rows.iter().chain(&four.null).copied().collect();
            for (j, a) in all.iter().enumerate() {
                for b in &all[..j] {
                    assert!(a.dot(*b).abs() < 1e-9);
                }
            }
            for rank in [1, 2] {
                let near = nearest_of_rank(&facts, rank);
                let gone: f64 = facts.sigma[rank..].iter().map(|s| s * s).sum::<f64>().sqrt();
                assert!(Facts3::of(near).rank <= rank && (maps3::apart(near, m) - gone).abs() <= 1e-9 * scale, "{m}");
                if r == 3 {
                    assert_eq!(Facts3::of(near).rank, rank, "{m}");
                    assert_eq!(Facts3::of(near.as_mat3().as_dmat3()).rank, rank, "{m}: rounded to the scene's numbers");
                }
                for _ in 0..20 {
                    let other = (0..rank).fold(DMat3::ZERO, |s, _| s + maps3::outer(arrow(&mut rng), arrow(&mut rng)));
                    let other = near + other * 0.05;
                    let other = nearest_of_rank(&Facts3::of(other), rank);
                    assert!(maps3::apart(other, m) >= gone - 1e-9 * scale, "{m}");
                }
            }
            assert!(crate::typeset::inspect(&rank_case(r)).error.is_none());
            assert_eq!(Asked::Rank(2).of(&facts), nearest_of_rank(&facts, 2));
        }
        assert!(ranks.iter().all(|n| *n > 0), "{ranks:?}");
        for text in RANK_BUTTONS {
            assert!(crate::headless::mathlint::lint("linmap3", text).is_empty());
        }
    }

    /// The spectral theorem: a symmetric map (with distinct eigenvalues, a repeated one,
    /// or every arrow an eigenvector) has no complex pair, is never short of eigenvector
    /// lines, and the lines drawn are eigenvector lines at right angles; maps that are
    /// not symmetric have the angles the picture measures, and (A + Aᵀ)/2 is the
    /// nearest symmetric map, as far away as the panel says.
    #[test]
    fn a_symmetric_map_has_eigenvector_lines_at_right_angles() {
        let mut rng = Rng::new(311);
        let mut symmetric: Vec<DMat3> = matrices(312, 400).into_iter().map(|m| (m + m.transpose()) * 0.5).collect();
        for _ in 0..60 {
            let q = Kind3::Rotation.nearest(random(&mut rng, 1.0));
            let (a, b) = (rng.normal() as f64 * 2.0, rng.normal() as f64 * 2.0);
            symmetric.push(q * DMat3::from_diagonal(DVec3::new(a, a, b)) * q.transpose());
            symmetric.push(q * DMat3::from_diagonal(DVec3::new(b, a, a)) * q.transpose());
        }
        let (mut planes, mut every) = (0, 0);
        for m in symmetric {
            let facts = Facts3::of(m);
            let scale = maps3::size(m).max(1.0);
            assert!(facts.eigen.pair.is_none() && facts.eigen.real.iter().all(|r| r.along.len() == r.times), "{m}: {:?}", facts.eigen);
            let lines = Lines::of(&facts);
            assert!(lines.symmetric && !lines.defective);
            for (d, l, _) in &lines.lines {
                assert!((m * *d - *d * *l).length() <= 1e-6 * scale, "{m}");
            }
            for (a, b, degrees) in lines.angles() {
                assert!(right(degrees) && right(line_angle(a, b)), "{m}: {degrees}");
            }
            planes += lines.planes.len();
            every += lines.every.is_some() as usize;
            if let Some(l) = lines.every {
                assert!(maps3::apart(m, DMat3::IDENTITY * l) <= 1e-3 * scale);
            }
            let said = spectral_case(&lines);
            assert!(crate::typeset::inspect(&said).error.is_none() && said.starts_with("Here $A = A^\\top"), "{said}");
        }
        assert!(planes >= 100 && every > 0, "{planes} {every}");
        // maps that are not symmetric: the angles are the angles between their own
        // eigenvector lines, and are often far from right angles
        let (mut leaning, mut defective) = (0, 0);
        for m in matrices(313, 600) {
            let facts = Facts3::of(m);
            if facts.is(Kind3::Symmetric) {
                continue;
            }
            let lines = Lines::of(&facts);
            for (a, b, degrees) in lines.angles() {
                assert!((0.0..=90.0 + 1e-9).contains(&degrees) && (line_angle(a, b) - degrees).abs() < 1e-5, "{m}");
            }
            if lines.pair.is_none() && lines.lines.len() == 3 && lines.angles().iter().any(|a| a.2 < 80.0) {
                leaning += 1;
            }
            // too few directions of eigenvectors: they span no more than a plane
            if lines.defective {
                defective += 1;
                assert!(facts.eigen.real.iter().map(|r| r.along.len()).sum::<usize>() < 3 && spectral_case(&lines).contains("too few"), "{m}");
            }
            if let Some(p) = lines.pair {
                let normal = p.plane[0].cross(p.plane[1]);
                for (a, shadow, degrees) in lines.angles() {
                    assert!(shadow.dot(normal).abs() < 1e-9 && (degrees - line_plane_angle(a, normal)).abs() < 1e-5, "{m}: {a} {shadow} {degrees} {normal}");
                }
            }
            // the nearest symmetric map, and how far it is
            let half = (m + m.transpose()) * 0.5;
            assert_eq!(Asked::Symmetric.of(&facts), half);
            assert!((maps3::apart(m, half) - Kind3::Symmetric.off(m)).abs() < 1e-12);
            for _ in 0..10 {
                let other = random(&mut rng, 1.0);
                let other = half + (other + other.transpose()) * 0.1;
                assert!(maps3::apart(m, other) >= maps3::apart(m, half) - 1e-12);
            }
            let said = spectral_case(&lines);
            assert!(crate::typeset::inspect(&said).error.is_none() && said.contains("not symmetric"), "{said}");
        }
        assert!(leaning > 100 && defective >= 2, "{leaning} {defective}");
        assert!(crate::typeset::inspect(SYMMETRIC_BUTTON).error.is_none() && crate::headless::mathlint::lint("linmap3", SYMMETRIC_BUTTON).is_empty());
    }

    /// Perron and Frobenius: for maps with every entry positive (large, small, near the
    /// identity, of rank 1), the largest eigenvalue is positive, not repeated and larger
    /// in size than the others; its eigenvector has every number positive and lies in
    /// every triangle drawn; each triangle lies inside the one before, none wider; and
    /// they close in on it. The entries said not to be positive are those, and the
    /// button's map is the nearest with every entry at least 0.05.
    #[test]
    fn a_positive_map_closes_the_octant_on_its_eigenvector() {
        let mut rng = Rng::new(315);
        let mut maps: Vec<DMat3> = (0..400).map(|i| DMat3::from_cols_array(&std::array::from_fn(|_| (rng.normal() as f64).abs() * [0.3, 1.0, 5.0, 40.0][i % 4] + 1e-3))).collect();
        maps.extend([DMat3::from_cols_array(&[1.0; 9]), DMat3::from_cols_array(&[100.0; 9]), DMat3::IDENTITY + DMat3::from_cols_array(&[0.01; 9]), maps3::rows([[1.2, 0.4, 0.3], [0.2, 0.9, 0.5], [0.3, 0.6, 1.1]])]);
        // (a point of the plane x + y + z = 1 inside a triangle of it, or on its edge)
        let inside = |q: DVec3, t: &[DVec3; 3]| {
            let n = DVec3::ONE;
            let side = |a: DVec3, b: DVec3| (b - a).cross(q - a).dot(n);
            let whole = (t[1] - t[0]).cross(t[2] - t[0]).dot(n);
            let slack = 1e-9 * width(t).max(1e-9);
            if whole.abs() < 1e-12 {
                // (a triangle squashed to a point or a stretch: q is on it)
                t.iter().any(|c| (q - *c).length() <= width(t) + 1e-9)
            } else {
                [side(t[0], t[1]), side(t[1], t[2]), side(t[2], t[0])].iter().all(|s| s * whole.signum() >= -slack)
            }
        };
        let mut closed = 0;
        for m in maps {
            let facts = Facts3::of(m);
            let scale = maps3::size(m);
            let p = Perron::of(&facts, 80).unwrap_or_else(|| panic!("{m}"));
            let top = &facts.eigen.real[0];
            assert!(p.value > 0.0 && top.times == 1 && p.value == top.l, "{m}");
            let others: Vec<f64> = facts.eigen.real.iter().skip(1).flat_map(|r| std::iter::repeat_n(r.l.abs(), r.times)).chain(facts.eigen.pair.map(|q| q.re.hypot(q.im))).collect();
            assert!(others.iter().all(|l| *l < p.value * (1.0 - 1e-9)), "{m}: {} {others:?}", p.value);
            assert!(p.vector.min_element() > 0.0 && (p.vector.element_sum() - 1.0).abs() < 1e-9 && (m * p.vector - p.vector * p.value).length() <= 1e-6 * scale, "{m}");
            for k in 1..p.triangles.len() {
                let (before, now) = (&p.triangles[k - 1], &p.triangles[k]);
                assert!(now.iter().all(|q| inside(*q, before)) && width(now) <= width(before) * (1.0 + 1e-9) + 1e-12, "{m} at {k}");
                assert!(inside(p.vector, now), "{m} at {k}");
            }
            let second = others.iter().copied().fold(0.0, f64::max) / p.value;
            if second < 0.8 {
                closed += 1;
                assert!(width(&p.triangles[80]) < 1e-3, "{m}");
            }
            assert!(crate::typeset::inspect(&perron_case(&facts)).error.is_none() && perron_case(&facts).contains("every entry is positive"));
        }
        assert!(closed > 300, "{closed}");
        // not positive: which entries, and the nearest map with every entry at least 0.05
        for m in matrices(316, 200) {
            let facts = Facts3::of(m);
            let bad = not_positive(m);
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(bad.iter().any(|e| e.0 == i && e.1 == j), m.col(j)[i] <= 0.0);
                }
            }
            assert_eq!(Perron::of(&facts, TIMES).is_none(), !bad.is_empty());
            if !bad.is_empty() {
                let said = perron_case(&facts);
                assert!(said.contains("says nothing") && crate::typeset::inspect(&said).error.is_none(), "{said}");
                // a negative entry: some arrow of the octant (a basis arrow) is sent out of it
                if bad.iter().any(|e| e.2 < 0.0) {
                    assert!((0..3).any(|j| m.col(j).min_element() < 0.0));
                }
            }
            let raised = Asked::Positive.of(&facts);
            assert!(raised.to_cols_array().iter().all(|e| *e >= RAISED) && not_positive(raised).is_empty());
            for _ in 0..10 {
                let other = DMat3::from_cols_array(&std::array::from_fn(|_| RAISED + (rng.normal() as f64).abs()));
                assert!(maps3::apart(m, other) >= maps3::apart(m, raised) - 1e-12);
            }
        }
        assert_eq!(listed(&["a".to_string(), "b".to_string(), "c".to_string()]), "a, b and c");
        assert_eq!(entry_named((0, 1, -0.4)), "$a_{12} = −0.40$");
        assert!(crate::headless::mathlint::lint("linmap3", POSITIVE_BUTTON).is_empty());
    }

    /// A line that stays put: det(A − xI) is what the chart draws, positive at the
    /// window's left end and negative at its right, 0 at every real eigenvalue (all of
    /// which are in the window); the lines said to be kept are kept, with their
    /// eigenvalues; a turn keeps its axis; the window moves without a jump as the map
    /// does; and a quarter turn of the plane keeps no line.
    #[test]
    fn every_map_of_space_keeps_a_line() {
        let mut rng = Rng::new(317);
        let mut maps = matrices(318, 600);
        for _ in 0..40 {
            maps.push(maps3::turn(arrow(&mut rng).normalize(), rng.f32() as f64 * 3.0));
        }
        for m in maps {
            let facts = Facts3::of(m);
            let (t, c, d) = (facts.trace, c2(m), facts.det);
            let scale = maps3::size(m).max(1.0);
            for _ in 0..5 {
                let x = rng.normal() as f64 * 3.0;
                assert!((char_poly(t, c, d, x) - (m - DMat3::IDENTITY * x).determinant()).abs() <= 1e-9 * (scale + x.abs()).powi(3), "{m}");
            }
            let [lo, hi] = poly_window(&facts);
            assert!(char_poly(t, c, d, lo) > 0.0 && char_poly(t, c, d, hi) < 0.0, "{m}: {lo} {hi}");
            assert!(!facts.eigen.real.is_empty());
            for r in &facts.eigen.real {
                assert!(r.l > lo && r.l < hi && char_poly(t, c, d, r.l).abs() <= 1e-6 * scale.powi(3), "{m}");
            }
            let (points, top) = poly_curve(&facts);
            assert!(points.len() == CURVE && points.iter().all(|p| p.1.abs() < top) && points[0].0 == lo && (points[CURVE - 1].0 - hi).abs() < 1e-9 * hi.abs().max(1.0));
            let kept = Kept::of(&facts);
            for (e, l) in &kept.lines {
                assert!((m * *e - *e * *l).length() <= 1e-6 * scale, "{m}");
            }
            for (plane, l) in &kept.planes {
                for e in plane {
                    assert!((m * *e - *e * *l).length() <= 1e-3 * scale, "{m}");
                }
            }
            assert!(!kept.lines.is_empty() || !kept.planes.is_empty() || kept.every.is_some(), "{m}");
            if facts.is(Kind3::Rotation) && !facts.is(Kind3::Identity) {
                let (axis, _) = maps3::axis_angle(m);
                assert!(kept.lines.len() == 1 && kept.lines[0].0.cross(axis).length() < 1e-6 && (kept.lines[0].1 - 1.0).abs() < 1e-9, "{m}");
                assert!(line_case(&facts).contains("the axis"));
            }
            assert!(crate::typeset::inspect(&line_case(&facts)).error.is_none(), "{}", line_case(&facts));
        }
        // the window moves without a jump, along a path from one map to another (real
        // roots meeting and parting as a complex pair on the way): where a step moves it
        // far (roots that meet move fast, as the root of how far they are from meeting),
        // smaller steps there move it less
        let at = |a: DMat3, b: DMat3, s: f64| poly_window(&Facts3::of(a + (b - a) * s));
        let moved = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).abs().max((p[1] - q[1]).abs());
        for _ in 0..20 {
            let (a, b) = (random(&mut rng, 1.5), random(&mut rng, 1.5));
            for k in 0..400 {
                let (s0, s1) = (k as f64 / 400.0, (k + 1) as f64 / 400.0);
                if moved(at(a, b, s0), at(a, b, s1)) >= 0.1 {
                    let most = (0..100).map(|j| moved(at(a, b, s0 + (s1 - s0) * j as f64 / 100.0), at(a, b, s0 + (s1 - s0) * (j + 1) as f64 / 100.0))).fold(0.0, f64::max);
                    assert!(most < 0.05, "{a} {b} at {k}: {most}");
                }
            }
        }
        // the plane: a quarter turn's polynomial x² + 1 is never 0
        let quarter = glam::DMat2::from_cols(glam::DVec2::new(0.0, 1.0), glam::DVec2::new(-1.0, 0.0));
        for k in -100..=100 {
            let x = k as f64 * 0.1;
            assert!(((quarter - glam::DMat2::IDENTITY * x).determinant() - (x * x + 1.0)).abs() < 1e-12);
        }
    }

    /// Arrows along lines keep the way they pointed: one found turned round is turned
    /// back, whatever order they come in; and turned or not, each is along its line.
    #[test]
    fn the_arrows_drawn_keep_their_sides() {
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        let mut drawn = [DVec3::ZERO; 6];
        assert_eq!(steady(&mut drawn, &[x, -y]), vec![x, -y]);
        assert_eq!(steady(&mut drawn, &[y, -x, z]), vec![-y, x, z]);
        assert_eq!(&drawn[..3], &[-y, x, z]);
        let mut rng = Rng::new(319);
        for _ in 0..100 {
            let m = random(&mut rng, 1.0);
            let facts = Facts3::of((m + m.transpose()) * 0.5);
            let lines = Lines::of(&facts).steadied(&mut drawn);
            for (d, l, _) in &lines.lines {
                assert!((facts.m * *d - *d * *l).length() < 1e-6 * maps3::size(facts.m).max(1.0));
            }
            let four = Four::of(&Facts3::of(Kind3::Singular.nearest(m))).steadied(&mut drawn);
            assert!(four.null.iter().all(|n| (Kind3::Singular.nearest(m) * *n).length() < 1e-6));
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
                let found = crate::headless::mathlint::lint("linmap3", text);
                assert!(found.is_empty(), "{text}: {} finding(s)", found.len());
            }
            // the key has something to say of each, set as it should be
            let state = State { which: Some(t.which), discs: 2, ..Default::default() };
            assert!(!key(&state).is_empty());
            for (_, text) in key(&state) {
                assert!(crate::typeset::inspect(&text).error.is_none() && crate::headless::mathlint::lint("linmap3", &text).is_empty(), "{text}");
            }
        }
        assert_eq!(complex((1.5, 0.0)), "$1.500$");
        assert_eq!(complex((1.5, -0.25)), r"$1.500 - 0.250\,i$");
        assert_eq!(signed_amount(-2.0), "- 2.00");
        assert_eq!(signed_amount(0.25), "+ 0.25");
        assert_eq!(amount(1273000.4), r"1.27 \times 10^{6}");
        assert_eq!(amount(-31050.0), "−31\u{2009}050");
    }
}

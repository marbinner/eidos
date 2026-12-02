//! What the two benches share (the scenes on linear maps of the plane and of space):
//! the sentence and the rows of tags that lie over the picture, and the list of kinds
//! in the panel.

use super::*;
use crate::scenes::stats::plot;

/// The colour of what a theorem draws on a bench, and a second tone beside it.
pub const THEOREM: Color = Color::hex(0xE879F9);
pub const THEOREM_OTHER: Color = Color::hex(0x5EEAD4);

/// A tag: what it says, whether it is lit (the map is of the kind, or keeps the
/// thing), and the number of the kind a click on it goes to (none: not to be clicked).
pub struct Tag {
    pub kind: Option<usize>,
    pub text: String,
    pub lit: bool,
}

/// What lies over the picture: a sentence, three rows of tags (what the map keeps,
/// the kinds it is of, the kinds nearest to it) and a row of buttons for what the
/// picture shows (each a name and whether it is on).
pub struct Overlay<'a> {
    pub sentence: &'a str,
    pub keeps: Vec<Tag>,
    pub is: Vec<Tag>,
    pub nearest: Vec<Tag>,
    pub show: &'a [(&'a str, bool)],
}

/// What was clicked, and where what lies along the top ends (logical pixels).
#[derive(Default)]
pub struct Clicked {
    /// The kind of a tag that is not lit: go to the nearest map of that kind.
    pub go: Option<usize>,
    /// One of the buttons of what the picture shows: its place in the row.
    pub show: Option<usize>,
    /// What the pointer rests on, of what lies over the picture: a tag (its kind), a
    /// button of what the picture shows (its place in the row), the sentence.
    pub over_kind: Option<usize>,
    pub over_show: Option<usize>,
    pub over_sentence: bool,
    pub bottom: f32,
    /// The box all of it lies in (its top-left and bottom-right corners), for what
    /// else is written on the picture to keep out of.
    pub taken: (Vec2, Vec2),
}

/// Buttons flowing from `x0` along rows `h` high, breaking to a new row at `x1`: the
/// box of each, and the bottom of the last row.
pub fn flow(f: &Frame, words: &[String], x0: f32, x1: f32, y: f32, h: f32, size: f32) -> (Vec<plot::Rect>, f32) {
    let gap = 5.0;
    let (mut x, mut y) = (x0, y);
    let mut boxes = Vec::with_capacity(words.len());
    for word in words {
        let width = f.text_size(word, size).x + 16.0;
        if x > x0 && x + width > x1 {
            (x, y) = (x0, y + h + gap);
        }
        boxes.push((Vec2::new(x, y), Vec2::new(x + width, y + h)));
        x += width + gap;
    }
    (boxes, y + h)
}

/// A tag on the picture: lit for something the map is or keeps, dim for something it
/// is not. True in the frame it is clicked (the click is then the tag's alone).
pub fn chip(f: &mut Frame, rect: plot::Rect, text: &str, size: f32, lit: bool, clickable: bool) -> bool {
    chip_over(f, rect, text, size, lit, clickable).0
}

/// The same, saying also whether the pointer rests on it (clickable or not).
pub fn chip_over(f: &mut Frame, (min, max): plot::Rect, text: &str, size: f32, lit: bool, clickable: bool) -> (bool, bool) {
    let on = plot::pointer(f).is_some_and(|p| plot::within(p, (min, max), 0.0));
    let over = clickable && on;
    let backing = match (lit, over) {
        (true, _) => Color::hex(0x2B3D66),
        (false, true) => Color::hex(0x232B42),
        _ => Color::hex(0x0D111B),
    };
    hud_rect(f, min, max, backing);
    let edge = [min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y), min];
    let ink = if lit {
        0.95
    } else if over {
        0.6
    } else {
        0.2
    };
    plot::path_of(f, plot::BUTTONS, &edge, if lit { 1.4 } else { 1.0 }, pal::LINK.a(ink));
    f.text_px((min + max) * 0.5, text, size, if lit { pal::WHITE } else { pal::DIM }, Align2::CENTER_CENTER);
    if over {
        f.handles.claim_clicks();
        f.handles.capture();
    }
    let clicked = over && f.ptr.clicked;
    if clicked {
        f.ptr.clicked = false;
    }
    (clicked, on)
}

/// Which rows of tags a narrow picture has unfolded (0: none, 1: the kinds, 2: what
/// the picture shows): kept from frame to frame, and the same for both benches.
fn unfolded(f: &Frame) -> u8 {
    f.ctx.data(|d| d.get_temp::<u8>(egui::Id::unique("the rows of tags a narrow bench has unfolded"))).unwrap_or(0)
}

fn unfold(f: &Frame, rows: u8) {
    f.ctx.data_mut(|d| d.insert_temp(egui::Id::unique("the rows of tags a narrow bench has unfolded"), rows));
}

/// A picture this narrow (a phone held upright) keeps the rows of tags folded into
/// one row of two buttons.
const NARROW: f32 = 560.0;

/// Draw what lies over the picture, along its top, and say what was clicked. Nothing
/// of it reaches beyond `right` (logical pixels: the picture's right edge, or where a
/// strip of charts begins). Labels placed through `room` afterwards keep out of it.
/// (Nothing is drawn on a picture too small to spare the room.)
///
/// On a narrow picture the rows are folded into one row of two buttons, "what it is"
/// and "show": each unfolds its rows under it, over the picture, and folds them away
/// again. `bottom` is then the bottom of that one row, whatever is unfolded: what is
/// laid out under it stays where it is.
pub fn overlay(f: &mut Frame, room: &mut Room, o: &Overlay, right: f32) -> Clicked {
    let view = f.view_size();
    let top = f.top_inset + 10.0;
    let mut clicked = Clicked { bottom: top, taken: (Vec2::new(0.0, top), Vec2::new(0.0, top)), ..Default::default() };
    if view.x < 230.0 || view.y < 220.0 {
        return clicked;
    }
    let mut reach = 0.0f32;
    let (x0, x1) = (12.0, (right.min(view.x) - 12.0).min(12.0 + 660.0));
    let mut y = top;

    // the sentence: on one line if it fits, else wrapped to the width of the rows
    let size = 13.5;
    let room_for_words = x1 - x0 - 20.0;
    let one_line = f.text_size(o.sentence, size).x;
    let (width, height) =
        if one_line <= room_for_words { (one_line + 20.0, size + 5.0) } else { (x1 - x0, wrapped_px_height(f, room_for_words, o.sentence, size)) };
    hud_panel(f, Vec2::new(x0, y), Vec2::new(x0 + width, y + height + 14.0));
    wrapped_px(f, Vec2::new(x0 + 10.0, y + 7.0), room_for_words, o.sentence, size, pal::TEXT);
    clicked.over_sentence = plot::pointer(f).is_some_and(|p| plot::within(p, (Vec2::new(x0, y), Vec2::new(x0 + width, y + height + 14.0)), 0.0));
    room.wall(Vec2::new(x0, y), Vec2::new(x0 + width, y + height + 14.0));
    reach = reach.max(x0 + width);
    y += height + 14.0 + 6.0;

    let h = 22.0;
    let narrow = view.x < NARROW;
    let mut open = if narrow { unfolded(f) } else { 3 };
    let mut folded_bottom = None;
    if narrow {
        // the one row: a button for the kinds, one for what the picture shows
        let words = ["what it is".to_string(), "show".to_string()];
        let (boxes, bottom) = flow(f, &words, x0, x1, y, h, 12.0);
        room.wall(Vec2::new(x0, y), Vec2::new(boxes.last().map_or(x0, |b| b.1.x), bottom));
        for (k, rect) in boxes.iter().enumerate() {
            let rows = k as u8 + 1;
            if chip(f, *rect, &words[k], 12.0, open == rows, true) {
                open = if open == rows { 0 } else { rows };
                unfold(f, open);
            }
            reach = reach.max(rect.1.x);
        }
        y = bottom + 5.0;
        folded_bottom = Some(y);
    }
    let heads = ["keeps", "is", "nearest", "show"];
    let head_w = heads.iter().map(|w| f.text_size(w, 12.0).x).fold(0.0f32, f32::max) + 12.0;
    if open == 1 || open == 3 {
        for (head, tags) in [(heads[0], &o.keeps), (heads[1], &o.is), (heads[2], &o.nearest)] {
            if tags.is_empty() {
                continue;
            }
            let words: Vec<String> = tags.iter().map(|t| t.text.clone()).collect();
            let (boxes, bottom) = flow(f, &words, x0 + head_w, x1, y, h, 12.0);
            if narrow {
                hud_rect(f, Vec2::new(x0 - 4.0, y - 3.0), Vec2::new(x1 + 4.0, bottom + 3.0), Color::hex(0x0D111B).a(0.86));
            }
            f.caption_px(Vec2::new(x0 + 2.0, y + h * 0.5), head, 12.0, pal::DIM, Align2::LEFT_CENTER);
            let end = boxes.iter().map(|b| b.1.x).fold(x0 + head_w, f32::max);
            reach = reach.max(end);
            room.wall(Vec2::new(x0, y), Vec2::new(end, bottom));
            for (tag, rect) in tags.iter().zip(&boxes) {
                let (hit, on) = chip_over(f, *rect, &tag.text, 12.0, tag.lit, tag.kind.is_some() && !tag.lit);
                if hit {
                    clicked.go = tag.kind;
                }
                if on && !tag.lit {
                    clicked.over_kind = tag.kind;
                }
            }
            y = bottom + 5.0;
        }
    }
    // and a fourth row: what the picture shows
    if open == 2 || open == 3 {
        let names: Vec<String> = o.show.iter().map(|s| s.0.to_string()).collect();
        let (boxes, bottom) = flow(f, &names, x0 + head_w, x1, y, h, 12.0);
        if bottom < view.y - 120.0 {
            if narrow {
                hud_rect(f, Vec2::new(x0 - 4.0, y - 3.0), Vec2::new(x1 + 4.0, bottom + 3.0), Color::hex(0x0D111B).a(0.86));
            }
            f.caption_px(Vec2::new(x0 + 2.0, y + h * 0.5), heads[3], 12.0, pal::DIM, Align2::LEFT_CENTER);
            let end = boxes.iter().map(|b| b.1.x).fold(x0 + head_w, f32::max);
            reach = reach.max(end);
            room.wall(Vec2::new(x0, y), Vec2::new(end, bottom));
            for (i, rect) in boxes.iter().enumerate() {
                let (hit, on) = chip_over(f, *rect, &names[i], 12.0, o.show[i].1, true);
                if hit {
                    clicked.show = Some(i);
                }
                if on {
                    clicked.over_show = Some(i);
                }
            }
            y = bottom + 5.0;
        }
    }
    clicked.bottom = folded_bottom.unwrap_or(y);
    clicked.taken = (Vec2::new(x0, top), Vec2::new(reach, y));
    clicked
}

/// A distance on a tag: three decimals while it is small, two otherwise.
pub fn away(off: f64) -> String {
    num(off, if off < 0.095 { 3 } else { 2 })
}

/// The panel's list of kinds: for each its name (with what it means, on hovering),
/// whether the map is of it, and if not how far away it is, with a button that goes to
/// the nearest map of the kind. The first `keeps` rows are what a map can keep. Says
/// which kind's button was pressed, and which kind's row the pointer rests on (of
/// those the map is not of).
pub fn kinds_list(ui: &mut egui::Ui, kinds: &[(&str, &str, bool, f64)], keeps: usize) -> (Option<usize>, Option<usize>) {
    let (mut go, mut over) = (None, None);
    for (i, (name, means, is, off)) in kinds.iter().enumerate() {
        if i == 0 {
            ui::note(ui, "It keeps:");
        } else if i == keeps {
            ui::note(ui, "It is (hover over a name for what it means):");
        }
        let row = ui.horizontal(|ui| {
            let text = format!("{} {}", if *is { "●" } else { "○" }, name);
            let label = ui.label(ui::label_text(ui, &text, 12.5, Some(if *is { pal::TEXT } else { pal::DIM }), false));
            ui::hover(label, means);
            if !*is {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button(ui::label_text(ui, "go", 11.5, None, false)).clicked() {
                        go = Some(i);
                    }
                    ui.label(ui::label_text(ui, &format!("${}$ away", num(*off, 3)), 12.0, Some(pal::DIM), false));
                });
            }
        });
        if !*is && row.response.contains_pointer() {
            over = Some(i);
        }
    }
    (go, over)
}

// ----- what the panel and the tags point at on the picture ---------------------------------

/// Something the pointer rests on, in the panel or over the picture, that the picture
/// answers by showing what it is about.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lit {
    /// An entry of the matrix, by row and column: the arrow it is a coordinate of,
    /// and that coordinate.
    Entry(usize, usize),
    /// A kind the map is not of: where the basis arrows would land under the nearest
    /// map of the kind.
    Kind(usize),
    /// The shape and its area (in space: the solid and its volume).
    Shape,
    /// An input (0 for v, 1 for w, 2 for u) and where it lands.
    Input(usize),
    /// A layer that is switched off, by its place in the row of "show" buttons: a
    /// look at it.
    Layer(usize),
    /// The sentence: the stretch it speaks of.
    Sentence,
}

/// How long the pointer must rest on a tag or a button over the picture before the
/// picture answers (seconds): a pointer on its way across them shows nothing.
pub const DWELL: f64 = 0.22;

/// What the pointer has rested on over the picture for long enough: `on` is what it
/// is on in this frame, `since` what it was on and from when (kept by the scene from
/// frame to frame: nothing, once the pointer is on nothing; and from a time without
/// end for a button just clicked). Asks for another frame while the wait is on.
pub fn dwelt(f: &Frame, on: Option<Lit>, since: &mut Option<(Lit, f64)>) -> Option<Lit> {
    let (answer, waiting) = rested(f.ctx.input(|i| i.time), on, since);
    if waiting {
        f.ctx.request_repaint();
    }
    answer
}

/// The same at the time `now` (seconds): what is answered, and whether the wait is on.
fn rested(now: f64, on: Option<Lit>, since: &mut Option<(Lit, f64)>) -> (Option<Lit>, bool) {
    let Some(on) = on else { return (None, false) };
    match since {
        // (a button just clicked answers nothing until the pointer has left it: what a
        // click switched off is not to come back as a glance)
        Some((was, from)) if *was == on && from.is_infinite() => return (None, false),
        Some((was, from)) if *was == on => {
            if now - *from >= DWELL {
                return (Some(on), false);
            }
        }
        _ => *since = Some((on, now)),
    }
    (None, true)
}

/// The matrix of a bench in its panel, to drag or type: the entries of each column in
/// the colour of the arrow it is where it lands. Says whether an entry changed, and
/// which entry the pointer rests on (row, column).
pub fn matrix_edit<const N: usize>(ui: &mut egui::Ui, a: &mut [[f32; N]; N], colors: [Color; N], max: f32) -> (bool, Option<(usize, usize)>) {
    let (mut changed, mut over) = (false, None);
    egui::Grid::new("a bench's matrix").spacing([6.0, 4.0]).show(ui, |ui| {
        for (i, row) in a.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let response = ui
                    .scope(|ui| {
                        ui.visuals_mut().override_text_color = Some(colors[j].mix(pal::WHITE, 0.2).egui());
                        ui.add(egui::DragValue::new(v).speed(0.01).fixed_decimals(2).range(-max..=max).custom_parser(typed_number))
                    })
                    .inner;
                changed |= response.changed();
                if response.contains_pointer() {
                    over = Some((i, j));
                }
            }
            ui.end_row();
        }
    });
    (changed, over)
}

/// A number as a visitor types it: plain, or as arithmetic with the usual functions
/// and constants ("1/3", "sqrt(2)/2", "cos(pi/6)"), an angle in degrees marked as one
/// ("cos(30°)"). Nothing, for what is not a finite number.
pub fn typed_number(text: &str) -> Option<f64> {
    let text = text.trim().replace('−', "-").replace('×', "*").replace('°', "*(pi/180)");
    if text.is_empty() {
        return None;
    }
    let value = Expr::parse(&text, &[]).ok()?.eval(&[]);
    value.is_finite().then_some(value as f64)
}

/// The pieces of `text` between the `cuts` that lie outside every pair of brackets,
/// trimmed, the empty ones left out.
fn pieces(text: &str, cuts: impl Fn(char) -> bool) -> Vec<&str> {
    let (mut depth, mut from, mut out) = (0i32, 0usize, Vec::new());
    for (at, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            c if depth <= 0 && cuts(c) => {
                out.push(text[from..at].trim());
                from = at + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(text[from..].trim());
    out.retain(|piece| !piece.is_empty());
    out
}

/// An `n` by `n` matrix as a visitor types or pastes it, row by row: "1 2; 3 4",
/// "1, 2, 3, 4", "[[1, 2], [3, 4]]", rows on lines of their own, or the body of a
/// matrix in LaTeX ("1 & 2 \\ 3 & 4"); each entry a number as [`typed_number`] reads
/// it. The entries row by row, or what is wrong with the text.
pub fn typed_matrix(text: &str, n: usize) -> Result<Vec<f32>, String> {
    // (rows and entries are both ends of an entry; square brackets only group)
    let plain = text.replace("\\\\", ";").replace(['[', ']', '{', '}'], " ").replace(['&', '\n', '\r', '\t'], ";");
    /// (The numbers, or the first piece that is not one.)
    fn entries<'t>(parts: &[&'t str]) -> Result<Vec<f32>, &'t str> {
        parts.iter().map(|part| typed_number(part).map(|v| v as f32).ok_or(*part)).collect()
    }
    // entries marked off by commas and semicolons; or, failing that, by spaces too
    // (so that "1 - 2" between commas is one number, and "1 -2; 3 4" is four)
    let marked = pieces(&plain, |c| c == ',' || c == ';');
    if marked.is_empty() {
        return Err(format!("Type the {} numbers, row by row.", n * n));
    }
    if marked.len() == n * n {
        if let Ok(numbers) = entries(&marked) {
            return Ok(numbers);
        }
    }
    let spaced: Vec<&str> = marked.iter().flat_map(|part| pieces(part, char::is_whitespace)).collect();
    match entries(&spaced) {
        Ok(numbers) if numbers.len() == n * n => Ok(numbers),
        Ok(numbers) => Err(format!("That is {} numbers: a matrix of {n} rows and {n} columns has {}.", numbers.len(), n * n)),
        Err(part) => Err(format!("\"{part}\" is not a number I can read.")),
    }
}

/// A line to type or paste a whole matrix into, under the panel's matrix: `text` is
/// what is in it, `wrong` what was wrong with it when it was last entered (shown
/// under it until it is typed in again). On Enter, says the matrix typed, row by row.
pub fn matrix_line(ui: &mut egui::Ui, text: &mut String, wrong: &mut Option<String>, n: usize) -> Option<Vec<f32>> {
    let hint = if n == 2 { "or type it: 1 2; 3 4" } else { "or type it: 1 0 0; 0 1 0; 0 0 1" };
    let line = ui.add(egui::TextEdit::singleline(text).hint_text(hint).desired_width(ui.available_width().min(250.0)).font(egui::FontId::proportional(12.5)));
    let line = ui::hover(line, "The whole matrix at once, row by row: numbers apart by spaces or commas, rows by semicolons. A number may be arithmetic: $1/3$, sqrt(2)/2, cos(30°). So may any single entry above. Enter takes it.");
    if line.changed() {
        *wrong = None;
    }
    let mut typed = None;
    if line.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
        match typed_matrix(text, n) {
            Ok(numbers) => {
                typed = Some(numbers);
                text.clear();
            }
            Err(why) => *wrong = Some(why),
        }
    }
    if let Some(why) = wrong {
        ui::note(ui, why);
    }
    typed
}

/// A read-out that says whether the pointer rests on it: for one the picture answers.
pub fn readout(ui: &mut egui::Ui, label: &str, value: impl Into<String>) -> bool {
    let value = value.into();
    ui.scope(|ui| ui::readout(ui, label, value)).response.contains_pointer()
}

/// The matrix on the picture: its name, then its entries between brackets, each in
/// its colour, on a dark plaque with its bottom-left corner at `corner`. Says how
/// wide and how tall it came out; labels placed through `room` keep out of it.
pub fn matrix_plaque(f: &mut Frame, room: &mut Room, corner: Vec2, name: &str, rows: &[Vec<(String, Color)>]) -> Vec2 {
    let size = 13.0;
    let widest = rows.iter().flatten().map(|(text, _)| text.chars().count()).max().unwrap_or(1);
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let matrix = matrix_size(rows.len(), cols, widest, size);
    let name_width = f.text_size(name, size).x;
    let total = Vec2::new(10.0 + name_width + 8.0 + matrix.x + 10.0, matrix.y + 14.0);
    let (min, max) = (corner - Vec2::new(0.0, total.y), corner + Vec2::new(total.x, 0.0));
    hud_panel(f, min, max);
    room.wall(min, max);
    f.text_px(Vec2::new(min.x + 10.0, (min.y + max.y) * 0.5), name, size, pal::TEXT, Align2::LEFT_CENTER);
    hud_matrix(f, Vec2::new(min.x + 10.0 + name_width + 8.0, min.y + 7.0), rows, widest, size, pal::DIM);
    total
}

/// A few words on a small dark backing, beside the point `at` of the picture (logical
/// pixels), on the side `towards`: for what follows the pointer, which the placing of
/// the picture's other names must not be disturbed by.
pub fn tip(f: &mut Frame, at: Vec2, towards: Vec2, text: &str, color: Color) {
    let size = 12.0;
    let half = f.text_size(text, size) * 0.5 + Vec2::new(6.0, 4.0);
    let view = f.view_size();
    let dir = if towards.length_squared() > 1e-6 { towards.normalize() } else { Vec2::new(0.7, -0.7) };
    // (far enough that the backing clears the point, and kept inside the picture)
    let centre = at + dir * (14.0 + (half.x * dir.x.abs()).max(half.y * dir.y.abs()));
    let centre = centre.max(half + Vec2::splat(4.0)).min(view - half - Vec2::splat(4.0));
    hud_rect(f, centre - half, centre + half, Color::hex(0x0D111B).a(0.9));
    f.text_px(centre, text, size, color, Align2::CENTER_CENTER);
}

// ----- controls that explain themselves out of the way ------------------------------------
//
// The benches have many controls, and a panel in which each is followed by a paragraph
// on what it does is a panel in which the controls are hard to find. Here a control is
// a pair: what it says, and what it does. What it does comes up on hovering over it,
// and is written out with the rest at the foot of the panel ([`about`]), for a first
// reading and for a screen with nothing to hover with.

/// A control: what it says, and what it does.
pub type Control = (&'static str, &'static str);

/// A checkbox that says what it does on being hovered over.
pub fn option(ui: &mut egui::Ui, on: &mut bool, (label, does): Control) -> egui::Response {
    let response = ui::checkbox(ui, on, label);
    if does.is_empty() {
        response
    } else {
        ui::hover(response, does)
    }
}

/// A wrapping row of choices, each saying what it does on being hovered over. True
/// when the choice changed.
pub fn choice(ui: &mut egui::Ui, options: &[Control], current: &mut usize) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        for (i, (label, does)) in options.iter().enumerate() {
            let response = ui.selectable_label(*current == i, ui::label_text(ui, label, 12.5, None, false));
            let response = if does.is_empty() { response } else { ui::hover(response, does) };
            if response.clicked() && *current != i {
                *current = i;
                changed = true;
            }
        }
    });
    changed
}

/// Controls written out with what each does: for the notes at the foot of the panel.
pub fn about(ui: &mut egui::Ui, controls: &[Control]) {
    for (label, does) in controls.iter().filter(|c| !c.1.is_empty()) {
        ui::term(ui, &format!("{label}:"), does);
    }
}

/// A switch for something on the picture that can also be made fainter: its checkbox,
/// and beside it, while it is on, a short slider from faint to full strength.
pub fn fade(ui: &mut egui::Ui, on: &mut bool, strength: &mut f32, control: Control) {
    ui.horizontal(|ui| {
        option(ui, on, control);
        if *on {
            ui.spacing_mut().slider_width = 64.0;
            ui.add(egui::Slider::new(strength, 0.15..=1.0).show_value(false));
        }
    });
}

/// A drop-down list in groups: `shown` is what the closed box says, and each group
/// has a heading and its entries. Says which entry was chosen, as (group, entry).
pub fn dropdown(ui: &mut egui::Ui, id: &str, shown: &str, groups: &[(&str, Vec<&str>)]) -> Option<(usize, usize)> {
    let mut chosen = None;
    egui::ComboBox::from_id_salt(id).selected_text(ui::label_text(ui, shown, 12.5, None, false)).width(ui.available_width().min(250.0)).height(440.0).show_ui(
        ui,
        |ui| {
            for (g, (heading, entries)) in groups.iter().enumerate() {
                if g > 0 {
                    ui.add_space(4.0);
                }
                ui.label(egui::RichText::new(heading.to_uppercase()).size(10.0).strong().color(pal::MUTED.egui()));
                for (e, entry) in entries.iter().enumerate() {
                    if ui.selectable_label(false, ui::label_text(ui, entry, 12.5, None, false)).clicked() {
                        chosen = Some((g, e));
                    }
                }
            }
        },
    );
    chosen
}

/// A plaque on the picture: a heading and a few lines under it (each wrapped to the
/// plaque's width), on a dark backing, with its bottom-left corner at `corner` and
/// `width` pixels wide. For a theorem's statement with the numbers of the map on the
/// bench. Says how tall it came out; labels placed through `room` keep out of it.
pub fn plaque(f: &mut Frame, room: &mut Room, corner: Vec2, width: f32, heading: (&str, Color), lines: &[(&str, Color)]) -> f32 {
    let inner = width - 20.0;
    let (head, size) = (13.0, 12.0);
    let heights: Vec<f32> = lines.iter().map(|(text, _)| wrapped_px_height(f, inner, text, size)).collect();
    let head_height = wrapped_px_height(f, inner, heading.0, head);
    let height = 8.0 + head_height + heights.iter().map(|h| h + 5.0).sum::<f32>() + 8.0;
    let (min, max) = (corner - Vec2::new(0.0, height), corner + Vec2::new(width, 0.0));
    hud_panel(f, min, max);
    room.wall(min, max);
    let mut y = min.y + 8.0;
    wrapped_px(f, Vec2::new(min.x + 10.0, y), inner, heading.0, head, heading.1);
    y += head_height + 5.0;
    for ((text, color), h) in lines.iter().zip(&heights) {
        wrapped_px(f, Vec2::new(min.x + 10.0, y), inner, text, size, *color);
        y += h + 5.0;
    }
    height
}

/// A plaque of formulas with words beside them: a heading, and under it rows of a
/// formula on the left (one line: a factor and its matrix) and what it is on the
/// right, wrapped to the room that is left. Otherwise as [`plaque`]: its bottom-left
/// corner at `corner`, `width` pixels wide; says how tall it came out.
pub fn plaque_rows(f: &mut Frame, room: &mut Room, corner: Vec2, width: f32, heading: (&str, Color), rows: &[(&str, &str, Color)]) -> f32 {
    let inner = width - 20.0;
    let (head, size, gap) = (13.0, 12.0, 8.0);
    let head_height = wrapped_px_height(f, inner, heading.0, head);
    // each row: the formula's box, and the words' height in what room is left
    let boxes: Vec<(Vec2, f32, f32)> = rows
        .iter()
        .map(|(formula, words, _)| {
            let formula = f.text_size(formula, size);
            let beside = (inner - formula.x - gap).max(60.0);
            (formula, beside, wrapped_px_height(f, beside, words, size))
        })
        .collect();
    let height = 8.0 + head_height + boxes.iter().map(|(formula, _, words)| formula.y.max(*words) + 7.0).sum::<f32>() + 6.0;
    let (min, max) = (corner - Vec2::new(0.0, height), corner + Vec2::new(width, 0.0));
    hud_panel(f, min, max);
    room.wall(min, max);
    let mut y = min.y + 8.0;
    wrapped_px(f, Vec2::new(min.x + 10.0, y), inner, heading.0, head, heading.1);
    y += head_height + 7.0;
    for ((formula, words, color), (formula_box, beside, words_height)) in rows.iter().zip(&boxes) {
        let tall = formula_box.y.max(*words_height);
        f.text_px(Vec2::new(min.x + 10.0, y + 0.5 * tall), *formula, size, *color, Align2::LEFT_CENTER);
        wrapped_px(f, Vec2::new(min.x + 10.0 + formula_box.x + gap, y + 0.5 * (tall - words_height)), *beside, words, size, *color);
        y += tall + 7.0;
    }
    height
}

/// The heading of a part of the panel that can be folded away: a click on it hides
/// what is under it, and another brings it back. `open` says how it is to begin with;
/// the visitor's own choice is remembered (between visits too, where the browser keeps
/// it: [`crate::keep`]) and holds for both benches. `note` is written beside the
/// heading of a part that is folded away: what in it is switched on, in a word or two.
/// Says whether the part is open: the panel lays it out only then. (While a tool
/// collects what a panel shows, every part is open.)
pub fn fold(ui: &mut egui::Ui, title: &str, open: bool, note: &str) -> bool {
    ui.add_space(8.0);
    crate::typeset::seen(title);
    let id = egui::Id::unique(("a folding part of a bench's panel", title));
    let kept = format!("fold.{title}");
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or_else(|| {
        let open = crate::keep::get(&kept).map_or(open, |was| was == "open");
        ui.data_mut(|d| d.insert_temp(id, open));
        open
    });
    let everything = crate::typeset::collecting() || crate::ui::collecting_panel();
    // (room on the left for the mark that says which way it is)
    let text = egui::RichText::new(format!("     {}", title.to_uppercase())).size(10.5).strong().color(pal::MUTED.egui());
    let response = ui
        .horizontal(|ui| {
            let response = ui.add(egui::Label::new(text).selectable(false).sense(egui::Sense::click())).on_hover_cursor(egui::CursorIcon::PointingHand);
            if !open && !everything && !note.is_empty() {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(ui::label_text(ui, note, 11.0, Some(pal::LINK.mix(pal::DIM, 0.45)), false));
                });
            }
            response
        })
        .inner;
    let middle = egui::pos2(response.rect.left() + 5.5, response.rect.center().y);
    let reach = 3.6;
    let corners = if open || everything {
        vec![middle + egui::vec2(-reach, -0.6 * reach), middle + egui::vec2(reach, -0.6 * reach), middle + egui::vec2(0.0, 0.8 * reach)]
    } else {
        vec![middle + egui::vec2(-0.6 * reach, -reach), middle + egui::vec2(0.8 * reach, 0.0), middle + egui::vec2(-0.6 * reach, reach)]
    };
    let ink = if response.hovered() { pal::TEXT } else { pal::MUTED };
    ui.painter().add(egui::Shape::convex_polygon(corners, ink.egui(), egui::Stroke::NONE));
    if response.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
        crate::keep::set(&kept, if open { "open" } else { "folded" });
    }
    open || everything
}

/// What the foot of a bench's panel says of its folding parts, of the rows of tags on
/// a narrow screen, and of the charts (on the plane; in space).
pub const ABOUT_FOLDS: &str = "Each control also says what it does when the pointer rests on it. A click on a heading with a small triangle before it opens that part of the panel, and another folds it away again; what you leave open is open on your next visit too. On a narrow screen the rows of tags over the picture are folded into two buttons, \"what it is\" and \"show\", each of which unfolds its rows.";
pub const ABOUT_CHARTS: [&str; 2] = [
    "on a wide picture the charts stand in a strip of their own beside the plane, and hide nothing; on a narrow one, and with the two planes side by side, they stand over the picture's lower right corner. The small tab over a chart's corner folds it away to a bar with its name on it, and a click on the bar brings it back. Where there is no room for a chart beside those open, it comes as such a bar, which opens it in their place.",
    "the charts stand over the picture's lower right corner. The small tab over a chart's corner folds it away to a bar with its name on it, and a click on the bar brings it back. Where there is no room for a chart beside those open, it comes as such a bar, which opens it in their place.",
];

/// What the foot of a bench's panel says of how the picture answers the pointer.
pub const ABOUT_POINTING: &str = "the picture answers what the pointer rests on. On an entry of the matrix in the panel: the arrow it belongs to, and that coordinate of its tip. On a tag of a kind the map is not of, or on that kind's row in the list: where the basis arrows would land under the nearest map of the kind (a click goes there). On a \"show\" button that is off: a look at that layer for as long as the pointer rests there. On the sentence: the stretch it speaks of. On the determinant: the shape. On an input's numbers: the input, where it lands, and the turn between them.";

// ----- a handle moved by the keyboard -------------------------------------------------------

/// The arrow keys pressed in this frame, as a step across and a step up (each −1, 0
/// or 1), and how long a step is: a tenth, or a hundredth with Shift held. Nothing
/// while something in the interface has the keyboard (a number being typed, a button
/// that was clicked), or while Ctrl, Alt or Cmd is held (those are the browser's).
pub fn arrow_keys(f: &Frame) -> Option<(Vec2, f32)> {
    if f.ctx.egui_wants_keyboard_input() || f.ctx.memory(|m| m.focused().is_some()) {
        return None;
    }
    let (dir, step) = f.ctx.input(|i| {
        if i.modifiers.ctrl || i.modifiers.alt || i.modifiers.command {
            return (Vec2::ZERO, 0.1);
        }
        let key = |k: egui::Key| i.key_pressed(k) as i32 as f32;
        let dir = Vec2::new(key(egui::Key::ArrowRight) - key(egui::Key::ArrowLeft), key(egui::Key::ArrowUp) - key(egui::Key::ArrowDown));
        (dir, if i.modifiers.shift { 0.01 } else { 0.1 })
    });
    (dir != Vec2::ZERO).then_some((dir, step))
}

/// A coordinate a step on (`by` is the step, with its sign), at a whole number of
/// steps: so that a handle moved by the keys comes to stand on round numbers.
pub fn stepped(x: f32, by: f32) -> f32 {
    if by == 0.0 || !by.is_finite() {
        return x;
    }
    let step = by.abs() as f64;
    // (first to the grid, then a step on if that did not already move it the right way)
    let on_grid = (x as f64 / step).round() * step;
    let moved = if (on_grid - x as f64) * by as f64 > step * 1e-3 { on_grid } else { on_grid + by as f64 };
    ((moved / step).round() * step) as f32
}

/// A ring round the point `at` of the picture (logical pixels): the mark of the
/// handle the keyboard moves.
pub fn ring(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    let round: Vec<Vec2> = (0..=28).map(|k| at + Vec2::from_angle(std::f32::consts::TAU * k as f32 / 28.0) * radius).collect();
    plot::path_of(f, plot::BUTTONS, &round, 1.4, color);
}

/// What the foot of a bench's panel says of the keyboard (in the plane; in space).
pub const ABOUT_KEYS: [&str; 2] = [
    "the handle last taken hold of (a basis arrow's tip, an input, an arrow of an outer product) wears a ring, and the arrow keys move it: a tenth a press, a hundredth with Shift held, to round numbers. Click on the picture first if a button or a number in the panel was the last thing used.",
    "the handle last taken hold of (a basis arrow's tip, an input, an arrow of an outer product) wears a ring and three short grips along the axes. Drag a grip's dot to move the handle along that axis alone. The keys X, Y and Z choose an axis, and the arrow keys move the handle along it: a tenth a press, a hundredth with Shift held, to round numbers. Click on the picture first if a button or a number in the panel was the last thing used.",
];

// ----- a bench's state in a link ------------------------------------------------------------

/// A number as a link carries it: to four decimals at most, with no noughts on its end.
pub fn link_number(x: f32) -> String {
    let text = format!("{x:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() || text == "-0" {
        "0".to_string()
    } else {
        text.to_string()
    }
}

/// Several, with commas between.
pub fn link_numbers(xs: &[f32]) -> String {
    xs.iter().map(|x| link_number(*x)).collect::<Vec<_>>().join(",")
}

/// The numbers of a value in a link: exactly `n` of them, each finite and no further
/// from 0 than `max`. Nothing otherwise: a link is typed and mistyped by hand too.
pub fn linked_numbers(value: &str, n: usize, max: f32) -> Option<Vec<f32>> {
    let numbers: Vec<f32> = value.split(',').map(|part| part.trim().parse::<f32>().ok().filter(|x| x.is_finite() && x.abs() <= max)).collect::<Option<_>>()?;
    (numbers.len() == n).then_some(numbers)
}

/// The parts of the state in a link, each a name and a value: `m=1,0,0,1&on=ga`.
pub fn link_parts(state: &str) -> impl Iterator<Item = (&str, &str)> {
    state.split('&').filter_map(|part| part.split_once('='))
}

/// What the foot of a bench's panel says of the page's address.
pub const ABOUT_LINK: &str = "the address of the page holds the map and what is switched on, a moment after either changes: copy it to come back to this very picture, or to send it to someone.";

// ----- charts on the picture ----------------------------------------------------------------

/// How wide the strip of charts beside the plane is (logical pixels), how much of
/// the picture's width must be left for the plane beside it, and how tall the tab
/// over a chart and the bar of a folded one are.
const STRIP: f32 = 332.0;
const PLANE_LEAST: f32 = 470.0;
const TAB: f32 = 15.0;
const BAR: f32 = 24.0;

/// The charts on a bench's picture: where each stands, and which the visitor has
/// folded away to a bar with its name on it.
///
/// On a picture wide enough, the bench of the plane gives its charts a strip of
/// their own down the right side, and lays its plane out beside it: a chart then
/// hides nothing. The strip comes and goes at a glide as charts do. Otherwise (space,
/// which has one view that fills the picture; two planes side by side; a narrow
/// picture) the charts stand in the lower right corner, over the picture, one on
/// another. Every chart has a small
/// tab over its corner that folds it away, to a bar in the corner that unfolds it
/// again; and where there is no room for a chart beside those already open, it comes
/// as such a bar, which opens it in the others' place.
#[derive(Clone, Debug, Default)]
pub struct Charts {
    /// The charts folded away, by key; and those whose kept choice has been read.
    folded: Vec<&'static str>,
    known: Vec<&'static str>,
    /// The strip's width now, and what the charts of the last frame asked for.
    strip: f32,
    strip_to: f32,
    // (the rest is of the frame being drawn)
    /// The charts stand in a strip of their own.
    column: bool,
    split: bool,
    foot: f32,
    /// How much of the strip, from the top down, and of the corner, from the bottom
    /// up, is taken.
    down: f32,
    up: f32,
    /// The charts that are open.
    open: Vec<&'static str>,
}

/// Is a picture of this size wide enough for a strip of charts beside its plane? (Two
/// planes side by side are narrow enough already: their charts stand over the lower
/// corner of the second.)
fn beside(view: Vec2, split: bool) -> bool {
    !split && view.x - STRIP >= PLANE_LEAST
}

impl Charts {
    /// Begin a frame. `strip`: the charts may stand in a strip of their own beside the
    /// picture; `split`: two planes share the picture; `foot`: how much of the
    /// picture's bottom is kept free under the charts. Says how wide the strip is in
    /// this frame (0: none), and draws it.
    pub fn begin(&mut self, f: &mut Frame, strip: bool, split: bool, foot: f32) -> f32 {
        let view = f.view_size();
        self.column = strip && beside(view, split);
        if !self.column {
            (self.strip, self.strip_to) = (0.0, 0.0);
        }
        // (a tenth of a second or so on the way; at once where no time passes)
        let step = if f.dt > 0.0 { 1.0 - (-f.dt / 0.07).exp() } else { 1.0 };
        self.strip += (self.strip_to - self.strip) * step;
        if (self.strip_to - self.strip).abs() < 0.75 {
            self.strip = self.strip_to;
        }
        (self.split, self.foot, self.down, self.up) = (split, foot, 0.0, 0.0);
        self.open.clear();
        if self.strip > 0.0 {
            // the strip: a shade darker than the picture, with an edge
            let x = view.x - self.strip;
            hud_rect(f, Vec2::new(x, 0.0), view, Color::hex(0x070A12).a(0.72));
            plot::path_of(f, plot::BUTTONS, &[Vec2::new(x, 0.0), Vec2::new(x, view.y)], 1.2, pal::FAINT);
        }
        self.strip
    }

    /// The strip is on its way in or out: the picture is still changing.
    pub fn moving(&self) -> bool {
        self.strip != self.strip_to
    }

    /// End a frame: the strip is wanted next frame if a chart stood open in this one.
    pub fn finish(&mut self) {
        self.strip_to = if self.column && !self.open.is_empty() { STRIP } else { 0.0 };
    }

    /// Where a chart `width` by `height` would stand open on a picture of size `view`
    /// whose top `top` pixels are the application's, with `down` of the strip and
    /// `up` of the corner taken, beside `others` open already.
    #[allow(clippy::too_many_arguments)]
    fn place(&self, view: Vec2, top: f32, width: f32, height: f32, down: f32, up: f32, others: usize) -> Option<plot::Rect> {
        if self.column {
            let min = Vec2::new(view.x - self.strip + 16.0, top + 12.0 + down + TAB);
            let max = min + Vec2::new(width, height);
            return (max.y <= view.y - 10.0).then_some((min, max));
        }
        // in the corner, over the picture. A narrow picture (a phone) has room for one,
        // standing on a strip kept free for the caption along the bottom, and for none
        // when two planes share it, each half the height; two planes side by side
        // keep their upper halves clear.
        let narrow = view.x < 700.0;
        let max = Vec2::new(view.x - 16.0, view.y - self.foot - if narrow { 20.0 } else { 0.0 } - up);
        let min = max - Vec2::new(width, height);
        let fits =
            min.x >= view.x * 0.45 && min.y - TAB >= top + 150.0 && !(narrow && (others > 0 || self.split)) && !(self.split && min.y - TAB < view.y * 0.5);
        fits.then_some((min, max))
    }

    /// Room for the chart `key`, of up to `want` logical pixels (narrower where the
    /// picture is narrow): its top-left and bottom-right corners, or nothing, when the
    /// chart is folded away or there is no room for it. `title` is what its bar says
    /// then. Labels placed through `room` keep out of what is placed here.
    pub fn room(&mut self, f: &mut Frame, room: &mut Room, key: &'static str, title: &str, want: Vec2) -> Option<plot::Rect> {
        let view = f.view_size();
        let width = if self.column { want.x.min(STRIP - 32.0) } else { want.x.min(view.x * 0.55 - 17.0) };
        if width < 170.0 {
            return None;
        }
        if !self.known.contains(&key) {
            self.known.push(key);
            if crate::keep::get(&format!("chart.{key}")).as_deref() == Some("folded") {
                self.folded.push(key);
            }
        }
        let folded = self.folded.contains(&key);
        if !folded {
            match self.place(view, f.top_inset, width, want.y, self.down, self.up, self.open.len()) {
                Some((min, max)) => {
                    // open, with a tab over its right corner that folds it away
                    let tab = (Vec2::new(max.x - 28.0, min.y - TAB), Vec2::new(max.x, min.y + 1.0));
                    let over = plot::pointer(f).is_some_and(|p| plot::within(p, tab, 2.0));
                    hud_rect(f, tab.0, tab.1, Color::hex(if over { 0x232B42 } else { 0x0D111B }));
                    plot::path_of(
                        f,
                        plot::BUTTONS,
                        &[Vec2::new(tab.0.x, tab.1.y), tab.0, Vec2::new(tab.1.x, tab.0.y), tab.1],
                        1.0,
                        pal::LINK.a(if over { 0.6 } else { 0.25 }),
                    );
                    let mid = (tab.0 + tab.1) * 0.5;
                    plot::path_of(f, plot::BUTTONS, &[mid - Vec2::new(5.0, 0.0), mid + Vec2::new(5.0, 0.0)], 1.6, if over { pal::WHITE } else { pal::DIM });
                    if over {
                        f.handles.claim_clicks();
                        f.handles.capture();
                    }
                    if over && f.ptr.clicked {
                        f.ptr.clicked = false;
                        self.folded.push(key);
                        crate::keep::set(&format!("chart.{key}"), "folded");
                    }
                    if self.column {
                        self.down += TAB + want.y + 12.0;
                    } else {
                        self.up += TAB + want.y + 12.0;
                    }
                    room.wall(min - Vec2::new(8.0, 8.0 + TAB), max + Vec2::splat(8.0));
                    self.open.push(key);
                    return Some((min, max));
                }
                // (no room for it even alone: left out, as it cannot be opened)
                None if self.place(view, f.top_inset, width, want.y, 0.0, 0.0, 0).is_none() => return None,
                None => {}
            }
        } else if self.place(view, f.top_inset, width, want.y, 0.0, 0.0, 0).is_none() {
            return None;
        }
        // a bar in the corner of the picture (beside the strip, if there is one), with
        // the chart's name: a click opens it, in the place of the others if need be
        let size = 11.5;
        let wide = (f.text_size(title, size).x + 34.0).min(width.max(view.x * 0.5));
        let max = Vec2::new(view.x - self.strip - 16.0, view.y - self.foot - if view.x < 700.0 { 20.0 } else { 0.0 } - self.up);
        let min = max - Vec2::new(wide, BAR);
        let over = plot::pointer(f).is_some_and(|p| plot::within(p, (min, max), 0.0));
        hud_rect(f, min, max, Color::hex(if over { 0x232B42 } else { 0x0D111B }));
        plot::path_of(f, plot::BUTTONS, &[min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y), min], 1.0, pal::LINK.a(if over { 0.6 } else { 0.25 }));
        // (the mark of something folded: a small arrowhead pointing at its name)
        let at = Vec2::new(min.x + 12.0, (min.y + max.y) * 0.5);
        plot::path_of(
            f,
            plot::BUTTONS,
            &[at + Vec2::new(-3.0, -4.5), at + Vec2::new(3.5, 0.0), at + Vec2::new(-3.0, 4.5)],
            1.5,
            if over { pal::WHITE } else { pal::DIM },
        );
        f.text_px(Vec2::new(min.x + 22.0, at.y), title, size, if over { pal::WHITE } else { pal::DIM }, Align2::LEFT_CENTER);
        room.wall(min - Vec2::splat(4.0), max + Vec2::splat(4.0));
        self.up += BAR + 6.0;
        if over {
            f.handles.claim_clicks();
            f.handles.capture();
        }
        if over && f.ptr.clicked {
            f.ptr.clicked = false;
            if !folded {
                // (it had no room beside the others: they make way)
                for other in std::mem::take(&mut self.open) {
                    if !self.folded.contains(&other) {
                        self.folded.push(other);
                    }
                }
            }
            self.folded.retain(|k| *k != key);
            crate::keep::set(&format!("chart.{key}"), "open");
        }
        None
    }
}

/// A dot at a place on the screen that can be dragged, whatever the view is (the
/// plane's, or space turned any way): where the pointer has taken it, in logical
/// pixels, while it is being dragged. `id` tells this handle from the scene's others.
pub fn knob(f: &mut Frame, id: u32, at: Vec2, color: Color) -> Option<Vec2> {
    if !at.is_finite() {
        return None;
    }
    // (a point of the sheet just in front of the viewer, moved within that sheet)
    let mut p = f.hud_at(2, at);
    if f.drag3(id, &mut p, None, color) {
        on_screen(f, p)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key's step takes a coordinate to the next round number that way: from a
    /// round number a whole step, from between two of them to the nearer one ahead.
    #[test]
    fn a_step_of_the_keys_lands_on_round_numbers() {
        let near = |x: f32, by: f32, want: f32| assert!((stepped(x, by) - want).abs() < 1e-5, "{x} by {by}: {}", stepped(x, by));
        near(1.2, 0.1, 1.3);
        near(1.2, -0.1, 1.1);
        near(1.23, 0.1, 1.3);
        near(1.23, -0.1, 1.2);
        near(1.27, 0.1, 1.3);
        near(1.27, -0.1, 1.2);
        near(-0.5, 0.1, -0.4);
        near(-0.5, -0.1, -0.6);
        near(0.0, -0.1, -0.1);
        near(0.3, 0.01, 0.31);
        near(0.304, 0.01, 0.31);
        near(0.304, -0.01, 0.3);
        near(2.0, 0.0, 2.0);
        // many steps one way and as many back: where it began
        let mut x = 0.7f32;
        for _ in 0..25 {
            x = stepped(x, 0.1);
        }
        near(x, 0.0, 3.2);
        for _ in 0..25 {
            x = stepped(x, -0.1);
        }
        near(x, 0.0, 0.7);
    }

    /// Numbers go into a link short and come out of it as they went in (to four
    /// decimals); what is not as many finite numbers as asked for, within the
    /// bounds, is not read at all.
    #[test]
    fn numbers_go_into_a_link_and_come_out() {
        for (x, text) in [
            (1.2f32, "1.2"),
            (0.0, "0"),
            (-0.0, "0"),
            (-0.00001, "0"),
            (3.0, "3"),
            (-0.5, "-0.5"),
            (1.0 / 3.0, "0.3333"),
            (100.0, "100"),
            (-12.345_68, "-12.3457"),
        ] {
            assert_eq!(link_number(x), text);
            assert!((linked_numbers(text, 1, 100.0).unwrap()[0] - x).abs() < 6e-5);
        }
        assert_eq!(link_numbers(&[1.5, -0.25, 0.0]), "1.5,-0.25,0");
        assert_eq!(linked_numbers("1.5,-0.25,0", 3, 100.0), Some(vec![1.5, -0.25, 0.0]));
        for bad in ["1.5,-0.25", "1,2,3,4", "1,two,3", "1,,3", "1,2,inf", "1,2,NaN", "1,2,101", ""] {
            assert!(linked_numbers(bad, 3, 100.0).is_none(), "{bad}");
        }
        let parts: Vec<(&str, &str)> = link_parts("m=1,0,0,1&on=ga&&junk&c=0.5").collect();
        assert_eq!(parts, [("m", "1,0,0,1"), ("on", "ga"), ("c", "0.5")]);
    }

    /// Numbers and matrices as a visitor types them.
    #[test]
    fn numbers_and_matrices_are_read_as_typed() {
        let near = |text: &str, value: f64| assert!(typed_number(text).is_some_and(|v| (v - value).abs() < 1e-6), "{text}: {:?}", typed_number(text));
        near("1.5", 1.5);
        near(" -0.25 ", -0.25);
        near("−2", -2.0);
        near("1/3", 1.0 / 3.0);
        near("sqrt(2)/2", std::f64::consts::FRAC_1_SQRT_2);
        near("cos(pi/6)", (std::f64::consts::PI / 6.0).cos());
        near("cos(30°)", (std::f64::consts::PI / 6.0).cos());
        near("2^0.5", std::f64::consts::SQRT_2);
        near("2×3", 6.0);
        for bad in ["", "  ", "one", "1/0", "sqrt(-1)", "2 +", "x"] {
            assert!(typed_number(bad).is_none(), "{bad}");
        }
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let same = |text: &str, n: usize, want: &[f32]| {
            let got = typed_matrix(text, n).unwrap_or_else(|why| panic!("{text}: {why}"));
            assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{text}: {got:?}");
        };
        for text in ["1 2; 3 4", "1, 2, 3, 4", "[[1, 2], [3, 4]]", "1 2\n3 4", "1 & 2 \\\\ 3 & 4", " 1  2 ;3 4 ; ", "[1 2; 3 4]", "1\t2\n3\t4"] {
            same(text, 2, &[1.0, 2.0, 3.0, 4.0]);
        }
        same("cos(45°), -sin(45°); sin(45°), cos(45°)", 2, &[h, -h, h, h]);
        // between commas an entry may have spaces in it; with none, a space ends an entry
        same("1 - 2, 3, 4, 5 * 2", 2, &[-1.0, 3.0, 4.0, 10.0]);
        same("1 -2; 3 4", 2, &[1.0, -2.0, 3.0, 4.0]);
        same("max(1, 2) 0; 0 1", 2, &[2.0, 0.0, 0.0, 1.0]);
        same("1 0 0; 0 1/2 0; 0 0 sqrt(4)", 3, &[1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 2.0]);
        // what is wrong is said, in words that are set as they should be
        for (text, n, says) in [
            ("1 2 3", 2, "That is 3 numbers"),
            ("1 2; 3 four", 2, "\"four\" is not a number"),
            ("", 2, "Type the 4 numbers"),
            ("1 2; 3 4", 3, "That is 4 numbers"),
        ] {
            let why = typed_matrix(text, n).unwrap_err();
            assert!(why.starts_with(says) && crate::typeset::inspect(&why).error.is_none(), "{text}: {why}");
        }
    }

    /// The picture answers what the pointer has rested on for a moment, not what it
    /// passes over; starts counting afresh when the pointer moves to something else;
    /// and answers nothing on a button just clicked, until the pointer has left it.
    #[test]
    fn the_picture_answers_a_pointer_that_rests() {
        let (a, b) = (Lit::Layer(3), Lit::Kind(5));
        let mut since = None;
        assert_eq!(rested(10.0, Some(a), &mut since), (None, true));
        assert_eq!(rested(10.0 + DWELL * 0.5, Some(a), &mut since), (None, true));
        assert_eq!(rested(10.0 + DWELL * 0.9, Some(b), &mut since), (None, true));
        assert_eq!(rested(10.0 + DWELL * 1.5, Some(b), &mut since), (None, true));
        assert_eq!(rested(10.0 + DWELL * 1.95, Some(b), &mut since), (Some(b), false));
        assert_eq!(rested(11.0, Some(b), &mut since), (Some(b), false));
        // on nothing: nothing, and no waiting (the scene then forgets what it was on)
        assert_eq!(rested(11.1, None, &mut since), (None, false));
        // a button just clicked
        let mut since = Some((a, f64::INFINITY));
        assert_eq!(rested(20.0, Some(a), &mut since), (None, false));
        assert_eq!(rested(99.0, Some(a), &mut since), (None, false));
        assert_eq!(rested(99.1, Some(b), &mut since), (None, true));
        assert_eq!(rested(99.1 + DWELL * 1.01, Some(b), &mut since), (Some(b), false));
    }

    /// Where charts stand. A wide picture of one plane gives them a strip of their
    /// own, from the top down, as many as its height holds; elsewhere they stand in
    /// the lower right corner, one on another, in the right 55% of the picture and
    /// clear of what is written along the top; a narrow picture has room for one, and
    /// for none when two planes share it; and two planes side by side keep their
    /// upper halves clear.
    #[test]
    fn charts_stand_in_a_strip_or_in_the_corner() {
        let want = Vec2::new(300.0, 240.0);
        assert!(beside(Vec2::new(1080.0, 1000.0), false) && !beside(Vec2::new(1080.0, 1000.0), true) && !beside(Vec2::new(780.0, 700.0), false));
        // in the strip: inside it, each under the one before, until the picture ends
        let view = Vec2::new(1080.0, 800.0);
        let strip = Charts { column: true, strip: STRIP, ..Default::default() };
        let mut down = 0.0;
        let mut placed = Vec::new();
        while let Some((min, max)) = strip.place(view, 0.0, 300.0, want.y, down, 0.0, placed.len()) {
            assert!(min.x >= view.x - STRIP && max.x <= view.x && max.y <= view.y && (max - min - want).length() < 1e-4);
            assert!(placed.last().is_none_or(|(_, last): &(Vec2, Vec2)| min.y >= last.y + TAB));
            placed.push((min, max));
            down += TAB + want.y + 12.0;
        }
        assert_eq!(placed.len(), 2, "{placed:?}");
        // in the corner of a wide picture: two, one on the other
        let corner = Charts { foot: 16.0, ..Default::default() };
        let (min, max) = corner.place(view, 0.0, 300.0, want.y, 0.0, 0.0, 0).unwrap();
        assert!((max - Vec2::new(view.x - 16.0, view.y - 16.0)).length() < 1e-4 && min.x >= view.x * 0.45);
        let up = TAB + want.y + 12.0;
        let (_, above) = corner.place(view, 0.0, 300.0, want.y, 0.0, up, 1).unwrap();
        assert!(above.y <= min.y - TAB);
        assert!(corner.place(view, 0.0, 300.0, want.y, 0.0, 2.0 * up, 2).is_none());
        // a phone: one, on the strip kept for the caption, and none beside another or
        // where two planes share the picture
        let phone = Vec2::new(390.0, 800.0);
        let width = 300.0f32.min(phone.x * 0.55 - 17.0);
        let (min, max) = corner.place(phone, 44.0, width, 214.0, 0.0, 0.0, 0).unwrap();
        assert!((max.y - (phone.y - 16.0 - 20.0)).abs() < 1e-4 && min.x >= phone.x * 0.45);
        assert!(corner.place(phone, 44.0, width, 214.0, 0.0, 0.0, 1).is_none());
        let shared = Charts { foot: 16.0, split: true, ..Default::default() };
        assert!(shared.place(phone, 44.0, width, 214.0, 0.0, 0.0, 0).is_none());
        // two planes side by side on a desktop: the charts keep to the lower half
        let (min, _) = shared.place(view, 0.0, 300.0, want.y, 0.0, 0.0, 0).unwrap();
        assert!(min.y - TAB >= view.y * 0.5);
        assert!(shared.place(view, 0.0, 300.0, want.y, 0.0, up, 1).is_none());
    }
}

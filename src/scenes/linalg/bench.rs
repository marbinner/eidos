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
pub fn chip(f: &mut Frame, (min, max): plot::Rect, text: &str, size: f32, lit: bool, clickable: bool) -> bool {
    let over = clickable && plot::pointer(f).is_some_and(|p| plot::within(p, (min, max), 0.0));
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
    clicked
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
                if chip(f, *rect, &tag.text, 12.0, tag.lit, tag.kind.is_some() && !tag.lit) {
                    clicked.go = tag.kind;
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
                if chip(f, *rect, &names[i], 12.0, o.show[i].1, true) {
                    clicked.show = Some(i);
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
/// which kind's button was pressed.
pub fn kinds_list(ui: &mut egui::Ui, kinds: &[(&str, &str, bool, f64)], keeps: usize) -> Option<usize> {
    let mut go = None;
    for (i, (name, means, is, off)) in kinds.iter().enumerate() {
        if i == 0 {
            ui::note(ui, "It keeps:");
        } else if i == keeps {
            ui::note(ui, "It is (hover over a name for what it means):");
        }
        ui.horizontal(|ui| {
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
    }
    go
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

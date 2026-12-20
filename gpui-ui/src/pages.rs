//! Library (frames 04–06), Glossary (07), Translate (08), Settings (11), the shared Listen/Copy
//! actions and the Select menu (drops from its trigger in 200 ms on a solid layer).

use gpui::prelude::*;
use gpui::AnimationExt as _;
use gpui::{AnyElement, Div, SharedString, StyledText, HighlightStyle, anchored, deferred, div, px};
use gpui_component::input::{Input, Textarea};

use crate::api::{self, ArchivedSession, ArchivedUtterance, Health};
use crate::live::{fmt_latency, ordered, search_field, speaker_idx, tr_line};
use crate::theme::{self, Pal, clock, col, ic, icon, label, para, row};
use crate::{DISPLAY, Field, Page, State, Tx, audio};

// ---------------- Select menu ----------------

pub struct Menu {
    pub trigger: String,
    pub items: Vec<(String, String)>,
    pub pick: fn(&mut State, &str, &mut Tx),
}

/// A select (combobox look). Its menu opens under it; a click outside or Esc closes it.
pub fn select(s: &State, p: &Pal, key: &'static str, current: &str, w: f32, items: Vec<(String, String)>,
    pick: fn(&mut State, &str, &mut Tx)) -> Div {
    let shown = items.iter().find(|(v, _)| v == current).map(|(_, n)| n.clone()).unwrap_or_else(|| current.to_string());
    let open = s.menu.as_ref().is_some_and(|m| m.trigger == key);
    let h = p.selected_row;
    let its = items.clone();
    let trigger = theme::pressable(p, row().w(px(w)).h(px(32.0)).px(px(10.0)).gap(px(7.0)).rounded(px(9.0)).bg(p.input).border_1().border_color(p.input_stroke)
        .child(label(shown, theme::t(12.5, 400.0), p.text).truncate().flex_1().min_w_0())
        .child(icon(ic::DOWN, 14.0, p.text2)),
        key, move |s, _| {
            s.menu = if s.menu.as_ref().is_some_and(|m| m.trigger == key) { None }
                else { Some(Menu { trigger: key.into(), items: its.clone(), pick }) };
        }).hover(move |st| st.bg(h));
    let mut wrap = div().relative().flex_none().child(trigger);
    if open { wrap = wrap.child(div().absolute().top(px(36.0)).left(px(0.0)).child(deferred(anchored().snap_to_window_with_margin(px(8.0)).child(menu(s, p, w))).with_priority(1))); }
    wrap
}

fn menu(s: &State, p: &Pal, w: f32) -> AnyElement {
    let Some(m) = &s.menu else { return div().into_any_element() };
    let mut list = col().id("menu").min_w(px(w.max(220.0))).p(px(5.0)).gap(px(1.0)).rounded(px(12.0)).bg(p.menu).border_1().border_color(p.input_stroke)
        .shadow(theme::shadow(10.0, 30.0, 0.18)).occlude()
        .on_mouse_down_out(|_, window, cx| crate::with_state(window, cx, |s, _| s.menu = None));
    for (v, n) in &m.items {
        let v2 = v.clone();
        let h = p.hover;
        list = list.child(theme::pressable(p, row().h(px(30.0)).px(px(10.0)).rounded(px(7.0)).child(label(n.clone(), theme::t(12.5, 400.0), p.text)),
            SharedString::from(format!("mi-{v}")), move |s, tx| {
                let pick = s.menu.take().map(|m| m.pick);
                if let Some(f) = pick { f(s, &v2, tx); }
            }).hover(move |st| st.bg(h)));
    }
    if s.reduce_motion { return list.into_any_element(); }
    list.with_animation("menu-in", gpui::Animation::new(theme::DROPDOWN).with_easing(theme::ease_out()),
        |d, t| d.opacity(t).mt(px(-4.0 * (1.0 - t)))).into_any_element()
}

/// Menus live with their trigger; nothing to draw at the root.
pub fn menu_layer(_: &State, _: &Pal) -> Div { div() }

// ---------------- Listen + Copy ----------------

#[derive(Default)]
pub struct Say {
    /// row key of the one voice playing app-wide
    pub key: String,
    pub phase: SayPhase,
    pub copied: String,
    pub copied_at: f64,
    pub novoice: std::collections::HashSet<String>,
}

#[derive(Default, PartialEq, Clone, Copy)]
pub enum SayPhase { #[default] Idle, Loading, Playing }

fn stop_saying(s: &mut State) {
    audio::stop_playback();
    s.say.phase = SayPhase::Idle;
}

/// Listen: the backend's Piper voice (vi/en/zh). One voice at a time; a second press stops it.
fn listen(s: &mut State, key: String, lang: String, txt: String) {
    if s.say.key == key && s.say.phase != SayPhase::Idle { stop_saying(s); return; }
    stop_saying(s);
    s.say.key = key.clone();
    s.say.phase = SayPhase::Loading;
    let h = s.handle.clone();
    s.bg({ let l = lang.clone(); move || api::tts(&txt, &l) }, move |s, r, _| {
        if s.say.key != key || s.say.phase != SayPhase::Loading { return; } // another button meanwhile
        match r {
            Ok(Some(wav)) => {
                let k2 = key.clone();
                let done = move || if let Some(h) = h { h.update(move |s, _| if s.say.key == k2 { s.say.phase = SayPhase::Idle }) };
                s.say.phase = if audio::play_wav(&wav, done).is_ok() { SayPhase::Playing } else { SayPhase::Idle };
            }
            // ponytail: no OS-voice fallback (Windows ships English voices only); get_tts.py installs vi/en/zh
            _ => { s.say.phase = SayPhase::Idle; s.say.novoice.insert(lang); }
        }
    });
}

pub fn tr_actions(s: &State, p: &Pal, key: &str, lang: &str, txt: &str) -> Div {
    let playing = s.say.key == key && s.say.phase != SayPhase::Idle;
    let novoice = s.say.novoice.contains(lang);
    let copied = s.say.copied == key && s.live.now - s.say.copied_at < 1.5;
    let name = DISPLAY.iter().find(|d| d.0 == lang).map_or(lang.to_uppercase(), |d| d.1.to_string());
    let (k1, k2, l1, t1, t2) = (key.to_string(), key.to_string(), lang.to_string(), txt.to_string(), txt.to_string());
    row().gap(px(4.0)).flex_none()
        .child(theme::round(p, &format!("{key}-say"), if playing { ic::STOP } else { ic::SPEAKER }, 28.0,
            &if playing { "Stop".to_string() } else if novoice { format!("No {name} voice — run scripts/get_tts.py") } else { format!("Listen in {name}") },
            false, !novoice, move |s, _| listen(s, k1.clone(), l1.clone(), t1.clone())))
        .child(theme::round(p, &format!("{key}-copy"), if copied { ic::CHECK } else { ic::COPY }, 28.0,
            &if copied { "Copied".to_string() } else { format!("Copy {name} translation") }, false, true,
            move |s, tx| {
                tx.copy(t2.clone());
                s.say.copied = k2.clone();
                s.say.copied_at = s.live.now;
            }))
}

// ---------------- Library ----------------

#[derive(Default)]
pub struct Library { pub q: String, pub open: Option<String> }

fn local_time(ms: f64) -> String {
    chrono::DateTime::from_timestamp_millis(ms as i64)
        .map(|d| d.with_timezone(&chrono::Local).format("%-m/%-d/%Y, %-I:%M:%S %p").to_string()).unwrap_or_default()
}

fn hits(u: &ArchivedUtterance, needle: &str) -> bool {
    needle.is_empty() || u.text.to_lowercase().contains(needle) || u.speaker.to_lowercase().contains(needle)
        || u.translations.values().any(|t| t.to_lowercase().contains(needle))
}

pub fn library(s: &State, p: &Pal) -> AnyElement {
    let needle = s.lib.q.trim().to_lowercase();
    let lead = "Sessions are saved on this computer when you stop recording or finish an upload.";
    if let Some(open) = s.lib.open.as_ref().and_then(|id| s.archive.iter().find(|a| &a.id == id)) {
        return session_detail(s, p, open, &needle);
    }
    let mut page = col().w_full().gap(px(14.0)).child(theme::heading(p, "Library", lead));
    if s.archive.is_empty() {
        return page.child(theme::card(p).w(px(720.0)).h(px(239.0)).items_center().justify_center().gap(px(8.0))
            .child(icon(ic::CLOCK, 28.0, p.text3))
            .child(label("No saved sessions", theme::t(15.0, 600.0), p.text))
            .child(label("Stop a recording to save it here.", theme::LEAD, p.text2))
            .child(div().h(px(6.0)))
            .child(theme::primary(p, "open-live", None, "Open Live Session", true, |s, tx| s.go(Page::Live, tx))))
            .into_any_element();
    }
    page = page.child(search_field(s, p, Field::LibQ, 360.0));
    let mut list = theme::card(p).w(px(860.0)).py(px(4.0));
    let mut shown = 0;
    for a in &s.archive {
        let n = if needle.is_empty() { 0 } else { a.utterances.iter().filter(|u| hits(u, &needle)).count() };
        if !needle.is_empty() && n == 0 && !a.label.to_lowercase().contains(&needle) { continue; }
        let id = a.id.clone();
        let title = if a.label.is_empty() { "Live session".to_string() } else { a.label.clone() };
        let meta = format!("{} · {}{} segments · {}", local_time(a.started_at),
            if needle.is_empty() { String::new() } else { format!("{n} match{} · ", if n == 1 { "" } else { "es" }) },
            a.utterances.len(), clock(a.seconds));
        let h = p.hover;
        let r = theme::pressable(p, row().w_full().h(px(58.0)).px(px(16.0)).gap(px(12.0))
            .child(div().size(px(34.0)).flex_none().rounded(px(10.0)).bg(p.track).flex().items_center().justify_center().child(icon(ic::WAVE, 16.0, p.text2)))
            .child(col().flex_1().min_w_0().gap(px(2.0))
                .child(label(title, theme::t(13.5, 600.0), p.text).truncate())
                .child(label(meta, theme::SMALL, p.text2).truncate()))
            .child(icon(ic::CHEVRON, 15.0, p.text3)),
            SharedString::from(format!("sess-{}", a.id)), move |s, tx| { s.lib.open = Some(id.clone()); tx.scroll_top(); })
            .hover(move |st| st.bg(h));
        list = list.child(theme::enter(r, SharedString::from(format!("sess-in-{}", a.id)), shown, s.reduce_motion));
        shown += 1;
    }
    if shown == 0 {
        list = list.child(div().p(px(16.0)).child(label(format!("No session mentions “{}”.", s.lib.q.trim()), theme::LEAD, p.text2)));
    }
    page.child(list).into_any_element()
}

fn session_detail(s: &State, p: &Pal, a: &ArchivedSession, needle: &str) -> AnyElement {
    let rows: Vec<&ArchivedUtterance> = a.utterances.iter().filter(|u| hits(u, needle)).collect();
    let count = if needle.is_empty() { format!("{} segments", a.utterances.len()) }
        else { format!("{} of {} segments match “{}”", rows.len(), a.utterances.len(), s.lib.q.trim()) };
    let id = a.id.clone();
    let back = theme::pressable(p, row().gap(px(2.0)).child(icon(ic::BACK, 15.0, p.primary)).child(label("Library", theme::LABEL, p.primary)),
        "back", |s, _| s.lib.open = None);
    let mut list = theme::card(p).w(px(980.0)).p(px(8.0)).gap(px(2.0));
    for (i, u) in rows.iter().enumerate() {
        let (bg, fg) = theme::avatar(p, speaker_idx(&u.speaker));
        let mut body = col().flex_1().min_w_0().gap(px(5.0))
            .child(label(if u.speaker.is_empty() { "Speaker".into() } else { u.speaker.clone() }, theme::t(12.0, 600.0), p.text))
            .child(marked(&u.text, needle, theme::BODY, p));
        for (code, t, _) in ordered(&u.translations, s.display(), None) {
            body = body.child(tr_line(s, p, &format!("a{}-{i}-{code}", a.id), &code, &t, false));
        }
        if s.prefs.dev { if let Some(l) = fmt_latency(&u.timings) { body = body.child(label(l, theme::TECH, p.text2)); } }
        let initials = u.speaker.replace("Speaker ", "S").replace("S0", "S");
        list = list.child(row().w_full().px(px(14.0)).py(px(12.0)).gap(px(12.0)).rounded(px(12.0)).items_start()
            .child(div().w(px(58.0)).flex_none().pt(px(7.0)).child(label(u.time.clone(), theme::TECH, p.text2)))
            .child(div().size(px(30.0)).flex_none().rounded_full().bg(bg).flex().items_center().justify_center().child(label(initials, theme::t(11.0, 700.0), fg)))
            .child(body));
    }
    col().w_full().gap(px(12.0))
        .child(div().child(back))
        .child(label(if a.label.is_empty() { "Live session".into() } else { a.label.clone() }, theme::H1, p.text))
        .child(label(format!("{} · {} · {count}", local_time(a.started_at), clock(a.seconds)), theme::LEAD, p.text2))
        .child(row().w(px(980.0)).gap(px(10.0))
            .child(search_field(s, p, Field::LibQ, 360.0))
            .child(div().flex_1())
            .child(theme::destructive(p, "delete-session", Some(ic::X), "Delete Session", true, move |s, _| {
                s.archive.retain(|x| x.id != id);
                s.save_archive();
                s.lib.open = None;
            })))
        .child(list)
        .into_any_element()
}

/// Search hits highlighted with the tag colour.
fn marked(t: &str, needle: &str, st: theme::Ts, p: &Pal) -> Div {
    let ranges = if needle.is_empty() { vec![] } else { matches(t, needle) };
    let hl = HighlightStyle { background_color: Some(p.tag_bg), ..Default::default() };
    theme::styled(div(), st, p.text).child(StyledText::new(t.to_string()).with_highlights(ranges.into_iter().map(|r| (r, hl))))
}

/// Byte ranges of case-insensitive matches (skipped where lowercasing changed byte lengths).
fn matches(t: &str, needle: &str) -> Vec<std::ops::Range<usize>> {
    let low = t.to_lowercase();
    let mut out = vec![];
    let mut i = 0;
    while let Some(j) = low.get(i..).and_then(|r| r.find(needle)) {
        let (a, b) = (i + j, i + j + needle.len());
        if b <= t.len() && t.is_char_boundary(a) && t.is_char_boundary(b) && t[a..b].to_lowercase() == needle { out.push(a..b); }
        i = b;
    }
    out
}

// ---------------- Glossary ----------------

#[derive(Default)]
pub struct Glossary { pub src: String, pub tgt: String }

pub fn add_term(s: &mut State, tx: &mut Tx) {
    let (a, b) = (s.gloss.src.trim().to_string(), s.gloss.tgt.trim().to_string());
    if a.is_empty() || b.is_empty() { return; }
    s.terms.insert(a, b);
    tx.set(Field::GSrc, "");
    tx.set(Field::GTgt, "");
    tx.focus(Field::GSrc);
    s.save_terms();
    crate::live::push_config(s);
}

fn input(s: &State, p: &Pal, f: Field, w: f32) -> Div {
    let mut b = row().w(px(w)).h(px(34.0)).flex_none().px(px(10.0)).rounded(px(9.0)).bg(p.input).border_1().border_color(p.input_stroke);
    if let Some(i) = &s.inputs {
        let e = if f == Field::GSrc { &i.g_src } else { &i.g_tgt };
        b = b.child(div().flex_1().min_w_0().text_size(px(12.5)).child(Input::new(e).appearance(false)));
    }
    b
}

pub fn glossary(s: &State, p: &Pal) -> AnyElement {
    let ready = !s.gloss.src.trim().is_empty() && !s.gloss.tgt.trim().is_empty();
    let add = row().w_full().gap(px(10.0))
        .child(input(s, p, Field::GSrc, 356.0))
        .child(icon(ic::ARROW, 15.0, p.text3))
        .child(input(s, p, Field::GTgt, 356.0))
        .child(theme::primary(p, "g-add", Some(ic::PLUS), "Add", ready, add_term));
    let mut list = theme::card(p).w(px(860.0)).py(px(4.0));
    if s.terms.is_empty() {
        list = list.child(div().p(px(16.0)).child(label("No terms yet. Example: “standup” → “站会”.", theme::LEAD, p.text2)));
    }
    let n = s.terms.len();
    for (i, (a, b)) in s.terms.iter().enumerate() {
        let k = a.clone();
        let r = row().w_full().h(px(48.0)).px(px(16.0)).gap(px(10.0))
            .child(label(a.clone(), theme::t(13.5, 500.0), p.text).w(px(280.0)).flex_none().truncate())
            .child(icon(ic::ARROW, 14.0, p.text3))
            .child(label(b.clone(), theme::t(13.5, 400.0), p.text).flex_1().min_w_0().truncate())
            .child(theme::text_button(p, &format!("rm-{a}"), None, "Remove", p.text2, move |s, _| {
                s.terms.remove(&k);
                s.save_terms();
                crate::live::push_config(s);
            }));
        let r = if i + 1 < n { col().w_full().child(r).child(div().ml(px(16.0)).h(px(1.0)).bg(p.hair)) } else { col().w_full().child(r) };
        list = list.child(theme::enter(r, SharedString::from(format!("term-in-{a}")), i, s.reduce_motion));
    }
    col().w_full().gap(px(14.0))
        .child(theme::heading(p, "Glossary", "Both sides of each pair help the recognizer hear these terms, and the pair is sent with every translation so they come out the way you want them."))
        .child(theme::card(p).w(px(860.0)).p(px(12.0)).child(add))
        .child(list)
        .into_any_element()
}

// ---------------- Translate ----------------

pub struct Translate { pub text: String, pub src: String, pub tgt: String, pub out: String, pub busy: bool }
impl Default for Translate {
    fn default() -> Self { Translate { text: String::new(), src: "auto".into(), tgt: String::new(), out: String::new(), busy: false } }
}

const EXTRA: [&str; 8] = ["fr", "de", "es", "pt", "ru", "th", "ar", "it"]; // ko, ja have their own segments

pub fn run_translate(s: &mut State, _: &mut Tx) {
    let t = s.tr.text.trim().to_string();
    if t.is_empty() || s.tr.busy { return; }
    if s.tr.tgt.is_empty() { s.tr.tgt = s.prefs.display_lang.clone(); }
    s.tr.busy = true;
    s.status = "Translating phrase…".into();
    let (g, terms, src) = (s.tr.tgt.clone(), s.terms.clone(), s.tr.src.clone());
    s.bg(move || api::translate(&t, &g, &terms, &src), |s, r, _| {
        s.tr.busy = false;
        match r { Ok(o) => { s.tr.out = o; s.status = "Ready.".into(); } Err(e) => s.status = format!("Translate failed: {e}") }
    });
}

pub fn translate(s: &State, p: &Pal) -> AnyElement {
    let tr = &s.tr;
    let tgt = if tr.tgt.is_empty() { s.display() } else { &tr.tgt };
    let n = s.terms.len();
    let lead = format!("Same Hy-MT3 engine as the live session{}. Press Return to translate, Shift-Return for a new line.",
        if n > 0 { format!(", with {n} glossary term{} applied", if n == 1 { "" } else { "s" }) } else { String::new() });
    let src_opts = [("auto", "Detect language"), ("en", "English"), ("zh", "Chinese"), ("vi", "Vietnamese"), ("ko", "Korean"), ("ja", "Japanese")];
    let tgt_opts = [("en", "English"), ("zh", "Chinese"), ("vi", "Vietnamese"), ("ko", "Korean"), ("ja", "Japanese")];
    let can_swap = tr.src != "auto" && !tr.out.is_empty();
    let words = tr.text.split_whitespace().count();
    let more: Vec<(String, String)> = EXTRA.iter().map(|c| (c.to_string(), c.to_uppercase())).collect();
    let bar = row().w_full().gap(px(10.0))
        .child(theme::segmented(p, "tr-src", &src_opts, &tr.src, |s, c, _| s.tr.src = c.into()))
        .child(theme::round(p, "swap", ic::SWAP, 32.0, "Swap languages", true, can_swap, |s, tx| {
            let old = std::mem::replace(&mut s.tr.src, s.tr.tgt.clone());
            s.tr.tgt = old;
            let out = std::mem::take(&mut s.tr.out);
            s.tr.text = out.clone();
            tx.set(Field::TrText, out);
            run_translate(s, tx);
        }))
        .child(theme::segmented(p, "tr-tgt", &tgt_opts, tgt, |s, c, _| s.tr.tgt = c.into()))
        .child(select(s, p, "tr-more", if EXTRA.contains(&tgt) { tgt } else { "More…" }, 96.0, more, |s, c, _| s.tr.tgt = c.into()));
    let big = theme::t(17.0, 400.0).lh(26.0);
    let mut source = theme::card(p).flex_1().flex_basis(px(0.0)).min_w_0().h(px(300.0)).p(px(20.0)).gap(px(8.0));
    if let Some(i) = &s.inputs {
        source = source.child(theme::styled(div().flex_1().min_h_0().w_full(), big, p.text).child(Textarea::new(&i.tr_text).appearance(false).h_full().text_size(px(17.0)).line_height(px(26.0)).aria_label("Text to translate")));
    }
    let mut foot = row().w_full().h(px(28.0)).gap(px(8.0));
    if !tr.text.trim().is_empty() {
        foot = foot.child(label(format!("{words} words · {} chars", tr.text.trim().chars().count()), theme::SMALL, p.text2).flex_1())
            .child(theme::round(p, "tr-clear", ic::X, 28.0, "Clear text", false, true, |s, tx| { tx.set(Field::TrText, ""); s.tr.out.clear(); }));
    }
    source = source.child(foot);
    let mut result = theme::card(p).flex_1().flex_basis(px(0.0)).min_w_0().h(px(300.0)).p(px(20.0)).gap(px(8.0));
    result = if tr.busy && tr.out.is_empty() { result.child(para("Translating…", big, p.text2).flex_1()) }
        else if tr.busy { result.child(para(tr.out.clone(), big, p.text).flex_1().opacity(0.45)) } // old result dims
        else if !tr.out.is_empty() {
            result.child(theme::fade_in(para(tr.out.clone(), big, p.text).flex_1(), SharedString::from(format!("out-{}", tr.out.len())), s.reduce_motion, theme::SHORT))
        }
        else { result.child(para("Translation", big, p.text3).flex_1()) };
    if !tr.out.is_empty() && !tr.busy {
        result = result.child(row().w_full()
            .child(label(if n > 0 { format!("glossary: {n} terms") } else { String::new() }, theme::SMALL, p.text2).flex_1())
            .child(tr_actions(s, p, "tr-out", tgt, &tr.out)));
    }
    col().w_full().gap(px(14.0))
        .child(theme::heading(p, "Translate", &lead))
        .child(bar)
        .child(row().w_full().gap(px(16.0)).items_start().child(source).child(result))
        .into_any_element()
}

// ---------------- Settings ----------------

fn diar_mode(h: &Option<Health>) -> &'static str {
    let Some(h) = h else { return "volume" };
    let b = h.diarizer_status.backend.as_str();
    if h.diarizer == "NemotronDiarizer" { "nemotron" }
    else if b == "pyannote" || h.diarizer == "PyannoteDiarizer" { "pyannote" }
    else if b == "nemo-titanet" || h.diarizer == "NeMoDiarizer" { "nemo" }
    else { "volume" }
}

pub fn backend_label(h: &Health) -> String {
    let d = &h.diarizer_status;
    match d.backend.as_str() {
        "nemo-titanet" => format!("NeMo Titanet{}", d.device.as_ref().map(|x| format!(" ({x})")).unwrap_or_default()),
        "nemotron" => format!("Nemotron streaming{}", d.latency_ms.map(|x| format!(" ({x} ms)")).unwrap_or_default()),
        "" => "volume".into(),
        b => b.into(),
    }
}

pub fn refresh_health(s: &mut State) {
    s.bg(api::health, |s, r, _| if let Ok(h) = r { s.health = Some(h) });
}

pub fn settings(s: &State, p: &Pal) -> AnyElement {
    let h = &s.health;
    let gb = |mb: Option<f64>| mb.map_or("—".to_string(), |m| format!("{:.1} GB", m / 1024.0));
    let value = |v: String| label(v, theme::t(12.5, 400.0), p.text2).max_w(px(320.0)).truncate();
    let mut mics = vec![(String::new(), "System default".to_string())];
    mics.extend(s.mics.iter().cloned());
    // five languages: wrap onto a second line instead of covering the row's label
    let mut chips = row().flex_wrap().justify_end().gap(px(6.0)).max_w(px(330.0)).flex_none();
    for (code, _, native) in DISPLAY {
        let on = s.targets.iter().any(|t| t == code);
        chips = chips.child(theme::chip(p, format!("tgt-{code}"), native, on, move |s, _| {
            if on { s.targets.retain(|t| t != code) } else { s.targets.push(code.into()) }
            if s.targets.is_empty() { s.targets.push(code.into()); }
            crate::live::push_config(s);
        }));
    }
    let voices = h.as_ref().and_then(|h| h.tts.as_ref()).map(|t| t.langs.clone()).unwrap_or_default();
    let left = col().w_full().gap(px(16.0))
        .child(theme::group(p, "Input", vec![
            theme::form_row(p, "Microphone", None, select(s, p, "mic", s.live.mic_id.as_deref().unwrap_or(""), 260.0, mics, |s, v, _| {
                s.live.mic_id = (!v.is_empty()).then(|| v.to_string());
                s.prefs.mic = s.live.mic_id.clone();
                s.save_prefs();
                crate::live::switch_mic(s); // hot-swap mid-session: session and transcript survive
            }), false),
            theme::form_row(p, "Spoken language", None, select(s, p, "src-lang", &s.src_choice, 260.0,
                [("auto", "Detect automatically"), ("Vietnamese", "Tiếng Việt"), ("English", "English"), ("Chinese", "中文"),
                 ("Korean", "한국어"), ("Japanese", "日本語")]
                    .map(|(a, b)| (a.to_string(), b.to_string())).to_vec(), |s, v, _| s.src_choice = v.into()), false),
            theme::form_row(p, "Noise reduction", Some("Cleans each segment before the final transcript"),
                theme::switch(p, "denoise", s.denoise, |s, _| s.denoise = !s.denoise), true),
        ]))
        .child(theme::group(p, "Translation", vec![
            theme::form_row(p, "Translate into", Some("Applies to new segments and uploads"), chips, false),
            theme::form_row(p, "Speaker voices", Some("Listen buttons under each translation"),
                value(if voices.is_empty() { "None — install: python scripts/get_tts.py".into() }
                    else { format!("Piper (offline, CPU) · {}", voices.iter().map(|v| v.to_uppercase()).collect::<Vec<_>>().join(" ")) }), true),
        ]))
        .child(theme::group(p, "Speakers", vec![
            theme::form_row(p, "Speaker detection", None, select(s, p, "diarizer", diar_mode(h), 320.0,
                [("nemotron", "Nemotron streaming (switches mid-sentence)"), ("pyannote", "pyannote embeddings (GPU)"),
                 ("nemo", "NeMo Titanet (neural)"), ("volume", "Volume levels (instant)")].map(|(a, b)| (a.to_string(), b.to_string())).to_vec(),
                |s, v, _| {
                    s.status = format!("Switching diarizer to {v}…");
                    let mode = v.to_string();
                    s.bg(move || api::set_diarizer(&mode).and_then(|_| api::health()).map(|h| (mode, h)), |s, r, _| match r {
                        Ok((m, h)) => { s.health = Some(h); s.status = format!("Diarizer: {m}. New sessions use it immediately."); }
                        Err(e) => s.status = format!("Switch failed: {e}"),
                    });
                }), true),
        ]));
    let dots = "…".to_string();
    let engines = theme::group(p, "Engines", vec![
        theme::form_row(p, "Device", None, value(h.as_ref().map_or(dots.clone(), |h| format!("{}{}", h.device.device.to_uppercase(),
            h.device.gpu_name.as_ref().map(|g| format!(" · {g}")).unwrap_or_default()))), false),
        theme::form_row(p, "Speech recognition", None, value(h.as_ref().map_or(dots.clone(), |h| format!("{}{}", h.asr.model, if h.asr.ready { "" } else { " · loading" }))), false),
        theme::form_row(p, "Translation", None, value(h.as_ref().map_or(dots.clone(), |h| format!("{}{}", h.mt.model, if h.mt.ready { "" } else { " · loading" }))), false),
        theme::form_row(p, "Speaker detection", None, value(h.as_ref().map_or(dots.clone(), backend_label)), false),
        theme::form_row(p, "Noise reduction", None, value(h.as_ref().map_or(dots.clone(), |h| if h.denoise.backend == "passthrough" { "Off — DeepFilterNet not installed".into() }
            else { format!("{} · {}", h.denoise.backend, h.denoise.device.clone().unwrap_or_default()) })), false),
        theme::form_row(p, "Memory", Some("Backend and its helpers"), label({
            let m = h.as_ref().and_then(|h| h.mem.as_ref());
            format!("RAM {} · GPU {}{}", gb(m.and_then(|m| m.ram_mb)), gb(m.and_then(|m| m.vram_mb)),
                m.and_then(|m| m.gpu_used_mb).map(|g| format!(" (device {})", gb(Some(g)))).unwrap_or_default())
        }, theme::TECH, p.text2), false),
        theme::form_row(p, "Animations", Some("Fades, slides and colour changes"),
            theme::switch(p, "motion", s.prefs.motion, |s, _| { s.prefs.motion = !s.prefs.motion; s.reduce_motion = !s.prefs.motion; s.save_prefs(); }), false),
        theme::form_row(p, "Latency readout", Some("Per-segment ASR / MT / speaker timings"),
            theme::switch(p, "dev", s.prefs.dev, |s, _| { s.prefs.dev = !s.prefs.dev; s.save_prefs(); }), true),
    ]);
    let right = col().w_full().gap(px(16.0)).child(engines)
        .child(label(s.status.clone(), theme::SMALL, p.text2).truncate())
        .child(row().gap(px(8.0))
            .child(theme::button(p, "reload", None, "Reload Models", true, |s, _| {
                s.status = "Loading models…".into();
                s.bg(|| api::warmup().and_then(|_| api::health()), |s, r, _| match r {
                    Ok(h) => { s.health = Some(h); s.status = "Ready.".into(); }
                    Err(e) => s.status = format!("Warmup failed: {e}"),
                });
            }))
            .child(theme::primary(p, "open-live", None, "Open Live Session", true, |s, tx| s.go(Page::Live, tx))));
    row().w_full().gap(px(28.0)).items_start()
        .child(col().flex_1().flex_basis(px(0.0)).min_w_0().gap(px(16.0))
            .child(label("Settings", theme::H1, p.text))
            .child(label("Input, languages and the engines running on this computer.", theme::LEAD, p.text2))
            .child(left))
        .child(col().flex_1().flex_basis(px(0.0)).min_w_0().pt(px(76.0)).child(right))
        .into_any_element()
}

// ---------------- demo data (Figma frame content) ----------------

pub fn demo_archive(s: &mut State) {
    let mk = |id: &str, label: &str, at: f64, n: usize, secs: f64| ArchivedSession {
        id: id.into(), label: label.into(), started_at: at, seconds: secs,
        utterances: (0..n).map(|i| ArchivedUtterance {
            time: clock(41.0 + 120.0 * i as f64), speaker: format!("Speaker {:02}", i % 3 + 1),
            text: if i % 2 == 0 { "我们的延迟已经降到一秒以内。".into() } else { "Latency stays flat even with three people talking over each other.".into() },
            translations: [("en".to_string(), "Our latency is now under one second.".to_string()), ("vi".to_string(), "Độ trễ của chúng tôi đã giảm xuống dưới một giây.".to_string())].into(),
            timings: Some(api::Timings { asr_ms: 164.0, mt_ms: 352.0, diar_ms: 33.0, total_ms: 600.0 }), translation: None,
        }).collect(),
    };
    s.archive = vec![
        mk("1", "Live session", 1_797_000_000_000.0, 48, 1930.0),
        mk("2", "Upload · keynote_ai_summit.m4a", 1_796_900_000_000.0, 126, 3862.0),
        mk("3", "Live session", 1_796_800_000_000.0, 31, 1127.0),
        mk("4", "Interrupted session", 1_796_700_000_000.0, 9, 252.0),
        mk("5", "Upload · weekly_sync_vi.wav", 1_796_500_000_000.0, 57, 1655.0),
        mk("6", "Live session", 1_796_300_000_000.0, 74, 2463.0),
    ];
}

pub fn demo_terms(s: &mut State) {
    for (a, b) in [("standup", "站会"), ("diarization", "phân tách người nói"), ("latency", "độ trễ"), ("Hy-MT", "Hy-MT"), ("OKR", "目标与关键成果"), ("Zipformer", "Zipformer")] {
        s.terms.insert(a.into(), b.into());
    }
}

pub fn demo_translate(s: &mut State) {
    s.tr.text = "Our team cut end-to-end latency below one second. Next quarter we will focus on speaker labels for overlapping speech.".into();
    s.tr.out = "Nhóm chúng tôi đã giảm độ trễ đầu cuối xuống dưới một giây. Quý tới chúng tôi sẽ tập trung vào nhãn người nói cho lời nói chồng lấn.".into();
    s.tr.tgt = "vi".into();
}

pub fn demo_health(s: &mut State) {
    s.health = serde_json::from_value(serde_json::json!({
        "device": { "device": "cuda", "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU" },
        "asr": { "model": "zipformer zh-en-vi onnx phaseB 2e", "ready": true },
        "mt": { "model": "tencent/Hy-MT3-1.8B-FP8", "ready": true },
        "diarizer": "NemotronDiarizer",
        "diarizer_status": { "backend": "nemotron", "latency_ms": 80 },
        "denoise": { "backend": "passthrough" },
        "tts": { "langs": ["vi", "en", "zh"] },
        "mem": { "ram_mb": 3482, "vram_mb": 2970, "gpu_used_mb": 4198 }
    })).ok();
    s.status = "Ready.".into();
    s.mics = vec![("Microphone Array (Realtek)".into(), "Microphone Array (Realtek)".into())];
    s.live.mic_id = Some("Microphone Array (Realtek)".into());
}

#[cfg(test)]
mod tests {
    #[test]
    fn matches_is_case_insensitive_and_char_safe() {
        assert_eq!(super::matches("Latency and LATENCY", "latency"), vec![0..7, 12..19]);
        assert!(super::matches("độ trễ", "trễ").len() == 1);
    }
}

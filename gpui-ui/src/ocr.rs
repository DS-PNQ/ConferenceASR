//! Document OCR (Figma frames 09/10): add images or PDFs, rotate, crop by dragging, pick the task
//! and translation language, run `/api/ocr`, then read blocks beside the page with their regions.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use base64::Engine;
use gpui::prelude::*;
use gpui::{AnyElement, Bounds, Div, MouseButton, ObjectFit, Pixels, ScrollHandle, SharedString, canvas, div, img, px};

use crate::api::{self, OcrJob, OcrPage};
use crate::pages::{select, tr_actions};
use crate::theme::{self, Pal, REGION, col, ic, icon, label, para, row};
use crate::{State, Tx};

const ZOOM_MIN: f32 = 0.25;
const ZOOM_MAX: f32 = 5.0;
const ZOOM_STEP: f32 = 1.25;

#[derive(Default, PartialEq, Clone, Copy)]
pub enum Tab { #[default] Text, Regions, Quality, Export }

/// A decoded page picture with its pixel size (for the region overlay).
#[derive(Clone)]
pub struct Pic { pub img: Arc<gpui::Image>, pub w: u32, pub h: u32 }

fn decode(bytes: Vec<u8>) -> Option<Pic> {
    use gpui::ImageFormat as G;
    let r = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format().ok()?;
    let fmt = match r.format()? {
        image::ImageFormat::Png => G::Png, image::ImageFormat::Jpeg => G::Jpeg, image::ImageFormat::WebP => G::Webp,
        image::ImageFormat::Gif => G::Gif, image::ImageFormat::Bmp => G::Bmp, image::ImageFormat::Tiff => G::Tiff,
        _ => return None,
    };
    let (w, h) = r.into_dimensions().ok()?;
    Some(Pic { img: Arc::new(gpui::Image::from_bytes(fmt, bytes)), w, h })
}

pub struct Ocr {
    pub files: Vec<PathBuf>,
    pub source: Option<Pic>,
    pub task: String,
    pub want_tr: bool,
    pub tgt: String,
    pub src: String,
    pub rotate: i32,
    pub zoom: f32,
    pub crop_mode: bool,
    pub crop: Option<[f64; 4]>,
    drag_from: Option<[f64; 2]>,
    pub busy: bool,
    pub pages: Vec<OcrPage>,
    pub previews: Vec<Option<Pic>>,
    pub sel: usize,
    pub sel_block: Option<u64>,
    pub tab: Tab,
    pub trace: Vec<String>,
    /// where the page canvas was last painted (window coordinates), for crop drags
    canvas_at: Rc<Cell<Bounds<Pixels>>>,
    side: ScrollHandle,
    trace_sh: ScrollHandle,
}

impl Default for Ocr {
    fn default() -> Self {
        Ocr { files: vec![], source: None, task: "ocr".into(), want_tr: true, tgt: String::new(), src: "auto".into(), rotate: 0,
            zoom: 1.0, crop_mode: false, crop: None, drag_from: None, busy: false, pages: vec![], previews: vec![], sel: 0,
            sel_block: None, tab: Tab::Text, trace: vec![], canvas_at: Rc::default(), side: ScrollHandle::new(), trace_sh: ScrollHandle::new() }
    }
}

fn stamp(o: &mut Ocr, msg: impl AsRef<str>) {
    let t = chrono::Local::now().format("%H:%M:%S");
    o.trace.push(format!("{t}  {}", msg.as_ref()));
    if o.trace.len() > 60 { o.trace.remove(0); }
    o.trace_sh.scroll_to_bottom();
}

fn is_image(p: &std::path::Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| matches!(e.to_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp" | "webp" | "gif" | "tif" | "tiff"))
}

fn pick(s: &mut State, files: Vec<PathBuf>) {
    let o = &mut s.ocr;
    *o = Ocr { trace: std::mem::take(&mut o.trace), task: o.task.clone(), want_tr: o.want_tr, tgt: o.tgt.clone(), src: o.src.clone(),
        trace_sh: o.trace_sh.clone(), files, ..Ocr::default() };
    if o.files.is_empty() { return; }
    let names = o.files.iter().filter_map(|f| f.file_name()).map(|n| n.to_string_lossy().into_owned()).collect::<Vec<_>>().join(", ");
    stamp(o, format!("Document loaded — {names}"));
    if let Some(img) = o.files.iter().find(|f| is_image(f)).cloned() {
        s.bg(move || std::fs::read(img).ok(), |s, bytes, _| { s.ocr.source = bytes.and_then(decode); });
    }
}

/// Rotate / crop edit the source; old results would no longer match it.
fn back_to_source(o: &mut Ocr) {
    if !o.pages.is_empty() {
        o.pages.clear();
        o.previews.clear();
        o.sel_block = None;
        stamp(o, "Results cleared — edit the page, then Run OCR again");
    }
}

fn turn(s: &mut State, deg: i32) {
    let o = &mut s.ocr;
    back_to_source(o);
    o.rotate = (o.rotate + deg + 360) % 360;
    if o.crop.take().is_some() { stamp(o, "Crop cleared (rotation resets the crop area)"); }
}

fn zoom_to(o: &mut Ocr, z: f32) { o.zoom = ((z * 1000.0).round() / 1000.0).clamp(ZOOM_MIN, ZOOM_MAX); }

/// `+` / `-` / `0` zoom the page on the OCR screen (called from the root key handler).
pub fn key(s: &mut State, k: &str) -> bool {
    let z = s.ocr.zoom;
    match k { "+" | "=" => zoom_to(&mut s.ocr, z * ZOOM_STEP), "-" => zoom_to(&mut s.ocr, z / ZOOM_STEP), "0" => s.ocr.zoom = 1.0, _ => return false }
    true
}

fn run(s: &mut State, _: &mut Tx) {
    let o = &mut s.ocr;
    if o.files.is_empty() || o.busy { return; }
    o.busy = true;
    let tgt = if o.tgt.is_empty() { s.prefs.display_lang.clone() } else { o.tgt.clone() };
    stamp(o, format!("Run OCR — task={}, rotate={}°, crop={}, translate={}", o.task, o.rotate, if o.crop.is_some() { "yes" } else { "no" },
        if o.want_tr { tgt.as_str() } else { "off" }));
    s.status = "OCR reading pages (diarizer deloaded)…".into();
    let job = OcrJob { files: o.files.clone(), task: o.task.clone(), translate_to: if o.want_tr { tgt } else { String::new() },
        src: o.src.clone(), terms: s.terms.clone(), rotate: o.rotate, crop: o.crop };
    let t0 = std::time::Instant::now();
    s.bg(move || {
        api::ocr(job).map(|pages| {
            let bytes: Vec<Option<Vec<u8>>> = pages.iter().map(|p| p.preview.as_deref().and_then(|u| u.split_once("base64,"))
                .and_then(|(_, b)| base64::engine::general_purpose::STANDARD.decode(b).ok())).collect();
            (pages, bytes)
        })
    }, move |s, r, _| {
        let o = &mut s.ocr;
        o.busy = false;
        match r {
            Ok((pages, bytes)) => {
                let n: usize = pages.iter().map(|p| p.blocks.len()).sum();
                let conf = if pages.is_empty() { 0.0 } else { pages.iter().map(|p| p.overall_conf.unwrap_or(0.0)).sum::<f64>() / pages.len() as f64 };
                let errs: Vec<String> = pages.iter().filter_map(|p| p.error.as_ref().map(|e| format!("Page {} of {}: {e}", p.page, p.file))).collect();
                stamp(o, format!("OCR completed — {} page(s), {n} blocks, {}% overall confidence", pages.len(), (conf * 100.0).round()));
                for e in &errs { stamp(o, e); }
                s.status = format!("OCR done — {} page(s), {n} blocks{}.", pages.len(), if errs.is_empty() { String::new() } else { format!(", {} failed", errs.len()) });
                o.previews = bytes.into_iter().map(|b| b.and_then(decode)).collect();
                o.pages = pages;
                o.sel = 0;
                o.sel_block = None;
                o.crop_mode = false;
            }
            Err(e) => { stamp(o, format!("OCR failed — {e}")); s.status = format!("OCR failed: {e}"); }
        }
        stamp(&mut s.ocr, format!("Job finished in {:.1}s", t0.elapsed().as_secs_f64()));
    });
}

fn export_txt(o: &Ocr) -> String {
    o.pages.iter().map(|p| format!("=== {} · page {} ===\n{}", p.file, p.page, p.text.clone().unwrap_or_default())).collect::<Vec<_>>().join("\n\n")
}

fn export(tx: &mut Tx, name: &'static str, body: String) {
    tx.save_file(name, move |s, path, _| {
        match std::fs::write(&path, body) { Ok(()) => stamp(&mut s.ocr, format!("Exported {name}")), Err(e) => stamp(&mut s.ocr, format!("Export failed — {e}")) }
    });
}

fn csv(o: &Ocr) -> String {
    let mut out = "\u{feff}file,page,id,text,conf\n".to_string();
    for p in &o.pages { for b in &p.blocks { out += &format!("{},{},{},\"{}\",{}\n", p.file, p.page, b.id, b.text.replace('"', "\"\""), b.conf); } }
    out
}

fn markdown(o: &Ocr, tgt: &str) -> String {
    o.pages.iter().map(|p| format!("## {} · page {}\n\n{}{}", p.file, p.page, p.text.clone().unwrap_or_default(),
        p.translation.as_ref().map(|t| format!("\n\n> [{tgt}] {t}")).unwrap_or_default())).collect::<Vec<_>>().join("\n\n")
}

fn add_doc(p: &Pal, key: &str) -> gpui::Stateful<Div> {
    // ponytail: GPUI's file dialog has no type filter; other files come back as a backend error
    theme::button(p, key, Some(ic::PLUS), "Add document", true, |_, tx| tx.open_files(true, |s, files, _| pick(s, files)))
}

// ---------------- view ----------------

pub fn view(s: &State, p: &Pal) -> AnyElement {
    let o = &s.ocr;
    let tgt = if o.tgt.is_empty() { s.display().to_string() } else { o.tgt.clone() };
    let page = o.pages.get(o.sel);
    let has = !o.files.is_empty();
    let terms = if s.terms.is_empty() { "" } else { " with your glossary applied" };
    let viet = s.health.as_ref().and_then(|h| h.ocr.as_ref()).map(|x| x.vietocr);
    let viet_txt = match viet {
        None => "Checking Vietnamese reader…".to_string(),
        Some(true) => "Vietnamese reader: VietOCR — diacritics kept, with regions".into(),
        Some(false) => "Vietnamese reader not installed — Vietnamese loses its diacritics. Add it (45 MB): python scripts/get_vietocr.py".into(),
    };
    let head = col().w_full().gap(px(6.0))
        .child(label("Document OCR", theme::H1, p.text))
        .child(para(format!("Images and PDFs, Vietnamese · English · Chinese. OCR mode switches speaker diarization off and frees its VRAM; optionally runs every block through Hy-MT3{terms}."), theme::LEAD, p.text2).max_w(px(760.0)))
        .child(row().gap(px(6.0)).child(div().size(px(6.0)).rounded_full().bg(if viet == Some(true) { p.primary } else { p.text3 }))
            .child(label(viet_txt, theme::SMALL, p.text2)));

    let can_crop = o.source.is_some() && o.rotate == 0;
    let run_label = if o.busy { "Reading…" } else if o.pages.is_empty() { "Run OCR" } else { "Run again" };
    let mut bar = theme::surface(p, row()).w_full().h(px(50.0)).px(px(10.0)).gap(px(8.0)).child(add_doc(p, "ocr-add"));
    if has {
        let n = if o.files.len() == 1 { o.files[0].file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default() } else { format!("{} files", o.files.len()) };
        bar = bar.child(label(n, theme::t(12.5, 400.0), p.text2).max_w(px(180.0)).truncate());
    }
    let crop_hint = if o.source.is_none() { "Crop needs an image (PDF pages: crop after export)" } else if o.rotate != 0 { "Reset rotation to 0° to crop" } else { "Drag a region on the page" };
    let check = div().size(px(16.0)).rounded(px(5.0)).bg(if o.want_tr { p.primary } else { p.input }).border_1().border_color(p.input_stroke)
        .flex().items_center().justify_center().children(o.want_tr.then(|| icon(ic::CHECK, 12.0, p.on_primary)));
    bar = bar.child(div().w(px(1.0)).h(px(20.0)).bg(p.input_stroke))
        .child(theme::round(p, "rot-l", ic::ROT_L, 32.0, "Rotate left", true, has, |s, _| turn(s, -90)))
        .child(theme::round(p, "rot-r", ic::ROT_R, 32.0, "Rotate right", true, has, |s, _| turn(s, 90)))
        .child(theme::button(p, "crop", Some(ic::CROP), if o.crop_mode { "Cropping" } else { "Crop" }, can_crop, |s, _| {
            back_to_source(&mut s.ocr);
            s.ocr.crop_mode = !s.ocr.crop_mode;
            s.ocr.crop = None;
        }).tooltip(theme::tooltip(crop_hint.into())))
        .child(select(s, p, "ocr-lang", &o.src, 150.0, [("auto", "Auto-detect"), ("vi", "Vietnamese"), ("en", "English"), ("zh", "Chinese")]
            .map(|(a, b)| (a.to_string(), b.to_string())).to_vec(), |s, v, _| s.ocr.src = v.into()))
        .child(div().flex_1())
        .child(theme::pressable(p, row().h(px(32.0)).gap(px(8.0)).child(check).child(label("Translate to", theme::t(12.5, 400.0), p.text2)),
            "ocr-tr", |s, _| s.ocr.want_tr = !s.ocr.want_tr))
        .children(o.want_tr.then(|| theme::segmented(p, "ocr-tgt", &[("vi", "Vietnamese"), ("en", "English"), ("zh", "Chinese"), ("ko", "Korean"), ("ja", "Japanese")], &tgt, |s, c, _| s.ocr.tgt = c.into())))
        .child(theme::primary(p, "ocr-run", Some(ic::PLAY), run_label, has && !o.busy, run));

    let mut tasks = row().w_full().gap(px(10.0))
        .child(theme::segmented(p, "ocr-task", &[("ocr", "Text"), ("table", "Table"), ("formula", "Formula"), ("chart", "Chart")], &o.task,
            |s, c, _| s.ocr.task = c.into()))
        .child(div().flex_1());
    if o.pages.len() > 1 {
        for (i, pg) in o.pages.iter().enumerate() {
            let on = i == o.sel;
            let mut th = row().h(px(46.0)).p(px(3.0)).gap(px(6.0)).rounded(px(8.0)).bg(if on { p.selected_row } else { p.tile });
            if on { th = th.border_1().border_color(p.text); }
            th = th.child(match o.previews.get(i).and_then(Option::as_ref) {
                Some(pic) => img(pic.img.clone()).w(px(30.0)).h(px(40.0)).rounded(px(4.0)).object_fit(ObjectFit::Fill).into_any_element(),
                None => div().w(px(30.0)).h(px(40.0)).rounded(px(4.0)).bg(p.track).into_any_element(),
            }).child(label(pg.page.to_string(), theme::TECH, p.text2));
            tasks = tasks.child(theme::pressable(p, th, SharedString::from(format!("thumb{i}")), move |s, _| { s.ocr.sel = i; s.ocr.sel_block = None; }));
        }
    }

    col().w_full().gap(px(12.0))
        .child(head)
        .child(bar)
        .child(tasks)
        .child(row().w_full().gap(px(16.0)).items_start().child(stage(s, p)).child(side(s, p, page, &tgt)))
        .child(row().w_full().gap(px(16.0)).items_start()
            .child(trace(s, p))
            .child(col().w(px(115.0)).gap(px(8.0))
                .child(theme::button(p, "ocr-export", Some(ic::DOWNLOAD), "Export text", !o.pages.is_empty(), |s, tx| export(tx, "ocr.txt", export_txt(&s.ocr))))
                .child(theme::button(p, "ocr-clear", None, "Clear", has, |s, _| { pick(s, vec![]); s.ocr.trace.clear(); stamp(&mut s.ocr, "Cleared"); }))))
        .into_any_element()
}

fn stage(s: &State, p: &Pal) -> Div {
    let o = &s.ocr;
    let page = o.pages.get(o.sel);
    let preview = o.previews.get(o.sel).and_then(Option::as_ref);
    let showing = preview.or(o.source.as_ref());
    let is_source = preview.is_none() && o.source.is_some();
    let viewer = div().id("ocr-view").w_full().h(px(406.0)).rounded(px(12.0)).bg(p.tile);
    let viewer = match showing {
        None => {
            let msg = if o.files.is_empty() { "Add an image or PDF to start." } else { "PDF pages render here after Run OCR." };
            viewer.flex().items_center().justify_center().child(col().gap(px(12.0)).items_center()
                .child(icon(ic::SCAN, 34.0, p.text3))
                .child(label(msg, theme::LEAD, p.text2))
                .children(o.files.is_empty().then(|| add_doc(p, "ocr-add2"))))
        }
        Some(pic) => {
            // a 90°/270° turn swaps the shown aspect; the backend gets the real rotation
            let (iw, ih) = if is_source && o.rotate % 180 != 0 { (pic.h, pic.w) } else { (pic.w, pic.h) };
            let w = 342.0 * o.zoom;
            let h = w * ih as f32 / iw.max(1) as f32;
            let at = o.canvas_at.clone();
            let mut page_el = div().id("ocr-canvas").relative().flex_none().w(px(w)).h(px(h)).bg(theme::c(0xffffff)).shadow(theme::shadow(6.0, 28.0, 0.18))
                .child(img(pic.img.clone()).size_full().object_fit(ObjectFit::Contain))
                .child(canvas(move |b, _, _| at.set(b), |_, _, _, _| {}).absolute().size_full());
            // ponytail: GPUI images have no rotation, so the source preview stays upright with a badge
            if is_source && o.rotate != 0 {
                page_el = page_el.child(div().absolute().top(px(8.0)).right(px(8.0)).child(theme::badge(&format!("Rotated {}°", o.rotate), p.tag_bg, p.tag_fg)));
            }
            if !is_source {
                for (i, b) in page.map(|p| p.blocks.as_slice()).unwrap_or(&[]).iter().enumerate() {
                    let Some([x0, y0, x1, y1]) = b.box_ else { continue };
                    let col_ = theme::c(REGION[i % 5]);
                    let on = o.sel_block == Some(b.id);
                    let id = b.id;
                    let mut bx = div().absolute().left(px(x0 as f32 * w)).top(px(y0 as f32 * h)).w(px((x1 - x0) as f32 * w)).h(px((y1 - y0) as f32 * h))
                        .rounded(px(3.0)).bg(theme::alpha(col_, if on { 0.20 } else { 0.08 })).border_color(col_);
                    bx = if on { bx.border_2() } else { bx.border_1() };
                    page_el = page_el.child(theme::pressable(p, bx, SharedString::from(format!("box{id}")), move |s, _| {
                        s.ocr.sel_block = Some(id);
                        s.ocr.tab = Tab::Text;
                        s.ocr.side.scroll_to_item(i);
                    }).tooltip(theme::tooltip(format!("{id} · {}% · {}", (b.conf * 100.0).round(), b.text).into())));
                }
            }
            if let (Some(c), true) = (o.crop, is_source) {
                page_el = page_el.child(div().absolute().left(px(c[0] as f32 * w)).top(px(c[1] as f32 * h)).w(px((c[2] - c[0]) as f32 * w)).h(px((c[3] - c[1]) as f32 * h))
                    .border_2().border_color(p.primary).bg(theme::alpha(p.primary, 0.10)));
            }
            if o.crop_mode {
                page_el = page_el.cursor_crosshair()
                    .on_mouse_down(MouseButton::Left, |e, window, cx| { let pt = e.position; crate::with_state(window, cx, move |s, _| crop_drag(s, pt, 0)) })
                    .on_mouse_move(|e, window, cx| if e.dragging() { let pt = e.position; crate::with_state(window, cx, move |s, _| crop_drag(s, pt, 1)) })
                    .on_mouse_up(MouseButton::Left, |e, window, cx| { let pt = e.position; crate::with_state(window, cx, move |s, _| crop_drag(s, pt, 2)) });
            } else {
                page_el = page_el.on_click(|e, window, cx| if e.click_count() >= 2 {
                    crate::with_state(window, cx, |s, _| { let z = if s.ocr.zoom > 1.0 { 1.0 } else { 2.0 }; zoom_to(&mut s.ocr, z) })
                });
            }
            viewer.overflow_scroll().child(col().min_w_full().min_h_full().py(px(18.0)).items_center().justify_center().child(page_el))
        }
    };
    let on = showing.is_some();
    let pct = (o.zoom * 100.0).round();
    let zoombar = row().w_full().h(px(32.0)).gap(px(8.0)).justify_center()
        .child(theme::round(p, "zoom-out", ic::ZOOM_OUT, 32.0, "Zoom out (−)", true, on && o.zoom > ZOOM_MIN, |s, _| { let z = s.ocr.zoom / ZOOM_STEP; zoom_to(&mut s.ocr, z) }))
        .child(div().w(px(180.0)).h(px(4.0)).rounded(px(2.0)).bg(p.track)
            .child(div().h_full().w(px(180.0 * ((o.zoom - ZOOM_MIN) / (ZOOM_MAX - ZOOM_MIN)))).rounded(px(2.0)).bg(if on { p.text } else { p.text3 })))
        .child(theme::round(p, "zoom-in", ic::ZOOM_IN, 32.0, "Zoom in (+)", true, on && o.zoom < ZOOM_MAX, |s, _| { let z = s.ocr.zoom * ZOOM_STEP; zoom_to(&mut s.ocr, z) }))
        .child(label(format!("{pct}%"), theme::TECH, p.text2).w(px(36.0)))
        .child(theme::button(p, "zoom-fit", None, "Fit", on && o.zoom != 1.0, |s, _| s.ocr.zoom = 1.0));
    theme::card(p).flex_1().min_w_0().p(px(10.0)).gap(px(10.0)).child(viewer).child(zoombar)
}

/// phase 0 down, 1 move, 2 up; `pt` in window coordinates.
fn crop_drag(s: &mut State, pt: gpui::Point<Pixels>, phase: u8) {
    let o = &mut s.ocr;
    let b = o.canvas_at.get();
    let (bw, bh) = (f32::from(b.size.width).max(1.0), f32::from(b.size.height).max(1.0));
    let rel = [(f32::from(pt.x - b.origin.x) / bw).clamp(0.0, 1.0) as f64, (f32::from(pt.y - b.origin.y) / bh).clamp(0.0, 1.0) as f64];
    match phase {
        0 => { o.drag_from = Some(rel); o.crop = None; }
        1 => if let Some(a) = o.drag_from {
            o.crop = Some([a[0].min(rel[0]), a[1].min(rel[1]), a[0].max(rel[0]), a[1].max(rel[1])]);
        },
        _ => {
            if o.drag_from.take().is_none() { return; }
            match o.crop {
                Some(c) if c[2] - c[0] >= 0.02 && c[3] - c[1] >= 0.02 => {
                    let msg = format!("Crop set — {}% × {}% of page", ((c[2] - c[0]) * 100.0).round(), ((c[3] - c[1]) * 100.0).round());
                    stamp(o, msg);
                }
                _ => o.crop = None,
            }
        }
    }
}

fn side(s: &State, p: &Pal, page: Option<&OcrPage>, tgt: &str) -> Div {
    let o = &s.ocr;
    let blocks = page.map(|p| p.blocks.as_slice()).unwrap_or(&[]);
    let overall = if o.pages.is_empty() { None } else { Some(o.pages.iter().map(|p| p.overall_conf.unwrap_or(0.0)).sum::<f64>() / o.pages.len() as f64) };
    let pct = |c: f64| format!("{}%", (c * 100.0).round());
    let tabs = theme::segmented(p, "ocr-tab", &[("text", "Text"), ("regions", "Regions"), ("quality", "Quality"), ("export", "Export")],
        match o.tab { Tab::Text => "text", Tab::Regions => "regions", Tab::Quality => "quality", Tab::Export => "export" },
        |s, c, _| s.ocr.tab = match c { "regions" => Tab::Regions, "quality" => Tab::Quality, "export" => Tab::Export, _ => Tab::Text });
    let mut head = col().w_full().gap(px(8.0));
    // the scrolled list holds only blocks, so a region click can scroll to block i
    let mut list = col().id("ocr-side-scroll").w_full().flex_1().min_h_0().gap(px(8.0)).overflow_y_scroll().track_scroll(&o.side);
    match o.tab {
        Tab::Text => {
            let meta = page.map(|pg| format!("{}{}", pg.backend.clone().unwrap_or_else(|| "—".into()),
                pg.ocr_ms.map(|m| format!(" · {:.1} s", m / 1000.0)).unwrap_or_default())).unwrap_or_else(|| "—".into());
            head = head.child(row().w_full().gap(px(8.0))
                .child(col().flex_1().gap(px(2.0)).child(label("Detected text", theme::t(13.0, 600.0), p.text)).child(label(meta, theme::TECH, p.text2)))
                .child(label("Confidence", theme::SMALL, p.text2))
                .child(label(overall.map_or("—".into(), pct), theme::t(15.0, 600.0), p.text)));
            if let Some(t) = page.and_then(|pg| pg.text.clone()).filter(|t| !t.is_empty()) {
                let full = match page.and_then(|pg| pg.translation.clone()) { Some(tr) => format!("{t}\n\n{tr}"), None => t };
                head = head.child(div().child(theme::button(p, "copy-page", Some(ic::COPY), "Copy page text", true, move |s, tx| {
                    tx.copy(full.clone());
                    let n = s.ocr.pages.get(s.ocr.sel).map_or(0, |p| p.page);
                    stamp(&mut s.ocr, format!("Copied page {n} text"));
                })));
            }
            if let Some(e) = page.and_then(|pg| pg.error.clone()) { head = head.child(para(e, theme::SMALL, p.warn_fg)); }
            for (i, b) in blocks.iter().enumerate() {
                let on = o.sel_block == Some(b.id);
                let low = b.conf < 0.6;
                let id = b.id;
                let region = theme::c(REGION[i % 5]);
                let mut blk = col().w_full().p(px(10.0)).px(px(12.0)).gap(px(6.0)).rounded(px(12.0))
                    .bg(if on { p.selected_row } else { p.tile })
                    .child(row().w_full()
                        .child(div().size(px(20.0)).rounded(px(6.0)).bg(region).flex().items_center().justify_center().child(label(b.id.to_string(), theme::t(11.0, 700.0), theme::c(0xffffff))))
                        .child(div().flex_1())
                        .child(label(format!("{}{}", if low { "check · " } else { "" }, pct(b.conf)), theme::t(11.0, 400.0), p.text2)))
                    .child(para(b.text.clone(), theme::LEAD, p.text));
                if on { blk = blk.border_2().border_color(region); } else if low { blk = blk.border_1().border_color(p.warn_bg); }
                if let (true, Some(t)) = (o.want_tr, &b.translation) {
                    blk = blk.child(row().w_full().gap(px(6.0)).items_start().child(theme::lang_tag(p, tgt))
                        .child(para(t.clone(), theme::t(12.5, 400.0).lh(18.0), p.text2).flex_1().min_w_0()));
                }
                list = list.child(div().id(SharedString::from(format!("blk{id}"))).flex_none().on_click(crate::act(move |s, _| s.ocr.sel_block = Some(id))).child(blk));
            }
            if blocks.is_empty() {
                if let Some(t) = page.and_then(|pg| pg.text.clone()) { list = list.child(div().w_full().p(px(12.0)).rounded(px(12.0)).bg(p.tile).child(para(t, theme::LEAD, p.text))); }
                if let Some(t) = page.and_then(|pg| pg.translation.clone()) {
                    list = list.child(col().w_full().p(px(12.0)).gap(px(6.0)).rounded(px(12.0)).bg(p.tile).child(label("Translation", theme::t(12.0, 600.0), p.text))
                        .child(para(t.clone(), theme::LEAD, p.text)).child(tr_actions(s, p, "ocr-page-tr", tgt, &t)));
                }
            }
            if page.is_none() { head = head.child(para(if o.busy { "Reading…" } else { "Recognised text appears here, one block per region." }, theme::t(12.5, 400.0), p.text3)); }
            if let Some(e) = page.and_then(|pg| pg.translation_error.clone()) { head = head.child(para(format!("Translation failed: {e}"), theme::SMALL, p.warn_fg)); }
        }
        Tab::Regions => {
            head = head.child(para(format!("{} regions {}", blocks.len(), if o.task != "ocr" { "(Table / Formula / Chart reads carry no regions — use Text)" } else { "" }), theme::SMALL, p.text2));
            for (i, b) in blocks.iter().enumerate() {
                list = list.child(region_row(p, o, b.id, i, &b.box_.map(|x| format!("[{:.2}, {:.2}, {:.2}, {:.2}]", x[0], x[1], x[2], x[3])).unwrap_or_default(), b.conf, false));
            }
        }
        Tab::Quality => {
            let review = blocks.iter().filter(|b| b.conf < 0.6).count();
            head = head.child(row().w_full().child(col().flex_1().gap(px(2.0)).child(label("Quality", theme::t(13.0, 600.0), p.text))
                .child(label(format!("{} blocks · {review} need review", blocks.len()), theme::TECH, p.text2)))
                .child(label(overall.map_or("—".into(), pct), theme::t(15.0, 600.0), p.text)));
            if review > 0 { head = head.child(para("Low-confidence blocks — blurred, handwritten or cut off. Check them against the page:", theme::SMALL, p.warn_fg)); }
            for (i, b) in blocks.iter().enumerate().filter(|(_, b)| b.conf < 0.85) {
                list = list.child(region_row(p, o, b.id, i, &b.text.chars().take(42).collect::<String>(), b.conf, true));
            }
            if !o.pages.is_empty() && blocks.iter().all(|b| b.conf >= 0.85) { head = head.child(label("All blocks above 85% — nothing to review.", theme::t(12.5, 400.0), p.text3)); }
            if o.pages.is_empty() { head = head.child(label("Quality stats appear after Run OCR.", theme::t(12.5, 400.0), p.text3)); }
        }
        Tab::Export => {
            let any = !o.pages.is_empty();
            let tg = tgt.to_string();
            head = head.child(label(format!("Downloads include all pages{}.", if o.want_tr { " + translations" } else { "" }), theme::SMALL, p.text2))
                .child(div().child(theme::button(p, "ex-txt", None, "Export text (.txt)", any, |s, tx| export(tx, "ocr.txt", export_txt(&s.ocr)))))
                .child(div().child(theme::button(p, "ex-json", None, "Export as JSON", any, |s, tx| {
                    let v: Vec<_> = s.ocr.pages.iter().map(|p| serde_json::json!({ "file": p.file, "page": p.page, "text": p.text,
                        "blocks": p.blocks.iter().map(|b| serde_json::json!({ "id": b.id, "text": b.text, "conf": b.conf, "box": b.box_, "translation": b.translation })).collect::<Vec<_>>(),
                        "overall_conf": p.overall_conf, "translation": p.translation })).collect();
                    export(tx, "ocr.json", serde_json::to_string_pretty(&v).unwrap_or_default())
                })))
                .child(div().child(theme::button(p, "ex-csv", None, "Export as CSV", any, |s, tx| export(tx, "ocr.csv", csv(&s.ocr)))))
                .child(div().child(theme::button(p, "ex-md", None, "Export Markdown", any, move |s, tx| export(tx, "ocr.md", markdown(&s.ocr, &tg)))));
        }
    }
    theme::card(p).w(px(340.0)).flex_none().h(px(470.0)).p(px(12.0)).gap(px(8.0)).child(tabs).child(head).child(list)
}

fn region_row(p: &Pal, o: &Ocr, id: u64, idx: usize, mid: &str, conf: f64, to_text: bool) -> gpui::Stateful<Div> {
    let on = o.sel_block == Some(id);
    let h = p.hover;
    theme::pressable(p, row().w_full().h(px(32.0)).flex_none().px(px(10.0)).gap(px(8.0)).rounded(px(8.0)).bg(if on { p.selected_row } else { p.tile })
        .child(label(format!("#{id}"), theme::t(12.0, 700.0), p.text))
        .child(label(mid.to_string(), theme::TECH, p.text2).truncate().flex_1().min_w_0())
        .child(label(format!("{}%", (conf * 100.0).round()), theme::TECH, p.text2)),
        SharedString::from(format!("reg{id}-{to_text}")), move |s, _| {
            if to_text { s.ocr.tab = Tab::Text; }
            s.ocr.sel_block = Some(id);
            s.ocr.side.scroll_to_item(idx);
        }).hover(move |st| st.bg(h))
}

fn trace(s: &State, p: &Pal) -> Div {
    let mut lines = col().id("ocr-trace").w_full().flex_1().min_h_0().gap(px(2.0)).overflow_y_scroll().track_scroll(&s.ocr.trace_sh);
    if s.ocr.trace.is_empty() { lines = lines.child(label("Each step of a job is logged here.", theme::SMALL, p.text3)); }
    for t in &s.ocr.trace { lines = lines.child(label(t.clone(), theme::t(11.5, 400.0), p.text2).font_family("Consolas")); }
    theme::card(p).flex_1().min_w_0().h(px(104.0)).px(px(14.0)).py(px(10.0)).gap(px(3.0))
        .child(label("OCR trace", theme::t(12.0, 600.0), p.text))
        .child(lines)
}

// ---------------- demo (frame 10) ----------------

pub fn demo(s: &mut State) {
    let blocks = [
        ("HỘI NGHỊ CÔNG NGHỆ GIỌNG NÓI 2026", "SPEECH TECHNOLOGY CONFERENCE 2026", 0.97, [0.08, 0.07, 0.92, 0.115]),
        ("Chương trình ngày 18 tháng 12 · Hội trường A", "Programme for 18 December · Hall A", 0.95, [0.08, 0.12, 0.665, 0.155]),
        ("08:30 Đón khách và nhận tài liệu", "08:30 Welcome and registration", 0.93, [0.08, 0.205, 0.56, 0.24]),
        ("09:00 Khai mạc — Ban tổ chức", "09:00 Opening — Organising committee", 0.94, [0.08, 0.256, 0.545, 0.29]),
        ("09:20 Nhận dạng tiếng nói thời gian thực trên CPU", "09:20 Real-time speech recognition on CPU", 0.91, [0.08, 0.305, 0.80, 0.34]),
        ("10:15 Giải lao", "10:15 Break", 0.88, [0.08, 0.356, 0.67, 0.39]),
        ("Liên hệ: ban to chuc", "Contact: organising committee", 0.52, [0.08, 0.55, 0.44, 0.575]),
    ];
    let page = OcrPage {
        file: "agenda_hoinghi.jpg".into(), page: 1, text: Some(blocks.iter().map(|b| b.0).collect::<Vec<_>>().join("\n")),
        blocks: blocks.iter().enumerate().map(|(i, b)| api::OcrBlock { id: i as u64 + 1, text: b.0.into(), conf: b.2, box_: Some(b.3), translation: Some(b.1.into()) }).collect(),
        overall_conf: Some(0.91), backend: Some("PaddleOCR-VL + VietOCR".into()), ocr_ms: Some(3100.0), ..Default::default()
    };
    s.ocr.files = vec!["agenda_hoinghi.jpg".into(), "agenda_p2.pdf".into()];
    s.ocr.pages = vec![page.clone(), OcrPage { page: 2, ..page }];
    s.ocr.previews = vec![None, None];
    s.ocr.sel_block = Some(5);
    s.ocr.tgt = "en".into();
    s.ocr.trace = vec!["09:41:02  Document loaded — agenda_hoinghi.jpg".into(), "09:41:05  OCR completed — 1 page(s), 7 blocks, 91% overall confidence".into()];
    s.status = "OCR done — 1 page(s), 7 blocks.".into();
    s.health = serde_json::from_value(serde_json::json!({ "ocr": { "vietocr": true } })).ok();
}

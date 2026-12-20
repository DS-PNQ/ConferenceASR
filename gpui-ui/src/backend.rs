//! Start (or attach to) the Python backend, as the old Electron main process did: find `run.py`,
//! probe a Python that has the backend deps, pick CUDA when `nvidia-smi` sees a GPU, spawn
//! `run.py`, wait up to 3 min for `/api/health`, then warm the models. Killed when the app quits.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::Handle;

use crate::api;

static CHILD: Mutex<Option<Child>> = Mutex::new(None);

#[cfg(windows)]
fn quiet(c: &mut Command) -> &mut Command {
    use std::os::windows::process::CommandExt;
    c.creation_flags(0x0800_0000) // CREATE_NO_WINDOW
}
#[cfg(not(windows))]
fn quiet(c: &mut Command) -> &mut Command { c }

/// `CONF_LIVE_BACKEND`, else the nearest folder above the executable holding `run.py`
/// (`gpui-ui/target/{debug,release}` → repo root), else `<exe dir>/backend` (packaged).
fn locate() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("CONF_LIVE_BACKEND").map(PathBuf::from) {
        if d.join("run.py").exists() { return Some(d); }
    }
    let exe = std::env::current_exe().ok()?;
    let found = exe.ancestors().skip(1).find(|d| d.join("run.py").exists()).map(Path::to_path_buf);
    found.or_else(|| Some(exe.parent()?.join("backend")).filter(|d| d.join("run.py").exists()))
}

fn ok(cmd: &str, args: &[&str]) -> Option<String> {
    let out = quiet(Command::new(cmd).args(args).stdin(Stdio::null())).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr))
}

fn python(dir: &Path) -> Option<(String, Vec<String>)> {
    let check = ["-c", "import fastapi, uvicorn, yaml, numpy"];
    let venv = dir.join(".venv").join("Scripts").join("python.exe");
    let mut cands: Vec<(String, Vec<String>)> = vec![];
    if venv.exists() { cands.push((venv.to_string_lossy().into_owned(), vec![])); }
    cands.push(("py".into(), vec!["-3".into()]));
    cands.push(("python".into(), vec![]));
    cands.into_iter().find(|(c, pre)| {
        let args: Vec<&str> = pre.iter().map(String::as_str).chain(check).collect();
        ok(c, &args).is_some()
    })
}

fn status(h: &Handle, msg: impl Into<String>) {
    let m = msg.into();
    h.update(move |s, _| if !s.live.live { s.status = m });
}

/// Blocking; run on a worker thread.
pub fn ensure(h: &Handle) {
    if !api::health_ok() {
        if let Err(e) = spawn(h) {
            status(h, format!("Backend unreachable — {e}"));
            return;
        }
    }
    match api::health() {
        Ok(hl) => h.update(move |s, _| s.health = Some(hl)),
        Err(e) => { status(h, format!("Backend unreachable — {e}")); return; }
    }
    status(h, "Loading models (first run downloads weights)…");
    let warm = api::warmup();
    let hl = api::health().ok();
    h.update(move |s, _| {
        if hl.is_some() { s.health = hl; }
        // warmup can finish after Record was pressed: don't clobber "Recording"
        if !s.live.live {
            s.status = match warm { Ok(()) => "Ready — press Record or New Session.".into(), Err(e) => format!("Warmup failed: {e}") };
        }
    });
}

fn spawn(h: &Handle) -> Result<(), String> {
    let dir = locate().ok_or("run.py not found; set CONF_LIVE_BACKEND")?;
    let device = if ok("nvidia-smi", &["-L"]).is_some_and(|o| o.to_lowercase().contains("gpu")) { "cuda" } else { "cpu" };
    status(h, format!("Starting backend on {device}…"));
    let (py, pre) = python(&dir).ok_or("no Python with fastapi, uvicorn, pyyaml, numpy")?;
    let child = quiet(Command::new(&py).args(&pre).arg("run.py").current_dir(&dir)
        .env("PYTHONPATH", &dir).env("DEVICE", device)
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()))
        .spawn().map_err(|e| format!("{py}: {e}"))?;
    *CHILD.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        if let Some(c) = CHILD.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            if let Ok(Some(code)) = c.try_wait() { return Err(format!("backend exited early ({code})")); }
        }
        if api::health_ok() { return Ok(()); }
        if Instant::now() > deadline { return Err("no /api/health answer in 3 min".into()); }
        std::thread::sleep(Duration::from_millis(1500));
    }
}

/// Only a backend this app started; one that was already running keeps running.
pub fn kill() {
    if let Some(mut c) = CHILD.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

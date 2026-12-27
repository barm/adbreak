//! The app's Model page: the installed model (`model.json`, `model-info.json` from `adbreak-ml export`), its
//! leave-one-out scores on the labelled recordings, and running the model again (`adbreak-ml` in `ml/`).

use crate::dataset::Dataset;
use adbreak_labels::{Kind, Score, Source, Suggestions, score_kind};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub struct Model {
    pub data: Arc<Dataset>,
    /// The installed model's directory (what a recorder loads).
    pub dir: PathBuf,
    /// The Python project (`ml/`) that trains it, run through uv.
    pub ml: PathBuf,
    job: Mutex<Job>,
}

/// The last run of `adbreak-ml` from the page.
#[derive(Serialize, Default, Clone)]
struct Job {
    running: bool,
    action: String,
    only: Option<String>,
    started: String,
    finished: String,
    ok: Option<bool>,
    log: Vec<String>,
    /// The training run it records (`runs`), for actions that train.
    run: Option<i64>,
}

impl Model {
    pub fn new(data: Arc<Dataset>, dir: PathBuf, ml: PathBuf) -> Self {
        Model { data, dir, ml, job: Mutex::default() }
    }
}

pub fn router(model: Arc<Model>) -> Router {
    Router::new().route("/api/model", get(show)).route("/api/model/run", get(job).post(run)).route("/api/recordings/{id}/found", get(found)).with_state(model)
}

/// What the installed model finds in a recording besides the kinds on screen (those are a source, `model`), as a
/// recorder would: for the timeline, next to the labels of the same things.
#[derive(Serialize, Default)]
struct Found {
    intermissions: Vec<adbreak_labels::Span>,
    around: Vec<Around>,
}

/// What is around a break besides the show: what a recorder can offer to skip.
#[derive(Serialize)]
struct Around {
    start: f64,
    end: f64,
    /// Whether it follows the break (else it comes before it).
    after: bool,
}

async fn found(State(m): State<Arc<Model>>, axum::extract::Path(id): axum::extract::Path<String>) -> Result<Json<Found>, (StatusCode, String)> {
    let bad = |e: anyhow::Error| (StatusCode::BAD_REQUEST, format!("{e:#}"));
    tokio::task::spawn_blocking(move || find(&m, &id)).await.map_err(anyhow::Error::from).flatten().map(Json).map_err(bad)
}

fn find(m: &Model, id: &str) -> anyhow::Result<Found> {
    let dir = m.data.media_dir(&m.data.resolve(id)?);
    let (features, file) = (dir.join("features"), m.dir.join("model.json"));
    // The pictures a recorder scans, when ingest had them, or the small copy's.
    let name = [crate::features::FULL, crate::features::NAME].into_iter().find(|n| adbreak_features::store::exists(&features, n));
    let (Some(name), true) = (name, file.is_file()) else { return Ok(Found::default()) };
    let model = adbreak_model::Model::from_json(&std::fs::read_to_string(&file)?).map_err(anyhow::Error::msg)?;
    let mut inputs = adbreak_features::store::read(&features, name)?.inputs;
    adbreak_features::with_captions(&mut inputs, &std::fs::read_to_string(dir.join("captions.vtt")).unwrap_or_default());
    Ok(Found {
        intermissions: model.intermissions(&inputs).iter().map(|b| adbreak_labels::Span::new(b.start, b.end)).collect(),
        around: model.around(&inputs, &model.breaks(&inputs)).iter().map(|f| Around { start: f.start, end: f.end, after: f.after }).collect(),
    })
}

#[derive(Serialize)]
struct KindScore {
    source: String,
    kind: &'static str,
    #[serde(flatten)]
    score: Scored,
}

#[derive(Serialize, Default)]
struct Scored {
    precision: f64,
    recall: f64,
    f1: f64,
    breaks: usize,
    found: usize,
    matched: usize,
    start_error: f64,
    end_error: f64,
    /// Programme skipped, and break not skipped, seconds per hour.
    wrongly_skipped_per_hour: f64,
    missed_per_hour: f64,
}

impl From<&Score> for Scored {
    fn from(s: &Score) -> Self {
        Scored {
            precision: s.precision(),
            recall: s.recall(),
            f1: s.f1(),
            breaks: s.breaks,
            found: s.found,
            matched: s.matched,
            start_error: s.mean_start_error(),
            end_error: s.mean_end_error(),
            wrongly_skipped_per_hour: s.wrongly_skipped_per_hour(),
            missed_per_hour: s.missed_per_hour(),
        }
    }
}

#[derive(Serialize)]
struct RecordingScore {
    id: String,
    title: String,
    /// The model's commercial breaks against the labels.
    model: Option<Scored>,
    /// The model trained only on other networks (`model-new-network`): how it does on a channel it hasn't seen.
    new_network: Option<Scored>,
    /// 5-fold cross-validation by recording (`model-cv`): every labelled recording, by a model that never saw it.
    cv: Option<Scored>,
    /// Per-second log loss and AUC of its commercial-break probability (`features/model-out.json`).
    log_loss: Option<f64>,
    auc: Option<f64>,
    /// How the model's suggestions were made (leave-one-out, or trained on all), and whether they predate the labels.
    how: String,
    stale: bool,
    /// In the held-out set: its model scores are fair ones. With a held-out set, the others' are left out (the model
    /// trained on them).
    held_out: bool,
}

#[derive(Serialize)]
struct Overview {
    dir: String,
    /// `model-info.json` as written (absent for a model exported before it existed).
    info: Option<serde_json::Value>,
    /// Bytes on disk: model.json, and the image model's package.
    model_bytes: u64,
    image_model_bytes: u64,
    image_model: String,
    kinds: Vec<String>,
    /// `learning-curve.json` beside the model (`adbreak-ml learning-curve`), less its individual runs.
    learning_curve: Option<serde_json::Value>,
    totals: Vec<KindScore>,
    recordings: Vec<RecordingScore>,
    can_run: bool,
    /// Earlier installed models kept in `history/` (their model-info.json), newest first; any can be put back.
    history: Vec<serde_json::Value>,
    /// What the labelled data covers, by channel: where more recordings would teach the model most.
    coverage: Vec<Coverage>,
    /// Recent training runs, newest first, from the app or the CLI (a running one first of all).
    runs: Vec<adbreak_db::Run>,
    /// The held-out set (`adbreak holdout`); empty: models are scored leave-one-recording-out.
    holdout: Vec<String>,
}

/// One channel's share of the labelled data, and how the model does there when it has never seen the network.
#[derive(Serialize, Default)]
struct Coverage {
    channel: String,
    network: String,
    recordings: usize,
    /// Reviewed seconds (usable), and labelled seconds of each kind in them.
    seconds: f64,
    breaks: usize,
    double_box_seconds: f64,
    ad_read_seconds: f64,
    /// Commercial-break F1 of the model trained on other networks (`model-new-network`), over this channel's
    /// recordings; absent when every recording is from this network.
    new_network_f1: Option<f64>,
    #[serde(skip)]
    new_network: Option<Score>,
}

/// Sources `adbreak-ml evaluate` writes for every labelled recording from models that never saw it, so they are scored
/// over all of them, held out or not: 5-fold cross-validation by recording (the headline), and other networks only.
pub(crate) const EVERY_RECORDING: [&str; 2] = ["model-cv", "model-new-network"];

/// Whether a source counts in a recording's score: one of EVERY_RECORDING written by the same `evaluate` run as its
/// "model" source (an older run's would mix another model's results in), or any other on a held-out recording.
pub(crate) fn counts(s: &Source, sugg: &Suggestions, held_out: bool) -> bool {
    if EVERY_RECORDING.contains(&s.name.as_str()) {
        sugg.sources.iter().find(|m| m.name == "model").is_none_or(|m| m.trained_on == s.trained_on)
    } else {
        held_out
    }
}

const KINDS: [(Kind, &str); 5] =
    [(Kind::Ad, "commercial break"), (Kind::DoubleBox, "double box"), (Kind::AdRead, "ad read"), (Kind::Bumper, "bumper"), (Kind::Credits, "credits")];

/// Writes `scores.json` beside the installed model: the commercial-break totals of the scores just computed (its
/// leave-one-out and new-network runs).
fn save_scores(m: &Model) -> anyhow::Result<()> {
    let o = overview(m)?;
    let totals: Vec<&KindScore> = o.totals.iter().filter(|t| t.kind == "commercial break").collect();
    let body = serde_json::json!({ "version": o.info.as_ref().and_then(|i| i["version"].as_str()), "recordings": o.recordings.len(), "totals": totals });
    let tmp = m.dir.join(".scores.json.tmp");
    std::fs::write(&tmp, serde_json::to_string(&body)?)?;
    std::fs::rename(tmp, m.dir.join("scores.json"))?;
    if let Some(id) = m.job.lock().unwrap().run {
        m.data.db.set_run_scores(id, &body)?;
    }
    Ok(())
}

/// The kept models' info, newest first (see `adbreak-ml history`).
/// A model directory's model-info.json, with its scores.json (if any) as `scores`.
fn with_scores(dir: &Path) -> Option<serde_json::Value> {
    let mut info: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("model-info.json")).ok()?).ok()?;
    if let (Some(o), Some(sc)) = (info.as_object_mut(), std::fs::read_to_string(dir.join("scores.json")).ok().and_then(|t| serde_json::from_str(&t).ok())) {
        o.insert("scores".into(), sc);
    }
    Some(info)
}

fn history(dir: &Path) -> Vec<serde_json::Value> {
    let mut h: Vec<serde_json::Value> =
        std::fs::read_dir(dir.join("history")).map(|d| d.flatten().filter_map(|e| with_scores(&e.path())).collect()).unwrap_or_default();
    h.sort_by(|a: &serde_json::Value, b| b["exported_at"].as_str().cmp(&a["exported_at"].as_str()));
    for i in &mut h {
        if let Some(o) = i.as_object_mut() {
            o.remove("loss");
        }
    }
    h
}

fn du(p: &Path) -> u64 {
    match std::fs::metadata(p) {
        Ok(m) if m.is_dir() => std::fs::read_dir(p).map(|d| d.flatten().map(|e| du(&e.path())).sum()).unwrap_or(0),
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

async fn show(State(m): State<Arc<Model>>) -> Response {
    match overview(&m) {
        Ok(o) => Json(o).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")).into_response(),
    }
}

fn overview(m: &Model) -> anyhow::Result<Overview> {
    let json: Option<serde_json::Value> = std::fs::read_to_string(m.dir.join("model.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
    let image_model = json.as_ref().and_then(|j| j["image_model"].as_str()).unwrap_or_default().to_string();
    let kinds = json.as_ref().and_then(|j| j["kinds"].as_object()).map(|k| k.keys().cloned().collect()).unwrap_or_default();
    let info = with_scores(&m.dir);
    let fingerprint = crate::label::fingerprint(&m.data);
    let mut totals: Vec<(String, Kind, &'static str, Score)> = vec![];
    let mut add = |source: &str, k: Kind, name: &'static str, s: &Score| match totals.iter_mut().find(|t| t.0 == source && t.1 == k) {
        Some(t) => t.3.add(s),
        None => totals.push((source.into(), k, name, *s)),
    };
    let mut recordings = vec![];
    let mut coverage: Vec<Coverage> = vec![];
    // With a held-out set, only its recordings are scored (the model trained on the rest); without, every one is.
    let held = m.data.db.holdout().unwrap_or_default();
    for e in m.data.all()? {
        let (Some(labels), Some(sugg)) = (&e.labels, &e.suggestions) else { continue };
        if labels.reviewed.is_empty() {
            continue;
        }
        let src = |n: &str| sugg.sources.iter().find(|s| s.name == n);
        let mut row = RecordingScore {
            id: e.id.clone(),
            title: e.recording.title.clone(),
            model: None,
            new_network: None,
            cv: None,
            log_loss: None,
            auc: None,
            how: String::new(),
            stale: false,
            held_out: held.contains(&e.id),
        };
        let scored = held.is_empty() || row.held_out;
        if let Some(s) = src("model").filter(|_| scored) {
            for (k, name) in KINDS {
                let sc = score_kind(labels, k, &s.spans(k));
                if k == Kind::Ad {
                    row.model = Some((&sc).into());
                }
                add("model", k, name, &sc);
            }
            row.how = s.detail.clone();
            row.stale = !s.trained_on.is_empty() && s.trained_on != fingerprint;
        }
        let c = match coverage.iter().position(|c| c.channel == e.recording.channel) {
            Some(i) => &mut coverage[i],
            None => {
                coverage.push(Coverage { channel: e.recording.channel.clone(), network: e.recording.network.clone(), ..Default::default() });
                coverage.last_mut().unwrap()
            }
        };
        let reviewed = labels.usable_reviewed();
        let inside = |b: &adbreak_labels::Break| reviewed.iter().map(|r| (b.end.min(r.end) - b.start.max(r.start)).max(0.0)).sum::<f64>();
        c.recordings += 1;
        c.seconds += reviewed.iter().map(adbreak_labels::Span::len).sum::<f64>();
        c.breaks += labels.breaks.iter().filter(|b| b.kind == Kind::Ad && inside(b) > 0.0).count();
        c.double_box_seconds += labels.breaks.iter().filter(|b| b.kind == Kind::DoubleBox).map(inside).sum::<f64>();
        c.ad_read_seconds += labels.breaks.iter().filter(|b| b.kind == Kind::AdRead).map(inside).sum::<f64>();
        if let Some(s) = src("model-new-network").filter(|s| counts(s, sugg, row.held_out)) {
            let sc = score_kind(labels, Kind::Ad, &s.spans(Kind::Ad));
            c.new_network.get_or_insert_with(Score::default).add(&sc);
            row.new_network = Some((&sc).into());
            add("model-new-network", Kind::Ad, "commercial break", &sc);
        }
        if let Some(s) = src("model-cv").filter(|s| counts(s, sugg, row.held_out)) {
            for (k, name) in KINDS {
                let sc = score_kind(labels, k, &s.spans(k));
                if k == Kind::Ad {
                    row.cv = Some((&sc).into());
                }
                add("model-cv", k, name, &sc);
            }
        }
        if let Some(s) = src("model").filter(|_| !scored) {
            row.how = s.detail.clone();
            row.stale = !s.trained_on.is_empty() && s.trained_on != fingerprint;
        }
        let out: Option<serde_json::Value> =
            std::fs::read_to_string(m.data.media_dir(&e.id).join("features/model-out.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
        if let Some(o) = out.filter(|_| scored) {
            row.log_loss = o["metrics"]["log_loss"].as_f64();
            row.auc = o["metrics"]["auc"].as_f64();
        }
        recordings.push(row);
    }
    let image = m.dir.join(format!("{image_model}-image.mlpackage"));
    Ok(Overview {
        dir: m.dir.display().to_string(),
        info,
        model_bytes: du(&m.dir.join("model.json")),
        image_model_bytes: du(&image),
        image_model,
        kinds,
        learning_curve: std::fs::read_to_string(m.dir.join("learning-curve.json")).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).map(
            |mut v| {
                if let Some(o) = v.as_object_mut() {
                    o.remove("runs");
                }
                v
            },
        ),
        totals: totals.into_iter().map(|(source, _, kind, s)| KindScore { source, kind, score: (&s).into() }).collect(),
        recordings,
        can_run: m.ml.join("pyproject.toml").is_file(),
        history: history(&m.dir),
        runs: m.data.db.runs(30).unwrap_or_default(),
        holdout: held.iter().cloned().collect(),
        coverage: {
            for c in &mut coverage {
                c.new_network_f1 = c.new_network.as_ref().map(Score::f1);
            }
            coverage.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
            coverage
        },
    })
}

async fn job(State(m): State<Arc<Model>>) -> Json<Job> {
    Json(m.job.lock().unwrap().clone())
}

#[derive(Deserialize)]
struct Run {
    /// "evaluate" (suggestions again, leave-one-out), "retrain" (evaluate, then export and install the model), or
    /// "learning-curve" (`adbreak-ml learning-curve` into the model's directory).
    action: String,
    /// Just this recording (evaluate only).
    only: Option<String>,
    /// "install": which kept model to put back (`history`).
    version: Option<String>,
    /// "retrain": what changed, kept with the model.
    note: Option<String>,
}

async fn run(State(m): State<Arc<Model>>, Json(r): Json<Run>) -> Response {
    if !matches!(r.action.as_str(), "evaluate" | "retrain" | "learning-curve" | "install") {
        return (StatusCode::BAD_REQUEST, "action is evaluate, retrain, learning-curve or install").into_response();
    }
    if r.action == "install" && !r.version.as_deref().is_some_and(|v| !v.is_empty() && v.chars().all(|c| c.is_ascii_hexdigit())) {
        return (StatusCode::BAD_REQUEST, "install needs the version of a kept model").into_response();
    }
    if !m.ml.join("pyproject.toml").is_file() {
        return (StatusCode::CONFLICT, format!("no ML project at {} (adbreak label --ml)", m.ml.display())).into_response();
    }
    {
        let mut j = m.job.lock().unwrap();
        if j.running {
            return (StatusCode::CONFLICT, format!("already running: {}", j.action)).into_response();
        }
        // A run started elsewhere (the CLI) holds the same dataset and model: one at a time.
        if let Some(other) = m.data.db.runs(5).ok().and_then(|rs| rs.into_iter().find(|r| r.status == "running")) {
            return (StatusCode::CONFLICT, format!("a {} run from the {} is going (run {}): {}", other.kind, other.origin, other.id, other.progress))
                .into_response();
        }
        let note = r.note.as_deref().map(str::trim).unwrap_or_default();
        let run = m.data.db.start_run(&r.action, "app", note, std::process::id()).ok();
        *j = Job { running: true, action: r.action.clone(), only: r.only.clone(), started: now(), run, ..Default::default() };
    }
    let mut steps: Vec<Vec<String>> = vec![];
    if let (Some(v), "install") = (&r.version, r.action.as_str()) {
        steps.push(vec!["run".into(), "-q".into(), "adbreak-ml".into(), "install".into(), m.dir.display().to_string(), "--version".into(), v.clone()]);
    }
    if r.action == "learning-curve" {
        steps.push(vec!["run".into(), "-q".into(), "adbreak-ml".into(), "learning-curve".into(), m.dir.display().to_string()]);
    }
    let mut evaluate = vec!["run".to_string(), "-q".into(), "adbreak-ml".into(), "evaluate".into()];
    if let Some(id) = &r.only {
        evaluate.extend(["--only".into(), id.clone()]);
    }
    if !matches!(r.action.as_str(), "learning-curve" | "install") {
        steps.push(evaluate);
    }
    if r.action == "retrain" {
        let mut export = vec!["run".into(), "-q".into(), "adbreak-ml".into(), "export".into(), m.dir.display().to_string()];
        if let Some(n) = r.note.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
            export.extend(["--note".into(), n.to_string()]);
        }
        steps.push(export);
    }
    let retrain = r.action == "retrain";
    let model = m.clone();
    tokio::spawn(async move {
        let mut ok = true;
        for args in steps {
            model.job.lock().unwrap().log.push(format!("$ uv {}", args.join(" ")));
            match exec(&model, &args).await {
                Ok(true) => {}
                Ok(false) => {
                    ok = false;
                    break;
                }
                Err(e) => {
                    model.job.lock().unwrap().log.push(format!("{e:#}"));
                    ok = false;
                    break;
                }
            }
        }
        if ok && retrain {
            // The new model's scores as they are now, kept with it (and with it in history when it's replaced).
            if let Err(e) = save_scores(&model) {
                model.job.lock().unwrap().log.push(format!("saving the scores: {e:#}"));
            }
        }
        let run = model.job.lock().unwrap().run;
        if let Some(id) = run {
            let why = if ok { None } else { model.job.lock().unwrap().log.last().cloned().or(Some("a step failed".into())) };
            let _ = model.data.db.finish_run(id, why.as_deref());
        }
        let mut j = model.job.lock().unwrap();
        j.running = false;
        j.ok = Some(ok);
        j.finished = now();
    });
    (StatusCode::ACCEPTED, Json(m.job.lock().unwrap().clone())).into_response()
}

/// Ingests the import directories that land in `inbox` (see `adbreak label --inbox`), one at a time, as the page's
/// job (so it shows there, and never runs beside a retrain). Checks every minute.
pub async fn watch_inbox(m: Arc<Model>, inbox: PathBuf) {
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return eprintln!("inbox: can't find this program to run ingest: {e}"),
    };
    // The folder may be on a network share that mounts after this starts (a reboot), so keep trying.
    let mut watching = None;
    loop {
        let found = std::fs::create_dir_all(&inbox);
        if watching != Some(found.is_ok()) {
            watching = Some(found.is_ok());
            match &found {
                Ok(()) => eprintln!("watching {} for recordings to ingest", inbox.display()),
                Err(e) => eprintln!("inbox: can't create {}: {e}; trying again every minute", inbox.display()),
            }
        }
        for dir in ready(&inbox) {
            let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
            {
                let mut j = m.job.lock().unwrap();
                if j.running {
                    break;
                }
                *j = Job { running: true, action: "ingest".into(), only: Some(name.clone()), started: now(), ..Default::default() };
            }
            let mut args: Vec<String> = vec!["ingest".into(), "--remove".into(), "--model-dir".into(), m.dir.display().to_string()];
            args.extend(["--ml".into(), std::fs::canonicalize(&m.ml).unwrap_or(m.ml.clone()).display().to_string(), dir.display().to_string()]);
            m.job.lock().unwrap().log.push(format!("$ adbreak {}", args.join(" ")));
            let ok = match exec_program(&m, exe.as_os_str(), &args, None).await {
                Ok(ok) => ok,
                Err(e) => {
                    m.job.lock().unwrap().log.push(format!("{e:#}"));
                    false
                }
            };
            if !ok {
                let failed = dir.with_file_name(format!("{name}.failed"));
                eprintln!("inbox: ingesting {name} failed; kept as {}", failed.display());
                let _ = std::fs::rename(&dir, failed);
            }
            let mut j = m.job.lock().unwrap();
            j.running = false;
            j.ok = Some(ok);
            j.finished = now();
        }
        tokio::time::sleep(std::time::Duration::from_secs(60)).await;
    }
}

/// Complete import directories in the inbox, oldest name first: not hidden (still being written), not failed, with
/// `recording.json` and `media.mp4`. `media.mp4` may be a symbolic link to the recording where it is kept (read only
/// when its turn comes, so a long queue takes no space); one that leads nowhere (the recording deleted meanwhile)
/// still counts, and its ingest fails.
fn ready(inbox: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(inbox)
        .map(|r| r.flatten().map(|e| e.path()).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy();
            !n.starts_with('.') && !n.ends_with(".failed") && p.join("recording.json").is_file() && p.join("media.mp4").symlink_metadata().is_ok()
        })
        .collect();
    dirs.sort();
    dirs
}

/// Runs `uv <args>` in the ML project, keeping the last lines of its output in the job's log.
async fn exec(m: &Model, args: &[String]) -> anyhow::Result<bool> {
    let uv = std::env::var("ADBREAK_UV").unwrap_or_else(|_| "uv".into());
    exec_program(m, std::ffi::OsStr::new(&uv), args, Some(&m.ml)).await
}

/// Runs a program with the server's dataset and media store, keeping the last lines of its output in the job's log.
async fn exec_program(m: &Model, program: &std::ffi::OsStr, args: &[String], dir: Option<&Path>) -> anyhow::Result<bool> {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut cmd = tokio::process::Command::new(program);
    if let Some(d) = dir {
        cmd.current_dir(d);
    }
    if let Some(id) = m.job.lock().unwrap().run {
        cmd.env("ADBREAK_RUN_ID", id.to_string()); // its steps report into the app's run
    }
    let mut child = cmd
        .args(args)
        // The same dataset and media store as this server.
        .env("ADBREAK_DB", &m.data.db.path)
        .env("ADBREAK_MEDIA", &m.data.media)
        // Progress as it happens, not when the step ends.
        .env("PYTHONUNBUFFERED", "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let push = |line: String| {
        let mut j = m.job.lock().unwrap();
        j.log.push(line);
        let n = j.log.len();
        if n > 200 {
            j.log.drain(..n - 200);
        }
    };
    let mut a = BufReader::new(out).lines();
    let mut b = BufReader::new(err).lines();
    let (mut a_done, mut b_done) = (false, false);
    while !(a_done && b_done) {
        tokio::select! {
            l = a.next_line(), if !a_done => match l? { Some(l) => push(l), None => a_done = true },
            l = b.next_line(), if !b_done => match l? { Some(l) if !l.contains("Warning") => push(l), Some(_) => {}, None => b_done = true },
        }
    }
    Ok(child.wait().await?.success())
}

fn now() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
    format!("{t}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inbox_takes_only_complete_directories() {
        let inbox = std::env::temp_dir().join(format!("adbreak-inbox-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&inbox);
        for (name, files) in [
            ("b", &["recording.json", "media.mp4"][..]),
            ("a", &["recording.json", "media.mp4"]),
            (".c", &["recording.json", "media.mp4"]),
            ("d.failed", &["recording.json", "media.mp4"]),
            ("e", &["recording.json"]),
        ] {
            std::fs::create_dir_all(inbox.join(name)).unwrap();
            for f in files {
                std::fs::write(inbox.join(name).join(f), "").unwrap();
            }
        }
        // Links to the media, one to a recording since deleted.
        std::fs::create_dir_all(inbox.join("f")).unwrap();
        std::fs::write(inbox.join("f/recording.json"), "").unwrap();
        std::os::unix::fs::symlink(inbox.join("a/media.mp4"), inbox.join("f/media.mp4")).unwrap();
        std::fs::create_dir_all(inbox.join("g")).unwrap();
        std::fs::write(inbox.join("g/recording.json"), "").unwrap();
        std::os::unix::fs::symlink(inbox.join("gone.mp4"), inbox.join("g/media.mp4")).unwrap();
        let names: Vec<_> = ready(&inbox).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["a", "b", "f", "g"]);
        std::fs::remove_dir_all(&inbox).unwrap();
    }
}

use super::*;
use crate::model::{SURV_BINS, SURV_MILESTONES};

/// The `dread` fit of the Silent v2600 (`Cal-PRun`, `Cal-EFloor`,
/// 2026-12-15), whose `expected_floor` counted the clear bin as floor 48.
const DREAD: &str = r#"{"version": 1, "meta": {"note": "unknown top-level keys are ignored"}, "modes": {"dread": {
 "p_run": {
  "combat": {"intercept": 0.732361651086612, "logit_p_run": 1.1150081915364454, "f": -1.4058672903290348, "f2": -0.7403172557398616},
  "ooc": {"intercept": 0.7961985545214171, "logit_p_run": 1.1046979497534668, "f": -1.6324856593243682, "f2": 0.12262919859671297}},
 "expected_floor": {"clear_floor": 48.0,
  "combat": {"intercept": 20.397156418538433, "expected_floor": 0.6521715596399292, "ev": -0.1584965454375824, "logit_p_run": 0.20846697037357767, "floor": -0.07126300942020503},
  "ooc": {"intercept": 22.873104079228195, "expected_floor": 0.6055791487846471, "ev": -0.3285438629075016, "logit_p_run": 0.21719643201716382, "floor": -0.0568993691663407}}}}}"#;

/// `(combat, floor, ev, p_run, expected_floor at clear = 48, p_clear,
/// calibrated p_run, calibrated expected_floor)`.
type Row = (bool, i32, f64, f64, f64, f64, f64, f64);

/// Recorded frames and what the fit script's formulas (Python) give on them.
#[rustfmt::skip]
const PYTHON: [Row; 11] = [
    (true, 9, 3.511192798614502, 0.33558709947877574, 34.07395075487914, 0.3584323641852041, 0.4240288307946483, 41.278951430335816),
    (true, 20, 6.345859527587891, 0.9638680121871873, 47.800751427208475, 0.9620518365845029, 0.9761771971014387, 49.0),
    (true, 33, 3.3060457706451416, 0.6128698071051715, 44.04629555427516, 0.4852249700999063, 0.498558079074343, 46.342989490909915),
    (true, 45, 5.162870407104492, 0.9600976191830559, 48.04155283850963, 0.9405872453436996, 0.9178749460223351, 48.366408144906714),
    (true, 48, 5.360527038574219, 0.9850350077532878, 48.01808509593003, 0.9792716884564148, 0.9667199695098369, 48.31578000500726),
    (false, 1, 4.648826599121094, 0.4422278172841996, 34.99225762013488, 0.4654663029123803, 0.6241426828579395, 42.4290260293952),
    (false, 9, 4.773221015930176, 0.5492712314339323, 41.25353970177687, 0.5832189578199519, 0.6736526901310846, 45.8180262562272),
    (false, 20, 4.381460189819336, 0.5690717463043798, 44.197878153939186, 0.5646619476279016, 0.6153843942100721, 47.121322976094824),
    (false, 33, 4.011568069458008, 0.595518959657947, 46.627282565332486, 0.5699756884224423, 0.5497111759912495, 47.99797665317208),
    (false, 45, 5.352806091308594, 0.964759937307268, 48.021910597923124, 0.9690725406588802, 0.9561653051990928, 48.353922720604814),
    (false, 48, 3.4937732219696045, 0.9256511172164772, 48.05847335289151, 0.9403967275334483, 0.8935736891994059, 48.644996481602206),
];

fn read(p_run: f64, ef48: f64, p_clear: f64) -> SurvivalRead {
    SurvivalRead {
        milestones: [0.9, 0.8, 0.7, p_run],
        // The build's decode counts the clear bin one floor higher.
        expected_floor: ef48 + p_clear,
        p_clear,
    }
}

fn at(mode: &str, combat: bool, floor: i32, ev: f64) -> Position<'_> {
    Position {
        mode,
        combat,
        floor,
        clear_floor: 49.0,
        ev: Some(ev),
    }
}

fn dread() -> SurvCalibrator {
    SurvCalibrator::parse(DREAD).expect("the file reads")
}

#[test]
fn the_fit_scripts_formulas_in_and_out_of_a_fight() {
    let c = dread();
    for (combat, floor, ev, p, ef48, p_clear, want_p, want_ef) in PYTHON {
        let got = c.calibrate(&read(p, ef48, p_clear), &at("dread", combat, floor, ev));
        let (got_p, got_ef) = (got.p_run.unwrap(), got.expected_floor.unwrap());
        assert!(
            (got_p - want_p).abs() <= 1e-6,
            "floor {floor}: {got_p} {want_p}"
        );
        assert!(
            (got_ef - want_ef).abs() <= 1e-6,
            "floor {floor}: {got_ef} {want_ef}"
        );
    }
}

/// A board's survival head: the clear bin and one death floor, `p` of the
/// mass on the clear bin, the win milestone at `win`.
fn out(win: f64, death_floor: usize, p: f64) -> Output {
    let mut surv = vec![-60.0f32; SURV_MILESTONES + SURV_BINS];
    surv[..3].copy_from_slice(&[2.0, 1.0, 0.0]);
    surv[3] = (win / (1.0 - win)).ln() as f32;
    surv[SURV_MILESTONES + death_floor] = (1.0 - p).ln() as f32;
    surv[SURV_MILESTONES + SURV_BINS - 1] = p.ln() as f32;
    Output {
        logits: vec![0.0],
        value: 3.0,
        aux: [0.0; 2],
        fh: vec![],
        surv: Some(surv),
    }
}

fn block(o: &Output, ev: Value) -> Value {
    let s = o.survival().unwrap();
    json!({
        "p_run": py::round(s.milestones[3], 4),
        "p_run_hazard": py::round(s.p_clear, 4),
        "expected_floor": py::round(s.expected_floor, 1),
        "milestones": {"act1_boss": py::round(s.milestones[0], 4), "win": py::round(s.milestones[3], 4)},
        "ev": ev,
        "p_fight": null,
    })
}

fn state(mode: Value) -> Value {
    json!({"run_state": {"game_mode": mode, "hp": 50}})
}

#[test]
fn the_estimate_block_carries_both_numbers() {
    let o = out(0.3, 12, 0.25);
    let raw = block(&o, json!(3.0));
    let s = o.survival().unwrap();
    let want = dread().calibrate(&s, &at("dread", false, 1, 3.0));
    let mut e = raw.clone();
    dread().apply(&mut e, &o, Some(&state(json!("Dread"))), false, 1, 49.0);
    assert_eq!(e["p_run"], json!(py::round(want.p_run.unwrap(), 4)));
    assert_eq!(e["milestones"]["win"], e["p_run"]);
    assert_eq!(e["p_run_raw"], raw["p_run"]);
    assert_eq!(
        e["expected_floor"],
        json!(py::round(want.expected_floor.unwrap(), 1))
    );
    assert_eq!(e["expected_floor_raw"], raw["expected_floor"]);
    for k in ["p_run_hazard", "ev", "p_fight"] {
        assert_eq!(e[k], raw[k], "{k}");
    }
    assert_eq!(e["milestones"]["act1_boss"], raw["milestones"]["act1_boss"]);
    assert_ne!(e["p_run"], raw["p_run"]);
}

#[test]
fn a_mode_the_file_does_not_name_stays_the_models() {
    let o = out(0.3, 12, 0.25);
    let raw = block(&o, json!(3.0));
    for s in [
        Some(state(json!("standard"))),
        Some(state(Value::Null)),
        Some(state(json!("blitz"))),
        Some(json!({"run_state": {}})),
        None,
    ] {
        let mut e = raw.clone();
        dread().apply(&mut e, &o, s.as_ref(), true, 9, 49.0);
        assert_eq!(e.to_string(), raw.to_string(), "{s:?}");
    }
    // `default` takes every mode the file does not name.
    let with_default = SurvCalibrator::parse(&DREAD.replace("\"dread\":", "\"default\":")).unwrap();
    let mut e = raw.clone();
    with_default.apply(&mut e, &o, Some(&state(json!("standard"))), true, 9, 49.0);
    assert_ne!(e["p_run"], raw["p_run"]);
}

#[test]
fn no_survival_head_and_no_ev() {
    // A v3 model: nothing to calibrate.
    let v3 = Output {
        surv: None,
        ..out(0.3, 12, 0.25)
    };
    let raw = json!({"p_run": null, "p_run_hazard": null, "ev": 3.0});
    let mut e = raw.clone();
    dread().apply(&mut e, &v3, Some(&state(json!("dread"))), false, 5, 49.0);
    assert_eq!(e, raw);
    // A deck select out of a fight shows no `ev`: `p_run` alone.
    let o = out(0.3, 12, 0.25);
    let raw = block(&o, Value::Null);
    let mut e = raw.clone();
    dread().apply(&mut e, &o, Some(&state(json!("dread"))), false, 5, 49.0);
    assert_ne!(e["p_run"], raw["p_run"]);
    assert_eq!(e["expected_floor"], raw["expected_floor"]);
    assert!(e.get("expected_floor_raw").is_none());
}

#[test]
fn the_edges_stay_in_range() {
    let c = dread();
    for (p, combat) in [(0.0, false), (1.0, false), (0.0, true), (1.0, true)] {
        let got = c.calibrate(&read(p, 30.0, p), &at("dread", combat, 1, 3.0));
        let q = got.p_run.unwrap();
        assert!(q > 0.0 && q < 1.0 && q.is_finite(), "{p} {q}");
        // The logit clips at 1e-6: an exact 0 or 1 reads as the clipped one.
        let clipped = p.clamp(1e-6, 1.0 - 1e-6);
        let same = c.calibrate(&read(clipped, 30.0, p), &at("dread", combat, 1, 3.0));
        assert_eq!(got.p_run, same.p_run);
    }
    let ef = |ef48: f64, floor: i32, ev: f64| {
        c.calibrate(&read(0.5, ef48, 0.0), &at("dread", false, floor, ev))
            .expected_floor
            .unwrap()
    };
    // Below the floor the run stands on, above the last one, and past it.
    assert_eq!(ef(0.0, 40, 30.0), 40.0);
    assert_eq!(ef(54.0, 40, -30.0), 49.0);
    // A floor past the clear floor (no standard run has one) is where it stays.
    assert_eq!(ef(30.0, 52, 3.0), 52.0);
}

#[test]
fn only_this_format_reads() {
    for bad in [
        "",
        "{}",
        r#"{"version": 2, "modes": {}}"#,
        // A misspelt section or coefficient is an error, not a silent skip.
        r#"{"version": 1, "modes": {"dread": {"p_runs": null}}}"#,
    ] {
        assert!(SurvCalibrator::parse(bad).is_err(), "{bad}");
    }
    assert!(SurvCalibrator::parse(&DREAD.replace("\"f2\"", "\"f3\"")).is_err());
    assert!(SurvCalibrator::parse(&DREAD.replace("\"clear_floor\": 48.0,", "")).is_err());
}

#[test]
fn the_file_beside_the_model_or_the_one_named() {
    let dir = std::env::temp_dir().join(format!("sts2ad-calib-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the directory");
    let model = dir.join("silent_v2600.onnx");
    let beside = dir.join("silent_v2600.calib.json");
    let unset = locate(&model, None);
    std::fs::write(&beside, DREAD).expect("written");
    let found = locate(&model, None);
    let empty = locate(&model, Some("".as_ref()));
    let named = locate(&model, Some("/elsewhere/other.json".as_ref()));
    std::fs::remove_file(&beside).expect("removed");
    std::fs::remove_dir(&dir).expect("removed");
    assert_eq!(unset, None);
    assert_eq!(found.as_deref(), Some(beside.as_path()));
    assert_eq!(empty, found);
    // A named file is the only one read, there or not.
    assert_eq!(named, Some(PathBuf::from("/elsewhere/other.json")));
}

/// The calibration as `08a7d3c3` computed it, with the floor-49 clamp.
fn before_variable_clear_floors(c: &SurvCalibrator, surv: &SurvivalRead, at: &Position<'_>) -> f64 {
    let s = c.modes["dread"].expected_floor.unwrap();
    let w = if at.combat { s.combat } else { s.ooc };
    let floor = f64::from(at.floor);
    let fitted = surv.expected_floor - (49.0 - s.clear_floor) * surv.p_clear;
    let y = w.intercept
        + w.expected_floor * fitted
        + w.ev * at.ev.unwrap()
        + w.logit_p_run * logit(surv.milestones[3])
        + w.floor * floor;
    y.clamp(floor.min(49.0), 49.0)
}

#[test]
fn a_floor_49_run_reads_bit_for_bit_as_before() {
    let c = dread();
    for combat in [false, true] {
        for floor in 0..=49 {
            for (p, ef48, p_clear, ev) in [
                (0.0, 0.0, 0.0, -30.0),
                (0.31, 27.3, 0.29, 2.5),
                (0.97, 47.9, 0.96, 5.5),
                (1.0, 48.0, 1.0, -3.0),
            ] {
                let s = read(p, ef48, p_clear);
                let at = at("dread", combat, floor, ev);
                let got = c.calibrate(&s, &at).expected_floor.unwrap();
                let was = before_variable_clear_floors(&c, &s, &at);
                assert_eq!(got.to_bits(), was.to_bits(), "{floor} {p} {got} {was}");
            }
        }
    }
}

#[test]
fn another_clear_floor_moves_the_won_share_with_it() {
    let c = dread();
    let no_p_run = SurvCalibrator::parse(&{
        let mut v: Value = serde_json::from_str(DREAD).unwrap();
        v["modes"]["dread"].as_object_mut().unwrap().remove("p_run");
        v.to_string()
    })
    .unwrap();
    // A mid-run read far from both clamps.
    let s = read(0.5, 30.0, 0.4);
    for (combat, floor) in [(false, 9), (true, 20), (false, 33)] {
        let ef = |c: &SurvCalibrator, clear_floor: f64| {
            let got = c.calibrate(
                &s,
                &Position {
                    clear_floor,
                    ..at("dread", combat, floor, 3.0)
                },
            );
            (got.expected_floor.unwrap(), got.p_run)
        };
        let (base, p) = ef(&c, 49.0);
        for clear in [46.0, 48.0, 51.0, 52.0] {
            let (moved, q) = ef(&c, clear);
            assert_eq!(q, p);
            let want = base + p.unwrap() * (clear - 49.0);
            assert!((moved - want).abs() < 1e-9, "{clear}: {moved} {want}");
        }
        // With no `p_run` fit the floor distribution's share moves it.
        let (base, p) = ef(&no_p_run, 49.0);
        assert_eq!(p, None);
        assert!((ef(&no_p_run, 51.0).0 - base - 2.0 * s.p_clear).abs() < 1e-9);
    }
}

#[test]
fn the_calibrated_floor_is_clamped_to_the_runs_clear_floor() {
    let c = dread();
    let ef = |floor: i32, ev: f64, clear_floor: f64| {
        c.calibrate(
            &read(1.0, 48.0, 1.0),
            &Position {
                clear_floor,
                ..at("dread", false, floor, ev)
            },
        )
        .expected_floor
        .unwrap()
    };
    // A sure win of a 51-floor run is not cut off at 49, up to 51 itself.
    for floor in [1, 20, 33, 45, 48, 50, 51] {
        let got = ef(floor, 3.0, 51.0);
        assert!(
            (f64::from(floor.max(49))..=51.0).contains(&got),
            "{floor}: {got}"
        );
    }
    assert_eq!(ef(50, -30.0, 51.0), 51.0);
    assert_eq!(ef(48, -30.0, 48.0), 48.0);
    assert_eq!(ef(45, -30.0, 46.0), 46.0);
    // No number reads as 49.
    assert_eq!(ef(45, -30.0, f64::NAN), 49.0);
}

#[test]
fn the_estimate_block_counts_the_runs_own_clear_floor() {
    let o = out(0.99, 12, 0.99);
    let s49 = o.survival().unwrap();
    let s51 = o.survival_with_clear_floor(51.0).unwrap();
    assert!((s51.expected_floor - s49.expected_floor - 2.0 * s49.p_clear).abs() < 1e-9);
    assert_eq!((s51.p_clear, s51.milestones), (s49.p_clear, s49.milestones));
    assert_eq!(o.survival_with_clear_floor(f64::NAN), Some(s49));
    let mut e = block(&o, json!(3.0));
    dread().apply(&mut e, &o, Some(&state(json!("dread"))), false, 50, 51.0);
    assert_eq!(
        e["expected_floor_raw"],
        json!(py::round(s51.expected_floor, 1))
    );
    let got = e["expected_floor"].as_f64().unwrap();
    assert!((50.0..=51.0).contains(&got), "{got}");
}

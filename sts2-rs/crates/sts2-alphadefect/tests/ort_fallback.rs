//! Without the ONNX Runtime library the model still loads, on tract, and
//! says why (a test process of its own: the library is loaded once per
//! process).

use std::path::Path;

use sts2_alphadefect::model::Model;

#[test]
#[ignore = "requires STS2_AD_LIVE_MODEL"]
fn a_missing_onnxruntime_falls_back_to_tract() {
    let path = std::env::var("STS2_AD_LIVE_MODEL").expect("STS2_AD_LIVE_MODEL");
    let path = Path::new(&path);
    std::env::set_var("ORT_DYLIB_PATH", "/nonexistent/libonnxruntime.so");
    for spec in ["auto", "ort-cpu", "ort-dml", "nonsense"] {
        let (model, note) = Model::load_chain(spec, path).expect("tract loads");
        assert_eq!(model.backend(), "tract", "{spec}");
        let note = note.expect("a note");
        assert!(note.contains("/nonexistent/libonnxruntime.so"), "{note}");
        assert!(note.ends_with("the model runs on tract"), "{note}");
    }
    let (model, note) = Model::load_chain("tract", path).expect("tract");
    assert_eq!((model.backend().as_str(), note), ("tract", None));
    // Asked for by name, a backend that does not open is an error.
    assert!(Model::open("ort-cpu", path)
        .unwrap_err()
        .contains("ort-cpu"));
    assert_eq!(Model::open("auto", path).expect("auto").backend(), "tract");
}

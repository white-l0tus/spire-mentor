//! `libsts2_aoti`, the C interface to an AOTInductor package
//! (`AlphaDefect-Public/tools/aoti_runner/sts2_aoti_runner.h`), opened at run
//! time: this crate builds without libtorch, and a machine without the
//! library only cannot use `--infer aoti:`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::Arc;

use libloading::Library;

use super::bucket::{Data, Spec};

/// Names the library's file, before the model's directory and the system's.
pub const LIB_ENV: &str = "STS2_AOTI_LIB";

/// `Sts2TensorDesc`: a tensor in host memory, contiguous. The library reads
/// an input's `data` and writes an output's.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Desc {
    data: *const c_void,
    dtype: i32,
    ndim: i32,
    shape: *const i64,
}

/// `Sts2AotiHandle`.
#[repr(C)]
struct Opaque {
    _private: [u8; 0],
}

type Load = unsafe extern "C" fn(*const c_char, i32, *mut c_char, usize) -> *mut Opaque;
type Run =
    unsafe extern "C" fn(*mut Opaque, *const Desc, i32, *mut Desc, i32, *mut c_char, usize) -> i32;
type Free = unsafe extern "C" fn(*mut Opaque);

/// The library and its three functions.
#[derive(Debug)]
pub struct Lib {
    load: Load,
    run: Run,
    free: Free,
    /// Never closed: libtorch does not survive being unloaded.
    _lib: ManuallyDrop<Library>,
}

/// An error message's buffer, and what the library wrote into it.
struct ErrBuf([c_char; 2048]);

impl ErrBuf {
    fn new() -> Self {
        Self([0; 2048])
    }

    fn message(&mut self) -> String {
        let [.., last] = &mut self.0;
        *last = 0;
        // SAFETY: the buffer ends in a NUL.
        let s = unsafe { CStr::from_ptr(self.0.as_ptr()) }.to_string_lossy();
        if s.is_empty() {
            "no message".into()
        } else {
            s.into_owned()
        }
    }
}

impl Lib {
    /// Open the library: the file [`LIB_ENV`] names, else the one in the
    /// model's directory, else the system's.
    ///
    /// # Errors
    ///
    /// It does not open, or is not this interface.
    pub fn open(model_dir: &Path) -> Result<Arc<Self>, String> {
        let name = libloading::library_filename("sts2_aoti");
        let beside = model_dir.join(&name);
        let path = match std::env::var_os(LIB_ENV) {
            Some(p) if !p.is_empty() => p,
            // A path with a separator: the loader does not search for it.
            _ if beside.is_file() => {
                std::path::absolute(&beside).map_or_else(|_| beside.into(), Into::into)
            }
            _ => name,
        };
        Self::open_file(Path::new(&path))
    }

    /// Open the library at `path` (a bare name: where the system has it).
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub fn open_file(path: &Path) -> Result<Arc<Self>, String> {
        let at = |e: libloading::Error| format!("{}: {e} (see {LIB_ENV})", path.display());
        // SAFETY: the library's initializers are libtorch's.
        let lib = ManuallyDrop::new(unsafe { Library::new(path) }.map_err(at)?);
        // SAFETY: the functions have these types in `sts2_aoti_runner.h`, and
        // the library stays open.
        unsafe {
            Ok(Arc::new(Self {
                load: *lib.get::<Load>(b"sts2_aoti_load\0").map_err(at)?,
                run: *lib.get::<Run>(b"sts2_aoti_run\0").map_err(at)?,
                free: *lib.get::<Free>(b"sts2_aoti_free\0").map_err(at)?,
                _lib: lib,
            }))
        }
    }
}

/// A tensor the C interface can be pointed at: its description, which holds
/// for as long as its buffer is not reallocated.
#[derive(Debug)]
pub struct Shape {
    dtype: i32,
    shape: Box<[i64]>,
}

impl Shape {
    pub fn of(t: &Spec) -> Self {
        Self {
            dtype: t.dtype as i32,
            shape: t.shape.iter().map(|&n| n as i64).collect(),
        }
    }

    fn desc(&self, data: &mut Data) -> Desc {
        Desc {
            data: data.ptr(),
            dtype: self.dtype,
            ndim: self.shape.len() as i32,
            shape: self.shape.as_ptr(),
        }
    }
}

/// A loaded package.
#[derive(Debug)]
pub struct Package {
    lib: Arc<Lib>,
    handle: *mut Opaque,
    inputs: Vec<Desc>,
    outputs: Vec<Desc>,
}

// SAFETY: the handle is used by one thread at a time (`run` and `drop` take
// `&mut`), which the interface allows from any thread. The descriptions point
// only at the buffers of the call in progress.
unsafe impl Send for Package {}

impl Package {
    /// Load the package at `path` on GPU `device`, or the CPU (negative).
    ///
    /// # Errors
    ///
    /// What the library says.
    pub fn load(lib: &Arc<Lib>, path: &Path, device: i32) -> Result<Self, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let c_path =
            CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| at(e.to_string()))?;
        let mut err = ErrBuf::new();
        // SAFETY: both strings outlive the call, and the length is the buffer's.
        let handle =
            unsafe { (lib.load)(c_path.as_ptr(), device, err.0.as_mut_ptr(), err.0.len()) };
        if handle.is_null() {
            return Err(at(err.message()));
        }
        Ok(Self {
            lib: Arc::clone(lib),
            handle,
            inputs: Vec::new(),
            outputs: Vec::new(),
        })
    }

    /// Run the model over `inputs`, in the package's order, into `outputs`.
    ///
    /// # Errors
    ///
    /// What the library says.
    pub fn run<'a>(
        &mut self,
        inputs: impl Iterator<Item = (&'a Shape, &'a mut Data)>,
        outputs: impl Iterator<Item = (&'a Shape, &'a mut Data)>,
    ) -> Result<(), String> {
        self.inputs.clear();
        self.inputs.extend(inputs.map(|(s, d)| s.desc(d)));
        self.outputs.clear();
        self.outputs.extend(outputs.map(|(s, d)| s.desc(d)));
        let mut err = ErrBuf::new();
        // SAFETY: every description is a live buffer of its shape and type
        // (the caller's borrows last through the call), and the library
        // writes the outputs only, whose buffers are borrowed mutably.
        let rc = unsafe {
            (self.lib.run)(
                self.handle,
                self.inputs.as_ptr(),
                self.inputs.len() as i32,
                self.outputs.as_mut_ptr(),
                self.outputs.len() as i32,
                err.0.as_mut_ptr(),
                err.0.len(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("{} (code {rc})", err.message()))
        }
    }
}

impl Drop for Package {
    fn drop(&mut self) {
        // SAFETY: the handle came from `load` and is freed once.
        unsafe { (self.lib.free)(self.handle) }
    }
}

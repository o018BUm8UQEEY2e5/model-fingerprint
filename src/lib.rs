//! Fingerprint GGUF and safetensors model files.
//!
//! A model "fingerprint" is a stable, content-derived identifier for the
//! weights. It is robust to renames, re-packaging and metadata edits (chat
//! template, file name, etc.) but changes if the actual tensor data changes.
//!
//! This is a Rust port of the `model-fingerprint` CLI (PyPI 0.1.1) preserving
//! its hashes and output byte-for-byte:
//!
//!  1. Detect the file format and parse its header:
//!     - GGUF: header magic, version, metadata KV store, tensor info table.
//!     - safetensors: u64 header length + JSON header (dtype/shape/data_offsets).
//!  2. For every tensor we hash (dimensions, dtype, raw bytes) and feed the
//!     per-tensor digests into a final Merkle-style hash. That final digest is
//!     the model fingerprint. Digests are sorted first so the result is
//!     independent of tensor ordering within the file. Tensor names are
//!     ignored by default so that differently-named but otherwise identical
//!     weights (e.g. Hugging Face vs GGUF naming) hash the same.
//!  3. A secondary "metadata fingerprint" is computed over the parsed metadata
//!     KV store, useful for detecting config/tokenizer changes without
//!     re-hashing gigabytes of weights.
//!
//! Tensor byte ranges for GGUF are derived from llama.cpp's per-type block
//! layouts, so hashing captures exactly the model weights (not file padding)
//! and is independent of tensor ordering within the file.

mod json;

use json::Js;
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const VERSION: &str = "0.1.1";

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
const CHUNK: usize = 1 << 20; // 1 MiB, mirrors model-fingerprint

const VALUE_UINT8: u32 = 0;
const VALUE_INT8: u32 = 1;
const VALUE_UINT16: u32 = 2;
const VALUE_INT16: u32 = 3;
const VALUE_UINT32: u32 = 4;
const VALUE_INT32: u32 = 5;
const VALUE_FLOAT32: u32 = 6;
const VALUE_BOOL: u32 = 7;
const VALUE_STRING: u32 = 8;
const VALUE_ARRAY: u32 = 9;

const GGML_TYPE_NAMES: &[(u32, &str)] = &[
    (0, "F32"),
    (1, "F16"),
    (2, "Q4_0"),
    (3, "Q4_1"),
    (6, "Q5_0"),
    (7, "Q5_1"),
    (8, "Q8_0"),
    (9, "Q8_1"),
    (10, "Q2_K"),
    (11, "Q3_K"),
    (12, "Q4_K"),
    (13, "Q5_K"),
    (14, "Q6_K"),
    (15, "Q8_K"),
    (16, "IQ2_XXS"),
    (17, "IQ2_XS"),
    (18, "IQ3_XXS"),
    (19, "IQ1_S"),
    (20, "IQ4_NL"),
    (21, "IQ3_S"),
    (22, "IQ2_S"),
    (23, "IQ4_XS"),
    (24, "I8"),
    (25, "I16"),
    (26, "I32"),
    (27, "I64"),
    (28, "F64"),
    (29, "IQ1_M"),
    (30, "BF16"),
    (31, "Q4_K_S"),
    (32, "Q2_K_S"),
    (34, "TQ1_0"),
    (35, "TQ2_0"),
];

const GGUF_FILE_TYPES: &[(i64, &str)] = &[
    (0, "ALL_F32"),
    (1, "MOSTLY_F16"),
    (2, "MOSTLY_Q4_0"),
    (3, "MOSTLY_Q4_1"),
    (7, "MOSTLY_Q8_0"),
    (8, "MOSTLY_Q5_0"),
    (9, "MOSTLY_Q5_1"),
    (10, "MOSTLY_Q2_K"),
    (11, "MOSTLY_Q3_K_S"),
    (12, "MOSTLY_Q3_K_M"),
    (13, "MOSTLY_Q3_K_L"),
    (14, "MOSTLY_Q4_K_S"),
    (15, "MOSTLY_Q4_K_M"),
    (16, "MOSTLY_Q5_K_S"),
    (17, "MOSTLY_Q5_K_M"),
    (18, "MOSTLY_Q6_K"),
    (19, "MOSTLY_IQ2_XXS"),
    (20, "MOSTLY_IQ2_XS"),
    (21, "MOSTLY_Q2_K_S"),
    (22, "MOSTLY_IQ3_XS"),
    (23, "MOSTLY_IQ3_XXS"),
    (24, "MOSTLY_IQ1_S"),
    (25, "MOSTLY_IQ4_NL"),
    (26, "MOSTLY_IQ3_S"),
    (27, "MOSTLY_IQ3_M"),
    (28, "MOSTLY_IQ2_S"),
    (29, "MOSTLY_IQ2_M"),
    (30, "MOSTLY_IQ4_XS"),
    (31, "MOSTLY_IQ1_M"),
    (32, "MOSTLY_BF16"),
];

/// ggml type index -> (block_size, bytes_per_block), used to compute the exact
/// unpadded byte size of a tensor (nblocks * bytes_per_block), so hashing
/// ignores inter-tensor alignment padding and is independent of block ordering
/// and repacking. Values follow llama.cpp ggml (GGML_TYPE_SIZE/BLCK_SIZE).
/// Unknown types fall back to the offset-derived size.
const GGML_TYPE_LAYOUTS: &[(u32, u64, u64)] = &[
    (0, 1, 4),
    (1, 1, 2),
    (2, 32, 18),
    (3, 32, 20),
    (6, 32, 22),
    (7, 32, 24),
    (8, 32, 34),
    (9, 32, 36),
    (10, 256, 84),
    (11, 256, 110),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (15, 256, 258),
    (16, 256, 66),
    (17, 256, 74),
    (18, 256, 74),
    (19, 256, 50),
    (20, 32, 18),
    (21, 256, 90),
    (22, 256, 82),
    (23, 256, 138),
    (24, 1, 1),
    (25, 1, 2),
    (26, 1, 4),
    (27, 1, 8),
    (28, 1, 8),
    (30, 1, 2),
    (31, 256, 144),
    (32, 256, 84),
];

#[derive(Debug)]
pub struct ModelError(String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

macro_rules! err {
    ($($t:tt)*) => {
        return Err(ModelError(format!($($t)*)))
    };
}

fn ggml_type_name(idx: u32) -> String {
    GGML_TYPE_NAMES
        .iter()
        .find(|(t, _)| *t == idx)
        .map(|(_, n)| (*n).to_string())
        .unwrap_or_else(|| format!("type_{idx}"))
}

fn quant_label(ft: &Js) -> Option<String> {
    let ft = match ft {
        Js::Int(i) => *i,
        _ => return None,
    };
    GGUF_FILE_TYPES
        .iter()
        .find(|(t, _)| *t == ft)
        .map(|(_, n)| (*n).to_string())
        .or_else(|| Some(format!("type_{ft}")))
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: String,
    pub offset: u64,
    pub nbytes: u64,
    pub ggml_type: Option<u32>,
}

pub struct Model {
    pub format: &'static str,
    pub tensors: Vec<TensorInfo>,
    pub metadata: Js,
    pub data_start: u64,
    pub file_size: u64,
    pub path: String,
    pub version: Option<u32>,
    pub alignment: u64,
}

impl Model {
    fn metadata_value(&self, key: &str) -> Option<&Js> {
        match &self.metadata {
            Js::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct FileReader {
    f: File,
    file_size: u64,
    pos: u64,
}

impl FileReader {
    fn open(path: &Path) -> Result<Self, ModelError> {
        let f = File::open(path).map_err(|e| ModelError(format!("{e}")))?;
        let file_size = f.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            f,
            file_size,
            pos: 0,
        })
    }

    fn read_n(&mut self, n: u64) -> Result<Vec<u8>, ModelError> {
        let avail = self.file_size.saturating_sub(self.pos);
        let to_read = n.min(avail) as usize;
        let mut buf = vec![0u8; to_read];
        self.f
            .read_exact(&mut buf)
            .map_err(|e| ModelError(format!("{e}")))?;
        self.pos += to_read as u64;
        if to_read as u64 != n {
            err!(
                "unexpected EOF at offset {} (wanted {n} bytes)",
                self.pos - to_read as u64
            );
        }
        Ok(buf)
    }

    fn read_u32(&mut self) -> Result<u32, ModelError> {
        let b = self.read_n(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, ModelError> {
        let b = self.read_n(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_string(&mut self, version: u32) -> Result<String, ModelError> {
        let n = if version == 1 {
            self.read_u32()? as u64
        } else {
            self.read_u64()?
        };
        let raw = self.read_n(n)?;
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    fn seek_abs(&mut self, pos: u64) -> Result<(), ModelError> {
        self.f
            .seek(SeekFrom::Start(pos))
            .map_err(|e| ModelError(format!("{e}")))?;
        self.pos = pos;
        Ok(())
    }
}

fn align_to(n: u64, a: u64) -> u64 {
    if a == 0 {
        return n;
    }
    n.div_ceil(a) * a
}

fn as_int(v: &Js) -> Option<i64> {
    match v {
        Js::Int(i) => Some(*i),
        Js::Float(f) => Some(*f as i64),
        Js::Bool(b) => Some(*b as i64),
        Js::Str(s) => s.parse::<i64>().ok(),
        _ => None,
    }
}

fn read_value(r: &mut FileReader, version: u32, vtype: u32) -> Result<Js, ModelError> {
    match vtype {
        VALUE_UINT8 => Ok(Js::Int(r.read_n(1)?[0] as i64)),
        VALUE_INT8 => Ok(Js::Int(r.read_n(1)?[0] as i8 as i64)),
        VALUE_UINT16 => Ok(Js::Int(
            u16::from_le_bytes(r.read_n(2)?.try_into().unwrap()) as i64,
        )),
        VALUE_INT16 => Ok(Js::Int(
            i16::from_le_bytes(r.read_n(2)?.try_into().unwrap()) as i64,
        )),
        VALUE_UINT32 => Ok(Js::Int(
            u32::from_le_bytes(r.read_n(4)?.try_into().unwrap()) as i64,
        )),
        VALUE_INT32 => Ok(Js::Int(
            i32::from_le_bytes(r.read_n(4)?.try_into().unwrap()) as i64,
        )),
        VALUE_FLOAT32 => Ok(Js::Float(
            f32::from_le_bytes(r.read_n(4)?.try_into().unwrap()) as f64,
        )),
        VALUE_BOOL => Ok(Js::Bool(r.read_n(1)?[0] != 0)),
        VALUE_STRING => Ok(Js::Str(r.read_string(version)?)),
        VALUE_ARRAY => {
            let sub = r.read_u32()?;
            let count = r.read_u64()?;
            read_array(r, version, sub, count)
        }
        _ => err!("unknown metadata value type {vtype}"),
    }
}

fn read_array(r: &mut FileReader, version: u32, sub: u32, count: u64) -> Result<Js, ModelError> {
    let mut items = Vec::new();
    if count == 0 {
        return Ok(Js::Arr(items));
    }
    match sub {
        VALUE_UINT8 => {
            for b in r.read_n(count)? {
                items.push(Js::Int(b as i64));
            }
        }
        VALUE_INT8 => {
            for b in r.read_n(count)? {
                items.push(Js::Int(b as i8 as i64));
            }
        }
        VALUE_UINT16 => {
            let raw = r.read_n(2 * count)?;
            for c in raw.chunks_exact(2) {
                items.push(Js::Int(u16::from_le_bytes(c.try_into().unwrap()) as i64));
            }
        }
        VALUE_INT16 => {
            let raw = r.read_n(2 * count)?;
            for c in raw.chunks_exact(2) {
                items.push(Js::Int(i16::from_le_bytes(c.try_into().unwrap()) as i64));
            }
        }
        VALUE_UINT32 => {
            let raw = r.read_n(4 * count)?;
            for c in raw.chunks_exact(4) {
                items.push(Js::Int(u32::from_le_bytes(c.try_into().unwrap()) as i64));
            }
        }
        VALUE_INT32 => {
            let raw = r.read_n(4 * count)?;
            for c in raw.chunks_exact(4) {
                items.push(Js::Int(i32::from_le_bytes(c.try_into().unwrap()) as i64));
            }
        }
        VALUE_FLOAT32 => {
            let raw = r.read_n(4 * count)?;
            for c in raw.chunks_exact(4) {
                items.push(Js::Float(f32::from_le_bytes(c.try_into().unwrap()) as f64));
            }
        }
        VALUE_BOOL => {
            for b in r.read_n(count)? {
                items.push(Js::Bool(b != 0));
            }
        }
        VALUE_STRING => {
            for _ in 0..count {
                items.push(Js::Str(r.read_string(version)?));
            }
        }
        VALUE_ARRAY => err!("nested arrays are not supported"),
        _ => err!("unknown array element type {sub}"),
    }
    Ok(Js::Arr(items))
}

fn parse_gguf(r: &mut FileReader) -> Result<Model, ModelError> {
    let magic = r.read_u32()?;
    if magic != GGUF_MAGIC {
        err!("not a GGUF file (bad magic)");
    }
    let version = r.read_u32()?;
    if !(1..=3).contains(&version) {
        err!("unsupported GGUF version {version}");
    }
    let tensor_count = r.read_u64()?;
    let kv_count = r.read_u64()?;

    let mut metadata = Vec::new();
    let mut alignment: i64 = 32;
    for _ in 0..kv_count {
        let key = r.read_string(version)?;
        let vtype = r.read_u32()?;
        let value = read_value(r, version, vtype)?;
        if key == "general.alignment" {
            if let Some(a) = as_int(&value) {
                alignment = a;
            }
        }
        metadata.push((key, value));
    }

    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let name = r.read_string(version)?;
        let n_dims = r.read_u32()?;
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.read_u64()?);
        }
        let ggml_type = r.read_u32()?;
        let offset = if version == 1 {
            r.read_u32()? as u64
        } else {
            r.read_u64()?
        };
        tensors.push(TensorInfo {
            name,
            dims,
            dtype: ggml_type_name(ggml_type),
            offset,
            nbytes: 0,
            ggml_type: Some(ggml_type),
        });
    }

    let header_end = r.pos;
    if alignment <= 0 {
        err!("invalid general.alignment value");
    }
    let alignment = alignment as u64;
    let data_start = align_to(header_end, alignment);

    tensors.sort_by_key(|t| t.offset);
    let data_end = r.file_size - data_start;
    for i in 0..tensors.len() {
        let nxt = tensors.get(i + 1).map(|t| t.offset).unwrap_or(data_end);
        if nxt < tensors[i].offset {
            err!("tensor offsets are not contiguous/sorted");
        }
        let avail = nxt - tensors[i].offset;
        let exact = ggml_nbytes(tensors[i].ggml_type.unwrap_or(0), &tensors[i].dims);
        if let Some(e) = exact {
            if e > 0 && e <= avail && avail - e < alignment {
                tensors[i].nbytes = e;
                continue;
            }
        }
        tensors[i].nbytes = avail;
    }

    Ok(Model {
        format: "gguf",
        tensors,
        metadata: Js::Obj(metadata),
        data_start,
        file_size: r.file_size,
        path: String::new(),
        version: Some(version),
        alignment,
    })
}

fn ggml_nbytes(ggml_type: u32, dims: &[u64]) -> Option<u64> {
    let (_, blck, per) = GGML_TYPE_LAYOUTS.iter().find(|(t, _, _)| *t == ggml_type)?;
    let mut ne: u128 = 1;
    for d in dims {
        ne = ne.checked_mul(*d as u128)?;
    }
    let nbytes = ne.div_ceil(*blck as u128) * *per as u128;
    u64::try_from(nbytes).ok()
}

fn number_as_i64(v: &Js) -> Result<i64, ModelError> {
    match v {
        Js::Int(i) => Ok(*i),
        Js::Float(f) => Ok(*f as i64),
        _ => err!("invalid tensor info"),
    }
}

fn parse_safetensors(r: &mut FileReader) -> Result<Model, ModelError> {
    if r.file_size < 8 {
        err!("file too small to be safetensors");
    }
    let n = r.read_u64()?;
    if n > r.file_size - 8 {
        err!("safetensors header length exceeds file size");
    }
    let raw = r.read_n(n)?;
    let text = String::from_utf8_lossy(&raw);
    let header =
        json::parse(&text).map_err(|e| ModelError(format!("invalid safetensors header: {e}")))?;
    let header = match &header {
        Js::Obj(_) => header,
        _ => err!("safetensors header is not a JSON object"),
    };

    let metadata = match &header {
        Js::Obj(pairs) => pairs
            .iter()
            .find(|(k, _)| k == "__metadata__")
            .map(|(_, v)| v.clone())
            .filter(|v| matches!(v, Js::Obj(_)))
            .unwrap_or(Js::Obj(Vec::new())),
        _ => Js::Obj(Vec::new()),
    };

    let data_start = r.pos;
    let mut tensors = Vec::new();
    if let Js::Obj(pairs) = &header {
        for (name, info) in pairs {
            if name == "__metadata__" {
                continue;
            }
            let info = match info {
                Js::Obj(_) => info,
                _ => err!("invalid tensor info for {name}"),
            };
            let dtype = match info {
                Js::Obj(p) => p
                    .iter()
                    .find(|(k, _)| k == "dtype")
                    .and_then(|(_, v)| match v {
                        Js::Str(s) => Some(s.clone()),
                        _ => None,
                    }),
                _ => None,
            }
            .ok_or_else(|| ModelError(format!("invalid tensor info for {name}")))?;
            let (shape, offsets) = match info {
                Js::Obj(p) => {
                    let shape = p.iter().find(|(k, _)| k == "shape").map(|(_, v)| v);
                    let data_offsets = p.iter().find(|(k, _)| k == "data_offsets").map(|(_, v)| v);
                    (shape, data_offsets)
                }
                _ => (None, None),
            };
            let dims = match shape {
                Some(Js::Arr(items)) => items
                    .iter()
                    .map(number_as_i64)
                    .map(|d| d.map(|d| d as u64))
                    .collect::<Result<Vec<u64>, _>>()?,
                _ => err!("invalid tensor info for {name}"),
            };
            let offsets = match offsets {
                Some(Js::Arr(items)) if items.len() >= 2 => items,
                _ => err!("invalid tensor info for {name}"),
            };
            let begin = number_as_i64(&offsets[0])?;
            let end = number_as_i64(&offsets[1])?;
            if begin < 0 || end < begin {
                err!("invalid data_offsets for tensor {name}");
            }
            if data_start + end as u64 > r.file_size {
                err!("tensor {name} extends past end of file");
            }
            tensors.push(TensorInfo {
                name: name.clone(),
                dims,
                dtype,
                offset: begin as u64,
                nbytes: (end - begin) as u64,
                ggml_type: None,
            });
        }
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Model {
        format: "safetensors",
        tensors,
        metadata,
        data_start,
        file_size: r.file_size,
        path: String::new(),
        version: None,
        alignment: 0,
    })
}

fn parse_detect(r: &mut FileReader) -> Result<Model, ModelError> {
    let mut head = [0u8; 4];
    let got =
        r.f.read(&mut head)
            .map_err(|e| ModelError(format!("{e}")))?;
    r.seek_abs(0)?;
    if got == 4 && head == *b"GGUF" {
        return parse_gguf(r);
    }
    parse_safetensors(r)
}

fn tensor_digest(
    reader: &mut FileReader,
    t: &TensorInfo,
    data_start: u64,
    include_names: bool,
) -> Result<Vec<u8>, ModelError> {
    let mut h = Sha256::new();
    if include_names {
        h.update(t.name.as_bytes());
    }
    for d in &t.dims {
        h.update(d.to_le_bytes());
    }
    h.update(t.dtype.as_bytes());

    reader.seek_abs(data_start + t.offset)?;
    let mut remaining = t.nbytes;
    let mut buf = vec![0u8; CHUNK];
    while remaining > 0 {
        let want = remaining.min(CHUNK as u64) as usize;
        let mut got = 0;
        while got < want {
            let n = reader
                .f
                .read(&mut buf[got..want])
                .map_err(|e| ModelError(format!("{e}")))?;
            if n == 0 {
                err!(
                    "unexpected EOF reading tensor {:?} ({} bytes short)",
                    t.name,
                    remaining - got as u64
                );
            }
            got += n;
        }
        h.update(&buf[..want]);
        remaining -= want as u64;
    }
    Ok(h.finalize().to_vec())
}

fn fingerprint(
    model: &Model,
    reader: &mut FileReader,
    include_names: bool,
) -> Result<String, ModelError> {
    let mut per_tensor: Vec<Vec<u8>> = Vec::with_capacity(model.tensors.len());
    for t in &model.tensors {
        per_tensor.push(tensor_digest(reader, t, model.data_start, include_names)?);
    }
    per_tensor.sort();
    let mut final_h = Sha256::new();
    for d in &per_tensor {
        final_h.update(d);
    }
    Ok(hex(&final_h.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Full content fingerprint of `path` (Merkle-style hash over every tensor's
/// raw bytes), honoring `include_names`.
pub fn content_fingerprint(path: &Path, include_names: bool) -> Result<String, ModelError> {
    let mut r = FileReader::open(path)?;
    let model = parse_detect(&mut r)?;
    fingerprint(&model, &mut r, include_names)
}

/// Fingerprint over the parsed metadata KV store only.
pub fn metadata_fingerprint(path: &Path) -> Result<String, ModelError> {
    let mut r = FileReader::open(path)?;
    let model = parse_detect(&mut r)?;
    Ok(metadata_fp(&model))
}

fn metadata_fp(model: &Model) -> String {
    let mut pairs: Vec<&(String, Js)> = match &model.metadata {
        Js::Obj(p) => p.iter().collect(),
        _ => Vec::new(),
    };
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut h = Sha256::new();
    for (key, value) in pairs {
        h.update(key.as_bytes());
        let payload = json::dumps(value, true);
        h.update((payload.len() as u64).to_le_bytes());
        h.update(payload.as_bytes());
    }
    hex(&h.finalize())
}

fn total_parameters(model: &Model) -> u64 {
    let mut total: u128 = 0;
    for t in &model.tensors {
        let mut n: u128 = 1;
        for d in &t.dims {
            n *= *d as u128;
        }
        total += n;
    }
    total.min(u64::MAX as u128) as u64
}

fn dtype_profile(model: &Model) -> Vec<(String, u64)> {
    let mut profile: Vec<(String, u64)> = Vec::new();
    for t in &model.tensors {
        match profile.iter_mut().find(|(d, _)| *d == t.dtype) {
            Some((_, n)) => *n += 1,
            None => profile.push((t.dtype.clone(), 1)),
        }
    }
    profile
}

fn resolve_vocab_size(model: &Model) -> Option<i64> {
    if let Some(Js::Str(arch)) = model.metadata_value("general.architecture") {
        if let Some(v) = model.metadata_value(&format!("{arch}.vocab_size")) {
            if let Some(n) = as_int(v) {
                return Some(n);
            }
        }
    }
    match model.metadata_value("tokenizer.ggml.tokens") {
        Some(Js::Arr(items)) => Some(items.len() as i64),
        _ => None,
    }
}

/// Human-readable summary of a fingerprint run, mirroring the reference CLI.
pub struct Summary {
    pub format: &'static str,
    pub file: String,
    pub gguf_version: Option<u32>,
    pub file_size: u64,
    pub tensor_count: usize,
    pub total_parameters: u64,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub quantization: Option<String>,
    pub dtype_profile: Vec<(String, u64)>,
    pub vocab_size: Option<i64>,
    pub content_fingerprint: String,
    pub metadata_fingerprint: String,
}

fn string_meta(model: &Model, key: &str) -> Option<String> {
    match model.metadata_value(key) {
        Some(Js::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

/// Fingerprint `path` and build a [`Summary`]; `content_fp` is "(skipped)"
/// when `metadata_only` is set.
pub fn analyze(
    path: &str,
    include_names: bool,
    metadata_only: bool,
) -> Result<Summary, ModelError> {
    let p = Path::new(path);
    let mut r = FileReader::open(p)?;
    let model = parse_detect(&mut r)?;

    let content_fp = if metadata_only {
        "(skipped)".to_string()
    } else {
        fingerprint(&model, &mut r, include_names)?
    };
    let meta_fp = metadata_fp(&model);

    let (quantization, vocab_size) = if model.format == "gguf" {
        let quant = model
            .metadata_value("general.file_type")
            .and_then(quant_label);
        let vocab = resolve_vocab_size(&model);
        (quant, vocab)
    } else {
        (None, None)
    };

    Ok(Summary {
        format: model.format,
        file: path.to_string(),
        gguf_version: model.version,
        file_size: model.file_size,
        tensor_count: model.tensors.len(),
        total_parameters: total_parameters(&model),
        architecture: string_meta(&model, "general.architecture"),
        name: string_meta(&model, "general.name").or_else(|| string_meta(&model, "_name_or_path")),
        quantization,
        dtype_profile: dtype_profile(&model),
        vocab_size,
        content_fingerprint: content_fp,
        metadata_fingerprint: meta_fp,
    })
}

impl Summary {
    fn value(&self) -> Js {
        let mut pairs = vec![
            ("format".to_string(), Js::Str(self.format.to_string())),
            ("file".to_string(), Js::Str(self.file.clone())),
        ];
        pairs.push((
            "gguf_version".to_string(),
            self.gguf_version
                .map(|v| Js::Int(v as i64))
                .unwrap_or(Js::Null),
        ));
        pairs.push((
            "file_size_bytes".to_string(),
            Js::Int(self.file_size as i64),
        ));
        pairs.push((
            "tensor_count".to_string(),
            Js::Int(self.tensor_count as i64),
        ));
        pairs.push((
            "total_parameters".to_string(),
            Js::Int(self.total_parameters as i64),
        ));
        pairs.push((
            "architecture".to_string(),
            self.architecture.clone().map(Js::Str).unwrap_or(Js::Null),
        ));
        pairs.push((
            "name".to_string(),
            self.name.clone().map(Js::Str).unwrap_or(Js::Null),
        ));
        pairs.push((
            "quantization".to_string(),
            self.quantization.clone().map(Js::Str).unwrap_or(Js::Null),
        ));
        let profile: Vec<(String, Js)> = self
            .dtype_profile
            .iter()
            .map(|(k, n)| (k.clone(), Js::Int(*n as i64)))
            .collect();
        pairs.push(("dtype_profile".to_string(), Js::Obj(profile)));
        pairs.push((
            "vocab_size".to_string(),
            self.vocab_size.map(Js::Int).unwrap_or(Js::Null),
        ));
        pairs.push((
            "content_fingerprint".to_string(),
            Js::Str(self.content_fingerprint.clone()),
        ));
        pairs.push((
            "metadata_fingerprint".to_string(),
            Js::Str(self.metadata_fingerprint.clone()),
        ));
        Js::Obj(pairs)
    }

    /// Python `json.dumps(summary, indent=2)`.
    pub fn to_json(&self) -> String {
        json::dumps_pretty(&self.value())
    }

    /// The `{:<20}` text layout of the reference CLI, with `{:,}` grouping on
    /// numbers.
    pub fn to_text(&self) -> String {
        let comma = |n: u64| group_thousands(n);
        format!(
            "Format              : {}\n\
             Content fingerprint : {}\n\
             Metadata fingerprint: {}\n\
             Architecture        : {}\n\
             Model name          : {}\n\
             Tensors             : {}\n\
             Parameters          : {}\n\
             Quantization        : {}\n\
             Dtype profile       : {}\n\
             File size           : {} bytes\n",
            self.format,
            self.content_fingerprint,
            self.metadata_fingerprint,
            self.architecture.as_deref().unwrap_or("None"),
            self.name.as_deref().unwrap_or("None"),
            self.tensor_count,
            comma(self.total_parameters),
            self.quantization.as_deref().unwrap_or("None"),
            Js::Obj(
                self.dtype_profile
                    .iter()
                    .map(|(k, n)| (k.clone(), Js::Int(*n as i64)))
                    .collect()
            ),
            comma(self.file_size),
        )
    }
}

fn group_thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    let bytes = s.as_bytes();
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(*b as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    fn fresh_dir(name: &str) -> std::path::PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("model-fp-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn align(n: u64, a: u64) -> u64 {
        n.div_ceil(a) * a
    }

    fn wstr(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// Byte-identical to the synthetic file `model_fingerprint.py` tests use
    /// (version 3, one u32 KV, one string KV, one string-array KV).
    fn write_synth_gguf(path: &str) {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        out.extend_from_slice(&5u64.to_le_bytes());
        wstr(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        wstr(&mut out, "llama");
        wstr(&mut out, "general.name");
        out.extend_from_slice(&8u32.to_le_bytes());
        wstr(&mut out, "synth");
        wstr(&mut out, "llama.block_count");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        wstr(&mut out, "general.file_type");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        wstr(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        wstr(&mut out, "a");
        wstr(&mut out, "bb");
        let header = out;

        let specs: [(&str, Vec<u64>, u32, u64); 3] = [
            ("blk.0.attn_q.weight", vec![4, 3], 1, 24),
            ("blk.0.ffn_norm.weight", vec![4], 0, 16),
            ("tok_embd.weight", vec![4, 2], 1, 16),
        ];
        let mut index: Vec<u8> = Vec::new();
        let mut offset = 0u64;
        for (name, dims, ggml_type, bytes_) in &specs {
            wstr(&mut index, name);
            index.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                index.extend_from_slice(&d.to_le_bytes());
            }
            index.extend_from_slice(&ggml_type.to_le_bytes());
            index.extend_from_slice(&offset.to_le_bytes());
            offset += align(*bytes_, 32);
        }
        let index = index;
        let data_start = align((header.len() + index.len()) as u64, 32);

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&header).unwrap();
        f.write_all(&index).unwrap();
        if data_start > (header.len() + index.len()) as u64 {
            let pad = vec![0u8; (data_start - (header.len() + index.len()) as u64) as usize];
            f.write_all(&pad).unwrap();
        }
        let mut cur = data_start;
        for (data, _) in [
            (&pattern(24, 1), 1u64),
            (&pattern(16, 2), 2u64),
            (&pattern(16, 3), 3u64),
        ] {
            let pad = align(cur, 32) - cur;
            if pad > 0 {
                f.write_all(&vec![0u8; pad as usize]).unwrap();
            }
            f.write_all(data).unwrap();
            cur = align(cur, 32) + data.len() as u64;
        }
        let end = align(cur, 32);
        if end > cur {
            f.write_all(&vec![0u8; (end - cur) as usize]).unwrap();
        }
    }

    fn write_synth_safetensors(path: &str) {
        let header = r#"{"__metadata__":{"format":"pt"},"blk.0.attn_q.weight":{"dtype":"F16","shape":[3,4],"data_offsets":[0,24]},"tok_embd.weight":{"dtype":"F32","shape":[4],"data_offsets":[24,40]}}"#;
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(&(0u8..24).collect::<Vec<u8>>()).unwrap();
        f.write_all(&(24u8..40).collect::<Vec<u8>>()).unwrap();
        f.write_all(&[0u8; 8]).unwrap();
    }

    const EXPECTED_GGUF: &str = "f90b457a55b3007f4aee87179ff9f69d50384d0806f946f1a6e07d3358467d49";
    const EXPECTED_GGUF_NAMES: &str =
        "d08418ce50c6705dedf5f29ccd2b857272ace298336307edb60b4776378f9c88";
    const EXPECTED_ST: &str = "792bea2a172875539d6cc79f74740637dac565b6c1a58c040dd6a2239b1a9d21";
    const EXPECTED_ST_NAMES: &str =
        "be9ea7d23199a71b370a941584e8b7a45b3ca0bfaa9ede13b2b24429c4199edb";
    const EXPECTED_GGUF_META: &str =
        "7ff25652a9c202a19bea5108f7a907af1e4059cb55acec631f2df0555d5ab359";
    const EXPECTED_ST_META: &str =
        "b88dbc24237375edca6d41c27882b4f098262dfc09b19fe748d30fce2755a11b";

    #[test]
    fn content_gguf_parity_offline() {
        let dir = fresh_dir("gguf");
        let path = dir.join("synth.gguf");
        let path = path.to_str().unwrap();
        write_synth_gguf(path);
        assert_eq!(
            content_fingerprint(Path::new(path), false).unwrap(),
            EXPECTED_GGUF
        );
        assert_eq!(
            content_fingerprint(Path::new(path), true).unwrap(),
            EXPECTED_GGUF_NAMES
        );
        assert_eq!(
            metadata_fingerprint(Path::new(path)).unwrap(),
            EXPECTED_GGUF_META
        );
    }

    #[test]
    fn content_safetensors_parity_offline() {
        let dir = fresh_dir("st");
        let path = dir.join("synth.safetensors");
        let path = path.to_str().unwrap();
        write_synth_safetensors(path);
        assert_eq!(
            content_fingerprint(Path::new(path), false).unwrap(),
            EXPECTED_ST
        );
        assert_eq!(
            content_fingerprint(Path::new(path), true).unwrap(),
            EXPECTED_ST_NAMES
        );
        assert_eq!(
            metadata_fingerprint(Path::new(path)).unwrap(),
            EXPECTED_ST_META
        );
    }

    #[test]
    fn summary_matches_reference() {
        let dir = fresh_dir("sum");
        let gguf = dir.join("synth.gguf");
        let gguf = gguf.to_str().unwrap();
        write_synth_gguf(gguf);
        let s = analyze(gguf, false, false).unwrap();
        assert_eq!(s.format, "gguf");
        assert_eq!(s.gguf_version, Some(3));
        assert_eq!(s.file_size, 512);
        assert_eq!(s.tensor_count, 3);
        assert_eq!(s.total_parameters, 24);
        assert_eq!(s.architecture.as_deref(), Some("llama"));
        assert_eq!(s.name.as_deref(), Some("synth"));
        assert_eq!(s.quantization.as_deref(), Some("MOSTLY_F16"));
        assert_eq!(s.vocab_size, Some(2));
        assert_eq!(
            s.dtype_profile,
            vec![("F16".to_string(), 2), ("F32".to_string(), 1)]
        );
        assert_eq!(s.content_fingerprint, EXPECTED_GGUF);
    }

    #[test]
    fn summary_text_layout() {
        let dir = fresh_dir("txt");
        let gguf = dir.join("synth.gguf");
        let gguf = gguf.to_str().unwrap();
        write_synth_gguf(gguf);
        let s = analyze(gguf, false, false).unwrap();
        let expected = "Format              : gguf\nContent fingerprint : f90b457a55b3007f4aee87179ff9f69d50384d0806f946f1a6e07d3358467d49\nMetadata fingerprint: 7ff25652a9c202a19bea5108f7a907af1e4059cb55acec631f2df0555d5ab359\nArchitecture        : llama\nModel name          : synth\nTensors             : 3\nParameters          : 24\nQuantization        : MOSTLY_F16\nDtype profile       : {'F16': 2, 'F32': 1}\nFile size           : 512 bytes\n";
        assert_eq!(s.to_text(), expected);
        let st = dir.join("synth.safetensors");
        let st = st.to_str().unwrap();
        write_synth_safetensors(st);
        let s = analyze(st, false, false).unwrap();
        let expected = "Format              : safetensors\nContent fingerprint : 792bea2a172875539d6cc79f74740637dac565b6c1a58c040dd6a2239b1a9d21\nMetadata fingerprint: b88dbc24237375edca6d41c27882b4f098262dfc09b19fe748d30fce2755a11b\nArchitecture        : None\nModel name          : None\nTensors             : 2\nParameters          : 16\nQuantization        : None\nDtype profile       : {'F16': 1, 'F32': 1}\nFile size           : 231 bytes\n";
        assert_eq!(s.to_text(), expected);
        let s = analyze(st, false, true).unwrap();
        assert_eq!(s.content_fingerprint, "(skipped)");
    }

    #[test]
    fn summary_json_layout() {
        let dir = fresh_dir("json");
        let st = dir.join("synth.safetensors");
        let st = st.to_str().unwrap();
        write_synth_safetensors(st);
        let s = analyze(st, false, false).unwrap();
        let expected = format!(
            "{{\n  \"format\": \"safetensors\",\n  \"file\": \"{st}\",\n  \"gguf_version\": null,\n  \"file_size_bytes\": 231,\n  \"tensor_count\": 2,\n  \"total_parameters\": 16,\n  \"architecture\": null,\n  \"name\": null,\n  \"quantization\": null,\n  \"dtype_profile\": {{\n    \"F16\": 1,\n    \"F32\": 1\n  }},\n  \"vocab_size\": null,\n  \"content_fingerprint\": \"792bea2a172875539d6cc79f74740637dac565b6c1a58c040dd6a2239b1a9d21\",\n  \"metadata_fingerprint\": \"b88dbc24237375edca6d41c27882b4f098262dfc09b19fe748d30fce2755a11b\"\n}}"
        );
        assert_eq!(s.to_json(), expected);
    }

    #[test]
    fn group_thousands_works() {
        assert_eq!(group_thousands(0), "0");
        assert_eq!(group_thousands(999), "999");
        assert_eq!(group_thousands(1000), "1,000");
        assert_eq!(group_thousands(1234567890), "1,234,567,890");
    }

    #[test]
    fn json_roundtrip_and_escaping() {
        let v = json::parse(r#"{"b":2,"a":[1,2.5,"x\n",true,null]}"#).unwrap();
        assert_eq!(
            json::dumps(&v, true),
            r#"{"a":[1,2.5,"x\n",true,null],"b":2}"#
        );
        assert_eq!(
            json::dumps(&Js::Str("hëllo".into()), false),
            r#""h\u00ebllo""#
        );
        assert_eq!(json::dumps(&Js::Float(1.0), false), "1.0");
        assert_eq!(json::dumps(&Js::Float(-0.0), false), "-0.0");
        assert_eq!(
            json::dumps(&Js::Str("quote\"back\\".into()), false),
            r#""quote\"back\\""#
        );
        let v = json::parse(r#""\u20ac""#).unwrap();
        assert_eq!(v, Js::Str("€".into()));
    }

    /// Cross-check hashes against the reference CLI when installed (skips
    /// silently otherwise), so a future model-fingerprint change is caught.
    #[test]
    fn parity_with_reference_live() {
        let dir = fresh_dir("live");
        let gguf = dir.join("synth.gguf");
        let st = dir.join("synth.safetensors");
        write_synth_gguf(gguf.to_str().unwrap());
        write_synth_safetensors(st.to_str().unwrap());

        let spec = std::env::var("MODEL_FINGERPRINT_BIN")
            .unwrap_or_else(|_| "uvx model-fingerprint".to_string());
        let mut parts = spec.split_whitespace();
        let program = parts.next().unwrap();
        let run = |path: &std::path::Path| -> Option<(String, String)> {
            let mut cmd = Command::new(program);
            cmd.args(parts.clone()).arg("--json").arg(path);
            let out = cmd.output().ok()?;
            if !out.status.success() {
                return None;
            }
            let text = String::from_utf8_lossy(&out.stdout);
            let v: serde_json::Value = serde_json::from_str(&text).ok()?;
            let content = v.get("content_fingerprint")?.as_str()?.to_string();
            let meta = v.get("metadata_fingerprint")?.as_str()?.to_string();
            Some((content, meta))
        };

        match run(&gguf) {
            Some((ref_c, ref_m)) => {
                assert_eq!(Some(ref_c), content_fingerprint(&gguf, false).ok());
                assert_eq!(Some(ref_m), metadata_fingerprint(&gguf).ok());
            }
            None => eprintln!("skipping live parity: model-fingerprint (uvx) unavailable"),
        }
        match run(&st) {
            Some((ref_c, ref_m)) => {
                assert_eq!(Some(ref_c), content_fingerprint(&st, false).ok());
                assert_eq!(Some(ref_m), metadata_fingerprint(&st).ok());
            }
            None => eprintln!("skipping live safetensors parity"),
        }
    }
}

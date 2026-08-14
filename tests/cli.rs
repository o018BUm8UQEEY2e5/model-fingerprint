use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_model-fingerprint")
}

fn fresh_dir(name: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "model-fp-cli-{name}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_in(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

fn align(n: u64, a: u64) -> u64 {
    n.div_ceil(a) * a
}

fn wstr(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_synth_gguf(dir: &std::path::Path) {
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
    let data_start = align((header.len() + index.len()) as u64, 32);

    let mut f = std::fs::File::create(dir.join("synth.gguf")).unwrap();
    f.write_all(&header).unwrap();
    f.write_all(&index).unwrap();
    if data_start > (header.len() + index.len()) as u64 {
        f.write_all(&vec![
            0u8;
            (data_start - (header.len() + index.len()) as u64)
                as usize
        ])
        .unwrap();
    }
    let pad = |f: &mut std::fs::File, cur: u64| {
        let n = align(cur, 32) - cur;
        if n > 0 {
            f.write_all(&vec![0u8; n as usize]).unwrap();
        }
    };
    let mut cur = data_start;
    for (i, len) in [24u64, 16, 16].iter().enumerate() {
        pad(&mut f, cur);
        f.write_all(
            &(0..*len)
                .map(|k| (1 + i as u64 + k) as u8)
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        cur = align(cur, 32) + len;
    }
    let end = align(cur, 32);
    if end > cur {
        f.write_all(&vec![0u8; (end - cur) as usize]).unwrap();
    }
}

fn write_synth_safetensors(dir: &std::path::Path) {
    let header = r#"{"__metadata__":{"format":"pt"},"blk.0.attn_q.weight":{"dtype":"F16","shape":[3,4],"data_offsets":[0,24]},"tok_embd.weight":{"dtype":"F32","shape":[4],"data_offsets":[24,40]}}"#;
    let mut f = std::fs::File::create(dir.join("synth.safetensors")).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(&(0u8..24).collect::<Vec<u8>>()).unwrap();
    f.write_all(&(24u8..40).collect::<Vec<u8>>()).unwrap();
    f.write_all(&[0u8; 8]).unwrap();
}

const TEXT_GGUF: &str = "Format              : gguf\n\
Content fingerprint : f90b457a55b3007f4aee87179ff9f69d50384d0806f946f1a6e07d3358467d49\n\
Metadata fingerprint: 7ff25652a9c202a19bea5108f7a907af1e4059cb55acec631f2df0555d5ab359\n\
Architecture        : llama\n\
Model name          : synth\n\
Tensors             : 3\n\
Parameters          : 24\n\
Quantization        : MOSTLY_F16\n\
Dtype profile       : {'F16': 2, 'F32': 1}\n\
File size           : 512 bytes\n";

const TEXT_GGUF_NAMES: &str = "Format              : gguf\n\
Content fingerprint : d08418ce50c6705dedf5f29ccd2b857272ace298336307edb60b4776378f9c88\n\
Metadata fingerprint: 7ff25652a9c202a19bea5108f7a907af1e4059cb55acec631f2df0555d5ab359\n\
Architecture        : llama\n\
Model name          : synth\n\
Tensors             : 3\n\
Parameters          : 24\n\
Quantization        : MOSTLY_F16\n\
Dtype profile       : {'F16': 2, 'F32': 1}\n\
File size           : 512 bytes\n";

const TEXT_ST: &str = "Format              : safetensors\n\
Content fingerprint : 792bea2a172875539d6cc79f74740637dac565b6c1a58c040dd6a2239b1a9d21\n\
Metadata fingerprint: b88dbc24237375edca6d41c27882b4f098262dfc09b19fe748d30fce2755a11b\n\
Architecture        : None\n\
Model name          : None\n\
Tensors             : 2\n\
Parameters          : 16\n\
Quantization        : None\n\
Dtype profile       : {'F16': 1, 'F32': 1}\n\
File size           : 231 bytes\n";

const TEXT_GGUF_META_ONLY: &str = "Format              : gguf\n\
Content fingerprint : (skipped)\n\
Metadata fingerprint: 7ff25652a9c202a19bea5108f7a907af1e4059cb55acec631f2df0555d5ab359\n\
Architecture        : llama\n\
Model name          : synth\n\
Tensors             : 3\n\
Parameters          : 24\n\
Quantization        : MOSTLY_F16\n\
Dtype profile       : {'F16': 2, 'F32': 1}\n\
File size           : 512 bytes\n";

const JSON_ST: &str = "{\n  \"format\": \"safetensors\",\n  \"file\": \"synth.safetensors\",\n  \"gguf_version\": null,\n  \"file_size_bytes\": 231,\n  \"tensor_count\": 2,\n  \"total_parameters\": 16,\n  \"architecture\": null,\n  \"name\": null,\n  \"quantization\": null,\n  \"dtype_profile\": {\n    \"F16\": 1,\n    \"F32\": 1\n  },\n  \"vocab_size\": null,\n  \"content_fingerprint\": \"792bea2a172875539d6cc79f74740637dac565b6c1a58c040dd6a2239b1a9d21\",\n  \"metadata_fingerprint\": \"b88dbc24237375edca6d41c27882b4f098262dfc09b19fe748d30fce2755a11b\"\n}\n";

const HELP: &str = "usage: model-fingerprint [-h] [--metadata-only] [--json] [--with-names] model\n\nFingerprint a GGUF or safetensors model file.\n\npositional arguments:\n  model            path to .gguf or .safetensors file\n\noptions:\n  -h, --help       show this help message and exit\n  --metadata-only  skip tensor hashing; fingerprint metadata only\n  --json           emit JSON\n  --with-names     include tensor names in the content fingerprint\n";

#[test]
fn text_output_gguf() {
    let dir = fresh_dir("text");
    write_synth_gguf(&dir);
    let out = run_in(&dir, &["synth.gguf"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), TEXT_GGUF);
    assert!(out.stderr.is_empty());
}

#[test]
fn text_output_with_names() {
    let dir = fresh_dir("names");
    write_synth_gguf(&dir);
    let out = run_in(&dir, &["--with-names", "synth.gguf"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), TEXT_GGUF_NAMES);
}

#[test]
fn text_output_safetensors() {
    let dir = fresh_dir("st");
    write_synth_safetensors(&dir);
    let out = run_in(&dir, &["synth.safetensors"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), TEXT_ST);
}

#[test]
fn json_output_safetensors() {
    let dir = fresh_dir("json");
    write_synth_safetensors(&dir);
    let out = run_in(&dir, &["--json", "synth.safetensors"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), JSON_ST);
}

#[test]
fn metadata_only() {
    let dir = fresh_dir("metaonly");
    write_synth_gguf(&dir);
    let out = run_in(&dir, &["--metadata-only", "synth.gguf"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), TEXT_GGUF_META_ONLY);
}

#[test]
fn help_flag() {
    let dir = fresh_dir("help");
    let out = run_in(&dir, &["-h"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), HELP);
    let out = run_in(&dir, &["--help"]);
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), HELP);
}

#[test]
fn missing_model_arg() {
    let dir = fresh_dir("noarg");
    let out = run_in(&dir, &[]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "usage: model-fingerprint [-h] [--metadata-only] [--json] [--with-names] model\n\
model-fingerprint: error: the following arguments are required: model\n"
    );
}

#[test]
fn file_not_found() {
    let dir = fresh_dir("missing");
    let out = run_in(&dir, &["nope.gguf"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "error: file not found: nope.gguf\n"
    );
}

#[test]
fn unrecognized_flag() {
    let dir = fresh_dir("badflag");
    let out = run_in(&dir, &["--bogus", "synth.gguf"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "usage: model-fingerprint [-h] [--metadata-only] [--json] [--with-names] model\n\
model-fingerprint: error: unrecognized arguments: --bogus\n"
    );
}

#[test]
fn unparseable_file() {
    let dir = fresh_dir("bad");
    std::fs::write(dir.join("junk.bin"), b"\x00\x01\x02\x03").unwrap();
    let out = run_in(&dir, &["junk.bin"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).starts_with("error: failed to parse junk.bin: "));
}

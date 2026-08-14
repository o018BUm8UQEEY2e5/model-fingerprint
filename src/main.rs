//! Command-line interface for `model-fingerprint`, mirroring the reference
//! argparse interface and output byte-for-byte.

use model_fingerprint::analyze;
use std::process::ExitCode;

const USAGE: &str = "usage: model-fingerprint [-h] [--metadata-only] [--json] [--with-names] model";

const HELP: &str = "usage: model-fingerprint [-h] [--metadata-only] [--json] [--with-names] model\n\nFingerprint a GGUF or safetensors model file.\n\npositional arguments:\n  model            path to .gguf or .safetensors file\n\noptions:\n  -h, --help       show this help message and exit\n  --metadata-only  skip tensor hashing; fingerprint metadata only\n  --json           emit JSON\n  --with-names     include tensor names in the content fingerprint\n";

struct Args {
    model: Option<String>,
    metadata_only: bool,
    json: bool,
    with_names: bool,
    error: Option<String>,
}

fn parse_args(argv: &[String]) -> Args {
    let mut args = Args {
        model: None,
        metadata_only: false,
        json: false,
        with_names: false,
        error: None,
    };
    let mut positionals = Vec::new();
    let mut extra = Vec::new();
    for a in argv {
        match a.as_str() {
            "--metadata-only" => args.metadata_only = true,
            "--json" => args.json = true,
            "--with-names" => args.with_names = true,
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            s if s.starts_with("--") || (s.starts_with('-') && s.len() > 1) => extra.push(s),
            s => positionals.push(s.to_string()),
        }
    }
    if !extra.is_empty() {
        args.error = Some(format!("unrecognized arguments: {}", extra.join(" ")));
        return args;
    }
    if positionals.len() > 1 {
        args.error = Some(format!(
            "unrecognized arguments: {}",
            positionals[1..].join(" ")
        ));
        return args;
    }
    args.model = positionals.into_iter().next();
    args
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = parse_args(&argv);

    if let Some(msg) = args.error {
        eprintln!("{USAGE}");
        eprintln!("model-fingerprint: error: {msg}");
        return ExitCode::from(2);
    }
    let model = match args.model {
        Some(m) => m,
        None => {
            eprintln!("{USAGE}");
            eprintln!("model-fingerprint: error: the following arguments are required: model");
            return ExitCode::from(2);
        }
    };

    if !std::path::Path::new(&model).is_file() {
        eprintln!("error: file not found: {model}");
        return ExitCode::from(2);
    }

    let summary = match analyze(&model, args.with_names, args.metadata_only) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to parse {model}: {e}");
            return ExitCode::from(1);
        }
    };

    if args.json {
        println!("{}", summary.to_json());
    } else {
        print!("{}", summary.to_text());
    }
    ExitCode::SUCCESS
}

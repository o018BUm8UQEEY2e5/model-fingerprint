//! Minimal JSON support with Python-compatible output conventions.
//!
//! `model-fingerprint` hashes and prints metadata the way Python's `json`
//! module does (compact `separators=(",", ":")` for the metadata fingerprint,
//! `indent=2` for `--json` output, `ensure_ascii=True` escaping everywhere),
//! so this module mirrors those rules instead of relying on a general-purpose
//! serializer.

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Js {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<Js>),
    Obj(Vec<(String, Js)>),
}

impl Js {
    /// Python `repr` of a float as `json.dumps` prints it. Uses the shortest
    /// round-tripping decimal (like Python's `repr(float)`); very large/small
    /// magnitudes are printed in full instead of scientific notation, which
    /// only diverges from Python beyond the range found in real metadata.
    fn float_text(f: f64) -> String {
        if f.is_nan() {
            return "NaN".to_string();
        }
        if f.is_infinite() {
            return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
        }
        let mut s = format!("{f}");
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            s.push_str(".0");
        }
        s
    }
}

/// Python `json.dumps(value, separators=(",", ":"))` with `ensure_ascii=True`
/// and optional key sorting - the byte form used by the metadata fingerprint.
pub fn dumps(v: &Js, sort_keys: bool) -> String {
    let mut out = String::new();
    write_value(v, sort_keys, &mut out);
    out
}

/// Python `json.dumps(value, indent=2)` (arrays expand onto their own lines;
/// empty containers stay inline). Used for the `--json` CLI output.
pub fn dumps_pretty(v: &Js) -> String {
    let mut out = String::new();
    write_pretty(v, 0, &mut out);
    out
}

fn write_value(v: &Js, sort_keys: bool, out: &mut String) {
    match v {
        Js::Null => out.push_str("null"),
        Js::Bool(true) => out.push_str("true"),
        Js::Bool(false) => out.push_str("false"),
        Js::Int(i) => out.push_str(&i.to_string()),
        Js::Float(f) => out.push_str(&Js::float_text(*f)),
        Js::Str(s) => write_escaped(s, out),
        Js::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, sort_keys, out);
            }
            out.push(']');
        }
        Js::Obj(pairs) => {
            let mut pairs: Vec<&(String, Js)> = pairs.iter().collect();
            if sort_keys {
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
            }
            out.push('{');
            for (i, (k, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_escaped(k, out);
                out.push(':');
                write_value(val, sort_keys, out);
            }
            out.push('}');
        }
    }
}

fn write_pretty(v: &Js, depth: usize, out: &mut String) {
    let indent = "  ";
    match v {
        Js::Obj(pairs) if !pairs.is_empty() => {
            out.push_str("{\n");
            for (i, (k, val)) in pairs.iter().enumerate() {
                out.push_str(&indent.repeat(depth + 1));
                write_escaped(k, out);
                out.push_str(": ");
                match val {
                    Js::Obj(_) | Js::Arr(_) if !container_empty(val) => {
                        write_pretty(val, depth + 1, out);
                    }
                    _ => write_value(val, false, out),
                }
                out.push_str(if i + 1 == pairs.len() { "\n" } else { ",\n" });
            }
            out.push_str(&indent.repeat(depth));
            out.push('}');
        }
        Js::Arr(items) if !items.is_empty() => {
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                out.push_str(&indent.repeat(depth + 1));
                write_pretty(item, depth + 1, out);
                out.push_str(if i + 1 == items.len() { "\n" } else { ",\n" });
            }
            out.push_str(&indent.repeat(depth));
            out.push(']');
        }
        other => write_value(other, false, out),
    }
}

fn container_empty(v: &Js) -> bool {
    match v {
        Js::Obj(p) => p.is_empty(),
        Js::Arr(a) => a.is_empty(),
        _ => false,
    }
}

/// Python `json.dumps` string escaping with `ensure_ascii=True`: control
/// characters and anything >= U+007F become `\uXXXX` (lowercase hex).
fn write_escaped(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) >= 0x7f => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse a UTF-8 JSON document (safetensors headers). Neglects duplicate-key
/// handling (later entries win is fine for our callers) and rejects trailing
/// garbage beyond a top-level value.
pub fn parse(text: &str) -> Result<Js, String> {
    let bytes = text.as_bytes();
    let mut p = Parser { b: bytes, i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i < bytes.len() {
        return Err("trailing data after JSON value".to_string());
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while let Some(&c) = self.b.get(self.i) {
            if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    fn value(&mut self) -> Result<Js, String> {
        self.ws();
        match self.b.get(self.i) {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Js::Str(self.string()?)),
            Some(b't') => self.literal("true", Js::Bool(true)),
            Some(b'f') => self.literal("false", Js::Bool(false)),
            Some(b'n') => self.literal("null", Js::Null),
            Some(_) => self.number(),
            None => Err("unexpected end of input".to_string()),
        }
    }

    fn literal(&mut self, word: &str, v: Js) -> Result<Js, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(format!("invalid literal at offset {}", self.i))
        }
    }

    fn object(&mut self) -> Result<Js, String> {
        self.i += 1; // '{'
        let mut pairs = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(Js::Obj(pairs));
        }
        loop {
            self.ws();
            if self.b.get(self.i) != Some(&b'"') {
                return Err(format!("expected string key at offset {}", self.i));
            }
            let k = self.string()?;
            self.ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(format!("expected ':' at offset {}", self.i));
            }
            self.i += 1;
            let v = self.value()?;
            pairs.push((k, v));
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Js::Obj(pairs));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.i)),
            }
        }
    }

    fn array(&mut self) -> Result<Js, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Ok(Js::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.b.get(self.i) {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b']') => {
                    self.i += 1;
                    return Ok(Js::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.i)),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // '"'
        let mut s = String::new();
        loop {
            match self.b.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(s);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let esc = *self
                        .b
                        .get(self.i)
                        .ok_or_else(|| "truncated escape".to_string())?;
                    self.i += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\x08'),
                        b'f' => s.push('\x0c'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) {
                                // surrogate pair: expect a low surrogate next
                                if self.b.get(self.i) == Some(&b'\\')
                                    && self.b.get(self.i + 1) == Some(&b'u')
                                {
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    if (0xDC00..0xE000).contains(&lo) {
                                        let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                        s.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
                                    } else {
                                        s.push('\u{FFFD}');
                                    }
                                } else {
                                    s.push('\u{FFFD}');
                                }
                            } else if (0xDC00..0xE000).contains(&hi) {
                                s.push('\u{FFFD}');
                            } else {
                                s.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                            }
                        }
                        _ => return Err(format!("invalid escape at offset {}", self.i - 2)),
                    }
                }
                Some(&c) if c >= 0x20 => {
                    let ch = char::from_u32(c as u32).unwrap_or('\u{FFFD}');
                    s.push(ch);
                    self.i += 1;
                }
                Some(_) => {
                    let start = self.i;
                    // Decode one UTF-8 sequence manually; invalid bytes become
                    // the replacement character like Python's errors="replace".
                    let n = utf8_len(self.b[self.i]);
                    let raw = &self.b[self.i..self.i + n];
                    match std::str::from_utf8(raw) {
                        Ok(chunk) => s.push_str(chunk),
                        Err(_) => s.push('\u{FFFD}'),
                    }
                    self.i = start + n;
                }
                None => return Err("unterminated string".to_string()),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let raw = &self.b[self.i..self.i + 4];
        let h = u32::from_str_radix(std::str::from_utf8(raw).unwrap_or("xxxx"), 16)
            .map_err(|_| "invalid \\uXXXX escape".to_string())?;
        self.i += 4;
        Ok(h)
    }

    fn number(&mut self) -> Result<Js, String> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while matches!(self.b.get(self.i), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        let mut is_float = false;
        if self.b.get(self.i) == Some(&b'.') {
            is_float = true;
            self.i += 1;
            while matches!(self.b.get(self.i), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if self.b.get(self.i) == Some(&b'e') || self.b.get(self.i) == Some(&b'E') {
            is_float = true;
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            while matches!(self.b.get(self.i), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let raw =
            std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number".to_string())?;
        if is_float {
            raw.parse::<f64>()
                .map(Js::Float)
                .map_err(|_| format!("invalid number {raw}"))
        } else {
            raw.parse::<i64>()
                .map(Js::Int)
                .map_err(|_| format!("invalid number {raw}"))
        }
    }
}

fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 1,
    }
}

impl fmt::Display for Js {
    /// Python `str(obj)`-style rendering used for the "Dtype profile" text
    /// line (`{'F16': 2, 'F32': 1}`). Only ints are expected in practice.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Js::Obj(pairs) => {
                f.write_str("{")?;
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "'{k}': {v}")?;
                }
                f.write_str("}")
            }
            Js::Int(i) => write!(f, "{i}"),
            Js::Float(x) => f.write_str(&Js::float_text(*x)),
            Js::Bool(b) => write!(f, "{b}"),
            Js::Str(s) => write!(f, "'{s}'"),
            Js::Null => f.write_str("None"),
            Js::Arr(_) => f.write_str("[...]"),
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
//! The digest(value) cases of cases.json ("digests", lane thin3-g1): each case's tagged value ("digests_about":
//! {"int": n}, {"float": x}, {"bool": b}, {"text": s}, {"none": null}, {"list": [...]}, {"tuple": [...]},
//! {"dict": [[key, value], ...]}) built as the crate's [`Value`] (a text with its NUL kept, a dict's keys in the given
//! order, a tuple as `Value::Tuple`) and passed to the generated `digest`; its 64 lower-case hex digits are written as
//! their ASCII bytes to `<out_dir>/<id>.digest.bin`. The runner has no dependency beyond the crate, so the JSON is read
//! by the small reader below: bounds-checked, and an unknown tag, a malformed value or trailing text is an error.
use std::error::Error;

use mojolearn::{FunctionOutput, Value};

/// A JSON value; a number keeps its own text (read exactly when its tag says which number it is).
#[derive(Debug)]
enum Json {
    Null,
    Bool(bool),
    Number(String),
    Text(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

struct Reader<'s> {
    s: &'s [u8],
    at: usize,
}

type Res<T> = Result<T, Box<dyn Error>>;

impl Reader<'_> {
    fn space(&mut self) {
        while self.at < self.s.len() && matches!(self.s[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn eat(&mut self, word: &[u8]) -> Res<()> {
        if self.s.get(self.at..self.at + word.len()) == Some(word) {
            self.at += word.len();
            Ok(())
        } else {
            Err(format!("xlang_rust: cases.json: expected {:?} at byte {}", String::from_utf8_lossy(word), self.at).into())
        }
    }

    fn value(&mut self) -> Res<Json> {
        self.space();
        match self.s.get(self.at).copied() {
            Some(b'n') => self.eat(b"null").map(|()| Json::Null),
            Some(b't') => self.eat(b"true").map(|()| Json::Bool(true)),
            Some(b'f') => self.eat(b"false").map(|()| Json::Bool(false)),
            Some(b'"') => self.text().map(Json::Text),
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.s.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value()?);
                    self.space();
                    match self.s.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(format!("xlang_rust: cases.json: a list ends badly at byte {}", self.at).into()),
                    }
                }
            }
            Some(b'{') => {
                self.at += 1;
                let mut entries = Vec::new();
                self.space();
                if self.s.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Object(entries));
                }
                loop {
                    self.space();
                    let key = self.text()?;
                    self.space();
                    self.eat(b":")?;
                    entries.push((key, self.value()?));
                    self.space();
                    match self.s.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Object(entries));
                        }
                        _ => return Err(format!("xlang_rust: cases.json: an object ends badly at byte {}", self.at).into()),
                    }
                }
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => {
                let start = self.at;
                while self.at < self.s.len() && matches!(self.s[self.at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.at += 1;
                }
                Ok(Json::Number(String::from_utf8_lossy(&self.s[start..self.at]).into_owned()))
            }
            _ => Err(format!("xlang_rust: cases.json: no value at byte {}", self.at).into()),
        }
    }

    /// A string, its escapes decoded (\u0000 kept as the NUL byte; a surrogate pair joined).
    fn text(&mut self) -> Res<String> {
        self.eat(b"\"")?;
        let mut out = String::new();
        loop {
            let Some(&c) = self.s.get(self.at) else {
                return Err("xlang_rust: cases.json: a string does not end".into());
            };
            self.at += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&e) = self.s.get(self.at) else {
                        return Err("xlang_rust: cases.json: an escape does not end".into());
                    };
                    self.at += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xD800..0xDC00).contains(&code) {
                                self.eat(b"\\u")?;
                                let low = self.hex4()?;
                                code = 0x10000 + ((code - 0xD800) << 10) + (low.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            out.push(char::from_u32(code).ok_or("xlang_rust: cases.json: a \\u escape is no character")?);
                        }
                        _ => return Err(format!("xlang_rust: cases.json: the escape \\{}", e as char).into()),
                    }
                }
                _ => {
                    // one UTF-8 character, whole
                    let start = self.at - 1;
                    let mut end = self.at;
                    while end < self.s.len() && (self.s[end] & 0xC0) == 0x80 {
                        end += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.s[start..end])?);
                    self.at = end;
                }
            }
        }
    }

    fn hex4(&mut self) -> Res<u32> {
        let digits = self.s.get(self.at..self.at + 4).ok_or("xlang_rust: cases.json: a short \\u escape")?;
        self.at += 4;
        Ok(u32::from_str_radix(std::str::from_utf8(digits)?, 16)?)
    }
}

fn field<'j>(o: &'j Json, key: &str) -> Option<&'j Json> {
    match o {
        Json::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// A tagged node as the crate's Value. Layout only.
fn value_of(node: &Json) -> Res<Value> {
    let Json::Object(entries) = node else {
        return Err("xlang_rust: a digest node is not a tagged value".into());
    };
    let [(tag, x)] = entries.as_slice() else {
        return Err("xlang_rust: a digest node holds other than one tag".into());
    };
    Ok(match (tag.as_str(), x) {
        ("int", Json::Number(n)) => Value::Int(n.parse()?),
        ("float", Json::Number(n)) => Value::Float(n.parse()?),
        ("bool", Json::Bool(b)) => Value::Bool(*b),
        ("text", Json::Text(s)) => Value::Text(s.clone()),
        ("none", Json::Null) => Value::None,
        ("list", Json::Array(items)) => Value::List(items.iter().map(value_of).collect::<Res<_>>()?),
        ("tuple", Json::Array(items)) => Value::Tuple(items.iter().map(value_of).collect::<Res<_>>()?),
        ("dict", Json::Array(pairs)) => Value::Map(
            pairs
                .iter()
                .map(|p| -> Res<(String, Value)> { match p {
                    Json::Array(kv) => match kv.as_slice() {
                        [Json::Text(k), v] => Ok((k.clone(), value_of(v)?)),
                        _ => Err("xlang_rust: a dict entry is not [key, value]".into()),
                    },
                    _ => Err("xlang_rust: a dict entry is not [key, value]".into()),
                } })
                .collect::<Res<_>>()?,
        ),
        (t, _) => return Err(format!("xlang_rust: the digest tag {t:?} with another value").into()),
    })
}

/// The digest cases of `<cases_dir>/cases.json`: (id, value).
pub fn cases(dir: &str) -> Res<Vec<(String, Value)>> {
    let raw = std::fs::read(format!("{dir}/cases.json"))?;
    let mut r = Reader { s: &raw, at: 0 };
    let doc = r.value()?;
    r.space();
    if r.at != raw.len() {
        return Err("xlang_rust: cases.json: text after its value".into());
    }
    let Some(Json::Array(digests)) = field(&doc, "digests") else {
        return Ok(Vec::new());
    };
    digests
        .iter()
        .map(|c| {
            let Some(Json::Text(id)) = field(c, "id") else {
                return Err("xlang_rust: a digest case has no id".into());
            };
            let value = field(c, "value").ok_or("xlang_rust: a digest case has no value")?;
            Ok((id.clone(), value_of(value)?))
        })
        .collect()
}

/// digest(value) through the generated Rust function (ONE TREE sent; the core writes the structure text and hashes
/// it): its 64 hex digits written as their ASCII bytes.
pub fn run(id: &str, value: &Value, out: &str) -> Res<()> {
    let outputs = mojolearn::functions::digest(value).call()?;
    // thin4-g1: the core answers the digest as ONE TEXT value (deleted: the read of a texts list's first item)
    let text = match outputs.get("value") {
        Some(FunctionOutput::Text(t)) => t.clone(),
        Some(_) => return Err(format!("xlang_rust: {id}: digest answered no text").into()),
        None => return Err(format!("xlang_rust: {id}: digest answered no value").into()),
    };
    if text.len() != 64 {
        return Err(format!("xlang_rust: {id}: digest answered {text:?}, not 64 hex digits").into());
    }
    std::fs::write(format!("{out}/{id}.digest.bin"), text.as_bytes())?;
    Ok(())
}

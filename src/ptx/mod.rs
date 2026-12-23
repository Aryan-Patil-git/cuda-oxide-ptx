//! PTX text utilities: a lightweight static validator/parser and a code
//! generator for simple elementwise kernels.
//!
//! The validator does **not** replace `ptxas`. It catches structural
//! mistakes early (missing directives, malformed entry signatures, unbalanced
//! braces, ...) with readable line numbers before the text is handed to the
//! CUDA driver's JIT, which performs the authoritative compilation.

pub mod codegen;

use std::fmt;

/// A single issue found by [`validate_ptx`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxViolation {
    /// 1-based line number, or `0` when the problem is not tied to a line.
    pub line: usize,
    pub message: String,
}

impl PtxViolation {
    pub fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for PtxViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "{}", self.message)
        } else {
            write!(f, "line {}: {}", self.line, self.message)
        }
    }
}

/// One `.param` of a `.entry` signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamInfo {
    /// Parameter name as written in the PTX (array suffix stripped).
    pub name: String,
    /// Type/state-space tokens between `.param` and the name, e.g.
    /// `[".u64"]` or `[".u64", ".ptr", ".global", ".align", "8"]`.
    pub type_tokens: Vec<String>,
    /// The type tokens joined by spaces.
    pub type_spec: String,
    /// True when the declaration contains an explicit `.ptr` qualifier.
    /// Legacy pointer parameters declared as plain `.param .u64 p` are
    /// indistinguishable from 64-bit integers at the PTX level.
    pub is_pointer: bool,
    /// Array length when the parameter is declared as `name[N]`.
    pub array_len: Option<usize>,
}

/// One `.entry` (kernel) found in a PTX module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryInfo {
    pub name: String,
    pub params: Vec<ParamInfo>,
    /// 1-based line of the `.entry` token.
    pub line: usize,
}

/// Result of statically validating a PTX module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxInfo {
    pub version: (u32, u32),
    pub target: String,
    pub address_size: Option<u32>,
    pub entries: Vec<EntryInfo>,
}

impl PtxInfo {
    /// Looks up an entry by its exact kernel name.
    pub fn entry(&self, name: &str) -> Option<&EntryInfo> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Names of all exported kernels, in source order.
    pub fn entry_names(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.name.as_str()).collect()
    }
}

impl fmt::Display for PtxInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PTX {}.{} target {} (address_size {}) entries: {}",
            self.version.0,
            self.version.1,
            self.target,
            self.address_size
                .map(|v| v.to_string())
                .unwrap_or_else(|| "default".to_string()),
            self.entry_names().join(", ")
        )
    }
}

/// Validates PTX source text and extracts version/target/entry metadata.
///
/// The checks performed are:
///
/// * the source is not empty and contains no interior NUL byte;
/// * comments (`//` and `/* ... */`) are well formed;
/// * a `.version <major>.<minor>` directive is present exactly once;
/// * a `.target <arch>` directive is present exactly once;
/// * `.address_size`, when present, is `32` or `64`;
/// * at least one `.entry <name>(...) { ... }` exists, with a valid
///   identifier, a parenthesised parameter list, non-empty body and balanced
///   braces, and entry names are unique;
/// * every entry parameter starts with `.param` and has a name.
///
/// On failure every violation found is returned so callers can fix them in
/// one pass. This function never touches the GPU.
pub fn validate_ptx(source: &str) -> Result<PtxInfo, Vec<PtxViolation>> {
    let mut violations: Vec<PtxViolation> = Vec::new();

    if source.trim().is_empty() {
        return Err(vec![PtxViolation::new(0, "PTX source is empty")]);
    }
    if let Some(pos) = source.find('\0') {
        let line = 1 + source[..pos].bytes().filter(|b| *b == b'\n').count();
        violations.push(PtxViolation::new(
            line,
            "PTX source contains an interior NUL byte",
        ));
    }

    let cleaned = strip_comments(source, &mut violations);
    let tokens = tokenize(&cleaned);

    let mut version: Option<(u32, u32)> = None;
    let mut target: Option<String> = None;
    let mut address_size: Option<u32> = None;
    let mut entries: Vec<EntryInfo> = Vec::new();
    let mut seen_address_size = false;

    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        match tok.text {
            ".version" => {
                match tokens.get(i + 1) {
                    Some(value) if !is_punctuation(value.text) => {
                        match parse_version(value.text) {
                            Some(v) => {
                                if version.is_some() {
                                    violations.push(PtxViolation::new(
                                        tok.line,
                                        "duplicate .version directive",
                                    ));
                                } else {
                                    version = Some(v);
                                }
                            }
                            None => violations.push(PtxViolation::new(
                                value.line,
                                format!(
                                    "invalid .version value '{}': expected <major>.<minor>, e.g. 8.0",
                                    value.text
                                ),
                            )),
                        }
                        i += 2;
                    }
                    _ => {
                        violations.push(PtxViolation::new(
                            tok.line,
                            "missing value after .version (expected e.g. .version 8.0)",
                        ));
                        i += 1;
                    }
                }
            }
            ".target" => {
                match tokens.get(i + 1) {
                    Some(value) if !is_punctuation(value.text) => {
                        if !is_target(value.text) {
                            violations.push(PtxViolation::new(
                                value.line,
                                format!(
                                    "invalid .target value '{}': expected an architecture such as sm_80",
                                    value.text
                                ),
                            ));
                        } else if target.is_some() {
                            violations.push(PtxViolation::new(
                                tok.line,
                                "duplicate .target directive",
                            ));
                        } else {
                            target = Some(value.text.to_string());
                        }
                        i += 2;
                    }
                    _ => {
                        violations.push(PtxViolation::new(
                            tok.line,
                            "missing value after .target (expected e.g. .target sm_80)",
                        ));
                        i += 1;
                    }
                }
            }
            ".address_size" => {
                match tokens.get(i + 1) {
                    Some(value) if !is_punctuation(value.text) => {
                        match value.text.parse::<u32>() {
                            Ok(32) | Ok(64) => {
                                if seen_address_size {
                                    violations.push(PtxViolation::new(
                                        tok.line,
                                        "duplicate .address_size directive",
                                    ));
                                } else {
                                    seen_address_size = true;
                                    address_size = value.text.parse().ok();
                                }
                            }
                            _ => violations.push(PtxViolation::new(
                                value.line,
                                format!(
                                    "invalid .address_size value '{}': expected 32 or 64",
                                    value.text
                                ),
                            )),
                        }
                        i += 2;
                    }
                    _ => {
                        violations.push(PtxViolation::new(
                            tok.line,
                            "missing value after .address_size (expected 32 or 64)",
                        ));
                        i += 1;
                    }
                }
            }
            ".entry" => {
                let (entry, next) = parse_entry(&tokens, i, &mut violations);
                if let Some(entry) = entry {
                    if entries.iter().any(|e| e.name == entry.name) {
                        violations.push(PtxViolation::new(
                            entry.line,
                            format!("duplicate .entry name '{}'", entry.name),
                        ));
                    } else {
                        entries.push(entry);
                    }
                }
                i = next.max(i + 1);
            }
            _ => i += 1,
        }
    }

    if version.is_none() {
        violations.push(PtxViolation::new(
            0,
            "missing required .version directive (e.g. .version 8.0)",
        ));
    }
    if target.is_none() {
        violations.push(PtxViolation::new(
            0,
            "missing required .target directive (e.g. .target sm_80)",
        ));
    }
    if entries.is_empty() {
        violations.push(PtxViolation::new(
            0,
            "missing required .entry directive: a module must export at least one kernel",
        ));
    }

    if !violations.is_empty() {
        return Err(violations);
    }

    Ok(PtxInfo {
        version: version.unwrap_or((1, 0)),
        target: target.unwrap_or_default(),
        address_size,
        entries,
    })
}

/// Convenience wrapper returning a pretty-printed error message.
pub fn describe_violations(violations: &[PtxViolation]) -> String {
    violations
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("; ")
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Token<'a> {
    text: &'a str,
    line: usize,
}

fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn is_punctuation(s: &str) -> bool {
    matches!(s, "(" | ")" | "{" | "}" | "," | ";")
}

fn is_target(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_version(s: &str) -> Option<(u32, u32)> {
    let (major, minor) = s.split_once('.')?;
    if major.is_empty() || minor.is_empty() || minor.contains('.') {
        return None;
    }
    let major = major.parse::<u32>().ok()?;
    let minor = minor.parse::<u32>().ok()?;
    if major == 0 {
        return None;
    }
    Some((major, minor))
}

/// Replaces comments with spaces while preserving newlines, so byte offsets
/// and line numbers stay identical to the original source.
fn strip_comments(source: &str, violations: &mut Vec<PtxViolation>) -> String {
    enum State {
        Normal,
        Line,
        Block(usize),
    }

    let bytes = source.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut state = State::Normal;
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match state {
            State::Normal => {
                if b == b'\n' {
                    out.push(b'\n');
                    line += 1;
                    i += 1;
                } else if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                    out.push(b' ');
                    out.push(b' ');
                    state = State::Line;
                    i += 2;
                } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    out.push(b' ');
                    out.push(b' ');
                    state = State::Block(line);
                    i += 2;
                } else {
                    out.push(b);
                    i += 1;
                }
            }
            State::Line => {
                if b == b'\n' {
                    out.push(b'\n');
                    line += 1;
                    state = State::Normal;
                } else {
                    out.push(b' ');
                }
                i += 1;
            }
            State::Block(_) => {
                if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    out.push(b' ');
                    out.push(b' ');
                    state = State::Normal;
                    i += 2;
                } else if b == b'\n' {
                    out.push(b'\n');
                    line += 1;
                    i += 1;
                } else {
                    out.push(b' ');
                    i += 1;
                }
            }
        }
    }

    if let State::Block(start_line) = state {
        violations.push(PtxViolation::new(start_line, "unterminated block comment"));
    }

    // Replacing single bytes with ASCII spaces keeps the buffer valid UTF-8:
    // non-ASCII bytes can only survive inside normal code, never in comments.
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

fn tokenize(cleaned: &str) -> Vec<Token<'_>> {
    let bytes = cleaned.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
        } else if b.is_ascii_whitespace() {
            i += 1;
        } else if matches!(b, b'(' | b')' | b'{' | b'}' | b',' | b';') {
            let text = &cleaned[i..i + 1];
            tokens.push(Token { text, line });
            i += 1;
        } else {
            let start = i;
            while i < bytes.len() {
                let c = bytes[i];
                if c.is_ascii_whitespace() || matches!(c, b'(' | b')' | b'{' | b'}' | b',' | b';')
                {
                    break;
                }
                i += 1;
            }
            tokens.push(Token {
                text: &cleaned[start..i],
                line,
            });
        }
    }

    tokens
}

/// Parses `.entry <name>(<params>) ... { <body> }`.
/// Returns the entry (when the signature was parseable) and the index of the
/// first token after the closing brace.
fn parse_entry(
    tokens: &[Token<'_>],
    entry_idx: usize,
    violations: &mut Vec<PtxViolation>,
) -> (Option<EntryInfo>, usize) {
    let entry_tok = &tokens[entry_idx];
    let line = entry_tok.line;

    let name_tok = match tokens.get(entry_idx + 1) {
        Some(t) if is_identifier(t.text) => t,
        Some(t) => {
            violations.push(PtxViolation::new(
                t.line,
                format!(
                    "invalid entry name '{}' after .entry: expected an identifier",
                    t.text
                ),
            ));
            return (None, entry_idx + 2);
        }
        None => {
            violations.push(PtxViolation::new(
                line,
                "missing entry name after .entry",
            ));
            return (None, tokens.len());
        }
    };
    let name = name_tok.text.to_string();

    let mut idx = entry_idx + 2;
    match tokens.get(idx) {
        Some(t) if t.text == "(" => idx += 1,
        Some(t) => {
            violations.push(PtxViolation::new(
                t.line,
                format!("expected '(' after entry name '{name}'"),
            ));
            return (None, idx);
        }
        None => {
            violations.push(PtxViolation::new(
                line,
                format!("expected parameter list after entry name '{name}'"),
            ));
            return (None, tokens.len());
        }
    }

    // Collect tokens between the parentheses.
    let params_start = idx;
    let mut depth = 1usize;
    let mut params_end = None;
    while idx < tokens.len() {
        match tokens[idx].text {
            "(" => depth += 1,
            ")" => {
                depth -= 1;
                if depth == 0 {
                    params_end = Some(idx);
                    idx += 1;
                    break;
                }
            }
            "{" | "}" => {
                violations.push(PtxViolation::new(
                    tokens[idx].line,
                    format!("unexpected '{}' inside parameter list of entry '{name}'", tokens[idx].text),
                ));
                return (None, idx);
            }
            _ => {}
        }
        idx += 1;
    }
    let params_end = match params_end {
        Some(e) => e,
        None => {
            violations.push(PtxViolation::new(
                line,
                format!("unclosed parameter list for entry '{name}' (missing ')')"),
            ));
            return (None, tokens.len());
        }
    };

    let params = parse_params(&tokens[params_start..params_end], &name, violations);

    // Find the opening brace of the body.
    let mut brace_idx = idx;
    while brace_idx < tokens.len() {
        match tokens[brace_idx].text {
            "{" => break,
            ";" | ".entry" | ".version" | ".target" => break,
            _ => brace_idx += 1,
        }
    }
    if brace_idx >= tokens.len() || tokens[brace_idx].text != "{" {
        let at = tokens.get(brace_idx).map(|t| t.line).unwrap_or(line);
        violations.push(PtxViolation::new(
            at,
            format!("expected '{{' to open the body of entry '{name}'"),
        ));
        return (None, brace_idx.min(tokens.len()));
    }
    let open_idx = brace_idx;

    // Match braces.
    let mut depth = 1usize;
    let mut close_idx = None;
    let mut j = open_idx + 1;
    while j < tokens.len() {
        match tokens[j].text {
            "{" => depth += 1,
            "}" => {
                depth -= 1;
                if depth == 0 {
                    close_idx = Some(j);
                    break;
                }
            }
            _ => {}
        }
        j += 1;
    }
    let close_idx = match close_idx {
        Some(c) => c,
        None => {
            violations.push(PtxViolation::new(
                tokens[open_idx].line,
                format!("unclosed body for entry '{name}' (missing '}}')"),
            ));
            return (None, tokens.len());
        }
    };

    if close_idx == open_idx + 1 {
        violations.push(PtxViolation::new(
            tokens[open_idx].line,
            format!("entry '{name}' has an empty body"),
        ));
        return (None, close_idx + 1);
    }

    (
        Some(EntryInfo {
            name,
            params,
            line,
        }),
        close_idx + 1,
    )
}

fn parse_params(tokens: &[Token<'_>], entry_name: &str, violations: &mut Vec<PtxViolation>) -> Vec<ParamInfo> {
    let mut params: Vec<ParamInfo> = Vec::new();
    if tokens.is_empty() {
        return params;
    }

    // Split on top-level commas (nested parentheses are tolerated).
    let mut segments: Vec<Vec<&Token<'_>>> = Vec::new();
    let mut current: Vec<&Token<'_>> = Vec::new();
    let mut depth = 0usize;
    for tok in tokens {
        match tok.text {
            "(" => {
                depth += 1;
                current.push(tok);
            }
            ")" => {
                depth = depth.saturating_sub(1);
                current.push(tok);
            }
            "," if depth == 0 => {
                segments.push(std::mem::take(&mut current));
            }
            _ => current.push(tok),
        }
    }
    segments.push(current);

    for seg in segments {
        if seg.is_empty() {
            let line = tokens.first().map(|t| t.line).unwrap_or(0);
            violations.push(PtxViolation::new(
                line,
                format!("empty parameter declaration in entry '{entry_name}'"),
            ));
            continue;
        }
        if seg[0].text != ".param" {
            violations.push(PtxViolation::new(
                seg[0].line,
                format!(
                    "expected '.param' at start of parameter declaration in entry '{entry_name}', found '{}'",
                    seg[0].text
                ),
            ));
            continue;
        }
        if seg.len() < 3 {
            violations.push(PtxViolation::new(
                seg[0].line,
                format!(
                    "malformed parameter declaration in entry '{entry_name}': expected '.param <type> <name>'"
                ),
            ));
            continue;
        }

        let name_tok = seg[seg.len() - 1];
        let raw_name = name_tok.text;
        let (base_name, array_len) = match raw_name.split_once('[') {
            Some((base, rest)) => {
                let len = rest
                    .strip_suffix(']')
                    .and_then(|n| n.parse::<usize>().ok());
                match len {
                    Some(n) if n > 0 => (base, Some(n)),
                    _ => {
                        violations.push(PtxViolation::new(
                            name_tok.line,
                            format!(
                                "invalid array size in parameter '{}' of entry '{entry_name}'",
                                raw_name
                            ),
                        ));
                        (base, None)
                    }
                }
            }
            None => (raw_name, None),
        };

        if !is_identifier(base_name) {
            violations.push(PtxViolation::new(
                name_tok.line,
                format!(
                    "invalid parameter name '{}' in entry '{entry_name}': expected an identifier",
                    raw_name
                ),
            ));
            continue;
        }
        if params.iter().any(|p| p.name == base_name) {
            violations.push(PtxViolation::new(
                name_tok.line,
                format!(
                    "duplicate parameter name '{}' in entry '{entry_name}'",
                    base_name
                ),
            ));
            continue;
        }

        let type_tokens: Vec<String> = seg[1..seg.len() - 1]
            .iter()
            .map(|t| t.text.to_string())
            .collect();
        let type_spec = type_tokens.join(" ");
        let is_pointer = type_tokens.iter().any(|t| t == ".ptr");

        params.push(ParamInfo {
            name: base_name.to_string(),
            type_tokens,
            type_spec,
            is_pointer,
            array_len,
        });
    }

    params
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "\
.version 8.0
.target sm_80
.address_size 64
.visible .entry noop() {
    ret;
}
";

    #[test]
    fn parses_minimal_module() {
        let info = validate_ptx(MINIMAL).expect("valid PTX");
        assert_eq!(info.version, (8, 0));
        assert_eq!(info.target, "sm_80");
        assert_eq!(info.address_size, Some(64));
        assert_eq!(info.entry_names(), vec!["noop"]);
        assert!(info.entry("noop").unwrap().params.is_empty());
    }

    #[test]
    fn parses_parameters_and_pointer_qualifiers() {
        let src = "\
.version 7.8
.target sm_89
.address_size 64
.visible .entry mixed(
    .param .u64 a,
    .param .u64 .ptr .global .align 8 b,
    .param .align 8 .b8 scratch[16],
    .param .f32 scale
) {
    ret;
}
";
        let info = validate_ptx(src).unwrap();
        assert_eq!(info.version, (7, 8));
        assert_eq!(info.target, "sm_89");
        let entry = info.entry("mixed").unwrap();
        let names: Vec<&str> = entry.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["a", "b", "scratch", "scale"]);
        assert!(!entry.params[0].is_pointer);
        assert_eq!(entry.params[0].type_spec, ".u64");
        assert!(entry.params[1].is_pointer);
        assert_eq!(entry.params[2].array_len, Some(16));
        assert_eq!(entry.params[3].type_spec, ".f32");
    }

    #[test]
    fn comments_are_ignored() {
        let src = "\
// .version 1.0 should be ignored
/*
.target sm_1
.entry fake() { ret; }
*/
.version 8.0
.target sm_80 // trailing comment
.address_size 64
.visible .entry real() {
    // .entry fake2() { ret; }
    ret;
}
";
        let info = validate_ptx(src).unwrap();
        assert_eq!(info.entry_names(), vec!["real"]);
        assert_eq!(info.version, (8, 0));
    }

    #[test]
    fn reports_all_missing_required_directives() {
        let err = validate_ptx("// nothing here\n").unwrap_err();
        let text = describe_violations(&err);
        assert!(text.contains(".version"), "{text}");
        assert!(text.contains(".target"), "{text}");
        assert!(text.contains(".entry"), "{text}");
    }

    #[test]
    fn rejects_empty_source() {
        let err = validate_ptx("   \n\t ").unwrap_err();
        assert_eq!(err.len(), 1);
        assert!(err[0].message.contains("empty"));
    }

    #[test]
    fn rejects_interior_nul_with_line_number() {
        let src = ".version 8.0\n.target sm_80\n\0\n";
        let err = validate_ptx(src).unwrap_err();
        assert!(err.iter().any(|v| v.line == 3 && v.message.contains("NUL")));
    }

    #[test]
    fn rejects_bad_version() {
        for bad in [".version 8", ".version x.y", ".version 0.1", ".version 8.0.1"] {
            let src = format!("{bad}\n.target sm_80\n.entry k() {{ ret; }}\n");
            let err = validate_ptx(&src).unwrap_err();
            assert!(
                err.iter().any(|v| v.message.contains(".version")),
                "{bad} -> {err:?}"
            );
        }
    }

    #[test]
    fn rejects_bad_target_and_address_size() {
        let src = ".version 8.0\n.target sm/80\n.address_size 128\n.entry k() { ret; }\n";
        let err = validate_ptx(src).unwrap_err();
        assert!(err.iter().any(|v| v.line == 2 && v.message.contains(".target")));
        assert!(err
            .iter()
            .any(|v| v.line == 3 && v.message.contains(".address_size")));
    }

    #[test]
    fn allows_32_bit_address_size_and_missing_address_size() {
        let src = ".version 8.0\n.target sm_80\n.address_size 32\n.entry k() { ret; }\n";
        assert_eq!(validate_ptx(src).unwrap().address_size, Some(32));
        let src = ".version 8.0\n.target sm_80\n.entry k() { ret; }\n";
        assert_eq!(validate_ptx(src).unwrap().address_size, None);
    }

    #[test]
    fn rejects_duplicate_version_target_entry() {
        let src = ".version 8.0\n.version 8.1\n.target sm_80\n.target sm_89\n.entry k() { ret; }\n.entry k() { ret; }\n";
        let err = validate_ptx(src).unwrap_err();
        assert!(err.iter().any(|v| v.message.contains("duplicate .version")));
        assert!(err.iter().any(|v| v.message.contains("duplicate .target")));
        assert!(err.iter().any(|v| v.message.contains("duplicate .entry")));
    }

    #[test]
    fn rejects_unbalanced_braces_and_empty_body() {
        let src = ".version 8.0\n.target sm_80\n.entry k() {\n  ret;\n";
        let err = validate_ptx(src).unwrap_err();
        assert!(err.iter().any(|v| v.message.contains("unclosed body")));

        let src = ".version 8.0\n.target sm_80\n.entry k() {}\n";
        let err = validate_ptx(src).unwrap_err();
        assert!(err.iter().any(|v| v.message.contains("empty body")));
    }

    #[test]
    fn rejects_malformed_entry_signatures() {
        let cases = [
            ".version 8.0\n.target sm_80\n.entry () { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k(.u64 a) { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k(.param) { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k(.param .u64) { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k(.param .u64 1bad) { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k(.param .u64 a, .param .u32 a) { ret; }\n",
            ".version 8.0\n.target sm_80\n.entry k(.param .u64 a,) { ret; }\n",
        ];
        for src in cases {
            assert!(validate_ptx(src).is_err(), "expected failure for:\n{src}");
        }
    }

    #[test]
    fn rejects_unterminated_block_comment() {
        let src = ".version 8.0\n.target sm_80\n.entry k() { ret; }\n/* never closed\n";
        let err = validate_ptx(src).unwrap_err();
        assert!(err.iter().any(|v| v.line == 4 && v.message.contains("unterminated")));
    }

    #[test]
    fn parses_multiple_entries_and_tracks_lines() {
        let src = ".version 8.0\n.target sm_80\n.entry first() { ret; }\n\n.entry second(\n  .param .u32 n\n) {\n  ret;\n}\n";
        let info = validate_ptx(src).unwrap();
        assert_eq!(info.entry_names(), vec!["first", "second"]);
        assert_eq!(info.entry("first").unwrap().line, 3);
        assert_eq!(info.entry("second").unwrap().line, 5);
        assert_eq!(info.entry("second").unwrap().params.len(), 1);
    }

    #[test]
    fn handcrafted_vector_add_ptx_is_valid() {
        let info = validate_ptx(crate::VECTOR_ADD_PTX).expect("bundled vector_add.ptx must validate");
        assert_eq!(info.version, (8, 0));
        assert_eq!(info.target, "sm_80");
        assert_eq!(info.entry_names(), vec!["vector_add"]);
        let params: Vec<&str> = info
            .entry("vector_add")
            .unwrap()
            .params
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(params, vec!["a", "b", "c", "n"]);
    }

    #[test]
    fn ptx_info_display_is_readable() {
        let info = validate_ptx(MINIMAL).unwrap();
        let text = info.to_string();
        assert!(text.contains("PTX 8.0"), "{text}");
        assert!(text.contains("sm_80"), "{text}");
        assert!(text.contains("noop"), "{text}");
    }
}

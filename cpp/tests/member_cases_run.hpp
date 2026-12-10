// SPDX-License-Identifier: Apache-2.0
//
// THE MEMBER CASE INTERPRETER of the C++ runner (lane mrun-g1, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md;
// the records: tools/ops/conformance_cases.py `member_records`; THE REFERENCE: src/capi/tests/member_cases_run.h, whose
// function each piece names in brackets). Included by tests/conformance.cpp INSIDE its anonymous namespace, after its
// Node, stated_float and case_value. Each M record is ONE CASE replayed through the adapter's PUBLIC API: the case's
// estimator made by name (mojolearn::Estimator(name, Keywords)), then each call in order: a method by its Python name
// (Estimator::call_member: X, y, sample_weight, its keyword values, Keywords::array for the arrays its block takes), an
// attribute (Model::stored_attribute and attribute_shape), a save (save_bytes, model_format), a load (load_bytes), a
// make, a clone (clone()), set_params, a digest (fitted_digest). After each call the refusal that applies on this
// library's column, else every expectation that applies. NO per-case code.
//
// Every expectation word of the C interpreter is implemented with its meaning. What C++ reads differently (named so a
// failure's reader knows): none. A case whose fit states a classes word other than the core's label encoding (0 / -1)
// is SKIPPED by name: Estimator::fit passes MOJOLEARN_CLASSES_GIVEN (the core routes y by the method's schema).
//
// OWNERSHIP: every model of a case (its slots) is freed at the case's end, BEFORE the input buffers it may borrow (the
// header's BORROWED INPUTS rule: the case's `keep` is declared first, destroyed last). A failing check names the case
// (lane.name), the call index and its op.
//
// Serial by nature within a shard (the cases share one library load and its process state); the shards split the
// records as the E records (index % count).

struct McField {
    std::int64_t dtype = -1;
    std::vector<std::int64_t> shape;  // rank = its size
    std::vector<double> values;       // a complex element's (re, im) parts
    std::string text;                 // a TEXT output: the values back to back, each NUL-ended
    bool is_text = false;
    bool none = false;
    std::vector<unsigned char> raw;  // the bytes as stored (an input of a later call)
};

struct McSlot {
    std::unique_ptr<Estimator> model;
    mojolearn::Outputs outs;
    double value = std::numeric_limits<double>::quiet_NaN();
    bool answer = false;
    std::vector<std::pair<std::string, McField>> fields;  // the first is the slot's one output
    std::vector<unsigned char> bytes;                      // a save's model file
};

struct McCase {
    // (declared first, destroyed last: the input buffers outlive every model that may borrow them)
    std::deque<std::vector<unsigned char>> keep;
    std::map<std::string, McSlot> slots;
    std::string lane, name, op = "make";
    int call = -1;
    const mojolearn::Column *col = nullptr;

    void fail(const std::string &what) {
        const std::string where = call < 0 ? "(the make)" : "call " + std::to_string(call) + " (" + op + ")";
        check::fail(__LINE__, "member case " + lane + "." + name + " " + where + ": " + what);
    }
};

// [mc_column_matches]: 1 this column, 0 another, -1 a word this runner does not know (the case fails)
int mc_column_matches(const std::string &word, const mojolearn::Column &col) {
    const bool gpu = col.device == "gpu", fast = col.numeric_mode == "fast";
    if (word.empty() || word == "any") return 1;
    if (word == "cpu") return !gpu;
    if (word == "gpu") return gpu;
    if (word == "identical") return !fast;
    if (word == "fast") return fast;
    if (word == "gpu_identical") return gpu && !fast;
    if (word == "gpu_fast") return gpu && fast;
    if (word == "gpu_fast_cuda_hip") return gpu && fast && (col.vendor == "cuda" || col.vendor == "hip");
    return -1;
}

// [mc_case_dir, mc_text]
std::string mc_case_dir() {
    const char *d = std::getenv("MOJOLEARN_CASE_DIR");
    return d != nullptr && *d != '\0' ? d : "build/capi";
}

std::string mc_text(std::string s) {
    static const std::string mark = "{case_dir}";
    const std::string dir = mc_case_dir();
    for (std::size_t at = s.find(mark); at != std::string::npos; at = s.find(mark, at + dir.size())) {
        s.replace(at, mark.size(), dir);
    }
    return s;
}

double mc_number(const Node &n) {
    double d = 0.0;
    return stated_float(n, d) ? d : n.number();
}

// ---- data [mc_element, mc_field_values] ------------------------------------------------------------------------------

double mc_half(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24)
                            : (e == 31 ? (m ? std::numeric_limits<double>::quiet_NaN()
                                            : std::numeric_limits<double>::infinity())
                                       : std::ldexp(static_cast<double>(m | 1024), e - 25));
    return (h & 0x8000) ? -v : v;
}

double mc_element(const unsigned char *b, std::int64_t dtype, std::int64_t i) {
    switch (dtype) {
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { float v; std::memcpy(&v, b + 4 * i, 4); return v; }
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: case MOJOLEARN_DTYPE_DATETIME_F64: {
        double v; std::memcpy(&v, b + 8 * i, 8); return v; }
    case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_BOOL32: { std::int32_t v; std::memcpy(&v, b + 4 * i, 4); return v; }
    case MOJOLEARN_DTYPE_U32: { std::uint32_t v; std::memcpy(&v, b + 4 * i, 4); return v; }
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME: {
        std::int64_t v; std::memcpy(&v, b + 8 * i, 8); return static_cast<double>(v); }
    case MOJOLEARN_DTYPE_U64: { std::uint64_t v; std::memcpy(&v, b + 8 * i, 8); return static_cast<double>(v); }
    case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: return b[i];
    case MOJOLEARN_DTYPE_I8: return static_cast<std::int8_t>(b[i]);
    case MOJOLEARN_DTYPE_I16: { std::int16_t v; std::memcpy(&v, b + 2 * i, 2); return v; }
    case MOJOLEARN_DTYPE_U16: { std::uint16_t v; std::memcpy(&v, b + 2 * i, 2); return v; }
    case MOJOLEARN_DTYPE_F16: { std::uint16_t v; std::memcpy(&v, b + 2 * i, 2); return mc_half(v); }
    case MOJOLEARN_DTYPE_BF16: {
        std::uint16_t v; std::memcpy(&v, b + 2 * i, 2);
        const std::uint32_t w = static_cast<std::uint32_t>(v) << 16; float f; std::memcpy(&f, &w, 4); return f; }
    default: return std::numeric_limits<double>::quiet_NaN();
    }
}

/// An array as data: its raw bytes, dtype, extents and float64 elements.
McField mc_array_field(const mojolearn::AnyArray &a) {
    McField f;
    f.dtype = a.dtype();
    for (std::int64_t k = 0; k < a.rank(); ++k) f.shape.push_back(a.extent(static_cast<std::size_t>(k)));
    const std::int64_t bytes = a.bytes();
    if (bytes > 0 && a.raw() != nullptr) {
        const auto *b = static_cast<const unsigned char *>(a.raw());
        f.raw.assign(b, b + bytes);
    }
    const bool complex = f.dtype == MOJOLEARN_DTYPE_C64 || f.dtype == MOJOLEARN_DTYPE_C128;
    const std::int64_t n = f.raw.empty() ? 0 : a.size() * (complex ? 2 : 1);
    for (std::int64_t i = 0; i < n; ++i) f.values.push_back(mc_element(f.raw.data(), f.dtype, i));
    return f;
}

McField mc_scalar(double v) {
    McField f;
    f.dtype = MOJOLEARN_DTYPE_F64;
    f.values.push_back(v);
    f.raw.resize(sizeof v);
    std::memcpy(f.raw.data(), &v, sizeof v);
    return f;
}

McField mc_text_field(const std::string &s) {
    McField f;
    f.dtype = MOJOLEARN_DTYPE_TEXT;
    f.text = s;
    f.is_text = true;
    return f;
}

McField mc_texts_field(const std::vector<std::string> &texts) {
    McField f;
    f.dtype = MOJOLEARN_DTYPE_TEXT;
    f.is_text = true;
    for (const std::string &t : texts) {
        f.text += t;
        f.text.push_back('\0');
    }
    f.shape.push_back(static_cast<std::int64_t>(texts.size()));
    return f;
}

/// One output entry of a RESULT as data [mc_result_field].
McField mc_entry_field(const mojolearn::Outputs::Entry &e) {
    if (!e.present) {
        McField f;
        f.none = true;
        return f;
    }
    if (e.is_text) {
        McField f = mc_text_field(e.text);
        f.text.push_back('\0');
        return f;
    }
    if (!e.texts.empty() || e.array.dtype() == MOJOLEARN_DTYPE_TEXT) return mc_texts_field(e.texts);
    if (e.flag.has_value()) {
        McField f = mc_scalar(*e.flag ? 1.0 : 0.0);
        f.dtype = MOJOLEARN_DTYPE_BOOL;
        return f;
    }
    if (e.array.dtype() >= 0) return mc_array_field(e.array);
    return mc_scalar(e.number);
}

/// Output `name` of a method's answer (a dotted name walks the nested value: a mapping by key, a list by index).
bool mc_output(const mojolearn::Outputs &outs, const std::string &name, McField &f) {
    const std::size_t dot = name.find('.');
    const std::string head = name.substr(0, dot);
    for (std::size_t k = 0; k < outs.size(); ++k) {  // small-loop(a RESULT's few outputs)
        const mojolearn::Outputs::Entry &e = outs[k];
        if (e.name != head) continue;
        if (dot == std::string::npos) {
            f = mc_entry_field(e);
            return true;
        }
        if (!e.tree) return false;
        const mojolearn::NestedValue *v = e.tree.get();
        std::size_t at = dot + 1;
        try {
            while (true) {  // small-loop(a dotted name's few parts)
                const std::size_t next = name.find('.', at);
                const std::string part = name.substr(at, next == std::string::npos ? std::string::npos : next - at);
                if (v->form() == mojolearn::NestedValue::Form::mapping) {
                    v = &v->at(part);
                } else {
                    v = &(*v)[static_cast<std::size_t>(std::stoul(part))];
                }
                if (next == std::string::npos) break;
                at = next + 1;
            }
            f = mc_entry_field(v->entry());
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }
    return false;
}

// [mc_read]: output `name` of slot s ("" its one output)
bool mc_read(McCase &c, const McSlot &s, const std::string &sname, std::string name, McField &f) {
    if (s.answer) {
        if (name.empty()) {
            std::size_t public_count = 0;
            for (std::size_t k = 0; k < s.outs.size(); ++k) {
                if (s.outs[k].name.empty() && !s.outs[k].present) continue;  // (the warnings' entry, if any)
                ++public_count;
                name = s.outs[k].name;
            }
            if (public_count == 0) {
                f = mc_scalar(s.value);
                return true;
            }
            if (public_count != 1) {
                c.fail(sname + " answers " + std::to_string(public_count) + " outputs: the expectation names one (of)");
                return false;
            }
        }
        if (mc_output(s.outs, name, f)) return true;
        if (name == "value") {
            f = mc_scalar(s.value);
            return true;
        }
        c.fail("no output " + name);
        return false;
    }
    for (const auto &field : s.fields) {
        if (name.empty() || field.first == name) {
            f = field.second;
            return true;
        }
    }
    c.fail(sname + " holds no output " + (name.empty() ? std::string("(its one)") : name));
    return false;
}

// [mc_read_ref]
bool mc_read_ref(McCase &c, const std::string &ref, McField &f) {
    const std::size_t dot = ref.find('.');
    const std::string head = ref.substr(0, dot);
    const auto it = c.slots.find(head);
    if (it == c.slots.end()) {
        c.fail(ref + ": no earlier result " + head + " (refused, or never made)");
        return false;
    }
    return mc_read(c, it->second, head, dot == std::string::npos ? std::string() : ref.substr(dot + 1), f);
}

// ---- inputs [mc_values, mc_arrays] -----------------------------------------------------------------------------------

/// A call value {key, kind, number, integer, text, tuple, texts, integers, ref} as the Value passed.
bool mc_value(McCase &c, const Node &v, Value &out) {
    const std::string kind = v.get("kind").text();
    if (kind == "int") {
        out = Value(v.get("integer").integer());
    } else if (kind == "float") {
        out = Value(mc_number(v.get("number")));
    } else if (kind == "bool") {
        out = Value(v.get("integer").integer() != 0);
    } else if (kind == "str") {
        out = Value(mc_text(v.get("text").text()));
    } else if (kind == "None") {
        out = Value();
    } else if (kind == "numbers") {
        std::vector<double> d;
        for (const Node &x : v.get("tuple").items()) d.push_back(mc_number(x));
        out = Value::numbers(std::move(d));
    } else if (kind == "integers") {
        std::vector<std::int64_t> d;
        for (const Node &x : v.get("integers").items()) d.push_back(x.integer());
        out = Value::integers(std::move(d));
    } else if (kind == "texts") {
        std::vector<std::string> d;
        for (const Node &x : v.get("texts").items()) d.push_back(mc_text(x.text()));
        out = Value::texts(d);
    } else if (kind == "estimator") {
        const auto it = c.slots.find(v.get("ref").text());
        if (it == c.slots.end() || !it->second.model) {
            c.fail("value " + v.get("key").text() + ": " + v.get("ref").text() + " is no state of this case");
            return false;
        }
        out = Value(*it->second.model);
    } else {
        c.fail("a value of kind " + kind + " this runner does not know");
        return false;
    }
    return true;
}

std::int64_t mc_dtype(const std::string &word) {
    if (word == "BOOL") return MOJOLEARN_DTYPE_BOOL;
    return dtype_word(word);
}

/// One record array {key, to, dtype, shape, data, ref}: its bytes in its dtype (kept by the case), viewed by an Input of
/// exactly its rank and extents (x of rank 3: the strided descriptor the runtime builds).
bool mc_array(McCase &c, const Node &a, Input &out) {
    const std::string ref = a.get("ref").text();
    if (!ref.empty()) {
        McField f;
        if (!mc_read_ref(c, ref, f)) return false;
        if (f.is_text) {
            c.keep.emplace_back(f.text.begin(), f.text.end());
            const std::int64_t n = f.shape.empty() ? 1 : f.shape[0];
            out = Input::texts(reinterpret_cast<const char *>(c.keep.back().data()), n);
            return true;
        }
        c.keep.push_back(std::move(f.raw));
        out = Input::raw(c.keep.back().data(), f.dtype, static_cast<std::int64_t>(f.shape.size()), f.shape.data());
        return true;
    }
    const std::int64_t dtype = mc_dtype(a.get("dtype").text());
    std::vector<std::int64_t> shape;
    for (const Node &e : a.get("shape").items()) shape.push_back(e.integer());
    const std::vector<Node> data = a.get("data").items();
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        std::vector<unsigned char> joined;
        for (const Node &x : data) {
            const std::string s = x.text();
            joined.insert(joined.end(), s.begin(), s.end());
            joined.push_back(0);
        }
        if (joined.empty()) joined.push_back(0);
        c.keep.push_back(std::move(joined));
        out = Input::texts(reinterpret_cast<const char *>(c.keep.back().data()), static_cast<std::int64_t>(data.size()));
        return true;
    }
    const std::int64_t size = dtype < 0 ? 0 : mojolearn::detail::element_size(dtype);
    if (size == 0) {
        c.fail("array " + a.get("key").text() + ": a dtype this runner does not know");
        return false;
    }
    // a complex array's data are its (re, im) parts, each written in the part's size
    const std::int64_t part = (dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) ? size / 2 : size;
    std::vector<unsigned char> b(static_cast<std::size_t>(std::max<std::int64_t>(1, part * static_cast<std::int64_t>(data.size()))));
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double d = mc_number(data[i]);
        const std::int64_t w = data[i].kind() == 'i' ? data[i].integer() : static_cast<std::int64_t>(d);
        unsigned char *p = b.data() + part * static_cast<std::int64_t>(i);
        switch (dtype) {
        case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { const float v = static_cast<float>(d); std::memcpy(p, &v, 4); break; }
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: std::memcpy(p, &d, 8); break;
        case MOJOLEARN_DTYPE_I32: { const auto v = static_cast<std::int32_t>(w); std::memcpy(p, &v, 4); break; }
        case MOJOLEARN_DTYPE_U32: { const auto v = static_cast<std::uint32_t>(w); std::memcpy(p, &v, 4); break; }
        case MOJOLEARN_DTYPE_I64: std::memcpy(p, &w, 8); break;
        case MOJOLEARN_DTYPE_BF16: { const auto v = static_cast<std::uint16_t>(w); std::memcpy(p, &v, 2); break; }  // its bits
        case MOJOLEARN_DTYPE_I8: *p = static_cast<unsigned char>(static_cast<std::int8_t>(w)); break;
        default: *p = static_cast<unsigned char>(w); break;  // U8, BOOL
        }
    }
    c.keep.push_back(std::move(b));
    out = Input::raw(c.keep.back().data(), dtype, static_cast<std::int64_t>(shape.size()), shape.data());
    return true;
}

// ---- refusals and expectations [mc_refusal_here, mc_check_refusal, mc_close, mc_expect] ----------------------------

bool mc_refusal_here(McCase &c, const Node &list, Node &out) {
    for (const Node &r : list.items()) {
        if (mc_column_matches(r.get("column").text(), *c.col) == 1) {
            out = r;
            return true;
        }
    }
    return false;
}

/// `refused`: the call threw, with `got` its words
void mc_check_refusal(McCase &c, bool refused, const std::string &got, const Node &r) {
    const std::string match = r.get("match").text(), want = r.get("text").text();
    if (!refused) {
        c.fail("was not refused (expected " + match + " \"" + want + "\")");
        return;
    }
    bool good = false;
    if (match == "text") good = got == want;
    else if (match == "prefix") good = got.compare(0, want.size(), want) == 0;
    else if (match == "contains") good = got.find(want) != std::string::npos;
    else if (match == "not_contains") good = !got.empty() && got.find(want) == std::string::npos;
    else if (match == "any") good = !got.empty();
    if (good) check::pass();
    else c.fail("refused with\n  got:  " + got + "\n  want (" + match + "): " + want);
}

bool mc_close(double got, double want, double tol, double rtol, bool absolute) {
    if (absolute) {
        got = std::fabs(got);
        want = std::fabs(want);
    }
    if (std::isnan(want)) return std::isnan(got);
    if (tol == 0.0 && rtol == 0.0) return std::memcmp(&got, &want, sizeof got) == 0;  // the same bits
    if (std::isinf(want)) return got == want;
    return std::fabs(got - want) <= tol + rtol * std::fabs(want);
}

std::string mc_first_text(const std::string &t) { return t.substr(0, t.find('\0')); }

std::string mc_g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

void mc_expect(McCase &c, const McSlot &s, const std::string &sname, const Node &x) {
    if (mc_column_matches(x.get("column").text(), *c.col) != 1) return;
    const std::string of = x.get("of").text();
    const double tol = mc_number(x.get("tolerance")), rtol = mc_number(x.get("rtol"));
    const bool absolute = x.get("abs").kind() == 't';
    const std::string what = of.empty() ? "its output" : of;
    McField f;
    if (!mc_read(c, s, sname, of, f)) return;
    const std::size_t count = f.values.size();
    bool fine = true;
    auto bad = [&](const std::string &words) {
        fine = false;
        c.fail(words);
    };
    if (x.has("dtype") && f.dtype != mc_dtype(x.get("dtype").text())) {
        bad(what + ": dtype " + std::to_string(f.dtype) + ", expected " + x.get("dtype").text());
    }
    if (x.has("shape")) {
        std::vector<std::int64_t> want;
        for (const Node &e : x.get("shape").items()) want.push_back(e.integer());
        if (want != f.shape) bad(what + ": its shape differs from the expected shape");
    }
    if (x.has("text") && (!f.is_text || mc_first_text(f.text) != x.get("text").text())) {
        bad(what + ": text\n  got:  " + (f.is_text ? mc_first_text(f.text) : "(no text)") + "\n  want: " +
            x.get("text").text());
    }
    for (int neg = 0; neg < 2; ++neg) {
        const char *key = neg ? "not_contains" : "contains";
        if (!x.has(key)) continue;
        std::string joined = f.text;
        std::replace(joined.begin(), joined.end(), '\0', '\n');
        for (const Node &p : x.get(key).items()) {
            const bool has = f.is_text && joined.find(p.text()) != std::string::npos;
            if (has == static_cast<bool>(neg)) {
                bad(what + ": the text " + (neg ? "holds" : "lacks") + " \"" + p.text() + "\": " +
                    (f.is_text ? joined.substr(0, 600) : "(no text)"));
            }
        }
    }
    if (x.has("values")) {
        const std::vector<Node> want = x.get("values").items();
        if (count != want.size()) {
            bad(what + ": " + std::to_string(count) + " elements, expected " + std::to_string(want.size()));
        }
        for (std::size_t i = 0; i < want.size() && i < count; ++i) {
            if (!mc_close(f.values[i], mc_number(want[i]), tol, rtol, absolute)) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(f.values[i]) + ", expected " +
                    mc_g(mc_number(want[i])) + " (tolerance " + mc_g(tol) + ", rtol " + mc_g(rtol) +
                    (absolute ? ", sign-free)" : ")"));
            }
        }
    }
    for (int differ = 0; differ < 2; ++differ) {
        const char *key = differ ? "differs_from" : "same_as";
        if (!x.has(key)) continue;
        McField g;
        if (!mc_read_ref(c, x.get(key).text(), g)) continue;
        bool same = g.values.size() == count && f.is_text == g.is_text;
        if (same && f.is_text) same = f.text == g.text;
        for (std::size_t i = 0; same && !f.is_text && i < count; ++i) {
            same = mc_close(f.values[i], g.values[i], differ ? 0.0 : tol, differ ? 0.0 : rtol, absolute);
        }
        if (same == static_cast<bool>(differ)) {
            bad(what + (differ ? " is the same as " : " differs from ") + x.get(key).text());
        }
    }
    if (x.has("finite")) {
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(f.values[i])) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(f.values[i]) + " is not finite");
                break;
            }
        }
    }
    if (x.has("range")) {
        const std::vector<Node> r = x.get("range").items();
        const double lo = r.size() == 2 ? mc_number(r[0]) : 0.0, hi = r.size() == 2 ? mc_number(r[1]) : 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!(f.values[i] >= lo && f.values[i] <= hi)) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(f.values[i]) + " is outside [" + mc_g(lo) + ", " +
                    mc_g(hi) + "]");
                break;
            }
        }
    }
    if (x.has("rows_sum")) {
        const double want = mc_number(x.get("rows_sum"));
        const std::int64_t rows = f.shape.size() == 2 ? f.shape[0] : 1;
        const std::int64_t cols = rows > 0 && count ? static_cast<std::int64_t>(count) / rows : 0;
        for (std::int64_t i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (std::int64_t j = 0; j < cols; ++j) sum += f.values[static_cast<std::size_t>(i * cols + j)];
            if (!(std::fabs(sum - want) <= tol + rtol * std::fabs(want))) {
                bad(what + " row " + std::to_string(i) + " sums to " + mc_g(sum) + ", expected " + mc_g(want));
            }
        }
    }
    if (x.has("monotone")) {
        const bool up = x.get("monotone").text() == "up";
        for (std::size_t i = 1; i < count; ++i) {
            if (up ? f.values[i] < f.values[i - 1] : f.values[i] > f.values[i - 1]) {
                bad(what + " is not monotone " + x.get("monotone").text() + " at " + std::to_string(i));
                break;
            }
        }
    }
    if (x.has("in_set")) {
        const std::vector<Node> set = x.get("in_set").items();
        for (std::size_t i = 0; i < count; ++i) {
            bool found = false;
            for (const Node &p : set) found = found || mc_close(f.values[i], mc_number(p), tol, rtol, absolute);
            if (!found) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(f.values[i]) + " is in none of the expected values");
                break;
            }
        }
    }
    if (fine) check::pass();
}

// ---- the calls [mc_make, mc_method, mc_call] -------------------------------------------------------------------------

/// The construct values (the E records' form, case_value) as Keywords; false (printed) on one this runner cannot pass.
bool mc_construct(McCase &c, const Node &list, Keywords &out) {
    for (const Node &k : list.items()) {
        const std::string kind = k.get("kind").text();
        Value v;
        std::string why;
        if (!case_value(kind, k.get("value"), k.get("cols").integer(), v, why)) {
            c.fail("a construct value this runner cannot pass: " + why);
            return false;
        }
        if (kind == "str") v = Value(mc_text(k.get("value").text()));
        out.set(k.get("param").text(), v);
    }
    return true;
}

/// One call of the case; the call's answer slot, and whether it was refused (with its words). false: the runner could
/// not make the call (printed; nothing of it is checked).
bool mc_do(McCase &c, const Node &call, const std::string &op, const std::string &name, Estimator *on, McSlot &s) {
    if (op == "method") {
        Input X, y, w;
        Keywords kw;
        for (const Node &v : call.get("values").items()) {
            Value val;
            if (!mc_value(c, v, val)) return false;
            kw.set(v.get("key").text(), val);
        }
        for (const Node &a : call.get("arrays").items()) {
            Input in;
            if (!mc_array(c, a, in)) return false;
            const std::string to = a.get("to").text();
            if (to == "x") X = in;
            else if (to == "y") y = in;
            else if (to == "weights") w = in;
            else kw.array(a.get("key").text(), in);
        }
        s.answer = true;
        s.outs = on->call_member(name.c_str(), X, y, w, kw, s.value);
    } else if (op == "attribute") {
        const mojolearn::Outputs::Entry e = on->stored_attribute(name.c_str());
        McField f = mc_entry_field(e);
        if (e.present && !f.is_text) f.shape = on->attribute_shape(name.c_str());
        if (e.present && f.is_text) f.shape.clear();  // (a TEXT attribute: rank 0, as the C reads it)
        s.fields.emplace_back(name, std::move(f));
    } else if (op == "digest") {
        s.fields.emplace_back("digest", mc_text_field(on->fitted_digest()));
    } else if (op == "save") {
        s.bytes = on->save_bytes();
        s.fields.emplace_back("format", mc_text_field(mojolearn::model_format(s.bytes)));
        s.fields.emplace_back("length", mc_scalar(static_cast<double>(s.bytes.size())));
    } else if (op == "load") {
        const auto it = c.slots.find(call.get("on").text());
        if (it == c.slots.end() || it->second.bytes.empty()) {
            c.fail("load " + call.get("on").text() + ": no saved bytes (the save refused, or never made)");
            return false;
        }
        s.model = std::make_unique<Estimator>(mojolearn::load_bytes<Estimator>(it->second.bytes));
    } else if (op == "make") {
        Keywords kw;
        if (!mc_construct(c, call.get("construct"), kw)) return false;
        s.model = std::make_unique<Estimator>(name, kw);
    } else if (op == "clone") {
        s.model = std::make_unique<Estimator>(on->clone<Estimator>());
    } else if (op == "set_params") {
        Keywords kw;
        for (const Node &v : call.get("values").items()) {
            Value val;
            if (!mc_value(c, v, val)) return false;
            kw.set(v.get("key").text(), val);
        }
        on->set_params(kw);
    } else {
        c.fail("an op " + op + " this runner does not know");
        return false;
    }
    return true;
}

void mc_call(McCase &c, const Node &call) {
    const std::string op = call.get("op").text(), name = call.get("name").text();
    const std::string on_name = call.get("on").text(), as = call.get("as").text();
    c.op = op;
    Estimator *on = nullptr;
    if (op != "make" && op != "load") {
        const auto it = c.slots.find(on_name);
        if (it == c.slots.end() || !it->second.model) {
            c.fail("on " + on_name + ": no such state (refused, or never made)");
            return;
        }
        on = it->second.model.get();
    }
    McSlot s;
    bool refused = false;
    std::string got;
    try {
        if (!mc_do(c, call, op, name, on, s)) return;
    } catch (const mojolearn::Error &e) {
        refused = true;
        got = e.what();
    } catch (const std::exception &e) {
        refused = true;
        got = e.what();
    }
    Node r;
    if (mc_refusal_here(c, call.get("refusal"), r)) {
        mc_check_refusal(c, refused, got, r);
        return;
    }
    if (refused) {
        c.fail((name.empty() ? op : name) + " refused: " + got);
        return;
    }
    for (const Node &x : call.get("expect").items()) mc_expect(c, s, as, x);
    if (!as.empty()) c.slots[as] = std::move(s);
}

// [mc_files]
bool mc_files(McCase &c, const Node &files) {
    for (const Node &f : files.items()) {
        const std::string path = mc_case_dir() + "/" + f.get("name").text();
        const std::string text = f.get("text").text();
        std::FILE *fp = std::fopen(path.c_str(), "wb");
        bool ok = fp != nullptr && std::fwrite(text.data(), 1, text.size(), fp) == text.size();
        if (fp != nullptr && std::fclose(fp) != 0) ok = false;
        if (!ok) {
            c.fail("the case's file " + path + " could not be written");
            return false;
        }
    }
    return true;
}

/// [mc_run_case]: one M record; 1 replayed, 0 skipped (another column, or a classes word the C++ fit has no form for)
int member_case_record(const Node &r, const mojolearn::Column &col) {
    McCase c;
    c.lane = r.get("lane").text();
    c.name = r.get("name").text();
    c.col = &col;
    const int here = mc_column_matches(r.get("column").text(), col);
    if (here < 0) {
        c.fail("a column word " + r.get("column").text() + " this runner does not know");
        return 1;
    }
    if (here == 0) return 0;
    for (const Node &call : r.get("calls").items()) {
        const Node cl = call.get("classes");
        if (cl.kind() == 'i' && cl.integer() != 0 && cl.integer() != -1) {
            std::printf("SKIPPED: member case %s.%s: its fit states the classes word %lld; the C++ fit passes the core's "
                        "label encoding only (MOJOLEARN_CLASSES_GIVEN)\n",
                        c.lane.c_str(), c.name.c_str(), static_cast<long long>(cl.integer()));
            return 0;
        }
    }
    if (!mc_files(c, r.get("files"))) return 1;
    const Node est = r.get("estimator");
    if (est.kind() == 's') {
        Keywords kw;
        if (!mc_construct(c, r.get("construct"), kw)) return 1;
        bool refused = false;
        std::string got;
        McSlot self;
        try {
            self.model = std::make_unique<Estimator>(est.text(), kw);
        } catch (const std::exception &e) {
            refused = true;
            got = e.what();
        }
        Node ref;
        if (mc_refusal_here(c, r.get("refusal"), ref)) {
            mc_check_refusal(c, refused, got, ref);
            return 1;
        }
        if (refused) {
            c.fail(est.text() + " refused: " + got);
            return 1;
        }
        c.slots["$self"] = std::move(self);
    }
    c.call = 0;
    for (const Node &call : r.get("calls").items()) {
        mc_call(c, call);
        ++c.call;
    }
    return 1;
}

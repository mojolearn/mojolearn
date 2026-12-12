// SPDX-License-Identifier: Apache-2.0
//
// THE MEMBER CASE INTERPRETER of the C++ runner (lane mrun-g1, 2026-12-09; version 2: lane mrun2-g1; the form:
// docs/plans/CONFORMANCE_MEMBER_CASES.md sections 3 to 5 and 8; the records: tools/ops/conformance_cases.py
// `member_records`; THE REFERENCE: src/capi/tests/member_cases_run.h, whose function each piece names in brackets).
// Included by tests/conformance.cpp INSIDE its anonymous namespace, after its Node, stated_float and case_value. Each M
// record is ONE CASE replayed through the adapter's PUBLIC API: the case's estimator made by name
// (mojolearn::Estimator(name, Keywords)), then each call in order: a method by its Python name (Estimator::call_member:
// X, y, sample_weight, its keyword values, Keywords::array for the arrays its block takes), an attribute
// (Model::stored_attribute and attribute_shape), a save (save_bytes, model_format), a load (load_bytes), a make, a
// clone (clone()), set_params, a digest (fitted_digest); version 2: a public function (detail::FunctionTable, as the
// function cases call it), a handle attribute's RESULT (mojolearn_estimator_result read by detail::read_result), the
// training digest (training_digest), get_params()[key] (Model::get_param), state outputs taken as models
// (Outputs::take_models, detail::Adopted). After each call the refusal that applies on this library's column, else every
// expectation that applies. NO per-case code.
//
// Every word of the C interpreter is implemented with its meaning, version 2's included (mc_word_known lists them; a
// case naming another word FAILS naming it). A `framework` make is Estimator::from_framework; a dict value with text
// values is Value::dict(keys, numbers, texts) (lane thin9-g1: both were SKIPPED). A fit stating a classes COUNT above
// 0 (class codes with their count, the C form) passes it as the reserved INT keyword "__classes__" (lane del2; was
// SKIPPED); 0 / -1 / -2 replay as the fit's MOJOLEARN_CLASSES_GIVEN. What C++ reads differently: a
// get_param of an ESTIMATOR answers its handle as `integer` and `handle` (Value::integer() holds the handle).
// A ctor make ("SCVI.load") is Estimator::by_entry, adopted as the class the core answers.
//
// OWNERSHIP: every model of a case (its slots) is freed at the case's end, BEFORE the input buffers it may borrow (the
// header's BORROWED INPUTS rule: the case's `keep` is declared first, destroyed last). A
// failing check names the case (lane.name), the call index and its op.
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
    std::vector<unsigned char> raw;  // the bytes as stored (an input of a later call; `bits`)
};

struct McSlot {
    std::unique_ptr<Estimator> model;
    mojolearn::Outputs outs;
    double value = std::numeric_limits<double>::quiet_NaN();
    bool answer = false;
    std::vector<std::pair<std::string, McField>> fields;  // the first is the slot's one output
    std::vector<unsigned char> bytes;                      // a save's model file
    // version 2 `states`: an ESTIMATOR output's models, taken once (Outputs::take_models) and handed out by index
    std::map<std::string, std::vector<Estimator>> taken;
};

struct McCase {
    // (declared first, destroyed last: the input buffers outlive every model that may borrow them)
    std::deque<std::vector<unsigned char>> keep;
    std::map<std::string, McSlot> slots;
    std::string lane, name, op = "make";
    int call = -1;
    const mojolearn::Column *col = nullptr;
    std::string skip;  // a SKIP reason met while running (the case is reported SKIPPED, never passed)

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
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME:
    case MOJOLEARN_DTYPE_ESTIMATOR: {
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

/// The bytes of one element as stored (a complex dtype: one PART; 0 for a dtype with none) [mc_element_bytes].
std::int64_t mc_part_bytes(std::int64_t dtype) {
    if (dtype < 0) return 0;
    const std::int64_t size = mojolearn::detail::element_size(dtype);
    return (dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) ? size / 2 : size;
}

/// Element i of a field as an exact int64 (a handle, a family, a tensor id: never through a double when stored as
/// int64) [mc_word].
std::int64_t mc_word(const McField &f, std::size_t i) {
    if ((f.dtype == MOJOLEARN_DTYPE_I64 || f.dtype == MOJOLEARN_DTYPE_ESTIMATOR) && (i + 1) * 8 <= f.raw.size()) {
        std::int64_t w;
        std::memcpy(&w, f.raw.data() + 8 * i, 8);
        return w;
    }
    return i < f.values.size() ? static_cast<std::int64_t>(f.values[i]) : 0;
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

McField mc_tree_field(const mojolearn::NestedValue &v);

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
    // lane r8-cpp-rust: a top-level field the RESULT nests as a LIST / TUPLE leaf (MultiLabelBinarizer's
    // inverse_transform: "0" the tuple (1, 3)) is an entry holding its nested value (detail::read_result), no array:
    // read as the field it is, as the C runner reads it (mc_result_field "0": [1, 3]); it read the entry's NaN number
    if (e.tree) return mc_tree_field(*e.tree);
    return mc_scalar(e.number);
}

/// A nested value as one field: a leaf its field; a list / tuple of leaves their elements in order (dtype and bytes the
/// items' own); anything else (a mapping) no field.
McField mc_tree_field(const mojolearn::NestedValue &v) {
    using Form = mojolearn::NestedValue::Form;
    if (v.form() == Form::value) return mc_entry_field(v.entry());
    McField f;
    if (v.form() != Form::list && v.form() != Form::tuple) {
        f.none = true;
        return f;
    }
    for (const mojolearn::NestedValue &item : v) {  // small-loop(one container's few items)
        const McField g = mc_tree_field(item);
        if (f.dtype < 0) f.dtype = g.dtype;
        f.values.insert(f.values.end(), g.values.begin(), g.values.end());
        f.raw.insert(f.raw.end(), g.raw.begin(), g.raw.end());
    }
    f.shape.push_back(static_cast<std::int64_t>(v.size()));
    return f;
}

/// The entry `name` of a method's / function's answer (a dotted name walks the nested value: a mapping by key, a list
/// by index); false: no such output.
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

// [mc_read_quiet]: output `name` of slot s ("" its one output); `quiet` prints nothing (the `absent` check). A
// method's / function's "": its one data output, else its one scalar output (a function's), else the call's number.
bool mc_read(McCase &c, const McSlot &s, const std::string &sname, std::string name, McField &f, bool quiet = false) {
    if (s.answer) {
        if (name.empty()) {
            std::size_t data = 0, scalars = 0;
            std::string data_name, scalar_name;
            for (std::size_t k = 0; k < s.outs.size(); ++k) {
                const mojolearn::Outputs::Entry &e = s.outs[k];
                if (e.name.empty() && !e.present) continue;  // (the warnings' entry, if any)
                if (e.kind == MOJOLEARN_OUTPUT_KIND_SCALAR) {
                    ++scalars;
                    scalar_name = e.name;
                } else {
                    ++data;
                    data_name = e.name;
                }
            }
            if (data == 1) {
                name = data_name;
            } else if (data == 0 && scalars == 1) {
                name = scalar_name;
            } else if (data == 0 && scalars == 0) {
                f = mc_scalar(s.value);
                return true;
            } else {
                if (!quiet) {
                    c.fail(sname + " answers " + std::to_string(data + scalars) +
                           " outputs: the expectation names one (of)");
                }
                return false;
            }
        }
        if (mc_output(s.outs, name, f)) {
            if (quiet && f.none) return false;  // (absent: an output the call answered None)
            return true;
        }
        if (name == "value") {
            f = mc_scalar(s.value);
            return true;
        }
        if (!quiet) c.fail("no output " + name);
        return false;
    }
    for (const auto &field : s.fields) {
        if (name.empty() || field.first == name) {
            f = field.second;
            return true;
        }
    }
    if (!quiet) c.fail(sname + " holds no output " + (name.empty() ? std::string("(its one)") : name));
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

// ---- inputs [mc_values_h, mc_construct, mc_arrays] -------------------------------------------------------------------

/// version 2 `refs` [mc_ref_handles, mc_joined]: an estimator list ("drop" / "passthrough": drop_step /
/// passthrough_step), named by `names` ([]: a plain list).
bool mc_refs(McCase &c, const Node &v, Value &out) {
    const std::vector<Node> refs = v.get("refs").items(), names = v.get("names").items();
    std::vector<mojolearn::Nested> items;
    for (std::size_t k = 0; k < refs.size(); ++k) {
        const std::string ref = refs[k].text();
        const std::string item = k < names.size() ? names[k].text() : std::string();
        if (ref == "drop" || ref == "passthrough") {
            const mojolearn::Special word = ref == "drop" ? mojolearn::drop_step : mojolearn::passthrough_step;
            items.push_back(names.empty() ? mojolearn::Nested(word) : mojolearn::Nested(item, word));
            continue;
        }
        const auto it = c.slots.find(ref);
        if (it == c.slots.end() || !it->second.model) {
            c.fail("refs: " + ref + " is no state of this case");
            return false;
        }
        items.push_back(names.empty() ? mojolearn::Nested(*it->second.model) : mojolearn::Nested(item, *it->second.model));
    }
    out = Value::estimators(items);
    return true;
}

/// version 2 `dict` [mc_value_dict]: text keys or numeric keys with number values; text keys with text values too
/// (Value::dict(keys, numbers, texts)).
bool mc_dict(McCase &c, const Node &v, Value &out) {
    (void)c;
    const std::vector<Node> keys = v.get("dict_keys").items(), numbers = v.get("dict_numbers").items();
    std::vector<std::string> texts;
    bool any_text = false;
    for (const Node &t : v.get("dict_texts").items()) {
        texts.push_back(t.text());
        any_text = any_text || !t.text().empty();
    }
    if (any_text) {
        std::vector<std::string> ks;
        std::vector<double> nums;
        for (std::size_t k = 0; k < keys.size(); ++k) {
            ks.push_back(keys[k].text());
            nums.push_back(k < numbers.size() ? mc_number(numbers[k]) : 0.0);
        }
        texts.resize(keys.size());
        out = Value::dict(ks, nums, texts);
        return true;
    }
    if (v.get("numeric_keys").kind() == 't') {
        std::vector<std::pair<double, double>> entries;
        for (std::size_t k = 0; k < keys.size(); ++k) {
            entries.emplace_back(std::strtod(keys[k].text().c_str(), nullptr),
                                 k < numbers.size() ? mc_number(numbers[k]) : 0.0);
        }
        out = Value::dict(entries);
        return true;
    }
    std::vector<std::pair<std::string, double>> entries;
    for (std::size_t k = 0; k < keys.size(); ++k) {
        entries.emplace_back(keys[k].text(), k < numbers.size() ? mc_number(numbers[k]) : 0.0);
    }
    out = Value::dict(entries);
    return true;
}

/// A call value {key, kind, number, integer, text, tuple, texts, integers, ref; version 2: refs, dict, array, from} as
/// the Value passed [mc_values_h].
bool mc_value(McCase &c, const Node &v, Value &out) {
    const std::string kind = v.get("kind").text();
    const std::string from = v.get("from").text();
    if (!from.empty()) {
        // version 2 `from`: the value read from an earlier output (int / float: its first element; integers: its
        // elements as int64; tensors: the ids)
        McField f;
        if (!mc_read_ref(c, from, f)) return false;
        if ((kind == "int" || kind == "float") && f.values.empty()) {
            c.fail("value " + v.get("key").text() + ": " + from + " holds no element");
            return false;
        }
        if (kind == "int") {
            out = Value(mc_word(f, 0));
        } else if (kind == "float") {
            out = Value(f.values[0]);
        } else if (kind == "integers" || kind == "tensors") {
            std::vector<std::int64_t> ids;
            for (std::size_t i = 0; i < f.values.size(); ++i) ids.push_back(mc_word(f, i));
            out = kind == "integers" ? Value::integers(std::move(ids)) : Value::tensors(std::move(ids));
        } else {
            c.fail("a from value of kind " + kind + " this runner does not know");
            return false;
        }
        return true;
    }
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
    } else if (kind == "estimators") {
        return mc_refs(c, v, out);  // version 2 `refs`
    } else if (kind == "dict") {
        return mc_dict(c, v, out);  // version 2 `dict`
    } else if (kind == "array") {
        // version 2 `array_value`: MOJOLEARN_VALUE_ARRAY, the elements and their cols (0 a vector)
        std::vector<double> d;
        for (const Node &x : v.get("tuple").items()) d.push_back(mc_number(x));
        out = Value::array(std::move(d), v.get("cols").integer());
    } else {
        c.fail("a value of kind " + kind + " this runner does not know");
        return false;
    }
    return true;
}

/// The construct values (the E records' form, case_value; version 2: estimator / estimators (refs), dict, integers,
/// texts lists) as Keywords [mc_construct]; false (printed, or c.skip) on one this runner cannot pass.
bool mc_construct(McCase &c, const Node &list, Keywords &out) {
    for (const Node &k : list.items()) {
        const std::string kind = k.get("kind").text(), param = k.get("param").text();
        Value v;
        if (kind == "estimator") {
            const auto it = c.slots.find(k.get("ref").text());
            if (it == c.slots.end() || !it->second.model) {
                c.fail("construct " + param + ": " + k.get("ref").text() + " is no state of this case");
                return false;
            }
            v = Value(*it->second.model);  // version 2 `ref`
        } else if (kind == "estimators") {
            if (!mc_refs(c, k, v)) return false;
        } else if (kind == "dict") {
            if (!mc_dict(c, k, v)) return false;
        } else if (kind == "integers") {
            std::vector<std::int64_t> d;  // version 2 `construct_lists`
            for (const Node &x : k.get("value").items()) d.push_back(x.integer());
            v = Value::integers(std::move(d));
        } else if (kind == "texts") {
            std::vector<std::string> d;
            for (const Node &x : k.get("value").items()) d.push_back(mc_text(x.text()));
            v = Value::texts(d);
        } else {
            std::string why;
            if (!case_value(kind, k.get("value"), k.get("cols").integer(), v, why)) {
                c.fail("a construct value this runner cannot pass: " + why);
                return false;
            }
            if (kind == "str") v = Value(mc_text(k.get("value").text()));
        }
        out.set(param, v);
    }
    return true;
}

std::int64_t mc_dtype(const std::string &word) {
    if (word == "BOOL") return MOJOLEARN_DTYPE_BOOL;
    return dtype_word(word);
}

int mc_hex_digit(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/// One hexadecimal word of 2 x size digits (most significant first) into `size` bytes in the host's order; false on a
/// malformed word [mc_bits_bytes].
bool mc_hex_word(const std::string &w, std::int64_t size, unsigned char *out) {
    if (size < 1 || size > 8 || static_cast<std::int64_t>(w.size()) != 2 * size) return false;
    std::uint64_t u = 0;
    for (char ch : w) {
        const int d = mc_hex_digit(ch);
        if (d < 0) return false;
        u = (u << 4) | static_cast<std::uint64_t>(d);
    }
    if (size == 8) {
        std::memcpy(out, &u, 8);
    } else if (size == 4) {
        const auto v = static_cast<std::uint32_t>(u);
        std::memcpy(out, &v, 4);
    } else if (size == 2) {
        const auto v = static_cast<std::uint16_t>(u);
        std::memcpy(out, &v, 2);
    } else {
        out[0] = static_cast<unsigned char>(u);
    }
    return true;
}

/// Element (or complex part) i of a buffer of `dtype` written from d (a float dtype) or w (an integer dtype; BF16 its
/// bits) [mc_store].
void mc_store(unsigned char *b, std::int64_t dtype, std::int64_t i, double d, std::int64_t w) {
    switch (dtype) {
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { const float v = static_cast<float>(d); std::memcpy(b + 4 * i, &v, 4); break; }
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: std::memcpy(b + 8 * i, &d, 8); break;
    case MOJOLEARN_DTYPE_I32: { const auto v = static_cast<std::int32_t>(w); std::memcpy(b + 4 * i, &v, 4); break; }
    case MOJOLEARN_DTYPE_U32: { const auto v = static_cast<std::uint32_t>(w); std::memcpy(b + 4 * i, &v, 4); break; }
    case MOJOLEARN_DTYPE_I64: std::memcpy(b + 8 * i, &w, 8); break;
    case MOJOLEARN_DTYPE_BF16: { const auto v = static_cast<std::uint16_t>(w); std::memcpy(b + 2 * i, &v, 2); break; }
    case MOJOLEARN_DTYPE_I8: b[i] = static_cast<unsigned char>(static_cast<std::int8_t>(w)); break;
    default: b[i] = static_cast<unsigned char>(w); break;  // U8, BOOL
    }
}

/// version 2 `fill` [mc_fill_bytes]: n elements (parts) of `dtype` generated into b; each operation its own statement
/// (rounded on its own: no fused multiply-add), so every language makes the same words. false: an unknown rule.
bool mc_fill(const Node &fill, std::int64_t dtype, std::int64_t n, unsigned char *b) {
    const std::string rule = fill.get("rule").text();
    const bool real = dtype == MOJOLEARN_DTYPE_F32 || dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_C64 ||
                      dtype == MOJOLEARN_DTYPE_C128;
    const double start = mc_number(fill.get("start")), step = mc_number(fill.get("step"));
    const double stop = mc_number(fill.get("stop")), lo = mc_number(fill.get("lo")), hi = mc_number(fill.get("hi"));
    const std::vector<Node> values = fill.get("values").items();
    const std::int64_t len = static_cast<std::int64_t>(values.size()), times = fill.get("times").integer();
    std::int64_t x = fill.get("seed").integer();
    volatile double d = 0.0;  // (volatile: each operation rounded on its own, never contracted into a fused multiply-add)
    if (rule == "linspace" && n > 1) {
        const double span = stop - start;
        d = span / static_cast<double>(n - 1);
    }
    for (std::int64_t i = 0; i < n; ++i) {
        volatile double v = 0.0;
        std::int64_t w = 0;
        if (rule == "arange") {
            volatile double p = static_cast<double>(i) * step;
            v = start + p;
        } else if (rule == "linspace") {
            volatile double p = static_cast<double>(i) * d;
            v = (i == n - 1 && n > 1) ? stop : start + p;
        } else if (rule == "lcg") {
            x = (48271 * x) % 2147483647;  // exact in int64
            if (real) {
                volatile double u = static_cast<double>(x) / 2147483647.0;
                volatile double span = hi - lo;
                volatile double p = span * u;
                v = lo + p;
            } else {
                const auto ilo = static_cast<std::int64_t>(lo), ihi = static_cast<std::int64_t>(hi);
                w = ilo + x % (ihi - ilo + 1);
                v = static_cast<double>(w);
            }
        } else if (rule == "tile" && len > 0) {
            v = mc_number(values[static_cast<std::size_t>(i % len)]);
        } else if (rule == "repeat" && len > 0 && times > 0) {
            v = mc_number(values[static_cast<std::size_t>((i / times) % len)]);
        } else {
            return false;
        }
        if (rule != "lcg" || real) w = static_cast<std::int64_t>(v);
        mc_store(b, dtype, i, v, w);
    }
    return true;
}

/// One record array {key, to, dtype, shape, data, ref; version 2: bits, fill, ref with shape (reshape)}: its bytes in
/// its dtype (kept by the case), viewed by an Input of exactly its rank and extents [mc_arrays].
bool mc_array(McCase &c, const Node &a, Input &out) {
    const std::string ref = a.get("ref").text();
    if (!ref.empty()) {
        McField f;
        if (!mc_read_ref(c, ref, f)) return false;
        if (f.is_text) {
            c.keep.emplace_back(f.text.begin(), f.text.end());
            if (c.keep.back().empty()) c.keep.back().push_back(0);
            const std::int64_t n = f.shape.empty() ? 1 : f.shape[0];
            out = Input::texts(reinterpret_cast<const char *>(c.keep.back().data()), n);
            return true;
        }
        // version 2 `reshape`: the same elements under another shape
        const std::vector<Node> reshape = a.get("shape").items();
        if (!reshape.empty()) {
            std::int64_t count = 1, have = 1;
            std::vector<std::int64_t> shape;
            for (const Node &e : reshape) {
                shape.push_back(e.integer());
                count *= e.integer();
            }
            for (std::int64_t e : f.shape) have *= e;
            if (count != have) {
                c.fail("array " + a.get("key").text() + ": " + ref + " holds " + std::to_string(have) +
                       " elements, the reshape asks " + std::to_string(count));
                return false;
            }
            f.shape = shape;
        }
        if (f.raw.empty()) f.raw.push_back(0);
        c.keep.push_back(std::move(f.raw));
        out = Input::raw(c.keep.back().data(), f.dtype, static_cast<std::int64_t>(f.shape.size()), f.shape.data());
        return true;
    }
    const std::int64_t dtype = mc_dtype(a.get("dtype").text());
    std::vector<std::int64_t> shape;
    std::int64_t count = 1;
    for (const Node &e : a.get("shape").items()) {
        shape.push_back(e.integer());
        count *= e.integer();
    }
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
    const std::int64_t part = mc_part_bytes(dtype);
    if (part == 0) {
        c.fail("array " + a.get("key").text() + ": a dtype this runner does not know");
        return false;
    }
    const bool complex = dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128;
    if (a.has("bits") || a.has("fill")) {
        // version 2: the elements as IEEE / integer words, or generated by a fill rule
        const std::int64_t n = count * (complex ? 2 : 1);
        std::vector<unsigned char> b(static_cast<std::size_t>(std::max<std::int64_t>(1, n * part)));
        bool good = true;
        if (a.has("bits")) {
            const std::vector<Node> words = a.get("bits").items();
            good = static_cast<std::int64_t>(words.size()) == n;
            for (std::size_t i = 0; good && i < words.size(); ++i) {
                good = mc_hex_word(words[i].text(), part, b.data() + part * static_cast<std::int64_t>(i));
            }
        } else {
            good = mc_fill(a.get("fill"), dtype, n, b.data());
        }
        if (!good) {
            c.fail("array " + a.get("key").text() + ": its bits or fill could not be read");
            return false;
        }
        c.keep.push_back(std::move(b));
        out = Input::raw(c.keep.back().data(), dtype, static_cast<std::int64_t>(shape.size()), shape.data());
        return true;
    }
    // a complex array's data are its (re, im) parts, each written in the part's size
    std::vector<unsigned char> b(static_cast<std::size_t>(std::max<std::int64_t>(1, part * static_cast<std::int64_t>(data.size()))));
    for (std::size_t i = 0; i < data.size(); ++i) {
        const double d = mc_number(data[i]);
        const std::int64_t w = data[i].kind() == 'i' ? data[i].integer() : static_cast<std::int64_t>(d);
        mc_store(b.data(), dtype, static_cast<std::int64_t>(i), d, w);
    }
    c.keep.push_back(std::move(b));
    out = Input::raw(c.keep.back().data(), dtype, static_cast<std::int64_t>(shape.size()), shape.data());
    return true;
}

// ---- refusals and expectations [mc_refusal_here, mc_check_refusal, mc_close, mc_view_of, mc_other_side, mc_expect] ----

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
    // version 2 `contains_all`: the list's other phrases ("also") are in the words too
    for (const Node &p : r.get("also").items()) good = good && got.find(p.text()) != std::string::npos;
    if (good) check::pass();
    else c.fail("refused with\n  got:  " + got + "\n  want (" + match + "): " + want);
}

/// version 2 `or_served` [mc_or_served]
bool mc_or_served(const Node &r) { return r.get("or_served").kind() == 't'; }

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

/// version 2: a side of an expectation as a view (its selection, then its apply); rows x cols: the first axis and the
/// rest (rank 0 / 1: cols 1). idx: each selected element's flat index in the stored output (bits read its bytes).
struct McView {
    std::vector<double> v;
    std::vector<std::int64_t> idx;
    std::int64_t rows = 0, cols = 1;
};

/// [mc_view_of]: the view of f under the expectation's `<prefix>at / row / col / apply` (prefix "" or "ref_"); false
/// (printed) when an index is outside the output
bool mc_view_of(McCase &c, const McField &f, const Node &x, const std::string &prefix, const std::string &what,
                McView &w) {
    const std::int64_t n = static_cast<std::int64_t>(f.values.size());
    w.v = f.values;
    w.idx.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) w.idx[static_cast<std::size_t>(i)] = i;
    w.rows = !f.shape.empty() && f.shape[0] > 0 ? f.shape[0] : n;
    w.cols = w.rows > 0 ? n / w.rows : 1;
    if (w.cols < 1) w.cols = 1;
    const Node at = x.get((prefix + "at").c_str()), row = x.get((prefix + "row").c_str()),
               col = x.get((prefix + "col").c_str());
    const bool has_at = x.has((prefix + "at").c_str()), has_row = x.has((prefix + "row").c_str()),
               has_col = x.has((prefix + "col").c_str());
    if (has_at || has_row || has_col) {
        const std::vector<Node> ats = at.items();
        const std::int64_t m = has_at ? static_cast<std::int64_t>(ats.size())
                                      : (has_row && has_col ? 1 : (has_row ? w.cols : w.rows));
        std::int64_t rr = has_row ? row.integer() : 0, cc = has_col ? col.integer() : 0;
        if (rr < 0) rr += w.rows;
        if (cc < 0) cc += w.cols;
        if ((has_row && (rr < 0 || rr >= w.rows)) || (has_col && (cc < 0 || cc >= w.cols))) {
            c.fail(what + ": " + prefix + "row / " + prefix + "col outside its " + std::to_string(w.rows) + " x " +
                   std::to_string(w.cols));
            return false;
        }
        std::vector<double> v;
        std::vector<std::int64_t> idx;
        for (std::int64_t i = 0; i < m; ++i) {
            std::int64_t flat;
            if (has_at) {
                flat = ats[static_cast<std::size_t>(i)].integer();
                if (flat < 0) flat += n;
            } else if (has_row && has_col) {
                flat = rr * w.cols + cc;
            } else if (has_row) {
                flat = rr * w.cols + i;
            } else {
                flat = i * w.cols + cc;
            }
            if (flat < 0 || flat >= n) {
                c.fail(what + ": element " + std::to_string(flat) + " is outside its " + std::to_string(n));
                return false;
            }
            v.push_back(w.v[static_cast<std::size_t>(flat)]);
            idx.push_back(flat);
        }
        w.v = std::move(v);
        w.idx = std::move(idx);
        w.rows = m;
        w.cols = 1;
    }
    const std::string apply = x.get((prefix + "apply").c_str()).text();
    if (apply.empty()) return true;
    if (apply == "exp" || apply == "log" || apply == "sqrt" || apply == "neg" || apply == "abs") {
        for (double &e : w.v) {
            e = apply == "exp" ? std::exp(e) : apply == "log" ? std::log(e) : apply == "sqrt" ? std::sqrt(e)
              : apply == "neg" ? -e : std::fabs(e);
        }
        return true;
    }
    if (apply == "sort_rows") {
        for (std::int64_t i = 0; i < w.rows; ++i) {
            const auto first = w.v.begin() + i * w.cols;
            if (i * w.cols + w.cols <= static_cast<std::int64_t>(w.v.size())) std::sort(first, first + w.cols);
        }
        return true;
    }
    if (apply == "transpose") {
        std::vector<double> t(w.v.size());
        for (std::int64_t i = 0; i < w.rows; ++i) {
            for (std::int64_t j = 0; j < w.cols && i * w.cols + j < static_cast<std::int64_t>(w.v.size()); ++j) {
                t[static_cast<std::size_t>(j * w.rows + i)] = w.v[static_cast<std::size_t>(i * w.cols + j)];
            }
        }
        w.v = std::move(t);
        std::swap(w.rows, w.cols);
        return true;
    }
    // the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows)
    const bool per_row = apply == "sum_rows" || apply == "argmax_rows";
    const std::int64_t m = per_row ? w.rows : 1, span = per_row ? w.cols : static_cast<std::int64_t>(w.v.size());
    std::vector<double> v(static_cast<std::size_t>(m));
    for (std::int64_t i = 0; i < m; ++i) {
        double acc = 0.0;
        std::int64_t best = 0;
        for (std::int64_t j = 0; j < span; ++j) {
            const double e = w.v[static_cast<std::size_t>(i * span + j)];
            if (apply == "argmax_rows") {
                if (e > w.v[static_cast<std::size_t>(i * span + best)]) best = j;
            } else if (apply == "count_nonzero") {
                acc += e != 0.0 ? 1.0 : 0.0;
            } else {
                acc += e;
            }
        }
        v[static_cast<std::size_t>(i)] = apply == "argmax_rows" ? static_cast<double>(best)
                                       : apply == "count" ? static_cast<double>(span)
                                       : apply == "mean" ? (span > 0 ? acc / static_cast<double>(span)
                                                                     : std::numeric_limits<double>::quiet_NaN())
                                       : acc;
    }
    w.v = std::move(v);
    w.idx.clear();
    w.rows = m;
    w.cols = 1;
    return true;
}

/// [mc_other_side]: the reference read, its ref_* view, then ref_scale / ref_shift and ref_plus / ref_minus element by
/// element (a one-element side broadcast)
bool mc_other_side(McCase &c, const Node &x, const std::string &ref, const std::string &what, McView &w) {
    McField g;
    if (!mc_read_ref(c, ref, g)) return false;
    if (!mc_view_of(c, g, x, "ref_", what, w)) return false;
    if (x.has("ref_scale")) {
        const double a = mc_number(x.get("ref_scale"));
        for (double &e : w.v) e = a * e;
    }
    if (x.has("ref_shift")) {
        const double b = mc_number(x.get("ref_shift"));
        for (double &e : w.v) e = e + b;
    }
    for (int minus = 0; minus < 2; ++minus) {
        const char *key = minus ? "ref_minus" : "ref_plus";
        if (!x.has(key)) continue;
        McField h;
        if (!mc_read_ref(c, x.get(key).text(), h)) return false;
        if (h.values.size() != w.v.size() && h.values.size() != 1) {
            c.fail(what + ": " + x.get(key).text() + " holds " + std::to_string(h.values.size()) +
                   " elements, the other side " + std::to_string(w.v.size()));
            return false;
        }
        for (std::size_t i = 0; i < w.v.size(); ++i) {
            const double d = h.values[h.values.size() == 1 ? 0 : i];
            w.v[i] = minus ? w.v[i] - d : w.v[i] + d;
        }
    }
    return true;
}

void mc_expect(McCase &c, const McSlot &s, const std::string &sname, const Node &x) {
    if (mc_column_matches(x.get("column").text(), *c.col) != 1) return;
    const std::string of = x.get("of").text();
    const double tol = mc_number(x.get("tolerance")), rtol = mc_number(x.get("rtol"));
    const bool absolute = x.get("abs").kind() == 't';
    const std::string what = of.empty() ? "its output" : of;
    McField f;
    bool fine = true;
    auto bad = [&](const std::string &words) {
        fine = false;
        c.fail(words);
    };
    if (x.has("absent")) {
        // version 2 `absent`: the call answers no output of that name
        if (mc_read(c, s, sname, of, f, true)) bad(what + ": answered, expected absent");
        if (fine) check::pass();
        return;
    }
    if (!mc_read(c, s, sname, of, f)) return;
    if (x.has("dtype") && f.dtype != mc_dtype(x.get("dtype").text())) {
        bad(what + ": dtype " + std::to_string(f.dtype) + ", expected " + x.get("dtype").text());
    }
    if (x.has("shape")) {
        std::vector<std::int64_t> want;
        for (const Node &e : x.get("shape").items()) want.push_back(e.integer());
        bool same = want.size() == f.shape.size();
        for (std::size_t k = 0; same && k < want.size(); ++k) same = want[k] < 0 || want[k] == f.shape[k];  // shape_any
        if (!same) bad(what + ": its shape differs from the expected shape");
    }
    if (f.is_text && (x.has("at") || x.has("count"))) {
        // lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values
        // are its NUL-ended strings (a tail without its NUL one more), never a numeric view, which a TEXT field does not
        // have: `count` counts them, `at` selects them for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
        std::vector<std::string> values;
        std::size_t start = 0;
        for (std::size_t i = 0; i < f.text.size(); ++i) {
            if (f.text[i] == '\0') {
                values.push_back(f.text.substr(start, i - start));
                start = i + 1;
            }
        }
        if (start < f.text.size()) values.push_back(f.text.substr(start));
        if (x.has("count") && static_cast<std::int64_t>(values.size()) != x.get("count").integer())
            bad(what + ": " + std::to_string(values.size()) + " elements, expected " +
                std::to_string(x.get("count").integer()));
        if (x.has("at")) {
            for (const Node &p : x.get("at").items()) {
                const std::int64_t k = p.integer();
                if (k < 0 || k >= static_cast<std::int64_t>(values.size())) {
                    bad(what + ": value " + std::to_string(k) + " is outside its text");
                } else if (x.has("text") && values[static_cast<std::size_t>(k)] != mc_text(x.get("text").text())) {
                    bad(what + "[" + std::to_string(k) + "]: text\n  got:  " + values[static_cast<std::size_t>(k)] +
                        "\n  want: " + mc_text(x.get("text").text()));
                }
            }
            return;
        }
    }
    if (x.has("text") && (!f.is_text || mc_first_text(f.text) != mc_text(x.get("text").text()))) {
        bad(what + ": text\n  got:  " + (f.is_text ? mc_first_text(f.text) : "(no text)") + "\n  want: " +
            mc_text(x.get("text").text()));
    }
    for (int neg = 0; neg < 2; ++neg) {
        const char *key = neg ? "not_contains" : "contains";
        if (!x.has(key)) continue;
        std::string joined = f.text;
        std::replace(joined.begin(), joined.end(), '\0', '\n');
        for (const Node &p : x.get(key).items()) {
            const std::string phrase = mc_text(p.text());  // (version 2: {case_dir} replaced)
            const bool has = f.is_text && joined.find(phrase) != std::string::npos;
            if (has == static_cast<bool>(neg)) {
                bad(what + ": the text " + (neg ? "holds" : "lacks") + " \"" + phrase + "\": " +
                    (f.is_text ? joined.substr(0, 600) : "(no text)"));
            }
        }
    }
    McView w;
    if (!mc_view_of(c, f, x, "", what, w)) return;
    const std::vector<double> &v = w.v;
    const std::size_t n = v.size();
    if (x.has("values")) {
        const std::vector<Node> want = x.get("values").items();
        if (n != want.size()) bad(what + ": " + std::to_string(n) + " elements, expected " + std::to_string(want.size()));
        for (std::size_t i = 0; i < want.size() && i < n; ++i) {
            if (!mc_close(v[i], mc_number(want[i]), tol, rtol, absolute)) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(v[i]) + ", expected " + mc_g(mc_number(want[i])) +
                    " (tolerance " + mc_g(tol) + ", rtol " + mc_g(rtol) + (absolute ? ", sign-free)" : ")"));
            }
        }
    }
    if (x.has("bits")) {
        // version 2 `bits`: the selected elements' stored bytes (a complex output: its parts)
        const std::int64_t size = mc_part_bytes(f.dtype);
        const std::vector<Node> words = x.get("bits").items();
        if (n != words.size()) bad(what + ": " + std::to_string(n) + " elements, expected " + std::to_string(words.size()) + " words");
        for (std::size_t i = 0; i < words.size() && i < n && i < w.idx.size(); ++i) {
            unsigned char want[8] = {0};
            const std::int64_t at = w.idx[i];
            const bool ok = mc_hex_word(words[i].text(), size, want) &&
                            static_cast<std::size_t>((at + 1) * size) <= f.raw.size() &&
                            std::memcmp(f.raw.data() + at * size, want, static_cast<std::size_t>(size)) == 0;
            if (!ok) bad(what + "[" + std::to_string(i) + "]: stored word differs from " + words[i].text());
        }
    }
    for (int differ = 0; differ < 2; ++differ) {
        const char *key = differ ? "differs_from" : "same_as";
        if (!x.has(key)) continue;
        const std::string ref = x.get(key).text();
        if (f.is_text && !x.has("ref_apply") && !x.has("at")) {
            // a TEXT output against another: byte for byte
            McField g;
            if (!mc_read_ref(c, ref, g)) continue;
            const bool same = g.is_text && f.text == g.text;
            if (same == static_cast<bool>(differ)) bad(what + (differ ? " is the same as " : " differs from ") + ref);
            continue;
        }
        McView o;
        if (!mc_other_side(c, x, ref, what, o)) continue;
        bool same = o.v.size() == n || o.v.size() == 1 || n == 1;
        const std::size_t m = std::max(n, o.v.size());
        for (std::size_t i = 0; same && i < m; ++i) {
            same = mc_close(v[n == 1 ? 0 : i], o.v[o.v.size() == 1 ? 0 : i], differ ? 0.0 : tol, differ ? 0.0 : rtol,
                            absolute);
        }
        if (same == static_cast<bool>(differ)) bad(what + (differ ? " is the same as " : " differs from ") + ref);
    }
    for (int which = 0; which < 3; ++which) {
        // version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
        static const char *const names[] = {"less_than", "at_most", "ratio_to"};
        if (!x.has(names[which])) continue;
        const std::string ref = x.get(names[which]).text();
        McView o;
        if (!mc_other_side(c, x, ref, what, o)) continue;
        if (o.v.size() != n && o.v.size() != 1 && n != 1) {
            bad(what + ": " + std::to_string(n) + " elements against " + ref + "'s " + std::to_string(o.v.size()));
            continue;
        }
        const std::size_t m = std::max(n, o.v.size());
        const double ratio = mc_number(x.get("ratio"));
        for (std::size_t i = 0; i < m; ++i) {
            const double a = v[n == 1 ? 0 : i], b = o.v[o.v.size() == 1 ? 0 : i];
            const bool good = which == 0 ? a < b : which == 1 ? a <= b + tol
                                                              : std::fabs(a / b - ratio) <= tol + rtol * std::fabs(ratio);
            if (!good) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(a) + " is not " + names[which] + " " + ref + " (" +
                    mc_g(b) + (which == 2 ? ", ratio)" : ")"));
                break;
            }
        }
    }
    if (x.has("finite")) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(v[i])) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(v[i]) + " is not finite");
                break;
            }
        }
    }
    if (x.has("nan")) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isnan(v[i])) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(v[i]) + " is not NaN");
                break;
            }
        }
    }
    if (!f.is_text && x.has("count") && static_cast<std::int64_t>(n) != x.get("count").integer()) {
        bad(what + ": " + std::to_string(n) + " elements, expected " + std::to_string(x.get("count").integer()));
    }
    if (x.has("distinct")) {
        bool done = false;
        for (std::size_t i = 0; i < n && !done; ++i) {
            for (std::size_t j = i + 1; j < n && !done; ++j) {
                if (v[i] == v[j]) {
                    bad(what + "[" + std::to_string(i) + "] = " + what + "[" + std::to_string(j) + "] = " + mc_g(v[i]) +
                        ": not distinct");
                    done = true;
                }
            }
        }
    }
    if (x.has("partition")) {
        // the same grouping as the labels: equal here iff equal there (labels up to renaming)
        const std::vector<Node> p = x.get("partition").items();
        if (n != p.size()) {
            bad(what + ": " + std::to_string(n) + " elements, the partition " + std::to_string(p.size()));
        } else {
            std::vector<double> labels;
            for (const Node &e : p) labels.push_back(mc_number(e));
            bool done = false;
            for (std::size_t a = 0; a < n && !done; ++a) {
                for (std::size_t b = a + 1; b < n && !done; ++b) {
                    if ((v[a] == v[b]) != (labels[a] == labels[b])) {
                        bad(what + ": elements " + std::to_string(a) + " and " + std::to_string(b) + " are " +
                            (v[a] == v[b] ? "together" : "apart") + ", the partition has them " +
                            (labels[a] == labels[b] ? "together" : "apart"));
                        done = true;
                    }
                }
            }
        }
    }
    if (x.has("range")) {
        const std::vector<Node> r = x.get("range").items();
        const double lo = r.size() == 2 ? mc_number(r[0]) : 0.0, hi = r.size() == 2 ? mc_number(r[1]) : 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(v[i] >= lo && v[i] <= hi)) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(v[i]) + " is outside [" + mc_g(lo) + ", " + mc_g(hi) +
                    "]");
                break;
            }
        }
    }
    if (x.has("rows_sum")) {
        const double want = mc_number(x.get("rows_sum"));
        const std::int64_t rows = (f.shape.size() == 2 && n == f.values.size()) ? f.shape[0] : 1;
        const std::int64_t cols = rows > 0 && n ? static_cast<std::int64_t>(n) / rows : 0;
        for (std::int64_t i = 0; i < rows; ++i) {
            double sum = 0.0;
            for (std::int64_t j = 0; j < cols; ++j) sum += v[static_cast<std::size_t>(i * cols + j)];
            if (!(std::fabs(sum - want) <= tol + rtol * std::fabs(want))) {
                bad(what + " row " + std::to_string(i) + " sums to " + mc_g(sum) + ", expected " + mc_g(want));
            }
        }
    }
    if (x.has("monotone")) {
        const bool up = x.get("monotone").text() == "up";
        for (std::size_t i = 1; i < n; ++i) {
            if (up ? v[i] < v[i - 1] : v[i] > v[i - 1]) {
                bad(what + " is not monotone " + x.get("monotone").text() + " at " + std::to_string(i));
                break;
            }
        }
    }
    for (int negate = 0; negate < 2; ++negate) {
        // in_set: every element is one of these; not_in (version 2): none is
        const char *key = negate ? "not_in" : "in_set";
        if (!x.has(key)) continue;
        const std::vector<Node> set = x.get(key).items();
        for (std::size_t i = 0; i < n; ++i) {
            bool found = false;
            for (const Node &p : set) found = found || mc_close(v[i], mc_number(p), tol, rtol, absolute);
            if (found == static_cast<bool>(negate)) {
                bad(what + "[" + std::to_string(i) + "] = " + mc_g(v[i]) + " is " +
                    (negate ? "one of" : "in none of") + " the expected values");
                break;
            }
        }
    }
    if (fine) check::pass();
}

// ---- the calls [mc_make, mc_method, mc_function, mc_take_states, mc_call] -------------------------------------------

/// [mc_make]: `cls` made from its construct values; a named constructor ("SCVI.load": a name with a dot, version 2
/// `ctor`) through the C entry Estimator's constructor calls, adopted as the class the core answers. Throws the core's
/// refusal; false (printed, or c.skip): a value this runner cannot pass.
bool mc_make(McCase &c, const std::string &cls, const Node &construct, std::unique_ptr<Estimator> &out) {
    Keywords kw;
    if (!mc_construct(c, construct, kw)) return false;
    if (cls.find('.') == std::string::npos) {
        out = std::make_unique<Estimator>(cls, kw);
        // lane fix-convc-audit (the C runner's rule, src/capi/tests/member_cases_run.h `mc_make`): the state is of the
        // class the core answers (a named constructor's state is the class it constructs: LanguageModel(config) is a
        // Sequential, whose methods a later call names): made again by the entry, adopted as the core's class
        if (mojolearn::detail::state_class(out->handle()) != cls) {
            out.reset();
            out = std::make_unique<Estimator>(Estimator::by_entry(cls.c_str(), kw));
        }
    } else {
        out = std::make_unique<Estimator>(Estimator::by_entry(cls.c_str(), kw));  // a named constructor's entry
    }
    return true;
}

/// A `framework` make [mc_make]: Estimator::from_framework (mojolearn_estimator_new_framework) with the construct.
bool mc_make_framework(McCase &c, const Node &fw, const Node &construct, std::unique_ptr<Estimator> &out) {
    Keywords kw;
    if (!mc_construct(c, construct, kw)) return false;
    out = std::make_unique<Estimator>(Estimator::from_framework(
        fw.get("framework").text().c_str(), fw.get("model").text().c_str(), fw.get("mode").text().c_str(), kw));
    return true;
}

/// version 2 `states` [mc_take_states]: each {of, at, as} of the call's answer taken as a state of the case: an
/// ESTIMATOR output's models (Outputs::take_models, taken once, handed out by index); a RESULT with a "family" field
/// (mojolearn_estimator_result's form): handle of[at], family family[at]; else of's int64 pairs (family, handle).
void mc_take_states(McCase &c, McSlot &answer, const std::string &sname, const Node &list) {
    for (const Node &e : list.items()) {
        const std::string of = e.get("of").text(), as = e.get("as").text();
        const std::int64_t at = e.get("at").integer();
        McSlot made;
        try {
            const mojolearn::Outputs::Entry *entry = answer.answer ? answer.outs.find(of) : nullptr;
            if (entry != nullptr && entry->states) {
                answer.taken[of] = answer.outs.take_models(of);
            }
            const auto taken = answer.taken.find(of);
            if (taken != answer.taken.end()) {
                if (at < 0 || static_cast<std::size_t>(at) >= taken->second.size() || !taken->second[static_cast<std::size_t>(at)]) {
                    c.fail("states: " + of + " holds no state at " + std::to_string(at));
                    continue;
                }
                made.model = std::make_unique<Estimator>(std::move(taken->second[static_cast<std::size_t>(at)]));
            } else {
                McField f, fam;
                if (!mc_read(c, answer, sname, of, f)) continue;
                const bool has_family = mc_read(c, answer, sname, "family", fam, true);
                std::int64_t family = -1, state = 0;
                if (has_family && static_cast<std::size_t>(at) < f.values.size() &&
                    static_cast<std::size_t>(at) < fam.values.size()) {
                    state = mc_word(f, static_cast<std::size_t>(at));
                    family = mc_word(fam, static_cast<std::size_t>(at));
                } else if (!has_family && static_cast<std::size_t>(2 * at + 1) < f.values.size()) {
                    family = mc_word(f, static_cast<std::size_t>(2 * at));
                    state = mc_word(f, static_cast<std::size_t>(2 * at + 1));
                } else if (!has_family && at == 0 && f.values.size() == 1) {
                    // a function's scalar state handle (lm_corpus.prepare's corpus, check_cv's cv: the schema's
                    // handle_of; the dynamic FunctionTable answers it as one word, its family not answered): the handle
                    // alone, its family that of its class (below), as the C runner's mc_take_states
                    state = mc_word(f, 0);
                }
                if (state == 0) {
                    c.fail("states: " + of + " holds no state at " + std::to_string(at));
                    continue;
                }
                const std::string cls = mojolearn::detail::state_class(state);
                if (family < 0) {
                    std::int64_t described = -1, kind = 0, n_params = 0;
                    if (cls.empty() || mojolearn_estimator_describe(cls.c_str(), &described, &kind, &n_params) != 0) {
                        c.fail("states: " + of + " = " + std::to_string(state) + " is not a live state handle (no class)");
                        continue;
                    }
                    family = described;
                }
                mojolearn::detail::Adopted adopted(std::string(), family, state, has_family);  // owned now
                adopted.estimator = cls;
                made.model = std::make_unique<Estimator>(std::move(adopted));
            }
        } catch (const std::exception &ex) {
            c.fail("states: " + of + ": " + ex.what());
            continue;
        }
        c.slots[as] = std::move(made);
    }
}

/// The call's values as Keywords; false (printed, or c.skip): one this runner cannot pass.
bool mc_keywords(McCase &c, const Node &call, Keywords &kw) {
    for (const Node &v : call.get("values").items()) {
        Value val;
        if (!mc_value(c, v, val)) return false;
        kw.set(v.get("key").text(), val);
    }
    return true;
}

/// One call of the case; the call's answer slot, and whether it was refused (with its words). false: the runner could
/// not make the call (printed, or c.skip; nothing of it is checked).
bool mc_do(McCase &c, const Node &call, const std::string &op, const std::string &name, Estimator *on, McSlot &s) {
    if (op == "method") {
        Input X, y, w;
        Keywords kw;
        if (!mc_keywords(c, call, kw)) return false;
        // a fit stating its classes COUNT (class codes 0 .. count-1, the C form): the reserved INT keyword
        // "__classes__", which mojolearn_member_fit and _call_named both take (lane core-audit3 C1); 0 / -1 / -2: the
        // fit's own MOJOLEARN_CLASSES_GIVEN
        const Node cl = call.get("classes");
        if (cl.kind() == 'i' && cl.integer() > 0) kw.set("__classes__", Value(static_cast<std::int64_t>(cl.integer())));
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
    } else if (op == "function") {
        // version 2 [mc_function]: the public function by its path, every array in the block as ranked (the call the
        // function cases make, detail::FunctionTable); its scalar outputs are entries of their names
        Keywords kw;
        if (!mc_keywords(c, call, kw)) return false;
        std::vector<std::string> keys;
        std::vector<Input> arrays;
        for (const Node &a : call.get("arrays").items()) {
            Input in;
            if (!mc_array(c, a, in)) return false;
            keys.push_back(a.get("key").text());
            arrays.push_back(in);
        }
        std::vector<const char *> names;
        for (const std::string &k : keys) names.push_back(k.c_str());
        const mojolearn::detail::FunctionTable table(name.c_str());
        const mojolearn::detail::Pack values = mojolearn::detail::pack(kw);
        s.answer = true;
        s.outs = table.call(names.data(), arrays.data(), arrays.size(), values);
    } else if (op == "result") {
        // version 2: the RESULT of a handle-valued attribute (mojolearn_estimator_result), its fields by name
        mojolearn::detail::ResultGuard kept;
        mojolearn::detail::check(mojolearn_estimator_result(on->handle(), name.c_str(), &kept.handle),
                                 "estimator_result");
        s.answer = true;
        s.outs = mojolearn::detail::read_result(kept.handle);
    } else if (op == "attribute") {
        const mojolearn::Outputs::Entry e = on->stored_attribute(name.c_str());
        McField f = mc_entry_field(e);
        if (e.present && !f.is_text) f.shape = on->attribute_shape(name.c_str());
        if (e.present && f.is_text) f.shape.clear();  // (a TEXT attribute: rank 0, as the C reads it)
        s.fields.emplace_back(name, std::move(f));
    } else if (op == "digest") {
        s.fields.emplace_back("digest", mc_text_field(on->fitted_digest()));
    } else if (op == "training_digest") {
        s.fields.emplace_back("digest", mc_text_field(on->training_digest()));  // version 2
    } else if (op == "get_param") {
        // version 2: get_params()[key] as the C's five fields (an ESTIMATOR's handle is Value::integer())
        const Value v = on->get_param(name.c_str());
        const bool estimator = v.kind() == MOJOLEARN_VALUE_ESTIMATOR;
        s.fields.emplace_back("kind", mc_scalar(static_cast<double>(v.kind())));
        s.fields.emplace_back("number", mc_scalar(v.number()));
        s.fields.emplace_back("integer", mc_scalar(static_cast<double>(v.integer())));
        s.fields.emplace_back("handle", mc_scalar(estimator ? static_cast<double>(v.integer()) : 0.0));
        s.fields.emplace_back("text", mc_text_field(v.kind() == MOJOLEARN_VALUE_TEXT ? v.text() : std::string()));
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
        if (call.has("framework")) {
            if (!mc_make_framework(c, call.get("framework"), call.get("construct"), s.model)) return false;
        } else if (!mc_make(c, name, call.get("construct"), s.model)) {
            return false;
        }
    } else if (op == "clone") {
        s.model = std::make_unique<Estimator>(on->clone<Estimator>());
    } else if (op == "set_params") {
        Keywords kw;
        if (!mc_keywords(c, call, kw)) return false;
        on->set_params(kw);
    // lane adopt-go-cpp: the core-forms words (src/capi/tests/member_cases_core_forms.json), each through the header's
    // adoption of the core's answer [member_cases_run.h: the same words]
    } else if (op == "present") {
        // B1: the attribute's whole answer, one RESULT (Model::present)
        s.answer = true;
        s.outs = on->present(name.c_str());
    } else if (op == "get_params") {
        // B4: get_params(deep) whole, one RESULT (Model::get_params); name "deep" asks deep=True
        s.answer = true;
        s.outs = on->get_params(name == "deep");
    } else if (op == "closed") {
        // B8b: the class's closed words left as the thread's refusal (buf NULL, cap -1), read as every refusal is
        // (detail::core_error: the core's kind and message)
        const std::int64_t rc = mojolearn_estimator_closed_text(on->estimator_name(), nullptr, -1, nullptr);
        if (rc == 0) {
            c.fail("mojolearn_estimator_closed_text(buf NULL, cap -1) answered, not refused");
            return false;
        }
        const mojolearn::Error e = mojolearn::detail::core_error(rc, "estimator_closed_text");
        s.fields.emplace_back("kind", mc_text_field(e.kind()));
        s.fields.emplace_back("message", mc_text_field(e.what()));
        s.fields.emplace_back("text", mc_text_field(e.what()));
    } else if (op == "items_refuse") {
        // R13: the item count with *items MOJOLEARN_ITEMS_REFUSE (list_attribute's ask): a non-list attribute is the
        // core's refusal
        const std::vector<mojolearn::Matrix<double>> items = on->list_attribute(name.c_str());
        s.fields.emplace_back("items", mc_scalar(static_cast<double>(items.size())));
    } else if (op == "state_save") {
        // R15: the state blob and the class it holds, read from the blob by the core (detail::state_class_of; save_blob
        // itself names the class the model knows)
        mojolearn::SavedModel saved = on->save_blob();
        s.fields.emplace_back("class", mc_text_field(mojolearn::detail::state_class_of(saved.blob)));
        s.fields.emplace_back("length", mc_scalar(static_cast<double>(saved.blob.size())));
        s.bytes = std::move(saved.blob);
    } else if (op == "state_load") {
        // R15: a state from an earlier state_save's blob with NO class expected (detail::load_blob with "")
        const auto it = c.slots.find(call.get("on").text());
        if (it == c.slots.end() || it->second.bytes.empty()) {
            c.fail("state_load " + call.get("on").text() + ": no saved blob (the state_save refused, or never made)");
            return false;
        }
        const std::vector<unsigned char> &blob = it->second.bytes;
        s.model = std::make_unique<Estimator>(
            mojolearn::detail::load_blob(blob.data(), static_cast<std::int64_t>(blob.size()), std::string()));
    } else if (op == "attribute_cm") {
        // B6: the attribute read column-major (Model::attribute_column_major), turned back to row-major HERE, so
        // `same_as` compares it with the row-major read: equal only if the core wrote the exact column-major order
        std::vector<std::int64_t> ext;
        const std::vector<double> cm = on->attribute_column_major(name.c_str(), ext);
        McField f;
        f.dtype = MOJOLEARN_DTYPE_F64;
        f.shape = ext;
        f.values.resize(cm.size());
        std::vector<std::int64_t> coord(ext.size(), 0);
        for (std::size_t q = 0; q < cm.size(); ++q) {  // row-major element q: its coordinates, then its column-major index
            std::size_t rest = q;
            for (std::size_t a = ext.size(); a-- > 0;) {
                const std::size_t e = static_cast<std::size_t>(ext[a]);
                coord[a] = static_cast<std::int64_t>(rest % e);
                rest /= e;
            }
            std::size_t at = 0, step = 1;
            for (std::size_t a = 0; a < ext.size(); ++a) {
                at += static_cast<std::size_t>(coord[a]) * step;
                step *= static_cast<std::size_t>(ext[a]);
            }
            f.values[q] = cm[at];
        }
        f.raw.resize(f.values.size() * sizeof(double));
        if (!f.values.empty()) std::memcpy(f.raw.data(), f.values.data(), f.raw.size());
        s.fields.emplace_back(name, std::move(f));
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
    if (op != "make" && op != "load" && op != "function" && op != "state_load") {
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
    bool here = mc_refusal_here(c, call.get("refusal"), r);
    if (here && !refused && mc_or_served(r)) here = false;  // version 2: served, so checked
    if (here) {
        mc_check_refusal(c, refused, got, r);
        return;
    }
    if (refused) {
        c.fail((name.empty() ? op : name) + " refused: " + got);
        return;
    }
    for (const Node &x : call.get("expect").items()) mc_expect(c, s, as, x);
    if (call.has("states")) mc_take_states(c, s, as, call.get("states"));  // version 2
    if (!as.empty()) c.slots[as] = std::move(s);
}

// [mc_files]: the case's files under {case_dir} (version 2 `hex`: its bytes)
bool mc_files(McCase &c, const Node &files) {
    for (const Node &f : files.items()) {
        const std::string path = mc_case_dir() + "/" + f.get("name").text();
        std::string text = f.get("text").text();
        if (f.has("hex") && f.get("hex").kind() == 's') {
            const std::string hex = f.get("hex").text();
            text.clear();
            for (std::size_t k = 0; k + 1 < hex.size(); k += 2) {
                text.push_back(static_cast<char>(16 * mc_hex_digit(hex[k]) + mc_hex_digit(hex[k + 1])));
            }
        }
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

/// [mc_word_known]: the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS: every one)
bool mc_word_known(const std::string &word) {
    static const char *const known[] = {
        "ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill", "reshape",
        "function", "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only", "at", "row",
        "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most",
        "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus",
        "ref_minus", "case_dir_expect", "or_served", "contains_all", "hex",
        // lane adopt-go-cpp: the core-forms words (named_fit: call_member's plain fit asks the RESULT, core-forms B2)
        "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm", "named_fit"};
    for (const char *k : known) {
        if (word == k) return true;
    }
    return false;
}

void mc_skipped(const McCase &c, const std::string &why) {
    std::printf("SKIPPED: member case %s.%s: %s\n", c.lane.c_str(), c.name.c_str(), why.c_str());
}

/// [mc_run_case]: one M record; 1 replayed, 0 skipped (another column, or a SKIPPED word: printed with its reason)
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
    // version 2: every word the case uses must be one this runner implements (a partly updated runner never passes a
    // case by ignoring a key)
    for (const Node &w : r.get("words").items()) {
        // (lane adopt-go-cpp: deleted core_forms_pending, the words of member_cases_core_forms.json that SKIPPED a
        // case: each is in mc_word_known now, implemented in mc_do)
        if (!mc_word_known(w.text())) {
            c.fail("a word this runner does not implement: " + w.text());
            return 1;
        }
    }
    if (!mc_files(c, r.get("files"))) return 1;
    const Node est = r.get("estimator");
    if (est.kind() == 's') {
        bool refused = false, made = false;
        std::string got;
        McSlot self;
        try {
            made = mc_make(c, est.text(), r.get("construct"), self.model);
        } catch (const std::exception &e) {
            refused = true;
            got = e.what();
        }
        if (!refused && !made) {
            if (!c.skip.empty()) mc_skipped(c, c.skip);
            return c.skip.empty() ? 1 : 0;
        }
        Node ref;
        bool refusal = mc_refusal_here(c, r.get("refusal"), ref);
        if (refusal && !refused && mc_or_served(ref)) refusal = false;  // version 2
        if (refusal) {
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
        if (!c.skip.empty()) {
            mc_skipped(c, c.skip);
            return 0;
        }
        ++c.call;
    }
    return 1;
}

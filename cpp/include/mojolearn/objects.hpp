// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// THE OBJECTS THAT HOLD A FIT (hand-written, generic; lane w779): scipy.interpolate's classes, from the manifest's
// "objects". `interpolate::CubicSpline s(x, y, {{"bc_type", "natural"}});` calls the object's fit once and holds its
// outputs and the arguments its methods take; `s(t)`, `s.derivative()` are each one call of a public function with them.
// Nothing is computed here, and nothing here names an object, an argument or a function: the generated classes
// (functions.hpp) do.
#ifndef MOJOLEARN_CPP_OBJECTS_HPP
#define MOJOLEARN_CPP_OBJECTS_HPP

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "mojolearn.hpp"

namespace mojolearn {

/// The points asked for: one array of them (anything an Input is made from), or the coordinate arrays, one per dimension,
/// which broadcast against one another (SciPy's `(X, Y)`): `interpolate::griddata(points, values, {x, y})`.
class Points {
public:
    template <class A, std::enable_if_t<std::is_convertible_v<A &&, Input>, int> = 0>
    Points(A &&array) : items_{Input(std::forward<A>(array))} {}

    Points(std::initializer_list<Input> coordinates) : items_(coordinates) {}
    explicit Points(std::vector<Input> coordinates) : items_(std::move(coordinates)) {}

    /// One array as Input takes it: `{data, {rows, cols}}`, `{data, rows, cols}`.
    template <class T, detail::if_array_element<T> = 0>
    Points(const T *data, std::initializer_list<std::int64_t> shape) : items_{Input(data, shape)} {}
    template <class T, detail::if_element<T> = 0>
    Points(const T *data, std::int64_t rows, std::int64_t cols, Layout layout = Layout::row_major)
        : items_{Input(data, rows, cols, layout)} {}

    std::vector<Input>::const_iterator begin() const noexcept { return items_.begin(); }
    std::vector<Input>::const_iterator end() const noexcept { return items_.end(); }
    std::size_t size() const noexcept { return items_.size(); }

private:
    std::vector<Input> items_;
};

namespace detail {

using ObjectNames = std::vector<const char *>;

/// What a class's constructor without a fit takes, so that it is never the one of no arguments (BFGS()).
struct Unmade {};

/// What a held argument is that was not given: `value`, always (`when` "") or where the argument `when` is the text `is`.
struct ObjectRule {
    const char *param;
    Value value;
    const char *when;
    const char *is;
};

/// A method's own value: its name, the function's, whether it stands for a held one when given.
struct OwnValue {
    const char *name;
    const char *target;
    bool falls;
};

/// The construction of an object: its name, the arrays and values its fit gets, the outputs kept (those in `numbers` one
/// integer each), the values the constructor takes, the arguments held, their rules.
struct ObjectRow {
    const char *name;
    ObjectNames fit_arrays, fit_values, keeps, numbers, takes, holds;
    std::vector<ObjectRule> defaults;
};

/// A method: its name, the arrays and values its function gets, its own values, the outputs its object keeps and their
/// numbers, the rules on that object's held values (no object: on the values of this call that are not given); of the
/// object it answers, the method's own arguments it holds from then on and the held ones it does not get.
struct ObjectMethod {
    const char *name;
    ObjectNames arrays, values;
    std::vector<OwnValue> own;
    ObjectNames keeps, numbers;
    std::vector<ObjectRule> sets;
    ObjectNames replaces, drops;
};

/// What an object holds. The caller's arrays are held as views, as every Input is (never copied): they must outlive the
/// object. A fit's outputs are the object's own, shared by its copies.
class HeldFit {
public:
    /// An array the object's fit made, by its name (a spline's coefficients "c").
    const AnyArray &array(std::string_view name) const {
        for (std::size_t k = answers_.size(); k-- > 0;) {  // small-loop(the fits behind the object, the last first)
            if (answers_[k]->find(name) != nullptr) return answers_[k]->array(name);
        }
        throw Error("KeyError: mojolearn: the object made no array '" + std::string(name) + "'");
    }

    /// A value the object holds, by its name ("extrapolate"); nullptr when it holds none.
    const Value *value(std::string_view name) const noexcept { return find(values_, name); }

    /// The array held under `name`, the caller's or a fit's; absent when it holds none (lane w813: an operator lends
    /// the other object's).
    Input lent(std::string_view name) const {
        for (const auto &a : arrays_) {  // small-loop(an object's arrays)
            if (a.first == name) return a.second;
        }
        return Input();
    }

    /// The array held under `name` with what goes with it where a function takes the object (lane w1325, the schema's
    /// "stands_for"): held arrays, {the function's argument, the held name}, and values.
    Input lent_with(std::string_view name, std::initializer_list<std::pair<const char *, const char *>> arrays,
                    std::initializer_list<std::pair<const char *, Value>> values) const {
        auto goes = std::make_shared<Beside>();
        for (const auto &a : arrays) goes->arrays.emplace_back(a.first, lent(a.second));  // small-loop(at most a few)
        goes->values.assign(values.begin(), values.end());
        return lent(name).with_beside(std::move(goes));
    }

protected:
    using Arrays = std::vector<std::pair<std::string, Input>>;
    using Values = std::vector<std::pair<std::string, Value>>;

    HeldFit() = default;

    /// The object's arguments: `arrays` as given (a list's items under one name), `params` by name.
    void take(const ObjectRow &row, const Arrays &arrays, const Keywords &params) {
        given_values_.clear();
        for (const auto &item : params.items()) {  // small-loop(the arguments given)
            if (!has(row.takes, item.first)) unexpected(row.name, item.first);
            put(given_values_, item.first, item.second);
        }
        for (const auto &a : arrays) {
            if (has(row.holds, a.first)) arrays_.push_back(a);
        }
        for (const auto &v : given_values_) {
            if (has(row.holds, v.first)) values_.push_back(v);
        }
        rule(values_, row.defaults, given_values_, false);
    }

    /// The fit: one call of `table` with the arguments given.
    void fit(const ObjectRow &row, const FunctionTable &table, const Arrays &arrays) {
        keep(row.name, row.keeps, row.numbers, ask(table, row.fit_arrays, row.fit_values, arrays, given_values_));
    }

    /// The object a function answers (make_interp_spline's BSpline): `answer` kept, and what it holds of the values given.
    void answered(const ObjectRow &row, const Pack &given, Outputs answer) {
        Values named;
        for (const char *name : row.takes) {  // small-loop(the function's values)
            if (std::optional<Value> v = given.plain(name)) named.emplace_back(name, std::move(*v));
        }
        for (const auto &v : named) {
            if (has(row.holds, v.first)) values_.push_back(v);
        }
        rule(values_, row.defaults, named, false);
        keep(row.name, row.keeps, row.numbers, std::move(answer));
    }

    /// A method's call with what the object holds, its own `arrays` and its own values by name.
    Outputs call(const ObjectMethod &m, const FunctionTable &table, const Arrays &own, const Keywords &params) const {
        Arrays arrays;
        Values values = values_;
        gather(m, own, params, arrays, values);
        if (m.keeps.empty()) rule(values, m.sets, values, false);  // (`derivative(x)` is of order 1)
        return ask(table, m.arrays, m.values, arrays, values);
    }

    /// This object as the one a method answers, after the method's call: what it holds less what the method drops, the
    /// method's own arguments where they stand for held ones, what its rules say, the outputs kept.
    void become(const ObjectMethod &m, const FunctionTable &table, const Arrays &own, const Keywords &params) {
        Arrays arrays;
        Values values = values_;
        gather(m, own, params, arrays, values);
        Outputs answer = ask(table, m.arrays, m.values, arrays, values);
        const Values seen = values_;
        arrays_.erase(std::remove_if(arrays_.begin(), arrays_.end(), [&](const auto &a) {
            return has(m.drops, a.first) || (has(m.replaces, a.first) && named(own, a.first));
        }), arrays_.end());
        for (const auto &a : own) {
            if (has(m.replaces, a.first)) arrays_.push_back(a);
        }
        values_.erase(std::remove_if(values_.begin(), values_.end(), [&](const auto &v) { return has(m.drops, v.first); }),
                      values_.end());
        for (const char *name : m.replaces) {
            if (const Value *v = find(values, name)) put(values_, name, *v);
        }
        rule(values_, m.sets, seen, true);
        keep(m.name, m.keeps, m.numbers, std::move(answer));
    }

private:
    static bool named(const Arrays &arrays, std::string_view name) {
        for (const auto &a : arrays) {
            if (a.first == name) return true;
        }
        return false;
    }

    /// What a method's call is made with: `values` (the held ones) with the method's own, `arrays` the held ones but for
    /// those an own array of the same name stands for (a spline's points x, not its data's), then its own.
    void gather(const ObjectMethod &m, const Arrays &own, const Keywords &params, Arrays &arrays, Values &values) const {
        for (const auto &item : params.items()) {  // small-loop(the arguments given)
            const OwnValue *mine = nullptr;
            for (const OwnValue &o : m.own) {
                if (item.first == o.name) mine = &o;
            }
            if (mine == nullptr) unexpected(m.name, item.first);
            if (!(mine->falls && item.second.kind() == MOJOLEARN_VALUE_NONE)) put(values, mine->target, item.second);
        }
        for (const auto &a : arrays_) {
            if (!named(own, a.first)) arrays.push_back(a);
        }
        arrays.insert(arrays.end(), own.begin(), own.end());
    }

    static bool has(const ObjectNames &names, std::string_view name) {
        for (const char *n : names) {
            if (name == n) return true;
        }
        return false;
    }

    static const Value *find(const Values &values, std::string_view name) noexcept {
        for (const auto &v : values) {
            if (v.first == name) return &v.second;
        }
        return nullptr;
    }

    static void put(Values &values, std::string_view name, const Value &value) {
        for (auto &v : values) {
            if (v.first == name) {
                v.second = value;
                return;
            }
        }
        values.emplace_back(std::string(name), value);
    }

    [[noreturn]] static void unexpected(const char *what, const std::string &name) {
        throw Error("TypeError: " + std::string(what) + " got an unexpected keyword argument '" + name + "'");
    }

    /// The held values the rules say, the first that holds of each argument.
    static void rule(Values &held, const std::vector<ObjectRule> &rules, const Values &seen, bool over) {
        std::vector<std::string_view> done;
        for (const ObjectRule &r : rules) {  // small-loop(the schema's rules, at most two)
            bool skip = false;
            for (std::string_view d : done) skip = skip || d == r.param;
            const Value *given = over ? nullptr : find(held, r.param);
            if (skip || (given != nullptr && given->kind() != MOJOLEARN_VALUE_NONE)) continue;
            if (*r.when != '\0') {
                const Value *word = find(seen, r.when);
                if (word == nullptr || word->kind() != MOJOLEARN_VALUE_TEXT || word->text() != r.is) continue;
            }
            put(held, r.param, r.value);
            done.push_back(r.param);
        }
    }

    static Outputs ask(const FunctionTable &table, const ObjectNames &arrays, const ObjectNames &values,
                       const Arrays &given, const Values &named) {
        std::vector<const char *> names;
        std::vector<Input> inputs;
        for (const char *name : arrays) {  // small-loop(the function's arrays; a list's items share their name)
            for (const auto &a : given) {
                if (a.first == name) {
                    names.push_back(name);
                    inputs.push_back(a.second);
                }
            }
        }
        Pack pack;
        for (const char *name : values) {  // small-loop(the function's values)
            if (const Value *v = find(named, name)) pack.add(name, *v);
        }
        return table.call(names.data(), inputs.data(), inputs.size(), pack);
    }

    /// The outputs a fit answered, held: the array of a name replaces the one held under it.
    void keep(const char *what, const ObjectNames &keeps, const ObjectNames &numbers, Outputs answer) {
        const auto held = std::make_shared<const Outputs>(std::move(answer));
        for (const char *name : keeps) {  // small-loop(the outputs kept)
            if (held->find(name) == nullptr) {
                throw Error("RuntimeError: mojolearn: " + std::string(what) + " answered no " + name);
            }
            if (has(numbers, name)) {
                const AnyArray &a = held->array(name);
                put(values_, name, a.size() > 0 ? Value(a.data<std::int64_t>()[0])
                                                : Value(static_cast<std::int64_t>(held->scalar(name))));
                continue;
            }
            Input view = record_part(*held, name);
            bool placed = false;
            for (auto &a : arrays_) {
                if (a.first == name) {
                    a.second = view;
                    placed = true;
                }
            }
            if (!placed) arrays_.emplace_back(name, view);
        }
        answers_.push_back(held);
    }

    Arrays arrays_;
    Values values_;
    Values given_values_;  // the constructor's arguments, for its fit
    std::vector<std::shared_ptr<const Outputs>> answers_;
};

} // namespace detail
} // namespace mojolearn

#endif // MOJOLEARN_CPP_OBJECTS_HPP

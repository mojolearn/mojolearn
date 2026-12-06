// SPDX-License-Identifier: Apache-2.0
//
// The tests' only helper (no test framework): CHECK(condition) and expect_error(line, call, text, what) count passes and
// failures; summary() prints them and is the runner's exit status (nonzero on any failure).
#ifndef MOJOLEARN_CPP_TESTS_CHECK_HPP
#define MOJOLEARN_CPP_TESTS_CHECK_HPP

#include <cstdio>
#include <exception>
#include <string>

#include "mojolearn/mojolearn.hpp"

namespace check {

inline int &failures() {
    static int n = 0;
    return n;
}

inline int &passes() {
    static int n = 0;
    return n;
}

inline void fail(int line, const std::string &what) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what.c_str());
    ++failures();
}

inline void pass() { ++passes(); }

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        if (condition) {                                                                                               \
            ::check::pass();                                                                                           \
        } else {                                                                                                       \
            ::check::fail(__LINE__, #condition);                                                                       \
        }                                                                                                              \
    } while (0)

/// `call` must throw a mojolearn::Error whose text CONTAINS `text` (R's expect_error(fixed = TRUE)); "" accepts any.
template <class F>
void expect_error(int line, F &&call, const std::string &text, const std::string &what) {
    try {
        call();
    } catch (const mojolearn::Error &e) {
        if (std::string(e.what()).find(text) == std::string::npos) {
            fail(line, what + ": expected the text <" + text + ">, got <" + e.what() + ">");
        } else {
            pass();
        }
        return;
    } catch (const std::exception &e) {
        fail(line, what + ": a non-mojolearn exception <" + e.what() + ">");
        return;
    }
    fail(line, what + ": no error; expected <" + text + ">");
}

/// `call` must not throw; a mojolearn::Error is reported with its text.
template <class F>
void expect_ok(int line, F &&call, const std::string &what) {
    try {
        call();
        pass();
    } catch (const std::exception &e) {
        fail(line, what + ": " + e.what());
    }
}

inline int summary(const char *suite) {
    std::printf("%s: %d passed, %d failed\n", suite, passes(), failures());
    return failures() == 0 ? 0 : 1;
}

} // namespace check

#endif // MOJOLEARN_CPP_TESTS_CHECK_HPP

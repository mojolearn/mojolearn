// SPDX-License-Identifier: Apache-2.0
//! THE TEXT BUFFER PROTOCOL of the amended ABI 9 C interface, by the raw C calls the runtime makes
//! (capi/mojolearn_core.h mojolearn_estimator_get_param: "*text_length is ALWAYS written; a buffer too short
//! (text_cap <= *text_length) is refused and nothing is written into it: call again with *text_length + 1 bytes";
//! capi/tests/smoke_p3w1b.h: criterion "gini", length 4).
//!
//! Its own test binary, so its own process: these calls take no process lock (the crate's locks are private), and no
//! other thread of this process calls the library while they run (header "THREADS").

use std::ptr;

use mojolearn_sys as sys;

#[test]
fn a_short_buffer_is_refused_with_the_length_then_the_length_reads_the_text() {
    let (mut family, mut state) = (0i64, 0i64);
    // SAFETY: a NUL-terminated name and no values (n 0, every array NULL: NULL RULES "keys, kinds, numbers by n");
    // family and state live locals.
    let rc = unsafe {
        sys::mojolearn_estimator_new_named(
            c"RandomForestClassifier".as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut family,
            &mut state,
        )
    };
    assert_eq!(rc, 0);
    let mut short = [0x55u8; 2];
    let mut length = -1i64;
    // SAFETY: short is 2 writable bytes and text_cap says so; length a live local; the other outs NULL ("text_buf
    // (asks the length) and every out may be NULL").
    let rc = unsafe {
        sys::mojolearn_estimator_get_param(
            state,
            c"criterion".as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            short.as_mut_ptr().cast(),
            2,
            &mut length,
            ptr::null_mut(),
        )
    };
    assert_ne!(rc, 0, "a 2-byte buffer for \"gini\" is refused");
    assert_eq!(length, 4, "the length is written also when the buffer is refused");
    assert_eq!(short, [0x55, 0x55], "nothing is written into a refused buffer");
    let mut buf = [0u8; 5];
    // SAFETY: buf is length + 1 writable bytes and text_cap says so.
    let rc = unsafe {
        sys::mojolearn_estimator_get_param(
            state,
            c"criterion".as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            5,
            &mut length,
            ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(&buf, b"gini\0");
    // SAFETY: the live handle this test made, freed once.
    assert_eq!(unsafe { sys::mojolearn_member_free(family, state) }, 0);
}

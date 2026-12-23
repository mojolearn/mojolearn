/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
 *
 * adapters/select/mojolearn_select.c -- WHICH CORE LIBRARY AN ADAPTER LOADS (lane old-python-release, 2026-12-08).
 *
 * THE ONE PLACE THE CHOICE IS MADE, for all ten adapters (tools/ops/adapter_templates/plan.py COLUMN_CHOICE names this
 * file and its words). An installed Mojolearn holds one core library per column and mode in one directory, listed in
 * that directory's columns.json (written by tools/ops/capi_wheel.py `columns`, which tools/ops/capi_build.sh and the
 * release's packer call). A library counts as installed when its file is there, or, for a packed set (its row's
 * "packed" field, tools/ops/packed_sets.py), when its archive is (the Python adapter unpacks it at its first use). The
 * rule, in order:
 *
 *   1. AN EXPLICIT CHOICE WINS: the name the caller passes (the adapter's argument, else MOJOLEARN_LIB_NAME), e.g.
 *      mojolearn_core_sm_80_fast. It must be a library of columns.json; otherwise an error naming the installed ones.
 *   2. ELSE THE INSTALLED GPU LIBRARY OF THE ASKED MODE WHOSE DEVICE IS PRESENT (the mode: MOJOLEARN_NUMERIC_MODE,
 *      identical when unset; MOJOLEARN_VENDOR=cuda|hip|metal limits it to that vendor, =cpu skips it), in this order:
 *        cuda   the library built for the device's compute capability (sm_<major><minor>), else the PTX library of the
 *               highest target at or below that capability (a row whose "code" is "ptx", tools/ops/
 *               release_targets.py DEVICE CODE: the driver compiles PTX for the card it is on, so a PTX library
 *               built for sm_NN serves that capability and every newer one). A release ships sm_89 `identical`
 *               (cubins) and PTX libraries in both modes (sm_80, sm_75), so an sm_89 card asking `identical` gets
 *               sm_89_identical and asking `fast` gets sm_80_fast (the sm_89 fast set was the same PTX), an sm_86 or
 *               sm_90 card gets the sm_80 libraries and an sm_75 card the sm_75 ones; below the lowest PTX target no
 *               NVIDIA library answers (identical: the CPU library; fast: refused)
 *        hip    the library built for the device's architecture (gfx<...> of the kernel driver's topology)
 *        metal  on Apple silicon, when this macOS is not older than the library's minimum and Metal starts (THE METAL
 *               RULE, `sel_metal`)
 *   3. ELSE THE CPU LIBRARY (mojolearn_core). When a Metal library is installed and cannot run here, one message says
 *      why, naming the macOS found, the minimum and how to force a choice: the program form prints it on standard
 *      error; the shared library hands its text to the adapter once (`mojolearn_select_note`), which says it the way
 *      its language does (standard error is not shown in the MATLAB desktop or an R GUI).
 *   4. ELSE AN ERROR: a GPU library is installed, its device is absent, and no CPU library is installed.
 *   A Metal library NAMED under rule 1 that cannot run here is an error in the same words, never the CPU library.
 *
 * THE PROBES ask the OS or the driver only, and load no Mojolearn code: NVIDIA through the driver's own library
 * (libcuda.so.1: cuInit, cuDeviceGetCount, cuDeviceGetAttribute of the compute capability), AMD through the kernel
 * driver's topology files (/sys/class/kfd/kfd/topology/nodes/<n>/properties, gfx_target_version), Apple through the
 * macOS version (sysctl) and the Metal framework (THE START CHECK, `sel_metal_starts`). Nothing else is computed: the
 * adapters call this and open what it answers.
 *
 * THREADS. The three exported functions hold one lock for their whole call, and Metal's answer is kept for the process
 * (`sel_metal`): two threads that ask at once get one start check, one answer and one message.
 *
 * TWO FORMS from this one file:
 *   a shared library (libmojolearn_select.so / .dylib, shipped beside the core libraries) for the adapters that open
 *   the core at run time (Python, Julia, MATLAB, Lean):
 *     int64_t mojolearn_select_library(const char *libdir, const char *explicit_name, char *out, int64_t cap)
 *       0: `out` holds the library name (mojolearn_core or mojolearn_core_<target>_<mode>);
 *       1: `out` holds the error text (the rule above, the installed libraries, what was probed; or the host check:
 *          a Linux x86-64 CPU without x86-64-v3 is refused before anything is chosen)
 *       2: `out` holds the ROCm two-runtime refusal (an AMD library chosen while another HIP / HSA copy is loaded)
 *     int64_t mojolearn_select_note(char *out, int64_t cap)
 *       1: `out` holds the message of rule 3's fall-back, handed over once per process; 0: nothing to say
 *     int64_t mojolearn_select_metal(const char *libdir, char *out, int64_t cap)
 *       THE METAL RULE alone, asked by a Metal library already loaded (a program linked with it when it was built, on
 *       whatever Mac it now runs: src/core/column_forward.mojo `column_metal_device_refusal`): 0 it can run here, 1
 *       `out` holds why not
 *   Before it answers an AMD library it also bounds MAX's device memory manager for this process (THE PROCESS SETUP
 *   BEFORE THE CORE IS OPENED, below) and loads the HIP / HSA runtimes by the bare names the Mojo runtime uses (the
 *   single-runtime step, below), so every adapter that opens the core at run time gets both steps from here.
 *   a program (built with -DMOJOLEARN_SELECT_MAIN) for the adapters that link the core when they are built (Rust
 *   build.rs, Go's environment script, C++'s CMake, the Mojo language package's link line):
 *     mojolearn_select <libdir> [explicit name]   prints the name and exits 0, or prints the error and exits 1
 *     mojolearn_select --metal-start [probe file] the start check in a process of its own, run by either form
 *                                                 (`sel_start_asked`): prints "ok" or the reason
 *   The explicit name may also come from MOJOLEARN_LIB_NAME in both forms (an empty argument reads it). Both forms
 *   give the same answer: the rule above, on AMD as on NVIDIA (SEL_LINKED_AMD, at main, is the one switch of the
 *   program form's answer on AMD). The program form prepares no process: the program it names a library for runs
 *   later, in a process of its own, where the AMD library bounds MAX's device memory manager itself at its first use
 *   (src/core/process_setup.mojo).
 *
 * A TEST VARIABLE, read by the program form only: MOJOLEARN_SELECT_KFD_ROOT=<dir> makes the AMD probe read <dir> in
 * place of the kernel driver's topology directory, so the install checks can test the AMD rule on a machine with no
 * AMD GPU (tools/ops/install_checks.sh). MOJOLEARN_SELECT_CUDA_CC=<major*10+minor> likewise stands for the NVIDIA
 * driver's compute capability, so the NVIDIA rule is tested for sm_75, sm_80, sm_86, sm_89, sm_90 and sm_120 with no
 * NVIDIA GPU (tools/tests/test_select_choice.py, tools/ops/install_checks.sh). MOJOLEARN_SELECT_MACOS=<version> stands
 * for a Mac of that macOS, and MOJOLEARN_SELECT_METAL_INIT=ok or an error text for what starting Metal gives, so THE
 * METAL RULE is tested on any machine. The program says on stderr that any is set; the shared library that ships never
 * reads them, so no process that opens the core at run time can have its choice moved by them (the tests build a shared
 * library of their own with -DMOJOLEARN_SELECT_TEST, which does). Not for users: to choose a library, name it (MOJOLEARN_LIB_NAME).
 *
 * Build: cc -O2 -shared -fPIC -o libmojolearn_select.so mojolearn_select.c -ldl   (macOS: -dynamiclib, .dylib)
 *        cc -O2 -DMOJOLEARN_SELECT_MAIN -o mojolearn_select mojolearn_select.c -ldl
 */
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h> /* posix_spawn (THE START CHECK's own process) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h> /* strcasecmp (the ROCm switch's words) */
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h> /* _NSGetEnviron (a macOS shared library has no `environ`) */
#include <sys/sysctl.h>  /* sysctlbyname (the macOS version, THE METAL RULE) */
#define SEL_ENVIRON (*_NSGetEnviron())
#else
extern char **environ;
#define SEL_ENVIRON environ
#endif

/* the test variables (A TEST VARIABLE, the header) exist in the program form and in a test's own build only */
#if defined(MOJOLEARN_SELECT_MAIN) || defined(MOJOLEARN_SELECT_TEST)
#define SEL_TEST_VARIABLES 1
#endif

#define SEL_MAX 64 /* the columns of one platform: the CPU library and every (target, mode) of release_targets.py */
#define SEL_TEXT 128

typedef struct {
    char library[SEL_TEXT]; /* mojolearn_core or mojolearn_core_<target>_<mode> */
    char target[SEL_TEXT];  /* host, sm_75, sm_80, sm_89, gfx942, metal */
    char vendor[SEL_TEXT];  /* cpu, cuda, hip, metal */
    char mode[SEL_TEXT];    /* identical, fast */
    char code[SEL_TEXT];    /* the form of a GPU library's device code: ptx, cubin, hip, metallib ("" for the CPU) */
    char minimum[SEL_TEXT]; /* Metal: the oldest macOS its kernels run on, "15.0" ("" when the row does not say) */
    char probe[SEL_TEXT];   /* Metal: the file of the set's small Metal library that THE METAL RULE loads ("": none) */
} sel_column;

/* one field of one columns.json line ("key": "value"): the writer puts each column on its own line */
static int sel_field(const char *line, const char *key, char *dst) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\": \"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    const char *e = strchr(p, '"');
    if (!e || (size_t)(e - p) >= SEL_TEXT) return 0;
    memcpy(dst, p, (size_t)(e - p));
    dst[e - p] = 0;
    return 1;
}

/* the columns of <libdir>/columns.json whose library file exists in libdir */
static int sel_read(const char *libdir, sel_column *cols, char *err, size_t cap) {
    char path[4096], line[4096];
    snprintf(path, sizeof path, "%s/columns.json", libdir);
    FILE *f = fopen(path, "r");
    if (!f) {
        snprintf(err, cap, "no columns.json in %s (tools/ops/capi_wheel.py columns writes it; tools/ops/capi_build.sh "
                 "and the released packages carry it)", libdir);
        return -1;
    }
    int n = 0;
    while (n < SEL_MAX && fgets(line, sizeof line, f)) {
        sel_column c;
        char file[SEL_TEXT];
        if (!sel_field(line, "library", c.library) || !sel_field(line, "file", file) ||
            !sel_field(line, "target", c.target) || !sel_field(line, "vendor", c.vendor) ||
            !sel_field(line, "numeric_mode", c.mode))
            continue;
        if (!sel_field(line, "code", c.code)) c.code[0] = 0;
        if (!sel_field(line, "minimum_macos", c.minimum)) c.minimum[0] = 0;
        if (!sel_field(line, "probe", c.probe)) c.probe[0] = 0;
        snprintf(path, sizeof path, "%s/%s", libdir, file);
        FILE *g = fopen(path, "rb");
        /* a PACKED set (tools/ops/packed_sets.py): its front travels in its vendor's archive beside the libraries,
         * named by the row's "packed" field, and the Python adapter unpacks the set at its first use; the column is
         * installed when the archive is (python_capi/mojolearn_capi/_packed.py) */
        char packed[SEL_TEXT];
        if (!g && sel_field(line, "packed", packed)) {
            snprintf(path, sizeof path, "%s/%s", libdir, packed);
            g = fopen(path, "rb");
        }
        if (!g) continue; /* listed but not installed (a vendor package not installed) */
        fclose(g);
        cols[n++] = c;
    }
    fclose(f);
    return n;
}

/* ---- the probes */

/* NVIDIA: the compute capability of device 0 as major*10+minor, 0 when there is none. In the program form only, the
 * test variable MOJOLEARN_SELECT_CUDA_CC=<major*10+minor> (75, 80, 86, 89, 90, 120; 0: a driver with no device) stands
 * for the driver's answer, on any OS, and the program says so on stderr (A TEST VARIABLE, the header). */
static int sel_cuda_capability(char *seen, size_t cap) {
#ifdef SEL_TEST_VARIABLES
    const char *test_cc = getenv("MOJOLEARN_SELECT_CUDA_CC");
    if (test_cc && test_cc[0]) {
        int t = atoi(test_cc);
        if (t < 0) t = 0;
        fprintf(stderr, "mojolearn_select: MOJOLEARN_SELECT_CUDA_CC is set (a test variable): the NVIDIA device is "
                "compute capability %d.%d, not read from the driver\n", t / 10, t % 10);
        snprintf(seen, cap, t ? "cuda: test device, compute capability %d.%d" : "cuda: test driver, no device",
                 t / 10, t % 10);
        return t;
    }
#endif
#if defined(__linux__)
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { snprintf(seen, cap, "cuda: no driver (libcuda.so.1)"); return 0; }
    typedef int (*init_t)(unsigned);
    typedef int (*count_t)(int *);
    typedef int (*get_t)(int *, int);
    typedef int (*attr_t)(int *, int, int);
    init_t init = (init_t)dlsym(h, "cuInit");
    count_t count = (count_t)dlsym(h, "cuDeviceGetCount");
    get_t get = (get_t)dlsym(h, "cuDeviceGet");
    attr_t attr = (attr_t)dlsym(h, "cuDeviceGetAttribute");
    int n = 0, dev = 0, major = 0, minor = 0, cc = 0;
    if (init && count && get && attr && init(0) == 0 && count(&n) == 0 && n > 0 && get(&dev, 0) == 0 &&
        attr(&major, 75, dev) == 0 && attr(&minor, 76, dev) == 0) /* COMPUTE_CAPABILITY_MAJOR / _MINOR */
        cc = major * 10 + minor;
    snprintf(seen, cap, cc ? "cuda: %d device(s), compute capability %d.%d" : "cuda: driver present, no device",
             n, major, minor);
    dlclose(h);
    return cc;
#else
    snprintf(seen, cap, "cuda: not on this OS");
    return 0;
#endif
}

/* AMD: the gfx name of the first GPU node of the kernel driver's topology ("" when none). In the program form only,
 * the test variable MOJOLEARN_SELECT_KFD_ROOT names another directory of the same layout (<root>/<n>/properties) and
 * the program says so on stderr (A TEST VARIABLE, the header). */
static void sel_hip_arch(char *arch, size_t acap, char *seen, size_t cap) {
    arch[0] = 0;
#if defined(__linux__)
    const char *root = "/sys/class/kfd/kfd/topology/nodes";
#ifdef SEL_TEST_VARIABLES
    const char *test_root = getenv("MOJOLEARN_SELECT_KFD_ROOT");
    if (test_root && test_root[0]) {
        root = test_root;
        fprintf(stderr, "mojolearn_select: MOJOLEARN_SELECT_KFD_ROOT is set (a test variable): the AMD device is read "
                "from %s, not from the kernel driver\n", root);
    }
#endif
    DIR *d = opendir(root);
    if (!d) { snprintf(seen, cap, "hip: no kernel driver topology (%s)", root); return; }
    struct dirent *e;
    while ((e = readdir(d)) && !arch[0]) {
        if (e->d_name[0] == '.') continue;
        char path[512], line[256];
        snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        while (fgets(line, sizeof line, f)) {
            long v = 0;
            if (sscanf(line, "gfx_target_version %ld", &v) == 1 && v > 0) {
                /* e.g. 90402 -> gfx942, 90010 -> gfx90a: major, minor, stepping (hex) */
                snprintf(arch, acap, "gfx%ld%ld%lx", v / 10000, (v / 100) % 100, v % 100);
                break;
            }
        }
        fclose(f);
    }
    closedir(d);
    snprintf(seen, cap, arch[0] ? "hip: device %s" : "hip: driver present, no GPU node", arch);
#else
    snprintf(seen, cap, "hip: not on this OS");
#endif
}

/* a dotted version ("15.0", "26.5.2") as one number that compares in order; 0 when it is none */
static long sel_version(const char *text) {
    int major = 0, minor = 0, patch = 0;
    if (sscanf(text, "%d.%d.%d", &major, &minor, &patch) < 1) return 0;
    return major * 1000000L + minor * 1000L + patch;
}

/* THE START CHECK's bound in seconds: a check that has not answered by then has failed (a test builds with less) */
#ifndef SEL_START_SECONDS
#define SEL_START_SECONDS 20
#endif

static int64_t sel_now_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0;
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

/* THE START CHECK IN A PROCESS OF ITS OWN: <libdir>/mojolearn_select --metal-start <probe>, the program form of this
 * file, shipped beside the libraries. A Metal that crashes or never returns then ends that process, not the caller's.
 * 1: it printed "ok"; 0: `why` holds its reason (or that it stopped, or gave no answer in SEL_START_SECONDS); -1: the
 * program is not there or cannot be started. The answer is read from a pipe, so a caller that reaps every child
 * process itself changes nothing. */
static int sel_start_asked(const char *libdir, const char *probe, char *why, size_t cap) {
    char program[4096], text[512];
    int fds[2], status = 0;
    pid_t pid = 0;
    snprintf(program, sizeof program, "%s/mojolearn_select", libdir);
    if (access(program, X_OK) != 0 || pipe(fds) != 0) return -1;
    (void)fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    posix_spawn_file_actions_t files;
    posix_spawnattr_t attr;
    if (posix_spawn_file_actions_init(&files) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    if (posix_spawnattr_init(&attr) != 0) {
        posix_spawn_file_actions_destroy(&files);
        close(fds[0]);
        close(fds[1]);
        return -1;
    }
    /* its own signal handling (a language's process blocks or ignores some signals, and a child inherits that) */
    short flags = POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF;
    sigset_t none, usual;
    sigemptyset(&none);
    sigemptyset(&usual);
    sigaddset(&usual, SIGPIPE);
    sigaddset(&usual, SIGSEGV);
    sigaddset(&usual, SIGBUS);
    sigaddset(&usual, SIGABRT);
    sigaddset(&usual, SIGTERM);
    posix_spawnattr_setsigmask(&attr, &none);
    posix_spawnattr_setsigdefault(&attr, &usual);
#if defined(__APPLE__)
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT; /* none of the caller's open files */
#endif
    posix_spawnattr_setflags(&attr, flags);
    int made = posix_spawn_file_actions_adddup2(&files, fds[1], 1) == 0 &&
               posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0) == 0 &&
               posix_spawn_file_actions_addopen(&files, 2, "/dev/null", O_WRONLY, 0) == 0;
    char *const args[] = {program, "--metal-start", (char *)probe, NULL};
    made = made && posix_spawn(&pid, program, &files, &attr, args, SEL_ENVIRON) == 0;
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&files);
    close(fds[1]);
    if (!made) {
        close(fds[0]);
        return -1;
    }
    /* one line, or the end of the pipe, or the bound */
    size_t used = 0;
    int answered = 0, late = 0;
    int64_t until = sel_now_ms() + SEL_START_SECONDS * 1000;
    while (!answered) {
        int64_t left = until - sel_now_ms();
        struct pollfd wait_for = {fds[0], POLLIN, 0};
        int ready = left > 0 ? poll(&wait_for, 1, (int)left) : 0;
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) {
            late = 1;
            break;
        }
        ssize_t got = read(fds[0], text + used, sizeof text - 1 - used);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        used += (size_t)got;
        text[used] = 0;
        char *end = strchr(text, '\n');
        if (end) *end = 0;
        answered = end != NULL || used == sizeof text - 1;
    }
    close(fds[0]);
    if (late) (void)kill(pid, SIGKILL);
    /* reaped here, for at most two seconds more: a process stuck in the GPU driver cannot be waited for */
    pid_t ended = 0;
    for (int k = 0; k < 1000 && ended == 0; k++) {
        ended = waitpid(pid, &status, WNOHANG);
        if (ended < 0 && errno == EINTR) ended = 0;
        if (ended == 0) (void)usleep(2000);
    }
    if (answered) {
        if (!strcmp(text, "ok")) return 1;
        snprintf(why, cap, "%s", text);
    } else if (late) {
        snprintf(why, cap, "the check that starts Metal gave no answer in %d seconds", SEL_START_SECONDS);
    } else if (ended == pid && WIFSIGNALED(status)) {
        snprintf(why, cap, "the check that starts Metal crashed (signal %d)", WTERMSIG(status));
    } else {
        snprintf(why, cap, "the check that starts Metal stopped before it answered");
    }
    return 0;
}

#if defined(__APPLE__) && defined(__aarch64__)
/* Objective-C calls through the runtime's own functions, found by name */
typedef struct {
    void *send;                  /* objc_msgSend */
    void *(*name)(const char *); /* sel_registerName */
    void *(*cls)(const char *);  /* objc_getClass */
} sel_objc;
typedef struct {
    unsigned long width, height, depth;
} sel_size; /* MTLSize */

static void *sel_ask(const sel_objc *o, void *who, const char *what) {
    return ((void *(*)(void *, void *))o->send)(who, o->name(what));
}

static void *sel_ask1(const sel_objc *o, void *who, const char *what, void *a) {
    return ((void *(*)(void *, void *, void *))o->send)(who, o->name(what), a);
}

static void *sel_ask2(const sel_objc *o, void *who, const char *what, void *a, void *b) {
    return ((void *(*)(void *, void *, void *, void *))o->send)(who, o->name(what), a, b);
}

static void sel_drop(const sel_objc *o, void *who) {
    if (who) (void)sel_ask(o, who, "release");
}

/* `what` and the words of an NSError in `why`, on one line; 0, for the caller to return */
static int sel_metal_said(const sel_objc *o, const char *what, void *error, char *why, size_t cap) {
    void *text = error ? sel_ask(o, error, "localizedDescription") : NULL;
    const char *said = text ? (const char *)sel_ask(o, text, "UTF8String") : NULL;
    snprintf(why, cap, "%s: %s", what, said ? said : "no reason given");
    for (char *p = why; *p; p++)
        if (*p == '\n' || *p == '\r') *p = ' ';
    return 0;
}

/* The set's own kernel, as its first launch takes it: the Metal library loaded, and its first kernel built for this GPU.
 * It is not launched: what it reads is known to its own library only. */
static int sel_own_kernel_builds(const sel_objc *o, void *device, void *data, char *why, size_t cap) {
    void *error = NULL;
    void *library = sel_ask2(o, device, "newLibraryWithData:error:", data, &error);
    if (!library) return sel_metal_said(o, "Metal does not load the library's kernels", error, why, cap);
    int ok = 1;
    void *names = sel_ask(o, library, "functionNames");
    if (names && (unsigned long)sel_ask(o, names, "count") > 0) {
        void *first = ((void *(*)(void *, void *, unsigned long))o->send)(names, o->name("objectAtIndex:"), 0UL);
        void *kernel = sel_ask1(o, library, "newFunctionWithName:", first);
        if (kernel && (unsigned long)sel_ask(o, kernel, "functionType") == 3UL) { /* MTLFunctionTypeKernel */
            error = NULL;
            void *built = sel_ask2(o, device, "newComputePipelineStateWithFunction:error:", kernel, &error);
            if (!built) ok = sel_metal_said(o, "Metal does not build the library's kernels", error, why, cap);
            sel_drop(o, built);
        }
        sel_drop(o, kernel);
    }
    sel_drop(o, library);
    return ok;
}

/* ONE TINY KERNEL RUN on `device`, its answer compared: SEL_CELLS whole numbers v[i] = i + 1 become v[i] * 3 + i, so
 * 4 i + 3. A launch that has not ended within the bound has failed (its objects are then left as they are: the GPU may
 * still use them). */
#define SEL_CELLS 64
static int sel_kernel_runs(const sel_objc *o, void *device, char *why, size_t cap) {
    static const char source[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void mojolearn_start(device uint *v [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        "    v[i] = v[i] * 3u + i;\n"
        "}\n";
    void *strings = o->cls("NSString"), *error = NULL;
    void *text = strings ? sel_ask1(o, strings, "stringWithUTF8String:", (void *)source) : NULL;
    void *title = strings ? sel_ask1(o, strings, "stringWithUTF8String:", (void *)"mojolearn_start") : NULL;
    if (!text || !title) return sel_metal_said(o, "the Metal framework is not whole", NULL, why, cap);
    void *library = ((void *(*)(void *, void *, void *, void *, void *))o->send)(
        device, o->name("newLibraryWithSource:options:error:"), text, NULL, &error);
    if (!library) return sel_metal_said(o, "Metal does not compile a kernel", error, why, cap);
    void *kernel = sel_ask1(o, library, "newFunctionWithName:", title);
    void *built = kernel ? sel_ask2(o, device, "newComputePipelineStateWithFunction:error:", kernel, &error) : NULL;
    void *queue = built ? sel_ask(o, device, "newCommandQueue") : NULL;
    void *buffer = queue ? ((void *(*)(void *, void *, unsigned long, unsigned long))o->send)(
        device, o->name("newBufferWithLength:options:"), SEL_CELLS * sizeof(uint32_t), 0UL) : NULL;
    uint32_t *cells = buffer ? (uint32_t *)sel_ask(o, buffer, "contents") : NULL;
    void *commands = cells ? sel_ask(o, queue, "commandBuffer") : NULL;
    void *encoder = commands ? sel_ask(o, commands, "computeCommandEncoder") : NULL;
    int ok = 0;
    if (!encoder) {
        (void)sel_metal_said(o, "Metal does not prepare a kernel", error, why, cap);
    } else {
        for (uint32_t i = 0; i < SEL_CELLS; i++) cells[i] = i + 1;
        sel_size groups = {8, 1, 1}, threads = {SEL_CELLS / 8, 1, 1};
        (void)sel_ask1(o, encoder, "setComputePipelineState:", built);
        ((void (*)(void *, void *, void *, unsigned long, unsigned long))o->send)(
            encoder, o->name("setBuffer:offset:atIndex:"), buffer, 0UL, 0UL);
        ((void (*)(void *, void *, sel_size, sel_size))o->send)(
            encoder, o->name("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
        (void)sel_ask(o, encoder, "endEncoding");
        (void)sel_ask(o, commands, "commit");
        int64_t until = sel_now_ms() + SEL_START_SECONDS * 1000;
        unsigned long state = 0;
        while ((state = (unsigned long)sel_ask(o, commands, "status")) < 4UL) { /* 4 completed, 5 failed */
            if (sel_now_ms() >= until) {
                snprintf(why, cap, "a kernel did not end in %d seconds", SEL_START_SECONDS);
                return 0;
            }
            (void)usleep(200);
        }
        if (state != 4UL) {
            (void)sel_metal_said(o, "Metal does not run a kernel", sel_ask(o, commands, "error"), why, cap);
        } else {
            ok = 1;
            for (uint32_t i = 0; ok && i < SEL_CELLS; i++)
                if (cells[i] != 4 * i + 3) {
                    snprintf(why, cap, "a kernel gave a wrong answer (%u in place of %u)", cells[i], 4 * i + 3);
                    ok = 0;
                }
        }
    }
    sel_drop(o, buffer);
    sel_drop(o, queue);
    sel_drop(o, built);
    sel_drop(o, kernel);
    sel_drop(o, library);
    return ok;
}

/* DOES METAL START HERE (THE START CHECK): the system's default device is made; the installed set's own small Metal
 * library (the row's "probe" file, written by tools/ops/capi_wheel.py from the set's first embedded one, so it was
 * compiled for the same macOS by the same compiler) is loaded and its kernel built; one tiny kernel is run and its
 * answer compared. 1, or 0 with the reason in `why`. The frameworks are opened by name, so the selector links none of
 * them; no Mojolearn code is loaded. A set with no probe file (made by hand) is asked for the device and the tiny
 * kernel. */
static int sel_metal_starts(const char *probe, char *why, size_t cap) {
    typedef void *(*create_t)(void);
    typedef void *(*name_t)(const char *);
    typedef void *(*push_t)(void);
    typedef void (*pop_t)(void *);
    typedef void *(*data_t)(const void *, size_t, void *, void *);
    typedef void (*release_t)(void *);
    /* (the default device is found only in a process that has CoreGraphics loaded) */
    (void)dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_LAZY | RTLD_LOCAL);
    void *metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY | RTLD_LOCAL);
    void *objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY | RTLD_LOCAL);
    create_t create = metal ? (create_t)dlsym(metal, "MTLCreateSystemDefaultDevice") : NULL;
    sel_objc o = {objc ? dlsym(objc, "objc_msgSend") : NULL, objc ? (name_t)dlsym(objc, "sel_registerName") : NULL,
                  objc ? (name_t)dlsym(objc, "objc_getClass") : NULL};
    push_t push = objc ? (push_t)dlsym(objc, "objc_autoreleasePoolPush") : NULL;
    pop_t pop = objc ? (pop_t)dlsym(objc, "objc_autoreleasePoolPop") : NULL;
    data_t data_create = (data_t)dlsym(RTLD_DEFAULT, "dispatch_data_create");
    release_t data_release = (release_t)dlsym(RTLD_DEFAULT, "dispatch_release");
    if (!create || !o.send || !o.name || !o.cls || !push || !pop || !data_create || !data_release) {
        snprintf(why, cap, "the Metal framework cannot be opened");
        return 0;
    }
    int ok = 0;
    void *pool = push();
    void *device = create();
    if (!device) {
        snprintf(why, cap, "Metal finds no GPU device");
    } else {
        FILE *f = probe[0] ? fopen(probe, "rb") : NULL;
        char *bytes = NULL;
        long size = 0;
        if (f && fseek(f, 0, SEEK_END) == 0 && (size = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0 &&
            (bytes = malloc((size_t)size)) && fread(bytes, 1, (size_t)size, f) != (size_t)size) {
            free(bytes);
            bytes = NULL;
        }
        if (f) fclose(f);
        if (!bytes) {
            ok = 1;
        } else {
            void *data = data_create(bytes, (size_t)size, NULL, NULL); /* (the default destructor: it copies) */
            ok = data ? sel_own_kernel_builds(&o, device, data, why, cap)
                      : sel_metal_said(&o, "Metal does not load the library's kernels", NULL, why, cap);
            if (data) data_release(data);
            free(bytes);
        }
        ok = ok && sel_kernel_runs(&o, device, why, cap);
        sel_drop(&o, device);
    }
    pop(pool);
    return ok;
}
#endif

/* THE METAL RULE (lane w704, 2026-12-22; 0.9.1's Metal libraries were compiled for macOS 26 and failed inside the first
 * fit on macOS 15): can this process use the Metal library `col` of `libdir`. The macOS found is compared with the row's
 * "minimum_macos" (one number: tools/ops/macos_floor.py METAL_MINIMUM_MACOS), then Metal is started (THE START CHECK,
 * in a process of its own; in this one only where the program is not beside the libraries). A macOS newer than the
 * build's is not refused: it is asked to start Metal like any other. 1, or 0 with the reason in `why`. Asked through
 * `sel_metal`, which keeps the answer. */
static int sel_metal_found(const char *libdir, const sel_column *col, char *why, size_t cap) {
    char os[64] = "", starts[512] = "";
    int apple = 0, ok = 1;
    const char *test_init = NULL;
#if defined(__APPLE__) && defined(__aarch64__)
    size_t len = sizeof os - 1;
    apple = 1;
    if (sysctlbyname("kern.osproductversion", os, &len, NULL, 0) != 0) os[0] = 0;
#endif
#ifdef SEL_TEST_VARIABLES
    const char *test_os = getenv("MOJOLEARN_SELECT_MACOS");
    test_init = getenv("MOJOLEARN_SELECT_METAL_INIT");
    if (test_init && !test_init[0]) test_init = NULL;
    if (test_os && test_os[0]) {
        apple = 1;
        snprintf(os, sizeof os, "%s", test_os);
    }
    if ((test_os && test_os[0]) || test_init)
        fprintf(stderr, "mojolearn_select: MOJOLEARN_SELECT_MACOS or MOJOLEARN_SELECT_METAL_INIT is set (a test "
                "variable): macOS %s, Metal's start %s\n", os[0] ? os : "?", test_init ? test_init : "not replaced");
#endif
    if (!apple) {
        snprintf(why, cap, "this is not a Mac with Apple silicon");
        return 0;
    }
    if (os[0] && col->minimum[0] && sel_version(os) < sel_version(col->minimum)) {
        snprintf(why, cap, "this Mac runs macOS %s and the Metal library needs macOS %s or later", os, col->minimum);
        return 0;
    }
    if (test_init) {
        ok = !strcmp(test_init, "ok");
        if (!ok) snprintf(starts, sizeof starts, "%s", test_init);
    } else {
        char probe[4096] = "";
        if (col->probe[0]) snprintf(probe, sizeof probe, "%s/%s", libdir, col->probe);
        int asked = sel_start_asked(libdir, probe, starts, sizeof starts);
        if (asked >= 0) ok = asked;
#if defined(__APPLE__) && defined(__aarch64__)
        else ok = sel_metal_starts(probe, starts, sizeof starts);
#endif
    }
    if (ok) snprintf(why, cap, "it starts on this Mac (macOS %s)", os[0] ? os : "version unknown");
    else snprintf(why, cap, "Metal does not start on this Mac (macOS %s; the Metal library needs macOS %s or later): %s",
                  os[0] ? os : "version unknown", col->minimum[0] ? col->minimum : "unknown", starts);
    return ok;
}

/* THE STATE OF THE PROCESS, read and written under `sel_lock` (every exported function holds it for its whole call; the
 * program has one thread): Metal's kept answer, and the message of the fall-back until it is handed over. A second copy
 * of this library in one process keeps its own: it would ask Metal once more and say the message once more. */
static pthread_mutex_t sel_lock = PTHREAD_MUTEX_INITIALIZER;
static struct {
    char of[4096 + 2 * SEL_TEXT + 4]; /* the directory, the probe and the minimum it was asked for ("": not asked) */
    char why[1024];
    int ok;
} sel_kept;
static char sel_note[2048];
static int sel_noted;

/* THE METAL RULE's answer, found once per process for one installed set: the identical and the fast library of a
 * directory have one minimum and one probe, so they share it. */
static int sel_metal(const char *libdir, const sel_column *col, char *why, size_t cap) {
    char of[sizeof sel_kept.of], real[4096];
    snprintf(of, sizeof of, "%.4095s|%s|%s", realpath(libdir, real) ? real : libdir, col->probe, col->minimum);
    if (strcmp(sel_kept.of, of) != 0) {
        sel_kept.ok = sel_metal_found(libdir, col, sel_kept.why, sizeof sel_kept.why);
        snprintf(sel_kept.of, sizeof sel_kept.of, "%s", of);
    }
    snprintf(why, cap, "%s", sel_kept.why);
    return sel_kept.ok;
}

/* THE ONE MESSAGE of the fall-back from the Metal library to the CPU library, once per process: kept for whoever says it
 * (mojolearn_select_note's caller; main on standard error). */
static void sel_say_cpu(const char *cpu, const char *metal, const char *why) {
    if (sel_noted) return;
    sel_noted = 1;
    snprintf(sel_note, sizeof sel_note, "mojolearn: using the CPU library (%s), not the GPU library %s: %s. "
             "MOJOLEARN_LIB_NAME=%s chooses the CPU library without this message; MOJOLEARN_LIB_NAME=%s requires the GPU "
             "library (an error where it cannot run).", cpu, metal, why, cpu, metal);
}

static void sel_list(const sel_column *cols, int n, char *dst, size_t cap) {
    dst[0] = 0;
    for (int i = 0; i < n; i++) {
        size_t used = strlen(dst);
        snprintf(dst + used, cap - used, "%s%s", i ? ", " : "", cols[i].library);
    }
    if (!n) snprintf(dst, cap, "none");
}

static int64_t sel_choose(const char *libdir, const char *explicit_name, char *out, int64_t cap) {
    sel_column cols[SEL_MAX];
    char err[1024], have[2048];
    size_t c = (size_t)cap;
    if (!out || cap <= 0) return 1;
    out[0] = 0;
    int n = sel_read(libdir, cols, err, sizeof err);
    if (n < 0) { snprintf(out, c, "%s", err); return 1; }
    sel_list(cols, n, have, sizeof have);
    if (!explicit_name || !explicit_name[0]) explicit_name = getenv("MOJOLEARN_LIB_NAME");
    /* 1. an explicit choice wins */
    if (explicit_name && explicit_name[0]) {
        for (int i = 0; i < n; i++)
            if (strcmp(cols[i].library, explicit_name) == 0) {
                char why[1024];
                if (!strcmp(cols[i].vendor, "metal") && !sel_metal(libdir, &cols[i], why, sizeof why)) {
                    snprintf(out, c, "mojolearn: the library %s (chosen by MOJOLEARN_LIB_NAME or the caller) cannot run "
                             "here: %s. Choose mojolearn_core for the CPU, or name no library to have one chosen",
                             explicit_name, why);
                    return 1;
                }
                snprintf(out, c, "%s", explicit_name);
                return 0;
            }
        snprintf(out, c, "mojolearn: the library %s (chosen by MOJOLEARN_LIB_NAME or the caller) is not installed in "
                 "%s; installed: %s", explicit_name, libdir, have);
        return 1;
    }
    /* THE PROCESS WORDS (lane lost-mechanisms, 2026-12-09: the old package's MOJOLEARN_NUMERIC_MODE and
     * MOJOLEARN_VENDOR, read by its _backend at import, went with it; README, the verify smoke's units and its CPU
     * side still set them). MOJOLEARN_NUMERIC_MODE=identical|fast picks the mode of the GPU library rule 2 takes
     * (the CPU library is identical only, so `fast` with no fast GPU library of a present device is an error, as the
     * old CPU-only install refused it); MOJOLEARN_VENDOR=cpu|cuda|hip|metal limits rule 2 to that vendor (cpu: no
     * GPU library). Unset: identical, every vendor, as before. */
    const char *want_mode = getenv("MOJOLEARN_NUMERIC_MODE");
    const char *want_vendor = getenv("MOJOLEARN_VENDOR");
    if (!want_mode || !want_mode[0]) want_mode = "identical";
    if (strcmp(want_mode, "identical") && strcmp(want_mode, "fast")) {
        snprintf(out, c, "mojolearn: MOJOLEARN_NUMERIC_MODE is 'identical' or 'fast', not '%s'", want_mode);
        return 1;
    }
    if (want_vendor && !want_vendor[0]) want_vendor = NULL;
    if (want_vendor && strcmp(want_vendor, "cpu") && strcmp(want_vendor, "cuda") && strcmp(want_vendor, "hip")
        && strcmp(want_vendor, "metal")) {
        snprintf(out, c, "mojolearn: MOJOLEARN_VENDOR is cpu, cuda, hip or metal, not '%s'", want_vendor);
        return 1;
    }
#define SEL_VENDOR_OK(v) (!want_vendor || !strcmp(want_vendor, (v)))
    /* 2. the installed GPU library of the asked mode (identical by default) whose device is present */
    char cuda_seen[160], hip_seen[160], metal_seen[1040], arch[32];
    int cc = 0, any_cuda = 0, any_hip = 0, any_metal = 0, any_gpu = 0;
    for (int i = 0; i < n; i++) {
        if (strcmp(cols[i].mode, want_mode) != 0) continue;
        any_cuda |= strcmp(cols[i].vendor, "cuda") == 0;
        any_hip |= strcmp(cols[i].vendor, "hip") == 0;
        any_metal |= strcmp(cols[i].vendor, "metal") == 0;
    }
    any_cuda = any_cuda && SEL_VENDOR_OK("cuda");
    any_hip = any_hip && SEL_VENDOR_OK("hip");
    any_metal = any_metal && SEL_VENDOR_OK("metal");
    any_gpu = any_cuda || any_hip || any_metal;
    snprintf(cuda_seen, sizeof cuda_seen, SEL_VENDOR_OK("cuda") ? "cuda: not probed (no `%s` NVIDIA library installed)"
             : "cuda: not probed (MOJOLEARN_VENDOR names another; mode %s)", want_mode);
    snprintf(hip_seen, sizeof hip_seen, SEL_VENDOR_OK("hip") ? "hip: not probed (no `%s` AMD library installed)"
             : "hip: not probed (MOJOLEARN_VENDOR names another; mode %s)", want_mode);
    snprintf(metal_seen, sizeof metal_seen, SEL_VENDOR_OK("metal") ? "metal: not probed (no `%s` Metal library installed)"
             : "metal: not probed (MOJOLEARN_VENDOR names another; mode %s)", want_mode);
    if (any_cuda && (cc = sel_cuda_capability(cuda_seen, sizeof cuda_seen)) > 0) {
        char native[32];
        snprintf(native, sizeof native, "sm_%d", cc);
        for (int i = 0; i < n; i++)
            if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].target, native)) {
                snprintf(out, c, "%s", cols[i].library); return 0; }
        /* no library of the card's own target: the PTX library of the highest target at or below its capability
         * (the driver compiles PTX for the card it is on; a cubin library serves its own target only) */
        int best = -1, best_cc = 0;
        for (int i = 0; i < n; i++) {
            if (strcmp(cols[i].mode, want_mode) || strcmp(cols[i].vendor, "cuda") || strcmp(cols[i].code, "ptx") ||
                strncmp(cols[i].target, "sm_", 3))
                continue;
            int built_for = atoi(cols[i].target + 3);
            if (built_for > 0 && built_for <= cc && built_for > best_cc) { best = i; best_cc = built_for; }
        }
        if (best >= 0) { snprintf(out, c, "%s", cols[best].library); return 0; }
    }
    if (any_hip) {
        sel_hip_arch(arch, sizeof arch, hip_seen, sizeof hip_seen);
        for (int i = 0; arch[0] && i < n; i++)
            if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].target, arch)) {
                snprintf(out, c, "%s", cols[i].library); return 0; }
    }
    int refused = -1; /* the Metal library that cannot run here */
    char metal_why[1024];
    for (int i = 0; any_metal && refused < 0 && i < n; i++) /* (one Metal library a mode) */
        if (!strcmp(cols[i].mode, want_mode) && !strcmp(cols[i].vendor, "metal")) {
            if (sel_metal(libdir, &cols[i], metal_why, sizeof metal_why)) {
                snprintf(out, c, "%s", cols[i].library); return 0; }
            refused = i;
            snprintf(metal_seen, sizeof metal_seen, "metal: %s", metal_why);
        }
    /* 3. the CPU library (identical only: a `fast` request no GPU library answered is refused by name) */
    if (!strcmp(want_mode, "fast")) {
        snprintf(out, c, "mojolearn: MOJOLEARN_NUMERIC_MODE=fast, but no installed `fast` GPU library%s%s has its "
                 "device here (the CPU library is identical only); probed: %s; %s; %s; installed: %s",
                 want_vendor ? " of MOJOLEARN_VENDOR=" : "", want_vendor ? want_vendor : "", cuda_seen, hip_seen,
                 metal_seen, have);
        return 1;
    }
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].vendor, "cpu")) {
            if (refused >= 0) sel_say_cpu(cols[i].library, cols[refused].library, metal_why);
            snprintf(out, c, "%s", cols[i].library);
            return 0;
        }
    /* 4. nothing this machine can run */
    snprintf(out, c, "mojolearn: %s in %s, but %s and no CPU library (mojolearn_core) is installed; probed: %s; %s; %s. "
             "Install the CPU library (on Linux: pip install mojolearn-core) or run on the device the library is for",
             any_gpu ? "GPU libraries are installed" : "no library is installed", libdir,
             any_gpu ? "no installed GPU library's device is present" : "nothing can run", cuda_seen, hip_seen,
             metal_seen);
    (void)have;
    return 1;
}

/* THE PROCESS SETUP BEFORE THE CORE IS OPENED (the shared library form). The old Python package set
 * MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1 GiB (os.environ.setdefault, Linux with /dev/kfd) first in select(),
 * BEFORE any compiled module or Mojo runtime library was loaded (e8b04101e1^:bindings/mojolearn/_backend.py:2196,
 * 2319): MAX's default reserves 90 % of free VRAM per process (a fresh process 5.9 s instead of 0.78 s; a second
 * process on the GPU segfaulted in libamdhip64). Every adapter that opens the core at run time asks this file which
 * library to open before it opens the runtime and the core (Python, Julia, R, MATLAB, Lean), so this keeps that order,
 * the proven one: when the answer is an AMD library and the caller has not set the variable, set it here. The AMD
 * library sets the same value under the same condition at its first use (src/core/process_setup.mojo
 * AMD_MEMORY_MANAGER_BYTES: change the two together, and BOUND_BYTES of tools/ops/install_checks.sh). That is the only
 * setting a program that LINKS the core gets, since such a program never passes through here in its own process;
 * after this one it changes nothing. Returns 1 when `name` is an AMD library of libdir's columns.json. */
#define SEL_AMD_MEMORY_MANAGER_BYTES "1073741824" /* 1 << 30 */
static int sel_process_setup(const char *libdir, const char *name) {
    sel_column cols[SEL_MAX];
    char err[256];
    int n = sel_read(libdir, cols, err, sizeof err);
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].library, name) && !strcmp(cols[i].vendor, "hip")) {
            setenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE", SEL_AMD_MEMORY_MANAGER_BYTES, 0); /* the caller's wins */
            return 1;
        }
    return 0;
}

/* THE HOST CHECK (lane core10, 2026-12-09; core-audit mechanism 1; was python_capi _runtime.py `_host_check`, the old
 * package's bindings/mojolearn/_host_guard.py). The Linux x86-64 libraries are built for x86-64-v3: a CPU without
 * those features would stop the process with an illegal instruction (no error text, no traceback) at the first call,
 * so the selection is refused first, in words, for every adapter. Reads the first `flags` line of /proc/cpuinfo only;
 * an unreadable /proc/cpuinfo is not a refusal (containers may hide it). Once per selection. Returns 0 (the host can
 * run the libraries) or 1 (`out` holds the refusal). */
static int sel_host_check(char *out, size_t cap) {
#if defined(__linux__) && (defined(__x86_64__) || defined(__amd64__))
    /* x86-64-v3 as /proc/cpuinfo names it (`abm` carries LZCNT, `pni` is SSE3, `bmi1` is BMI) */
    static const char *const v3[] = {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave", "popcnt",
                                      "sse4_1", "sse4_2", "ssse3", "pni", "cx16"};
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    char line[16384];
    int found = 0;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, "flags", 5)) { found = 1; break; }
    fclose(f);
    if (!found) return 0;
    char *colon = strchr(line, ':');
    const char *flags = colon ? colon + 1 : line;
    char missing[512];
    missing[0] = 0;
    for (size_t k = 0; k < sizeof v3 / sizeof v3[0]; k++) {
        size_t len = strlen(v3[k]);
        int have = 0;
        for (const char *p = flags; (p = strstr(p, v3[k])) != NULL; p += len) {
            /* a whole word: space (or the colon's tail) before, space / newline / end after */
            int start_ok = (p == flags) || p[-1] == ' ' || p[-1] == '\t';
            char after = p[len];
            if (start_ok && (after == ' ' || after == '\t' || after == '\n' || after == 0)) { have = 1; break; }
        }
        if (!have) {
            size_t used = strlen(missing);
            snprintf(missing + used, sizeof missing - used, "%s%s", used ? ", " : "", v3[k]);
        }
    }
    if (!missing[0]) return 0;
    snprintf(out, cap, "Mojolearn's Linux files are built for x86-64-v3 CPUs (AVX2, FMA, BMI2, F16C, MOVBE); this CPU "
             "lacks %s. Running them would stop the process with an illegal instruction, so the import is refused.",
             missing);
    return 1;
#else
    (void)out;
    (void)cap;
    return 0;
#endif
}

/* THE ROCm SINGLE-RUNTIME STEP (lane core10, 2026-12-09; core-audit mechanism 1; was python_capi _runtime.py
 * `_rocm_single_runtime` / `_rocm_loaded_copies` / `_rocm_locate`, the old package's _rocm_runtime.py). The Mojo
 * runtime opens HIP and HSA by bare name at the first device use; two copies of either cannot share a process ("Failed
 * to initialize HSA runtime", or an abort in hip.cpp at the next fat binary registration). For an AMD library on
 * Linux, before the caller opens the runtime and the core: nothing loaded yet -> load, by the same bare names, the
 * copies the runtime would load (a later torch import then reuses them); already loaded (torch imported first) -> ask
 * the loader with RTLD_NOLOAD whether the bare name reaches that object; if not, refuse in words naming the loaded
 * path and the two setups that work. MOJOLEARN_ROCM_SINGLE_RUNTIME=0 skips it (diagnosis only). Once per selection
 * of an AMD library. Returns 0, or 2 (`out` holds the refusal: the adapters raise their RocmRuntimeConflict). */
#if defined(__linux__)
/* the first real path of a mapped file whose base name is <stem>.so, <stem>.so.* or <stem>-* (hashed wheel copies) */
static int sel_rocm_mapped(const char *stem, char *path_out, size_t cap) {
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return 0;
    char line[4352];
    size_t sl = strlen(stem);
    int found = 0;
    while (!found && fgets(line, sizeof line, f)) {
        char *p = strchr(line, '/');
        if (!p) continue;
        char *nl = strchr(p, '\n');
        if (nl) *nl = 0;
        const char *base = strrchr(p, '/') + 1;
        if (strncmp(base, stem, sl)) continue;
        if (!strncmp(base + sl, ".so", 3) || base[sl] == '-') {
            char real[4096];
            snprintf(path_out, cap, "%s", realpath(p, real) ? real : p);
            found = 1;
        }
    }
    fclose(f);
    return found;
}

/* the file a bare-name dlopen of `name` would most likely open (LD_LIBRARY_PATH, then the default directories);
 * "nothing found" when none. Opens nothing. */
static void sel_rocm_locate(const char *name, char *dst, size_t cap) {
    char dirs[8192];
    const char *ld = getenv("LD_LIBRARY_PATH");
    snprintf(dirs, sizeof dirs, "%s%s/lib64:/usr/lib64:/lib:/usr/lib:/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu"
             ":/opt/rocm/lib", ld ? ld : "", (ld && ld[0]) ? ":" : "");
    for (char *d = strtok(dirs, ":"); d; d = strtok(NULL, ":")) {
        char p[4352], real[4096];
        snprintf(p, sizeof p, "%s/%s", d, name);
        FILE *g = fopen(p, "rb");
        if (!g) continue;
        fclose(g);
        snprintf(dst, cap, "%s", realpath(p, real) ? real : p);
        return;
    }
    snprintf(dst, cap, "nothing found");
}
#endif

static int sel_rocm_single_runtime(char *out, size_t cap) {
#if defined(__linux__)
    const char *sw = getenv("MOJOLEARN_ROCM_SINGLE_RUNTIME");
    if (sw && (!strcmp(sw, "0") || !strcasecmp(sw, "false") || !strcasecmp(sw, "no") || !strcasecmp(sw, "off")))
        return 0;
    /* the bare names the Mojo / MAX runtime passes to dlopen, in dependency order (HIP needs HSA) */
    static const char *const names[] = {"libhsa-runtime64.so", "libamdhip64.so"};
    static const char *const stems[] = {"libhsa-runtime64", "libamdhip64"};
    char lines[2][1200];
    char first_dir[4096];
    int conflicts = 0;
    first_dir[0] = 0;
    for (int k = 0; k < 2; k++) {
        char have[4096];
        if (!sel_rocm_mapped(stems[k], have, sizeof have)) {
            (void)dlopen(names[k], RTLD_NOW | RTLD_LOCAL); /* a missing file: the runtime's own error at first use */
            continue;
        }
        void *h = dlopen(names[k], RTLD_LAZY | RTLD_NOLOAD);
        if (h) { dlclose(h); continue; } /* NOLOAD took a reference: give it back; the object stays mapped */
        char would[4096];
        sel_rocm_locate(names[k], would, sizeof would);
        snprintf(lines[conflicts], sizeof lines[0], "  %s: loaded %s; the Mojo runtime would open %s", names[k], have,
                 would);
        if (!first_dir[0]) {
            snprintf(first_dir, sizeof first_dir, "%s", have);
            char *slash = strrchr(first_dir, '/');
            if (slash) *slash = 0;
        }
        conflicts++;
    }
    if (!conflicts) return 0;
    snprintf(out, cap, "mojolearn: this process already has a ROCm runtime loaded (usually by `import torch`) that the "
             "Mojo runtime would not reuse; its first GPU call would load a second copy, and two HIP or HSA runtimes "
             "cannot share a process.\n%s%s%s\nEither of these works:\n  1. import mojolearn before torch, so torch "
             "reuses the runtime mojolearn loads; or\n  2. start the process with LD_LIBRARY_PATH=%s:$LD_LIBRARY_PATH so "
             "both use the copy already loaded.\nMOJOLEARN_ROCM_SINGLE_RUNTIME=0 skips this check (the second copy then "
             "fails at the first fit).", lines[0], conflicts > 1 ? "\n" : "", conflicts > 1 ? lines[1] : "", first_dir);
    return 2;
#else
    (void)out;
    (void)cap;
    return 0;
#endif
}

/* rc 0: `out` the library name; 1: `out` the refusal (no library, an unknown word, a host that cannot run the
 * libraries); 2: `out` the ROCm two-runtime refusal (Python raises RocmRuntimeConflict, a LibraryError). */
int64_t mojolearn_select_library(const char *libdir, const char *explicit_name, char *out, int64_t cap) {
    if (!out || cap <= 0) return 1;
    out[0] = 0;
    pthread_mutex_lock(&sel_lock);
    int64_t rc = sel_host_check(out, (size_t)cap) ? 1 : sel_choose(libdir, explicit_name, out, cap);
    if (rc == 0 && sel_process_setup(libdir, out)) {
        char refusal[4096];
        refusal[0] = 0;
        if (sel_rocm_single_runtime(refusal, sizeof refusal)) {
            snprintf(out, (size_t)cap, "%s", refusal);
            rc = 2;
        }
    }
    pthread_mutex_unlock(&sel_lock);
    return rc;
}

/* 1: `out` the message of the fall-back to the CPU library, for the adapter to say its language's way; handed over once
 * per process, then 0 (nothing to say). A buffer too short gets the message's start. */
int64_t mojolearn_select_note(char *out, int64_t cap) {
    if (!out || cap <= 0) return 0;
    out[0] = 0;
    pthread_mutex_lock(&sel_lock);
    int64_t rc = sel_note[0] != 0;
    snprintf(out, (size_t)cap, "%s", sel_note);
    sel_note[0] = 0;
    pthread_mutex_unlock(&sel_lock);
    return rc;
}

/* THE METAL RULE for a Metal library already in the process: 0 the Metal libraries of `libdir` can run here (or its
 * columns.json lists none, a directory made by hand), 1 `out` the reason they cannot. */
int64_t mojolearn_select_metal(const char *libdir, char *out, int64_t cap) {
    if (!libdir || !out || cap <= 0) return 0;
    out[0] = 0;
    sel_column cols[SEL_MAX];
    char err[256], why[1024];
    int64_t rc = 0;
    pthread_mutex_lock(&sel_lock);
    int n = sel_read(libdir, cols, err, sizeof err);
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].vendor, "metal")) { /* (one minimum and one probe for the set) */
            if (!sel_metal(libdir, &cols[i], why, sizeof why)) {
                snprintf(out, (size_t)cap, "%s", why);
                rc = 1;
            }
            break;
        }
    pthread_mutex_unlock(&sel_lock);
    return rc;
}

#ifdef MOJOLEARN_SELECT_MAIN
/* The program form: the host check and the rule. It names the library a program will LINK; that program runs in
 * another process, so neither step of the shared library form (the process setup, the single-runtime step: both are
 * about the calling process) is done here.
 *
 * THE ONE SWITCH OF THE LINKED DEFAULT ON AMD: SEL_LINKED_AMD. 1 (the default since 2026-12-16): on an AMD machine
 * the answer with no name given is the AMD library, as on NVIDIA; the linked program's AMD library bounds MAX's device
 * memory manager itself at its first use (src/core/process_setup.mojo), after the Mojo runtime library is loaded.
 * Whether MAX honours a bound set that late is decided by measurement: the install checks' row `bound-hip` on the AMD
 * machine (tools/ops/install_checks.sh, THE BOUND ROW). 0 (the form before, kept until that row is green on the
 * MI300X, then deleted): with no name given the program form answers the CPU library where the rule chose an AMD one
 * and says on stderr how to link the AMD library; a named library is answered as named. The install checks read this
 * line (`#define SEL_LINKED_AMD <0|1>` at the start of a line) and expect the answer it gives, so setting it to 0 is
 * the whole revert of the behaviour and of its checks; the user texts that describe the AMD default (the language
 * packages' READMEs and docs-site/user_guide/language_packages.md) are changed back with it. */
#define SEL_LINKED_AMD 1
#if !SEL_LINKED_AMD
static int sel_linked_amd_default(const char *libdir, const char *given, char *out, size_t cap) {
    const char *env_name = getenv("MOJOLEARN_LIB_NAME");
    if ((given && given[0]) || (env_name && env_name[0])) return 0;
    sel_column cols[SEL_MAX];
    char err[256], amd[SEL_TEXT];
    int n = sel_read(libdir, cols, err, sizeof err);
    int hip = 0;
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].library, out) && !strcmp(cols[i].vendor, "hip")) hip = 1;
    if (!hip) return 0;
    snprintf(amd, sizeof amd, "%s", out);
    for (int i = 0; i < n; i++)
        if (!strcmp(cols[i].vendor, "cpu")) {
            snprintf(out, cap, "%s", cols[i].library);
            fprintf(stderr, "mojolearn: linking the CPU library %s, not the AMD library %s present here: a program that "
                    "links the core when it is built must be started with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE="
                    SEL_AMD_MEMORY_MANAGER_BYTES " on AMD. To link it, build with MOJOLEARN_LIB_NAME=%s and run the "
                    "program with that variable set.\n", out, amd, amd);
            return 0;
        }
    snprintf(out, cap, "mojolearn: the AMD library %s is the only library here that this machine can run; a program "
             "that links the core when it is built links an AMD library only when it is named: build with "
             "MOJOLEARN_LIB_NAME=%s and run the program with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE="
             SEL_AMD_MEMORY_MANAGER_BYTES, amd, amd);
    return 1;
}
#endif

int main(int argc, char **argv) {
    char out[4096];
    if (argc < 2) {
        fprintf(stderr, "usage: mojolearn_select <libdir> [explicit library name]\n");
        return 2;
    }
    if (!strcmp(argv[1], "--metal-start")) { /* THE START CHECK in this process, asked by `sel_start_asked` */
        char why[512] = "this is not a Mac with Apple silicon";
        int ok = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        ok = sel_metal_starts(argc > 2 ? argv[2] : "", why, sizeof why);
#endif
        printf("%s\n", ok ? "ok" : why);
        fflush(stdout);
        _exit(ok ? 0 : 1); /* the answer is out: the frameworks' own exit work is not run */
    }
    const char *given = argc > 2 ? argv[2] : NULL;
    out[0] = 0;
    int64_t rc = sel_host_check(out, sizeof out) ? 1 : sel_choose(argv[1], given, out, sizeof out);
#if !SEL_LINKED_AMD
    if (rc == 0) rc = sel_linked_amd_default(argv[1], given, out, sizeof out);
#endif
    if (sel_note[0]) fprintf(stderr, "%s\n", sel_note);
    fprintf(rc ? stderr : stdout, "%s\n", out);
    return rc ? 1 : 0;
}
#endif

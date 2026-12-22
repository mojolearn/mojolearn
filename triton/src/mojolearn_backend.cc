// SPDX-License-Identifier: Apache-2.0
//
// triton/src/mojolearn_backend.cc: THE MOJOLEARN BACKEND OF TRITON INFERENCE SERVER (lane triton, 2026-12-10).
//
// A THIN ADAPTER over the core's C library (src/capi/mojolearn_core.h, libmojolearn_core): load the library, hand
// Triton's tensors to the core as borrowed descriptors, one core call, wrap the answer in Triton's response. Every
// check of the data, every size, dtype and form of an answer, every refusal of a request and its words are the core's.
// The backend reads the core's own entries for what it needs to know about a model (mojolearn_estimator_class /
// _method / _method_output, mojolearn_member_output_form_x, mojolearn_function_output): it carries no per-estimator
// table, no generated C and no copy of the manifest (src/capi/mojolearn_api.json is the core's; nothing here reads it).
//
// Written against the Triton backend API of the release tag r24.12 (TRITONBACKEND_API_VERSION 1.19: the
// triton-inference-server/core, common and backend repositories at r24.12, fetched by triton/CMakeLists.txt) and the
// core's ABI 15 (MOJOLEARN_CORE_ABI_VERSION, compared at TRITONBACKEND_Initialize).
//
// NOT YET COMPILED (audit triton, 2026-12-10). Every TRITONBACKEND_* / TRITONSERVER_* call below was checked for one
// consistent use at every call site (argument count and types, every Triton object released or handed back on every
// path, every error either returned or sent in a response, never both). The calls MOST LIKELY TO DIFFER in r24.12, to
// look at first when the first build fails:
//   1. TRITONBACKEND_BackendAttributeAddPreferredInstanceGroup(attrs, kind, count, const uint64_t *device_ids,
//      id_count) (TRITONBACKEND_GetBackendAttribute): written from memory of API 1.10+.
//   2. The TritonJson helpers of triton/common (ModelStateCreate, ReadIo): Value::Find(name) with no out-value,
//      MemberAsInt(name, int64_t *), IndexAsInt(i, int64_t *), IndexAsObject, MemberAsObject, Members(vector *),
//      Parse(const char *, size_t).
//   3. ModelConfigDataTypeToTritonServerDataType(const std::string &) of backend_common.h (ReadIo).
//   4. TRITONBACKEND_InputProperties with NULL for outputs not wanted (Collect, Execute's statistics).
//   5. The argument order of TRITONBACKEND_ModelInstanceReportStatistics (instance, request, success, exec start,
//      compute start, compute end, exec end) and ..._ReportBatchStatistics (instance, batch size, the same four).
//   6. TRITONBACKEND_InputBuffer / TRITONBACKEND_OutputBuffer: memory type and id are in/out (the preference given,
//      the actual placement answered); CMake: the target names triton-core-serverapi, triton-core-backendapi,
//      triton-core-serverstub, triton-backend-utils and cmake_minimum_required of the fetched repositories.
//
// WHAT A MODEL IS (triton/README.md): a model repository entry whose config.pbtxt says backend: "mojolearn" and names
//   either a METHOD of a saved model (parameters model_file, model_format, method) or a FUNCTION of the core
//   (parameter function). Each model INSTANCE loads its own state from the file's bytes (one state per instance).
//
// WHERE EACH TRITON INPUT GOES: an input named "X" is the call's X, "y" its y, "sample_weight" its weights, each as one
//   mojolearn_strided descriptor (MOJOLEARN_LAYOUT_STRIDED: the core admits any rank, dtype and layout, by pointer
//   where it reads the dtype as given, else converted once by the core); every other input is an entry of the call's
//   ARRAY BLOCK under its own name (a Program's run reads its inputs there). A function's inputs are its arrays by name.
//   A GPU-resident input (Triton's CUDA shared memory) is ONE DLPack tensor over Triton's buffer, given as itself
//   (MOJOLEARN_LAYOUT_DLPACK, ABI 17; TritonDLTensor below) in the
//   array block of a KIND_GPU instance: the core reads it device to device where the method takes one (a Program's
//   run) and refuses it in its own words everywhere else. It is never copied to the host here.
//
// COPIES (each stated; nothing per row, per element or per step, except the text packing that Triton's BYTES format
//   itself requires):
//   - ONE CORE CALL PER REQUEST (audit triton, 2026-12-10: the requests of a dynamic batch are not joined where the
//     core states no row-independence of a method: InstanceStateCreate's TOMBSTONE), except a method the core states
//     row independent (MOJOLEARN_INPUT_ROWS_INDEPENDENT, audit core-forms): its batch is ONE call (ServeJoined: the
//     requests' X copied once into one X, the answer cut once into the responses; a refused joined call is served
//     again request by request, so each request gets its own words). An input that Triton holds in
//     one buffer (every tensor a client sends whole): no copy; X is the request's own buffer. An input Triton holds in
//     several host buffers: ONE memcpy per buffer into one host buffer (the header has no list-of-blocks form for a
//     dense array: Collect).
//   - an answer of the DST form (mojolearn_member_output_form_x answers MOJOLEARN_CALL_FORM_DST): written by the core
//     straight into Triton's response buffer (no copy).
//   - an answer the core keeps in a RESULT (several outputs, a list-form or keyword-sized answer, a fit's output, a
//     function's data-sized or entry-made output): ONE copy by mojolearn_result_get, into the response buffer.
//   - a Program's run on GPU inputs: the core writes Triton's GPU output buffers device to device (no host copy).
//   - a TEXT answer (a classifier's labels) is repacked once into Triton's BYTES elements (a 4-byte length, then the
//     bytes): the form Triton defines, which the core does not write.
//
// THREADS (src/capi/mojolearn_core.h "THREADS"; ~/mojolearn-evidence/briefs-20261210/fix-locks-AUDIT.md): Triton runs
//   each model instance on a backend thread of its own (several instances run at once) and never calls
//   TRITONBACKEND_ModelInstanceExecute twice at once for ONE instance (tritonbackend.h; the instance's finalize comes
//   after its last execute). One instance owns one state, so one state is used from one thread at a time by Triton's
//   own contract: the header's "a mutex per state handle in the adapter" is that contract here, and the backend takes
//   no lock of its own (audit triton: the per-instance mutex was redundant, removed; it was taken once per execute,
//   never contended). Different instances' states run at once: the core takes its process-wide
//   lock itself for a kind without MOJOLEARN_GIL_FREE and for every function call and load, and its device-work lock on
//   a GPU column; the backend takes no process-wide lock and decides nothing about one. Concurrent outside callers are
//   served: the core's host split admits ONE outside caller's split to its thread pool at a time and runs another
//   caller's split in that caller's own thread (the pool gate, fix-locks), so N instances never deadlock and the pool
//   is never oversubscribed. The backend holds NO global mutable state: the only file-scope objects are const tables.
//
// ERRORS: a nonzero return of the core becomes the request's TRITONSERVER_Error with the core's text whole (it begins
//   with the Python exception class: "ValueError: ..."); the class word picks Triton's error code (ValueError,
//   TypeError, KeyError, IndexError, AttributeError and the library's own argument refusals: INVALID_ARG;
//   NotImplementedError: UNSUPPORTED; anything else: INTERNAL). The backend's own words, prefixed "mojolearn backend:",
//   are only for what the core cannot see: the model configuration, Triton's buffer placement and instance kind.
//
// DEVICE AND NUMERIC MODE: the configuration's "device" and "numeric_mode" parameters are passed to the core as given
//   (mojolearn_device_word into the load; numeric_mode through mojolearn_estimator_set_params on the loaded state; both
//   as named values of a function call). The library linked at build time is the column (adapters/select/
//   mojolearn_select.c chose it); device='cpu' asked of a GPU library and numeric_mode='identical' asked of a fast one
//   are forwarded by the core itself. The backend loads no second library.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "triton/backend/backend_common.h"
#include "triton/core/tritonbackend.h"
#include "triton/core/tritonserver.h"

#include "mojolearn_core.h"

namespace triton { namespace backend { namespace mojolearn_triton {

namespace {

using common::TritonJson;

// The slot names of a method call (mojolearn_member_call_named's x, y and weights). Every other input name is an
// entry of the call's array block.
const char *const kSlotX = "X";
const char *const kSlotY = "y";
const char *const kSlotWeights = "sample_weight";

uint64_t NowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

// The backend's own words: only for what the core cannot see (the configuration, buffer placement, instance kind).
TRITONSERVER_Error *Refuse(TRITONSERVER_Error_Code code, const std::string &text) {
    return TRITONSERVER_ErrorNew(code, ("mojolearn backend: " + text).c_str());
}

// THE CORE'S REFUSAL as the request's error: its text whole (read on the thread whose call returned nonzero: the
// header keeps it per calling thread), its class word mapped to Triton's code. Nothing is added to the text.
TRITONSERVER_Error *CoreError(int64_t rc, const char *entry) {
    const int64_t n = mojolearn_core_last_error(nullptr, 0);
    std::string text;
    if (n > 0) {
        text.assign(static_cast<size_t>(n) + 1, '\0');
        mojolearn_core_last_error(&text[0], n + 1);
        text.resize(static_cast<size_t>(n));
    } else {
        text = std::string("RuntimeError: ") + entry + " returned " + std::to_string(rc) + " and kept no text";
    }
    const std::string cls = text.substr(0, text.find(':'));
    TRITONSERVER_Error_Code code = TRITONSERVER_ERROR_INTERNAL;
    if (rc == 2 || cls == "ValueError" || cls == "TypeError" || cls == "KeyError" || cls == "IndexError" ||
        cls == "AttributeError") {
        code = TRITONSERVER_ERROR_INVALID_ARG;
    } else if (cls == "NotImplementedError") {
        code = TRITONSERVER_ERROR_UNSUPPORTED;
    }
    return TRITONSERVER_ErrorNew(code, text.c_str());
}

#define CORE_CHECK(entry, call)                     \
    do {                                                \
        const int64_t rc__ = (call);                    \
        if (rc__ != 0) return CoreError(rc__, (entry)); \
    } while (false)

// Triton's element type as the core's dtype word (src/capi/mojolearn_core.h MOJOLEARN_DTYPE_*); -1: none (BYTES,
// which is Triton's length-prefixed text and is not a core array form).
int64_t CoreDtype(TRITONSERVER_DataType t) {
    switch (t) {
    case TRITONSERVER_TYPE_BOOL: return MOJOLEARN_DTYPE_BOOL;
    case TRITONSERVER_TYPE_UINT8: return MOJOLEARN_DTYPE_U8;
    case TRITONSERVER_TYPE_UINT16: return MOJOLEARN_DTYPE_U16;
    case TRITONSERVER_TYPE_UINT32: return MOJOLEARN_DTYPE_U32;
    case TRITONSERVER_TYPE_UINT64: return MOJOLEARN_DTYPE_U64;
    case TRITONSERVER_TYPE_INT8: return MOJOLEARN_DTYPE_I8;
    case TRITONSERVER_TYPE_INT16: return MOJOLEARN_DTYPE_I16;
    case TRITONSERVER_TYPE_INT32: return MOJOLEARN_DTYPE_I32;
    case TRITONSERVER_TYPE_INT64: return MOJOLEARN_DTYPE_I64;
    case TRITONSERVER_TYPE_FP16: return MOJOLEARN_DTYPE_F16;
    case TRITONSERVER_TYPE_FP32: return MOJOLEARN_DTYPE_F32;
    case TRITONSERVER_TYPE_FP64: return MOJOLEARN_DTYPE_F64;
    case TRITONSERVER_TYPE_BF16: return MOJOLEARN_DTYPE_BF16;
    default: return -1;
    }
}

// The 22 words of a descriptor by position (eight named extent and stride words each: mojolearn_core.h).
int64_t mojolearn_strided::*const kStridedExtent[8] = {
    &mojolearn_strided::extent0, &mojolearn_strided::extent1, &mojolearn_strided::extent2,
    &mojolearn_strided::extent3, &mojolearn_strided::extent4, &mojolearn_strided::extent5,
    &mojolearn_strided::extent6, &mojolearn_strided::extent7};
int64_t mojolearn_strided::*const kStridedStride[8] = {
    &mojolearn_strided::stride0, &mojolearn_strided::stride1, &mojolearn_strided::stride2,
    &mojolearn_strided::stride3, &mojolearn_strided::stride4, &mojolearn_strided::stride5,
    &mojolearn_strided::stride6, &mojolearn_strided::stride7};
// lane w687a (ABI 17: the caller-filled mojolearn_device_array left the header; a device array is given AS ITS DLPACK
// TENSOR, MOJOLEARN_LAYOUT_DLPACK, which the core describes): Triton hands raw CUDA buffers, so the backend wraps each
// in a DLPack 0.x DLManagedTensor (the standard's layout, dlpack.h, declared here: the backend has no dlpack.h) with no
// deleter (Triton owns the memory; nothing is freed). Object handling only: the pointer, its device, Triton's element
// type as DLPack's and the shape; the core reads and checks the rest.
struct TritonDLTensor {
    void *data;
    int32_t device_type;  // kDLCUDA 2
    int32_t device_id;
    int32_t ndim;
    uint8_t code;  // DLDataType: kDLInt 0, kDLUInt 1, kDLFloat 2, kDLBfloat 4, kDLBool 6
    uint8_t bits;
    uint16_t lanes;
    int64_t *shape;
    int64_t *strides;  // NULL: compact C order
    uint64_t byte_offset;
    void *manager_ctx;
    void (*deleter)(TritonDLTensor *);  // NULL: nothing to release
};
static_assert(sizeof(TritonDLTensor) == 64, "DLManagedTensor is 64 bytes (dlpack.h)");

// Triton's element type as DLPack's {code, bits} (BYTES has none: CoreDtype refuses it before any call).
void DLPackType(TRITONSERVER_DataType t, uint8_t *code, uint8_t *bits) {
    *code = 0;
    *bits = 0;
    switch (t) {
    case TRITONSERVER_TYPE_BOOL: *code = 6; *bits = 8; break;
    case TRITONSERVER_TYPE_UINT8: *code = 1; *bits = 8; break;
    case TRITONSERVER_TYPE_UINT16: *code = 1; *bits = 16; break;
    case TRITONSERVER_TYPE_UINT32: *code = 1; *bits = 32; break;
    case TRITONSERVER_TYPE_UINT64: *code = 1; *bits = 64; break;
    case TRITONSERVER_TYPE_INT8: *code = 0; *bits = 8; break;
    case TRITONSERVER_TYPE_INT16: *code = 0; *bits = 16; break;
    case TRITONSERVER_TYPE_INT32: *code = 0; *bits = 32; break;
    case TRITONSERVER_TYPE_INT64: *code = 0; *bits = 64; break;
    case TRITONSERVER_TYPE_FP16: *code = 2; *bits = 16; break;
    case TRITONSERVER_TYPE_FP32: *code = 2; *bits = 32; break;
    case TRITONSERVER_TYPE_FP64: *code = 2; *bits = 64; break;
    case TRITONSERVER_TYPE_BF16: *code = 4; *bits = 16; break;
    default: break;
    }
}

// One CUDA buffer of Triton's as a DLPack tensor over `shape` (which must outlive the call: the core reads it).
void FillDLPack(TritonDLTensor *d, void *data, int64_t device_id, std::vector<int64_t> &shape,
                TRITONSERVER_DataType dtype) {
    *d = TritonDLTensor{};
    d->data = data;
    d->device_type = 2;  // kDLCUDA: Triton's GPU memory is CUDA memory
    d->device_id = static_cast<int32_t>(device_id);
    d->ndim = static_cast<int32_t>(shape.size());
    DLPackType(dtype, &d->code, &d->bits);
    d->lanes = 1;
    d->shape = shape.data();
}

// ---- the model and its instances -------------------------------------------------------------------------------

struct IoSpec {
    std::string name;
    TRITONSERVER_DataType dtype = TRITONSERVER_TYPE_INVALID;
    std::vector<int64_t> dims;
};

// One visible output of a function (mojolearn_function_output), with its place among the scalar outputs.
struct FunctionOutput {
    std::string name;
    int64_t index = 0;
    int64_t kind = 0;
    int64_t scalar = -1;  // its place in `values` (MOJOLEARN_OUTPUT_KIND_SCALAR), else -1
};

struct ModelState {
    TRITONBACKEND_Model *model = nullptr;
    std::string name;
    int64_t max_batch_size = 0;
    std::vector<IoSpec> inputs;
    std::vector<IoSpec> outputs;

    // a METHOD model: the saved model's bytes (read once; each instance loads its own state from them)
    std::string method;
    std::vector<char> file;
    bool state_blob = false;     // model_format "state": mojolearn_state_load; else mojolearn_model_load_as
    std::string expected_class;  // "" any class
    bool device_given = false;
    std::string device;
    bool mode_given = false;
    std::string numeric_mode;

    // a FUNCTION model: its id, resolved once (a call by id looks nothing up), and its visible outputs
    int64_t function = -1;
    std::vector<FunctionOutput> function_outputs;

    // the named values of every call ("keyword.<name>" parameters, plus device / numeric_mode of a function), all
    // TEXT: the core reads a numeric text as Python's int() / float() read it where the parameter is a number. Packed
    // once here; the pointers stay valid while this state lives (the strings are not touched after the packing).
    std::vector<std::pair<std::string, std::string>> named;
    std::vector<const char *> keys;
    std::vector<int64_t> kinds;
    std::vector<double> numbers;
    std::vector<const char *> texts;

    int64_t n_named() const { return static_cast<int64_t>(keys.size()); }
    const char *const *keys_or_null() const { return keys.empty() ? nullptr : keys.data(); }
    const int64_t *kinds_or_null() const { return kinds.empty() ? nullptr : kinds.data(); }
    const double *numbers_or_null() const { return numbers.empty() ? nullptr : numbers.data(); }
    const char *const *texts_or_null() const { return texts.empty() ? nullptr : texts.data(); }
};

struct InstanceState {
    ModelState *model = nullptr;
    TRITONBACKEND_ModelInstance *instance = nullptr;
    std::string name;
    TRITONSERVER_InstanceGroupKind kind = TRITONSERVER_INSTANCEGROUPKIND_CPU;
    int32_t device_id = 0;

    // a METHOD model's state and the method, as the core describes it (mojolearn_estimator_method)
    int64_t family = 0;
    int64_t state = 0;
    std::string cls;
    int64_t op = 0;
    int64_t fit_output = 0;
    int64_t output_kind = 0;
    int64_t query = -1;
    std::vector<std::string> core_outputs;  // the method's output names (mojolearn_estimator_method_output)
    std::vector<std::string> field_of;      // per configured output: the RESULT field it is read from
    // audit core-forms (T1): the core states each output row of the method depends on its own input row and the
    // fitted state alone (MOJOLEARN_INPUT_ROWS_INDEPENDENT in mojolearn_estimator_method's inputs word): only then are
    // the requests of a dynamic batch joined into one core call (ServeJoined)
    bool rows_independent = false;
};

// A RESULT handle freed when it goes (mojolearn_result_free: 0 is nothing to free).
struct ResultGuard {
    int64_t handle = 0;
    ~ResultGuard() {
        if (handle != 0) mojolearn_result_free(handle);
    }
};

// ---- configuration -----------------------------------------------------------------------------------------------

TRITONSERVER_Error *ReadIo(TritonJson::Value &config, const char *which, std::vector<IoSpec> *dst) {
    TritonJson::Value ios;
    if (!config.Find(which, &ios)) return nullptr;
    for (size_t i = 0; i < ios.ArraySize(); ++i) {  // driver-loop: over the configured inputs / outputs (a few)
        TritonJson::Value io;
        RETURN_IF_ERROR(ios.IndexAsObject(i, &io));
        IoSpec spec;
        std::string dtype;
        RETURN_IF_ERROR(io.MemberAsString("name", &spec.name));
        RETURN_IF_ERROR(io.MemberAsString("data_type", &dtype));
        spec.dtype = ModelConfigDataTypeToTritonServerDataType(dtype);
        TritonJson::Value dims;
        if (io.Find("dims", &dims)) {
            for (size_t j = 0; j < dims.ArraySize(); ++j) {  // driver-loop: over one tensor's configured axes
                int64_t d = 0;
                RETURN_IF_ERROR(dims.IndexAsInt(j, &d));
                spec.dims.push_back(d);
            }
        }
        dst->push_back(std::move(spec));
    }
    return nullptr;
}

TRITONSERVER_Error *ReadFile(const std::string &path, std::vector<char> *bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return Refuse(TRITONSERVER_ERROR_NOT_FOUND, "cannot open the model file " + path);
    bytes->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (in.bad()) return Refuse(TRITONSERVER_ERROR_INTERNAL, "cannot read the model file " + path);
    return nullptr;
}

TRITONSERVER_Error *ModelStateCreate(TRITONBACKEND_Model *model, ModelState **out) {
    auto *m = new ModelState();
    m->model = model;
    const char *name = nullptr;
    TRITONSERVER_Error *err = TRITONBACKEND_ModelName(model, &name);
    if (err != nullptr) {
        delete m;
        return err;
    }
    m->name = name;

    TRITONSERVER_Message *message = nullptr;
    err = TRITONBACKEND_ModelConfig(model, 1 /* config_version */, &message);
    TritonJson::Value config;
    if (err == nullptr) {
        const char *base = nullptr;
        size_t size = 0;
        err = TRITONSERVER_MessageSerializeToJson(message, &base, &size);
        if (err == nullptr) err = config.Parse(base, size);
        TRITONSERVER_MessageDelete(message);
    }
    if (err == nullptr && config.Find("max_batch_size")) err = config.MemberAsInt("max_batch_size", &m->max_batch_size);
    if (err == nullptr) err = ReadIo(config, "input", &m->inputs);
    if (err == nullptr) err = ReadIo(config, "output", &m->outputs);
    if (err != nullptr) {
        delete m;
        return err;
    }

    // THE PARAMETERS: method / function, model_file, model_format, class, device, numeric_mode, keyword.<name>
    std::string model_file = "model.mojolearn";
    std::string model_format = "model";
    std::string function_name;
    TritonJson::Value params;
    if (config.Find("parameters", &params)) {
        std::vector<std::string> names;
        err = params.Members(&names);
        for (size_t i = 0; err == nullptr && i < names.size(); ++i) {  // driver-loop: over the config's parameters
            TritonJson::Value p;
            std::string value;
            err = params.MemberAsObject(names[i].c_str(), &p);
            if (err == nullptr) err = p.MemberAsString("string_value", &value);
            if (err != nullptr) break;
            const std::string &key = names[i];
            if (key == "method") {
                m->method = value;
            } else if (key == "function") {
                function_name = value;
            } else if (key == "model_file") {
                model_file = value;
            } else if (key == "model_format") {
                model_format = value;
            } else if (key == "class") {
                m->expected_class = value;
            } else if (key == "device") {
                m->device_given = true;
                m->device = value;
            } else if (key == "numeric_mode") {
                m->mode_given = true;
                m->numeric_mode = value;
            } else if (key.rfind("keyword.", 0) == 0) {
                m->named.emplace_back(key.substr(8), value);
            } else {
                // a parameter that would be named and dropped: refused, never ignored
                err = Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                             "model '" + m->name + "': unknown parameter '" + key +
                                 "' (taken: method, function, model_file, model_format, class, device, numeric_mode, "
                                 "keyword.<name>)");
            }
        }
    }
    if (err == nullptr && m->method.empty() == function_name.empty()) {
        err = Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                     "model '" + m->name + "': give exactly one of the parameters 'method' (a method of the model in "
                     "model_file) and 'function' (a function of the core, by its path)");
    }
    if (err == nullptr && model_format != "model" && model_format != "state") {
        err = Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                     "model '" + m->name + "': model_format is 'model' (a model file, mojolearn_model_save) or "
                     "'state' (a state blob, mojolearn_state_save), got '" + model_format + "'");
    }
    if (err != nullptr) {
        delete m;
        return err;
    }
    m->state_blob = model_format == "state";

    if (!function_name.empty()) {
        // a function's device and numeric_mode are its own named values: passed with the call
        if (m->device_given) m->named.emplace_back("device", m->device);
        if (m->mode_given) m->named.emplace_back("numeric_mode", m->numeric_mode);
        const int64_t rc = mojolearn_function_find(function_name.c_str(), &m->function);
        int64_t n_outputs = 0;
        if (rc != 0) {
            err = CoreError(rc, "mojolearn_function_find");
        } else {
            const int64_t rc2 =
                mojolearn_function_describe(m->function, nullptr, nullptr, &n_outputs, nullptr, nullptr, nullptr);
            if (rc2 != 0) err = CoreError(rc2, "mojolearn_function_describe");
        }
        int64_t scalars = 0;
        for (int64_t k = 0; err == nullptr && k < n_outputs; ++k) {  // driver-loop: over the function's outputs
            int64_t length = 0, kind = 0, dtype = 0, rank = 0;
            int64_t rc3 = mojolearn_function_output(m->function, k, nullptr, 0, &length, &kind, &dtype, &rank);
            std::string out_name(static_cast<size_t>(length) + 1, '\0');
            if (rc3 == 0) {
                rc3 = mojolearn_function_output(m->function, k, &out_name[0], length + 1, &length, &kind, &dtype,
                                                &rank);
            }
            if (rc3 != 0) {
                err = CoreError(rc3, "mojolearn_function_output");
                break;
            }
            out_name.resize(static_cast<size_t>(length));
            FunctionOutput fo;
            fo.name = out_name;
            fo.index = k;
            fo.kind = kind;
            fo.scalar = kind == MOJOLEARN_OUTPUT_KIND_SCALAR ? scalars++ : -1;
            m->function_outputs.push_back(std::move(fo));
        }
        for (size_t i = 0; err == nullptr && i < m->outputs.size(); ++i) {  // driver-loop: over configured outputs
            bool found = false;
            for (const FunctionOutput &fo : m->function_outputs) found = found || fo.name == m->outputs[i].name;
            if (!found) {
                std::string listed;
                for (const FunctionOutput &fo : m->function_outputs) listed += (listed.empty() ? "" : ", ") + fo.name;
                err = Refuse(TRITONSERVER_ERROR_INVALID_ARG, "model '" + m->name + "': the function " +
                                                                 function_name + " has no output '" +
                                                                 m->outputs[i].name + "' (its outputs: " + listed +
                                                                 ")");
            }
        }
    } else {
        // the model file of this version: <repository>/<version>/<model_file>
        TRITONBACKEND_ArtifactType artifact = TRITONBACKEND_ARTIFACT_FILESYSTEM;
        const char *location = nullptr;
        uint64_t version = 0;
        err = TRITONBACKEND_ModelRepository(model, &artifact, &location);
        if (err == nullptr) err = TRITONBACKEND_ModelVersion(model, &version);
        if (err == nullptr && artifact != TRITONBACKEND_ARTIFACT_FILESYSTEM) {
            err = Refuse(TRITONSERVER_ERROR_UNSUPPORTED, "model '" + m->name + "': the repository is not a file system");
        }
        if (err == nullptr) {
            err = ReadFile(std::string(location) + "/" + std::to_string(version) + "/" + model_file, &m->file);
        }
    }
    if (err != nullptr) {
        delete m;
        return err;
    }

    for (const auto &kv : m->named) {  // driver-loop: over the named values (packed once)
        m->keys.push_back(kv.first.c_str());
        m->kinds.push_back(MOJOLEARN_VALUE_TEXT);
        m->numbers.push_back(0.0);
        m->texts.push_back(kv.second.c_str());
    }
    *out = m;
    return nullptr;
}

// The warnings a state holds (a load's, a call's: MOJOLEARN_NOTICED), logged as Triton warnings: never dropped.
void LogStateNotices(const InstanceState *s) {
    int64_t count = 0;
    if (mojolearn_estimator_notice(s->family, s->state, -1, nullptr, 0, nullptr, nullptr, &count) != 0) {
        TRITONSERVER_Error *e = CoreError(1, "mojolearn_estimator_notice");
        LOG_MESSAGE(TRITONSERVER_LOG_WARN, TRITONSERVER_ErrorMessage(e));
        TRITONSERVER_ErrorDelete(e);
        return;
    }
    for (int64_t i = 0; i < count; ++i) {  // driver-loop: over the call's warnings (a few)
        int64_t length = 0, category = 0;
        std::string text;
        int64_t rc = mojolearn_estimator_notice(s->family, s->state, i, nullptr, 0, &length, &category, nullptr);
        if (rc == 0) {
            text.assign(static_cast<size_t>(length) + 1, '\0');
            rc = mojolearn_estimator_notice(s->family, s->state, i, &text[0], length + 1, &length, &category, nullptr);
            text.resize(static_cast<size_t>(length));
        }
        if (rc != 0) {
            TRITONSERVER_Error *e = CoreError(rc, "mojolearn_estimator_notice");
            text = TRITONSERVER_ErrorMessage(e);
            TRITONSERVER_ErrorDelete(e);
        }
        LOG_MESSAGE(TRITONSERVER_LOG_WARN, (s->name + ": " + text).c_str());
    }
}

// A RESULT's warnings (a function call's), logged the same way.
void LogResultNotices(const std::string &where, int64_t result) {
    for (int64_t i = 0;; ++i) {  // driver-loop: over the call's warnings, until the core answers category -1
        int64_t category = -1, length = 0;
        if (mojolearn_result_notice(result, i, &category, nullptr, 0, &length) != 0 || category < 0) return;
        std::string text(static_cast<size_t>(length) + 1, '\0');
        if (mojolearn_result_notice(result, i, &category, &text[0], length + 1, &length) != 0) return;
        text.resize(static_cast<size_t>(length));
        LOG_MESSAGE(TRITONSERVER_LOG_WARN, (where + ": " + text).c_str());
    }
}

TRITONSERVER_Error *InstanceStateCreate(TRITONBACKEND_ModelInstance *instance, ModelState *m, InstanceState **out) {
    auto *s = new InstanceState();
    s->model = m;
    s->instance = instance;
    const char *name = nullptr;
    TRITONSERVER_Error *err = TRITONBACKEND_ModelInstanceName(instance, &name);
    if (err == nullptr) err = TRITONBACKEND_ModelInstanceKind(instance, &s->kind);
    if (err == nullptr) err = TRITONBACKEND_ModelInstanceDeviceId(instance, &s->device_id);
    if (err != nullptr) {
        delete s;
        return err;
    }
    s->name = name;

    // PLACEMENT (what the core cannot see): a KIND_GPU instance is served by a GPU library on its first visible device
    // (the core runs every call on device 0 of its column); anything else would run where Triton did not place it
    int64_t column_device = 0;
    if (s->kind == TRITONSERVER_INSTANCEGROUPKIND_GPU) {
        const int64_t rc = mojolearn_core_column(&column_device, nullptr, nullptr);
        if (rc != 0) {
            err = CoreError(rc, "mojolearn_core_column");
        } else if (column_device != MOJOLEARN_DEVICE_GPU) {
            err = Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                         "instance " + s->name + " is KIND_GPU, and the core library this backend was built with is "
                         "the CPU column: build it against a GPU library (MOJOLEARN_LIB_NAME) or use KIND_CPU");
        } else if (s->device_id != 0) {
            err = Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                         "instance " + s->name + " is placed on GPU " + std::to_string(s->device_id) +
                             "; the core runs on the first visible GPU only: use gpus: [ 0 ], or one server per GPU "
                             "under CUDA_VISIBLE_DEVICES");
        }
    }
    if (err != nullptr || m->function >= 0) {
        if (err != nullptr) {
            delete s;
            return err;
        }
        *out = s;
        return nullptr;
    }

    // THE STATE: this instance's own, loaded from the file's bytes on the configured device
    int64_t device_word = MOJOLEARN_DEVICE_DEFAULT;
    int64_t rc = mojolearn_device_word(m->device_given ? m->device.c_str() : nullptr, 1, &device_word);
    if (rc != 0) err = CoreError(rc, "mojolearn_device_word");
    const char *expected = m->expected_class.empty() ? nullptr : m->expected_class.c_str();
    if (err == nullptr) {
        rc = m->state_blob ? mojolearn_state_load(m->file.data(), static_cast<int64_t>(m->file.size()), device_word,
                                                  expected, &s->family, &s->state)
                           : mojolearn_model_load_as(m->file.data(), static_cast<int64_t>(m->file.size()),
                                                     device_word, expected, &s->family, &s->state);
        if (rc != 0) err = CoreError(rc, m->state_blob ? "mojolearn_state_load" : "mojolearn_model_load_as");
    }
    if (err == nullptr && m->mode_given) {
        const char *key = "numeric_mode";
        const int64_t kind = MOJOLEARN_VALUE_TEXT;
        const double number = 0.0;
        const char *text = m->numeric_mode.c_str();
        rc = mojolearn_estimator_set_params(s->state, 1, &key, &kind, &number, nullptr, &text, nullptr, nullptr);
        if (rc != 0) err = CoreError(rc, "mojolearn_estimator_set_params");
    }
    if (err == nullptr) {
        // the load's warnings, read once after it (mojolearn_core.h ABI 15)
        int64_t mask = 0;
        rc = mojolearn_member_capabilities(s->family, s->state, &mask, nullptr, nullptr);
        if (rc != 0) {
            err = CoreError(rc, "mojolearn_member_capabilities");
        } else if ((mask & MOJOLEARN_CALL_NOTICES) != 0) {
            LogStateNotices(s);
        }
    }
    if (err == nullptr) {
        int64_t length = 0;
        rc = mojolearn_estimator_class(s->state, nullptr, 0, &length);
        if (rc == 0) {
            s->cls.assign(static_cast<size_t>(length) + 1, '\0');
            rc = mojolearn_estimator_class(s->state, &s->cls[0], length + 1, &length);
            s->cls.resize(static_cast<size_t>(length));
        }
        if (rc != 0) err = CoreError(rc, "mojolearn_estimator_class");
    }
    int64_t inputs = 0, output_dtype = 0, role = 0, n_outputs = 0;
    if (err == nullptr) {
        rc = mojolearn_estimator_method(s->cls.c_str(), m->method.c_str(), 0, nullptr, 0, nullptr, &s->op,
                                        &s->fit_output, &inputs, &s->output_kind, &output_dtype, &role, &s->query);
        if (rc != 0) err = CoreError(rc, "mojolearn_estimator_method");
        // the core's row-independence word (audit core-forms, T1): read here, once per instance
        s->rows_independent = (inputs & MOJOLEARN_INPUT_ROWS_INDEPENDENT) != 0;
    }
    if (err == nullptr) {
        rc = mojolearn_estimator_method_output(s->cls.c_str(), m->method.c_str(), -1, nullptr, 0, &n_outputs, nullptr,
                                               nullptr);
        if (rc != 0) err = CoreError(rc, "mojolearn_estimator_method_output");
    }
    for (int64_t k = 0; err == nullptr && k < n_outputs; ++k) {  // driver-loop: over the method's outputs (a few)
        char buf[512];
        rc = mojolearn_estimator_method_output(s->cls.c_str(), m->method.c_str(), k, buf, sizeof buf, nullptr, nullptr,
                                               nullptr);
        if (rc != 0) {
            err = CoreError(rc, "mojolearn_estimator_method_output");
        } else {
            s->core_outputs.emplace_back(buf);
        }
    }
    if (err != nullptr) {
        if (s->state != 0) mojolearn_member_free(s->family, s->state);
        delete s;
        return err;
    }

    // THE OUTPUT NAMES: one configured output of a one-output method is that output, whatever its Triton name; else
    // each configured output is the RESULT field of its own name (the method's outputs; "<output>.<j>" of a list form)
    for (const IoSpec &o : m->outputs) {  // driver-loop: over the configured outputs
        s->field_of.push_back(m->outputs.size() == 1 && s->core_outputs.size() == 1 ? s->core_outputs[0] : o.name);
    }
    // TOMBSTONE (audit triton, 2026-12-10): the "batchable" rule (one core call for the requests of a dynamic batch
    // when max_batch_size > 0, the op is not a fit, the output kind is MOJOLEARN_OUTPUT_ROWS and the inputs are X / y
    // only) was the backend's INFERENCE: MOJOLEARN_OUTPUT_ROWS says the answer has one row per input row, not that a
    // row's answer depends on its own row only (a signal filter, a forecast over a horizon, an ECG detector answer rows
    // that depend on their neighbours, and joining two requests' rows would change both answers silently). Code
    // recoverable at 8745db0579 (Collect over k requests, Scatter). Audit core-forms (2026-12-10): the core now STATES
    // it (MOJOLEARN_INPUT_ROWS_INDEPENDENT, read above), and the join returns for those methods only (ServeJoined).
    *out = s;
    return nullptr;
}

// ---- inputs ------------------------------------------------------------------------------------------------------

// One input of the call, as the core receives it.
struct Tensor {
    std::string name;
    TRITONSERVER_DataType dtype = TRITONSERVER_TYPE_INVALID;
    std::vector<int64_t> shape;  // the request's shape, as Triton gives it
    const void *data = nullptr;  // the request's own buffer, or `gathered`
    bool device = false;
    int64_t device_id = 0;
    std::vector<char> gathered;  // THE ONE COPY of a request whose input Triton holds in several buffers
    mojolearn_strided host{};
    TritonDLTensor dev{};  // lane w687a: a GPU input as its DLPack tensor (the direct form)

    int64_t elsize() const { return static_cast<int64_t>(TRITONSERVER_DataTypeByteSize(dtype)); }
    int64_t first() const { return shape.empty() ? 1 : shape[0]; }

    // the descriptor the core reads (C order: the byte strides from the shape)
    void Describe() {
        const int64_t rank = static_cast<int64_t>(shape.size());
        int64_t stride = elsize();
        if (device) {
            // lane w687a: the DLPack tensor over Triton's buffer (the core writes no input). The run is given no
            // stream (0): Triton hands the buffer with its producer's work complete
            FillDLPack(&dev, const_cast<void *>(data), device_id, shape, dtype);
        } else {
            host = mojolearn_strided{};
            host.data = data;
            host.dtype = CoreDtype(dtype);
            host.rank = rank;
            for (int64_t i = rank - 1; i >= 0; --i) {  // driver-loop: over the tensor's axes (at most 8)
                host.*kStridedExtent[i] = shape[static_cast<size_t>(i)];
                host.*kStridedStride[i] = stride;
                stride *= shape[static_cast<size_t>(i)];
            }
        }
    }
};

// The input `name` of one request: an input Triton holds in one buffer (every input a client sends as one tensor) is
// taken as it is, by pointer; an input Triton holds in several host buffers is gathered by one memcpy per buffer into
// one host buffer (the core's strided descriptor is one block of memory; the header offers no list of blocks for a
// dense X: its chunked form is the TABLE X, column pieces the core converts into its float32 X, a copy either way and
// a different admission). A GPU input is taken only as one buffer: it is never copied here.
TRITONSERVER_Error *Collect(TRITONBACKEND_Request *request, const std::string &name, Tensor *t, bool *given) {
    *given = false;
    TRITONBACKEND_Input *in = nullptr;
    TRITONSERVER_Error *err = TRITONBACKEND_RequestInput(request, name.c_str(), &in);
    if (err != nullptr) {
        TRITONSERVER_ErrorDelete(err);  // an optional input this request does not give
        return nullptr;
    }
    t->name = name;
    const int64_t *shape = nullptr;
    uint32_t dims = 0, buffers = 0;
    uint64_t bytes = 0;
    RETURN_IF_ERROR(TRITONBACKEND_InputProperties(in, nullptr, &t->dtype, &shape, &dims, &bytes, &buffers));
    if (dims > 8) {
        return Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                      "input " + name + " has " + std::to_string(dims) + " axes; a core array has at most 8");
    }
    t->shape.assign(shape, shape + dims);
    if (CoreDtype(t->dtype) < 0) {
        return Refuse(TRITONSERVER_ERROR_UNSUPPORTED,
                      "input " + name + " is " + TRITONSERVER_DataTypeString(t->dtype) +
                          "; the core takes numbers and booleans as arrays (TYPE_STRING inputs are not taken by this "
                          "backend)");
    }
    if (buffers == 1) {
        const void *buffer = nullptr;
        uint64_t size = 0;
        TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
        int64_t memory_id = 0;
        RETURN_IF_ERROR(TRITONBACKEND_InputBuffer(in, 0, &buffer, &size, &memory, &memory_id));
        t->data = buffer;
        t->device = memory == TRITONSERVER_MEMORY_GPU;
        t->device_id = memory_id;
        *given = true;
        return nullptr;
    }
    t->gathered.resize(static_cast<size_t>(bytes));
    size_t offset = 0;
    for (uint32_t b = 0; b < buffers; ++b) {  // driver-loop: over the request's buffers (one copy each)
        const void *buffer = nullptr;
        uint64_t size = 0;
        TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
        int64_t memory_id = 0;
        RETURN_IF_ERROR(TRITONBACKEND_InputBuffer(in, b, &buffer, &size, &memory, &memory_id));
        if (memory == TRITONSERVER_MEMORY_GPU) {
            return Refuse(TRITONSERVER_ERROR_UNSUPPORTED,
                          "input " + name + " is in GPU memory in several buffers; a GPU input goes to the core as "
                          "ONE device array and is never copied here: send it as one tensor");
        }
        if (offset + size > t->gathered.size()) {
            return Refuse(TRITONSERVER_ERROR_INTERNAL, "input " + name + "'s buffers exceed its byte size");
        }
        if (size > 0) std::memcpy(t->gathered.data() + offset, buffer, static_cast<size_t>(size));
        offset += static_cast<size_t>(size);
    }
    t->data = t->gathered.data();
    *given = true;
    return nullptr;
}

// Whether the request asked for output `name` (Triton fills every output when the client names none).
bool Requested(TRITONBACKEND_Request *request, const std::string &name) {
    uint32_t n = 0;
    TRITONSERVER_Error *err = TRITONBACKEND_RequestOutputCount(request, &n);
    if (err != nullptr) {
        TRITONSERVER_ErrorDelete(err);
        return true;
    }
    for (uint32_t i = 0; i < n; ++i) {  // driver-loop: over the request's requested outputs (a few)
        const char *o = nullptr;
        err = TRITONBACKEND_RequestOutputName(request, i, &o);
        if (err != nullptr) {
            TRITONSERVER_ErrorDelete(err);
            continue;
        }
        if (name == o) return true;
    }
    return false;
}

// A host response buffer of `bytes` for output `out` of `shape`.
TRITONSERVER_Error *HostOutput(TRITONBACKEND_Response *response, const IoSpec &out, const int64_t *shape,
                               uint32_t rank, uint64_t bytes, void **buffer) {
    TRITONBACKEND_Output *output = nullptr;
    RETURN_IF_ERROR(TRITONBACKEND_ResponseOutput(response, &output, out.name.c_str(), out.dtype, shape, rank));
    TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_CPU;
    int64_t memory_id = 0;
    RETURN_IF_ERROR(TRITONBACKEND_OutputBuffer(output, buffer, bytes, &memory, &memory_id));
    if (memory == TRITONSERVER_MEMORY_GPU) {
        return Refuse(TRITONSERVER_ERROR_INTERNAL, "Triton gave output " + out.name + " a GPU buffer where host "
                                                   "memory was asked");
    }
    return nullptr;
}

// ---- outputs -----------------------------------------------------------------------------------------------------

// A TEXT field (NUL-ended UTF-8 values back to back) as Triton BYTES elements (a 4-byte little-endian length, then
// the bytes): the form Triton defines, built once per response.
TRITONSERVER_Error *EmitText(int64_t result, const std::string &field, const IoSpec &out, const int64_t *shape,
                             int64_t rank, TRITONBACKEND_Request *request, TRITONBACKEND_Response *response) {
    if (response == nullptr || !Requested(request, out.name)) return nullptr;
    if (out.dtype != TRITONSERVER_TYPE_BYTES) {
        return Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                      "output " + out.name + ": the core answers text: declare its data_type TYPE_STRING");
    }
    int64_t values = 0, bytes = 0, dtype = 0;
    CORE_CHECK("mojolearn_result_get", mojolearn_result_get(result, field.c_str(), nullptr, 0, -1, &values,
                                                                &bytes, &dtype));
    std::string raw(static_cast<size_t>(bytes), '\0');
    if (bytes > 0) {
        CORE_CHECK("mojolearn_result_get", mojolearn_result_get(result, field.c_str(), &raw[0], bytes, -1, nullptr,
                                                                    nullptr, nullptr));
    }
    std::vector<std::pair<size_t, size_t>> spans;  // each value's start and length
    for (size_t start = 0; start < raw.size();) {  // the packing Triton's BYTES form needs: one pass over the text
        size_t end = raw.find('\0', start);
        if (end == std::string::npos) end = raw.size();
        spans.emplace_back(start, end - start);
        start = end + 1;
    }
    // the response's shape: the field's own (the core's); a rank-0 field holding several texts is a vector of them
    std::vector<int64_t> piece(shape, shape + rank);
    if (piece.empty()) piece.push_back(static_cast<int64_t>(spans.size()));
    uint64_t size = 0;
    for (const auto &span : spans) size += 4 + span.second;
    void *buffer = nullptr;
    RETURN_IF_ERROR(HostOutput(response, out, piece.data(), static_cast<uint32_t>(piece.size()), size, &buffer));
    char *p = static_cast<char *>(buffer);
    for (const auto &span : spans) {  // Triton's BYTES form: a 4-byte length, then the bytes (one pass)
        const uint32_t len = static_cast<uint32_t>(span.second);
        const unsigned char word[4] = {static_cast<unsigned char>(len), static_cast<unsigned char>(len >> 8),
                                       static_cast<unsigned char>(len >> 16), static_cast<unsigned char>(len >> 24)};
        std::memcpy(p, word, 4);
        std::memcpy(p + 4, raw.data() + span.first, len);
        p += 4 + len;
    }
    return nullptr;
}

// Field `field` of a RESULT into output `out`: ONE copy by mojolearn_result_get, in the output's dtype (the core
// converts), straight into the response buffer.
TRITONSERVER_Error *EmitField(int64_t result, const std::string &field, const IoSpec &out,
                              TRITONBACKEND_Request *request, TRITONBACKEND_Response *response) {
    if (response == nullptr || !Requested(request, out.name)) return nullptr;
    int64_t rank = 0;
    int64_t shape[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    CORE_CHECK("mojolearn_result_shape", mojolearn_result_shape(result, field.c_str(), &rank, shape));
    int64_t frows = 0, fcols = 0, fdtype = 0;
    CORE_CHECK("mojolearn_result_get", mojolearn_result_get(result, field.c_str(), nullptr, 0, -1, &frows, &fcols,
                                                                &fdtype));
    if (fdtype == MOJOLEARN_DTYPE_TEXT) return EmitText(result, field, out, shape, rank, request, response);
    if (fdtype == MOJOLEARN_DTYPE_NONE) return nullptr;  // Python's None: the output is absent from the response
    const int64_t word = CoreDtype(out.dtype);
    if (word < 0) {
        return Refuse(TRITONSERVER_ERROR_INVALID_ARG, "output " + out.name + ": the core answers numbers: declare "
                                                      "its data_type as a number type");
    }
    uint64_t bytes = TRITONSERVER_DataTypeByteSize(out.dtype);
    for (int64_t i = 0; i < rank; ++i) bytes *= static_cast<uint64_t>(shape[i]);
    void *buffer = nullptr;
    RETURN_IF_ERROR(HostOutput(response, out, shape, static_cast<uint32_t>(rank), bytes, &buffer));
    if (bytes > 0) {
        CORE_CHECK("mojolearn_result_get", mojolearn_result_get(result, field.c_str(), buffer,
                                                                static_cast<int64_t>(bytes), word, nullptr, nullptr,
                                                                nullptr));
    }
    return nullptr;
}

// One scalar (a score, a function's scalar output) as a float64 [1] output.
TRITONSERVER_Error *EmitScalar(double value, const IoSpec &out, TRITONBACKEND_Request *request,
                               TRITONBACKEND_Response *response) {
    if (response == nullptr || !Requested(request, out.name)) return nullptr;
    if (out.dtype != TRITONSERVER_TYPE_FP64) {
        return Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                      "output " + out.name + " is one float64 value: declare its data_type TYPE_FP64");
    }
    const int64_t shape[1] = {1};
    void *buffer = nullptr;
    RETURN_IF_ERROR(HostOutput(response, out, shape, 1, sizeof(double), &buffer));
    std::memcpy(buffer, &value, sizeof(double));
    return nullptr;
}

// ---- the calls ---------------------------------------------------------------------------------------------------

// ONE CORE CALL of the method for one request.
TRITONSERVER_Error *ServeMethod(InstanceState *s, TRITONBACKEND_Request *request, TRITONBACKEND_Response *response) {
    ModelState *m = s->model;
    std::vector<Tensor> tensors;
    tensors.reserve(m->inputs.size());
    for (const IoSpec &in : m->inputs) {  // driver-loop: over the configured inputs (a few)
        Tensor t;
        bool given = false;
        RETURN_IF_ERROR(Collect(request, in.name, &t, &given));
        if (!given) continue;
        if (t.device && s->kind != TRITONSERVER_INSTANCEGROUPKIND_GPU) {
            return Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                          "input " + in.name + " is in GPU memory and instance " + s->name +
                              " is not KIND_GPU: send host memory, or serve the model on a KIND_GPU instance");
        }
        tensors.push_back(std::move(t));
    }
    // the descriptors, once the tensors stop moving; X / y / sample_weight in their slots, the rest (and every device
    // array: the core reads a caller's device array in an array block only) in the array block by name
    const Tensor *x = nullptr, *y = nullptr, *w = nullptr;
    std::vector<const char *> akeys;
    std::vector<const void *> aptrs;
    std::vector<int64_t> aranks, adtypes;
    std::vector<const int64_t *> ashapes;
    for (Tensor &t : tensors) {  // driver-loop: over the call's inputs (a few)
        t.Describe();
        if (!t.device && t.name == kSlotX) {
            x = &t;
        } else if (!t.device && t.name == kSlotY) {
            y = &t;
        } else if (!t.device && t.name == kSlotWeights) {
            w = &t;
        } else {
            akeys.push_back(t.name.c_str());
            aptrs.push_back(t.device ? static_cast<const void *>(&t.dev) : static_cast<const void *>(&t.host));
            aranks.push_back(static_cast<int64_t>(t.shape.size()));
            ashapes.push_back(t.shape.data());
            // lane w687a: a GPU input in the direct form (the DLPack tensor's address; rank and shape unread)
            adtypes.push_back(t.device ? MOJOLEARN_LAYOUT_DLPACK : MOJOLEARN_LAYOUT_STRIDED);
        }
    }
    // A DEVICE RUN (a GPU input: only a block entry): the program's inputs, then the CALLER'S OWN OUTPUTS, each marked
    // MOJOLEARN_ARRAY_INOUT ("the core writes this array"; mojolearn_core.h, ABI 17: without them the core would
    // allocate the outputs itself as RESULT device fields). Each configured output is allocated by Triton in GPU
    // memory, of the configured dims (the batch axis: the first input's rows), and lent to the core as its DLPack
    // tensor after the inputs, in output order; the core writes it device to device and refuses in its own words what
    // it does not take. Nothing crosses the host.
    const Tensor *first_device = nullptr;
    for (const Tensor &t : tensors) {
        if (t.device && first_device == nullptr) first_device = &t;
    }
    std::vector<TritonDLTensor> out_arrays(first_device != nullptr ? m->outputs.size() : 0);
    std::vector<std::vector<int64_t>> out_shapes(out_arrays.size());
    for (size_t o = 0; o < out_arrays.size(); ++o) {  // driver-loop: over the configured outputs (a few)
        const IoSpec &out = m->outputs[o];
        std::vector<int64_t> &shape = out_shapes[o];
        if (m->max_batch_size > 0) shape.push_back(first_device->first());
        shape.insert(shape.end(), out.dims.begin(), out.dims.end());
        uint64_t bytes = TRITONSERVER_DataTypeByteSize(out.dtype);
        for (int64_t d : shape) {
            if (d < 0) {
                return Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                              "output " + out.name + " has a variable axis in its dims; a run on GPU inputs writes "
                              "its outputs into device arrays sized before the call: give every axis of the output");
            }
            bytes *= static_cast<uint64_t>(d);
        }
        if (response == nullptr || shape.size() > 8) {
            return Refuse(TRITONSERVER_ERROR_INTERNAL, "output " + out.name + " cannot be lent to the core");
        }
        TRITONBACKEND_Output *output = nullptr;
        RETURN_IF_ERROR(TRITONBACKEND_ResponseOutput(response, &output, out.name.c_str(), out.dtype, shape.data(),
                                                     static_cast<uint32_t>(shape.size())));
        void *buffer = nullptr;
        TRITONSERVER_MemoryType memory = TRITONSERVER_MEMORY_GPU;
        int64_t memory_id = s->device_id;  // the instance's GPU (0: InstanceStateCreate); an input elsewhere the core
                                           // refuses in its words (another ordinal)
        RETURN_IF_ERROR(TRITONBACKEND_OutputBuffer(output, &buffer, bytes, &memory, &memory_id));
        if (memory != TRITONSERVER_MEMORY_GPU) {
            return Refuse(TRITONSERVER_ERROR_UNAVAILABLE,
                          "Triton gave output " + out.name + " host memory where GPU memory was asked; a run on GPU "
                          "inputs writes its outputs on the device");
        }
        TritonDLTensor &d = out_arrays[o];
        FillDLPack(&d, buffer, memory_id, shape, out.dtype);  // lane w687a: the direct form
        akeys.push_back(out.name.c_str());
        aptrs.push_back(&d);
        aranks.push_back(0);  // (unread: the tensor states its rank and extents)
        ashapes.push_back(nullptr);
        adtypes.push_back(MOJOLEARN_LAYOUT_DLPACK | MOJOLEARN_ARRAY_INOUT);
    }
    const int64_t query = s->op == MOJOLEARN_OP_FIT ? s->fit_output : (s->query >= 0 ? s->query + 1 : 0);
    const int64_t flags = query | MOJOLEARN_CALL_NOTICES;
    const int64_t n_arrays = static_cast<int64_t>(akeys.size());

    // THE FORM of the answer, asked of the core for X as the call passes it (a method of one output only)
    bool dst_path = false;
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {};
    std::vector<int64_t> answer;  // the answer's extents in X's terms
    if (s->op != MOJOLEARN_OP_FIT && s->output_kind == MOJOLEARN_OUTPUT_ROWS && n_arrays == 0 &&
        s->core_outputs.size() == 1 && m->outputs.size() == 1 && m->outputs[0].dtype != TRITONSERVER_TYPE_BYTES &&
        (x != nullptr || y != nullptr)) {
        if (x != nullptr) {
            CORE_CHECK("mojolearn_member_output_form_x",
                           mojolearn_member_output_form_x(s->family, s->state, s->op, query, &x->host,
                                                          MOJOLEARN_LAYOUT_STRIDED, 0, -1, form));
            answer.assign(form + 9, form + 9 + form[8]);
        } else {
            CORE_CHECK("mojolearn_member_output_form",
                           mojolearn_member_output_form(s->family, s->state, s->op, query, y->first(), 0, 0, -1, form));
            answer.assign(form + 4, form + 4 + form[3]);
        }
        dst_path = form[7] == MOJOLEARN_CALL_FORM_DST || (form[7] == MOJOLEARN_CALL_FORM_KEYWORDS && m->keys.empty());
    }

    const void *x_ptr = x != nullptr ? static_cast<const void *>(&x->host) : nullptr;
    const void *y_ptr = y != nullptr ? static_cast<const void *>(&y->host) : nullptr;
    const void *w_ptr = w != nullptr ? static_cast<const void *>(&w->host) : nullptr;
    const int64_t x_word = x != nullptr ? MOJOLEARN_LAYOUT_STRIDED : MOJOLEARN_DTYPE_F32;
    const int64_t y_word = y != nullptr ? MOJOLEARN_LAYOUT_STRIDED : 0;
    const int64_t w_word = w != nullptr ? MOJOLEARN_LAYOUT_STRIDED : 0;
    const int64_t x_rows = x != nullptr ? x->first() : 0, y_rows = y != nullptr ? y->first() : 0;
    const int64_t w_len = w != nullptr ? w->first() : 0;
    double value = std::numeric_limits<double>::quiet_NaN();

    if (dst_path) {
        // THE CORE WRITES THE ANSWER straight into the response buffer (no copy)
        const IoSpec &out = m->outputs[0];
        uint64_t bytes = TRITONSERVER_DataTypeByteSize(out.dtype);
        for (int64_t e : answer) bytes *= static_cast<uint64_t>(e);
        // the dst as the core takes it: the answer's own extents up to rank 2, else its rows x cols (the same C-order
        // bytes: mojolearn_member_output_form_x)
        int64_t dst_shape[2] = {form[0], form[1]};
        int64_t dst_rank = 2;
        if (answer.size() <= 2) {
            dst_rank = static_cast<int64_t>(answer.size());
            for (size_t i = 0; i < answer.size(); ++i) dst_shape[i] = answer[i];
        }
        std::vector<char> scratch;
        void *dst = nullptr;
        if (response != nullptr && Requested(request, out.name)) {
            RETURN_IF_ERROR(HostOutput(response, out, answer.data(), static_cast<uint32_t>(answer.size()), bytes,
                                       &dst));
        } else {
            // the client asked for no output of this one-output method: the call still runs (it checks the request
            // in the core's words) into a buffer of its own
            scratch.resize(static_cast<size_t>(bytes));
            dst = scratch.data();
        }
        void *dsts[1] = {dst};
        const int64_t dst_ranks[1] = {dst_rank};
        const int64_t *dst_shapes[1] = {dst_shape};
        const int64_t dst_dtypes[1] = {CoreDtype(out.dtype)};
        const int64_t rc = mojolearn_member_call_named(
            s->family, s->state, s->op, x_ptr, x_rows, 0, x_word, y_ptr, y_rows, 0, y_word, w_ptr, w_len, w_word,
            m->n_named(), m->keys_or_null(), m->kinds_or_null(), m->numbers_or_null(), nullptr, m->texts_or_null(),
            nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 1, dsts, dst_ranks, dst_shapes,
            dst_dtypes, flags, &value, nullptr);
        if (rc == MOJOLEARN_NOTICED) {
            LogStateNotices(s);
        } else if (rc != 0) {
            return CoreError(rc, "mojolearn_member_call_named");
        }
        return nullptr;
    }

    // THE CORE KEEPS THE ANSWER IN A RESULT: each configured output read from its field (one copy)
    ResultGuard kept;
    const int64_t rc = mojolearn_member_call_named(
        s->family, s->state, s->op, x_ptr, x_rows, 0, x_word, y_ptr, y_rows, 0, y_word, w_ptr, w_len, w_word,
        m->n_named(), m->keys_or_null(), m->kinds_or_null(), m->numbers_or_null(), nullptr, m->texts_or_null(), nullptr,
        nullptr, n_arrays, n_arrays ? akeys.data() : nullptr, n_arrays ? aptrs.data() : nullptr,
        n_arrays ? aranks.data() : nullptr, n_arrays ? ashapes.data() : nullptr, n_arrays ? adtypes.data() : nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, flags, &value, &kept.handle);
    if (rc == MOJOLEARN_NOTICED) {
        LogStateNotices(s);
    } else if (rc != 0) {
        return CoreError(rc, "mojolearn_member_call_named");
    }
    if (first_device != nullptr) return nullptr;  // a device run: the core wrote every output into Triton's buffers
    for (size_t o = 0; o < m->outputs.size(); ++o) {  // driver-loop: over the configured outputs (a few)
        if (kept.handle == 0 && s->output_kind == MOJOLEARN_OUTPUT_SCALAR) {
            // a score answered in *value
            RETURN_IF_ERROR(EmitScalar(value, m->outputs[o], request, response));
            continue;
        }
        if (kept.handle == 0) {
            return Refuse(TRITONSERVER_ERROR_INTERNAL,
                          "the core kept no answer for output " + m->outputs[o].name + " of " + s->cls + "." +
                              m->method);
        }
        RETURN_IF_ERROR(EmitField(kept.handle, s->field_of[o], m->outputs[o], request, response));
    }
    return nullptr;
}

// THE ROW-INDEPENDENT JOIN (audit core-forms, T1; the batched form of 8745db0579 for the methods the core states row
// independent, MOJOLEARN_INPUT_ROWS_INDEPENDENT: the tree / forest / extra-trees predict and predict_proba, the
// StandardScaler / MinMaxScaler transform and inverse_transform). The k requests of a dynamic batch are ONE core call:
// each request's X (host memory, every request the same dtype and the same trailing extents, no other input given)
// copied once into one joined X (one memcpy per request), the core's answer written into one buffer (the DST form the
// core answers for the joined X, its first extent the batch's rows) and cut into the requests' responses (one memcpy
// per request). Two copies of the batch, paid only when Triton joins requests (max_batch_size > 0) for such a method,
// for one call where k were made.
// Answers false with NOTHING written or sent when the batch does not qualify, the core's form for the joined X is not
// the DST form, or the joined call is REFUSED: the caller then serves each request alone, so each request gets its
// own answer or its own refusal (one request's bad value never refuses its neighbours: a refusal is of the whole
// call, a NaN X or an overflowing transform). On true, `errors[r]` holds a failure of request r's response alone.
bool ServeJoined(InstanceState *s, TRITONBACKEND_Request **requests, uint32_t k, TRITONBACKEND_Response **responses,
                 std::vector<TRITONSERVER_Error *> *errors) {
    ModelState *m = s->model;
    if (!s->rows_independent || k < 2 || m->max_batch_size <= 0 || m->function >= 0 || s->op == MOJOLEARN_OP_FIT ||
        m->outputs.size() != 1 || s->core_outputs.size() != 1 || m->outputs[0].dtype == TRITONSERVER_TYPE_BYTES ||
        CoreDtype(m->outputs[0].dtype) < 0) {
        return false;
    }
    std::vector<Tensor> xs(k);
    std::vector<int64_t> rows(k, 0);
    int64_t total = 0;
    for (uint32_t r = 0; r < k; ++r) {  // driver-loop: over the batch's requests (their inputs read, nothing copied)
        for (const IoSpec &in : m->inputs) {  // driver-loop: over the configured inputs (a few)
            Tensor t;
            bool given = false;
            TRITONSERVER_Error *err = Collect(requests[r], in.name, &t, &given);
            if (err != nullptr) {
                TRITONSERVER_ErrorDelete(err);  // served alone, where it is answered in its own words
                return false;
            }
            if (!given) continue;
            if (in.name != kSlotX || t.device || t.shape.empty()) return false;  // only a host X is joined
            xs[r] = std::move(t);
        }
        const Tensor &x = xs[r];
        if (x.data == nullptr || x.shape.empty()) return false;  // a request without X: served alone
        if (r > 0 && (x.dtype != xs[0].dtype || x.shape.size() != xs[0].shape.size() ||
                      !std::equal(x.shape.begin() + 1, x.shape.end(), xs[0].shape.begin() + 1))) {
            return false;  // requests of different widths or dtypes: each its own call
        }
        rows[r] = x.first();
        total += rows[r];
    }
    // THE JOINED X: one memcpy per request (Triton's buffers are dense C order)
    int64_t row_bytes = xs[0].elsize();
    for (size_t i = 1; i < xs[0].shape.size(); ++i) row_bytes *= xs[0].shape[i];
    Tensor joined;
    joined.name = kSlotX;
    joined.dtype = xs[0].dtype;
    joined.shape = xs[0].shape;
    joined.shape[0] = total;
    joined.gathered.resize(static_cast<size_t>(total * row_bytes));
    size_t offset = 0;
    for (uint32_t r = 0; r < k; ++r) {  // driver-loop: over the batch's requests (one memcpy each)
        const size_t size = static_cast<size_t>(rows[r] * row_bytes);
        if (size > 0) std::memcpy(joined.gathered.data() + offset, xs[r].data, size);
        offset += size;
    }
    joined.data = joined.gathered.data();
    joined.Describe();

    // THE FORM for the joined X: the DST form, its answer laid out by the batch's rows, else each request alone
    const int64_t query = s->query >= 0 ? s->query + 1 : 0;
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {};
    if (mojolearn_member_output_form_x(s->family, s->state, s->op, query, &joined.host, MOJOLEARN_LAYOUT_STRIDED, 0, -1,
                                       form) != 0) {
        return false;
    }
    std::vector<int64_t> answer(form + 9, form + 9 + form[8]);
    const bool dst_form = form[7] == MOJOLEARN_CALL_FORM_DST || (form[7] == MOJOLEARN_CALL_FORM_KEYWORDS && m->keys.empty());
    if (!dst_form || answer.empty() || answer[0] != total) return false;
    const IoSpec &out = m->outputs[0];
    int64_t answer_row_bytes = static_cast<int64_t>(TRITONSERVER_DataTypeByteSize(out.dtype));
    for (size_t i = 1; i < answer.size(); ++i) answer_row_bytes *= answer[i];
    std::vector<char> scratch(static_cast<size_t>(total * answer_row_bytes));
    int64_t dst_shape[2] = {form[0], form[1]};
    int64_t dst_rank = 2;
    if (answer.size() <= 2) {
        dst_rank = static_cast<int64_t>(answer.size());
        for (size_t i = 0; i < answer.size(); ++i) dst_shape[i] = answer[i];
    }
    void *dsts[1] = {scratch.data()};
    const int64_t dst_ranks[1] = {dst_rank};
    const int64_t *dst_shapes[1] = {dst_shape};
    const int64_t dst_dtypes[1] = {CoreDtype(out.dtype)};
    double value = std::numeric_limits<double>::quiet_NaN();
    const int64_t rc = mojolearn_member_call_named(
        s->family, s->state, s->op, &joined.host, total, 0, MOJOLEARN_LAYOUT_STRIDED, nullptr, 0, 0, 0, nullptr, 0, 0,
        m->n_named(), m->keys_or_null(), m->kinds_or_null(), m->numbers_or_null(), nullptr, m->texts_or_null(),
        nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 1, dsts, dst_ranks, dst_shapes, dst_dtypes,
        query | MOJOLEARN_CALL_NOTICES, &value, nullptr);
    if (rc != 0 && rc != MOJOLEARN_NOTICED) return false;  // refused: each request alone, in its own words
    if (rc == MOJOLEARN_NOTICED) LogStateNotices(s);

    // THE ANSWER CUT into the requests' responses: one memcpy per request
    std::vector<int64_t> piece(answer);
    offset = 0;
    for (uint32_t r = 0; r < k; ++r) {  // driver-loop: over the batch's requests (one memcpy each)
        const size_t size = static_cast<size_t>(rows[r] * answer_row_bytes);
        if (responses[r] != nullptr && Requested(requests[r], out.name)) {
            piece[0] = rows[r];
            void *buffer = nullptr;
            TRITONSERVER_Error *err = HostOutput(responses[r], out, piece.data(), static_cast<uint32_t>(piece.size()),
                                                 static_cast<uint64_t>(size), &buffer);
            if (err != nullptr) {
                (*errors)[r] = err;
            } else if (size > 0) {
                std::memcpy(buffer, scratch.data() + offset, size);
            }
        }
        offset += size;
    }
    return true;
}

// ONE CORE CALL of the function for one request.
TRITONSERVER_Error *ServeFunction(InstanceState *s, TRITONBACKEND_Request *request, TRITONBACKEND_Response *response) {
    ModelState *m = s->model;
    std::vector<Tensor> tensors;
    tensors.reserve(m->inputs.size());
    for (const IoSpec &in : m->inputs) {  // driver-loop: over the configured inputs (a few)
        Tensor t;
        bool given = false;
        RETURN_IF_ERROR(Collect(request, in.name, &t, &given));
        if (!given) continue;
        if (t.device) {
            // a function's arrays are host arrays (mojolearn_core.h: a caller's device array is read only by a
            // Program's run); a device pointer handed as one would be read as host memory
            return Refuse(TRITONSERVER_ERROR_INVALID_ARG,
                          "input " + in.name + " is in GPU memory; a function of the core reads host arrays: send "
                          "host memory");
        }
        tensors.push_back(std::move(t));
    }
    // each array as ONE strided descriptor (audit triton: was its raw pointer with the dtype word, which the core
    // refuses for a dtype the function does not take as given; a descriptor it converts once, as for a method's X)
    std::vector<const char *> akeys;
    std::vector<const void *> aptrs;
    std::vector<int64_t> aranks, adtypes;
    std::vector<const int64_t *> ashapes;
    for (Tensor &t : tensors) {  // driver-loop: over the call's arrays (a few)
        t.Describe();
        akeys.push_back(t.name.c_str());
        aptrs.push_back(&t.host);
        aranks.push_back(static_cast<int64_t>(t.shape.size()));
        ashapes.push_back(t.shape.data());
        adtypes.push_back(MOJOLEARN_LAYOUT_STRIDED);
    }
    const int64_t n_arrays = static_cast<int64_t>(akeys.size());
    const int64_t n_values = static_cast<int64_t>(m->function_outputs.size());

    // THE SIZES, asked of the core before the call (mojolearn_function_outputs: no data read). An array output whose
    // shape the inputs give is written by the core straight into its response buffer, in the configured dtype (the
    // core converts); a data-sized, entry-made, absent or text output stays in the RESULT (one copy, below).
    std::vector<int64_t> o_ranks(static_cast<size_t>(n_values), 0);
    std::vector<int64_t> o_shapes(static_cast<size_t>(n_values) * MOJOLEARN_FUNCTION_RANK_MAX, 0);
    std::vector<int64_t> o_dtypes(static_cast<size_t>(n_values), -1);
    std::vector<void *> dsts(static_cast<size_t>(n_values), nullptr);
    std::vector<const int64_t *> dst_shapes(static_cast<size_t>(n_values), nullptr);
    std::vector<int64_t> dst_dtypes(static_cast<size_t>(n_values), 0);
    int64_t n_dst = 0;
    if (n_values > 0) {
        CORE_CHECK("mojolearn_function_outputs",
                   mojolearn_function_outputs(m->function, m->n_named(), m->keys_or_null(), m->kinds_or_null(),
                                              m->numbers_or_null(), nullptr, m->texts_or_null(), nullptr, nullptr,
                                              n_arrays, n_arrays ? akeys.data() : nullptr,
                                              n_arrays ? aranks.data() : nullptr, n_arrays ? ashapes.data() : nullptr,
                                              o_ranks.data(), o_shapes.data(), o_dtypes.data()));
    }
    for (const IoSpec &out : m->outputs) {  // driver-loop: over the configured outputs (a few)
        const FunctionOutput *fo = nullptr;
        for (const FunctionOutput &f : m->function_outputs) {
            if (f.name == out.name) fo = &f;
        }
        if (fo == nullptr || fo->kind != MOJOLEARN_OUTPUT_KIND_ARRAY) continue;
        const size_t k = static_cast<size_t>(fo->index);
        const int64_t rank = o_ranks[k];
        const int64_t word = CoreDtype(out.dtype);
        if (rank < 0 || o_dtypes[k] < 0 || word < 0 || response == nullptr || !Requested(request, out.name)) continue;
        const int64_t *shape = &o_shapes[k * MOJOLEARN_FUNCTION_RANK_MAX];
        uint64_t bytes = TRITONSERVER_DataTypeByteSize(out.dtype);
        bool sized = true;
        for (int64_t i = 0; i < rank; ++i) {  // driver-loop: over the output's axes (at most 8)
            sized = sized && shape[i] >= 0;
            bytes *= static_cast<uint64_t>(shape[i] >= 0 ? shape[i] : 0);
        }
        if (!sized) continue;
        RETURN_IF_ERROR(HostOutput(response, out, shape, static_cast<uint32_t>(rank), bytes, &dsts[k]));
        dst_shapes[k] = shape;
        dst_dtypes[k] = word;
        n_dst = n_values;
    }

    std::vector<double> values(static_cast<size_t>(n_values), std::numeric_limits<double>::quiet_NaN());
    ResultGuard kept;
    CORE_CHECK("mojolearn_function_call",
                   mojolearn_function_call(m->function, m->n_named(), m->keys_or_null(), m->kinds_or_null(),
                                           m->numbers_or_null(), nullptr, m->texts_or_null(), nullptr, nullptr,
                                           n_arrays, n_arrays ? akeys.data() : nullptr,
                                           n_arrays ? aptrs.data() : nullptr, n_arrays ? aranks.data() : nullptr,
                                           n_arrays ? ashapes.data() : nullptr, n_arrays ? adtypes.data() : nullptr,
                                           n_dst, n_dst ? dsts.data() : nullptr, n_dst ? o_ranks.data() : nullptr,
                                           n_dst ? dst_shapes.data() : nullptr, n_dst ? dst_dtypes.data() : nullptr,
                                           n_values ? values.data() : nullptr, n_values, &kept.handle));
    // "@present": one byte per visible output, kept only when an output is absent for these values
    std::vector<unsigned char> present(static_cast<size_t>(n_values), 1);
    if (kept.handle != 0) {
        LogResultNotices(s->name, kept.handle);
        int64_t r = 0, c = 0, d = 0;
        if (n_values > 0 &&
            mojolearn_result_get(kept.handle, "@present", nullptr, 0, -1, &r, &c, &d) == 0 && r * (c > 0 ? c : 1) ==
                n_values) {
            CORE_CHECK("mojolearn_result_get",
                           mojolearn_result_get(kept.handle, "@present", present.data(), n_values, -1, nullptr,
                                                nullptr, nullptr));
        }
    }
    for (const IoSpec &out : m->outputs) {  // driver-loop: over the configured outputs (a few)
        const FunctionOutput *fo = nullptr;
        for (const FunctionOutput &f : m->function_outputs) {
            if (f.name == out.name) fo = &f;
        }
        if (fo == nullptr || present[static_cast<size_t>(fo->index)] == 0) continue;  // absent for these values
        if (dsts[static_cast<size_t>(fo->index)] != nullptr) continue;  // the core wrote it into the response
        if (fo->scalar >= 0) {
            RETURN_IF_ERROR(EmitScalar(values[static_cast<size_t>(fo->scalar)], out, request, response));
        } else if (kept.handle != 0) {
            RETURN_IF_ERROR(EmitField(kept.handle, out.name, out, request, response));
        }
    }
    return nullptr;
}

}  // namespace

// ---- the Triton backend API --------------------------------------------------------------------------------------

extern "C" {

TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_Initialize(TRITONBACKEND_Backend *backend) {
    uint32_t api_major = 0, api_minor = 0;
    RETURN_IF_ERROR(TRITONBACKEND_ApiVersion(&api_major, &api_minor));
    if (api_major != TRITONBACKEND_API_VERSION_MAJOR || api_minor < TRITONBACKEND_API_VERSION_MINOR) {
        return Refuse(TRITONSERVER_ERROR_UNSUPPORTED,
                      "built for the Triton backend API " + std::to_string(TRITONBACKEND_API_VERSION_MAJOR) + "." +
                          std::to_string(TRITONBACKEND_API_VERSION_MINOR) + ", the server offers " +
                          std::to_string(api_major) + "." + std::to_string(api_minor));
    }
    // the core's ABI, compared before any other call (it is also the core's once-per-process setup)
    const int64_t abi = mojolearn_core_abi_version();
    if (abi != MOJOLEARN_CORE_ABI_VERSION) {
        return Refuse(TRITONSERVER_ERROR_UNSUPPORTED,
                      "built against mojolearn_core.h ABI " + std::to_string(MOJOLEARN_CORE_ABI_VERSION) +
                          ", the loaded core library is ABI " + std::to_string(abi));
    }
    char version[64] = {0};
    int64_t length = 0;
    int64_t device = 0, vendor = 0, mode = 0;
    if (mojolearn_core_version(version, sizeof version, &length) == 0 &&
        mojolearn_core_column(&device, &vendor, &mode) == 0) {
        LOG_MESSAGE(TRITONSERVER_LOG_INFO,
                    (std::string("mojolearn backend: core ") + version + ", column device " + std::to_string(device) +
                     " vendor " + std::to_string(vendor) + " mode " + std::to_string(mode))
                        .c_str());
    }
    return nullptr;  // no backend state: nothing is shared between models
}

// The instance kind Triton picks when a model's config names none: the column of the linked library.
TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_GetBackendAttribute(
    TRITONBACKEND_Backend *backend, TRITONBACKEND_BackendAttribute *backend_attributes) {
    int64_t device = MOJOLEARN_DEVICE_CPU;
    const int64_t rc = mojolearn_core_column(&device, nullptr, nullptr);
    if (rc != 0) return CoreError(rc, "mojolearn_core_column");
    if (device == MOJOLEARN_DEVICE_GPU) {
        const uint64_t first[1] = {0};
        return TRITONBACKEND_BackendAttributeAddPreferredInstanceGroup(backend_attributes,
                                                                       TRITONSERVER_INSTANCEGROUPKIND_GPU, 1, first, 1);
    }
    return TRITONBACKEND_BackendAttributeAddPreferredInstanceGroup(backend_attributes,
                                                                   TRITONSERVER_INSTANCEGROUPKIND_CPU, 1, nullptr, 0);
}

TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_ModelInitialize(TRITONBACKEND_Model *model) {
    ModelState *m = nullptr;
    RETURN_IF_ERROR(ModelStateCreate(model, &m));
    TRITONSERVER_Error *err = TRITONBACKEND_ModelSetState(model, reinterpret_cast<void *>(m));
    if (err != nullptr) delete m;
    return err;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_ModelFinalize(TRITONBACKEND_Model *model) {
    void *state = nullptr;
    RETURN_IF_ERROR(TRITONBACKEND_ModelState(model, &state));
    delete reinterpret_cast<ModelState *>(state);
    return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_ModelInstanceInitialize(TRITONBACKEND_ModelInstance *instance) {
    TRITONBACKEND_Model *model = nullptr;
    void *model_state = nullptr;
    RETURN_IF_ERROR(TRITONBACKEND_ModelInstanceModel(instance, &model));
    RETURN_IF_ERROR(TRITONBACKEND_ModelState(model, &model_state));
    InstanceState *s = nullptr;
    RETURN_IF_ERROR(InstanceStateCreate(instance, reinterpret_cast<ModelState *>(model_state), &s));
    TRITONSERVER_Error *err = TRITONBACKEND_ModelInstanceSetState(instance, reinterpret_cast<void *>(s));
    if (err != nullptr) {
        if (s->state != 0) mojolearn_member_free(s->family, s->state);
        delete s;
    }
    return err;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_ModelInstanceFinalize(TRITONBACKEND_ModelInstance *instance) {
    void *state = nullptr;
    RETURN_IF_ERROR(TRITONBACKEND_ModelInstanceState(instance, &state));
    auto *s = reinterpret_cast<InstanceState *>(state);
    if (s != nullptr && s->state != 0) {
        const int64_t rc = mojolearn_member_free(s->family, s->state);
        if (rc != 0) {
            TRITONSERVER_Error *e = CoreError(rc, "mojolearn_member_free");
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, TRITONSERVER_ErrorMessage(e));
            TRITONSERVER_ErrorDelete(e);
        }
    }
    delete s;
    return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error *TRITONBACKEND_ModelInstanceExecute(TRITONBACKEND_ModelInstance *instance,
                                                                          TRITONBACKEND_Request **requests,
                                                                          const uint32_t request_count) {
    void *state = nullptr;
    RETURN_IF_ERROR(TRITONBACKEND_ModelInstanceState(instance, &state));
    auto *s = reinterpret_cast<InstanceState *>(state);  // this instance's own state: Triton's one thread (THREADS)
    const uint64_t exec_start = NowNs();

    std::vector<TRITONBACKEND_Response *> responses(request_count, nullptr);
    std::vector<bool> ok(request_count, true);
    for (uint32_t r = 0; r < request_count; ++r) {  // driver-loop: over the batch's requests
        TRITONSERVER_Error *err = TRITONBACKEND_ResponseNew(&responses[r], requests[r]);
        if (err != nullptr) {
            LOG_MESSAGE(TRITONSERVER_LOG_ERROR, TRITONSERVER_ErrorMessage(err));
            TRITONSERVER_ErrorDelete(err);
            responses[r] = nullptr;
            ok[r] = false;
        }
    }
    // an error answers every request of the call it came from (the core refused the whole call)
    auto answer = [&](uint32_t first, uint32_t count, TRITONSERVER_Error *err) {
        if (err == nullptr) return;
        for (uint32_t r = first; r < first + count; ++r) {  // driver-loop: over the call's requests
            ok[r] = false;
            if (responses[r] != nullptr) {
                LOG_IF_ERROR(TRITONBACKEND_ResponseSend(responses[r], TRITONSERVER_RESPONSE_COMPLETE_FINAL, err),
                             "mojolearn backend: failed to send an error response");
                responses[r] = nullptr;
            }
        }
        TRITONSERVER_ErrorDelete(err);
    };

    // ONE CORE CALL FOR THE BATCH where the core states the method row independent (audit core-forms, T1:
    // ServeJoined), else, or when the joined call is refused, ONE CORE CALL PER REQUEST (audit triton: a method the core
    // states nothing of is never joined; InstanceStateCreate's TOMBSTONE)
    const uint64_t compute_start = NowNs();
    const bool function = s->model->function >= 0;
    std::vector<TRITONSERVER_Error *> joined_errors(request_count, nullptr);
    if (!function && ServeJoined(s, requests, request_count, responses.data(), &joined_errors)) {
        for (uint32_t r = 0; r < request_count; ++r) answer(r, 1, joined_errors[r]);  // a response's own failure
    } else {
        for (uint32_t r = 0; r < request_count; ++r) {  // driver-loop: over the batch's requests, one core call each
            answer(r, 1,
                   function ? ServeFunction(s, requests[r], responses[r]) : ServeMethod(s, requests[r], responses[r]));
        }
    }
    const uint64_t compute_end = NowNs();

    for (uint32_t r = 0; r < request_count; ++r) {  // driver-loop: over the batch's requests
        if (responses[r] != nullptr) {
            LOG_IF_ERROR(TRITONBACKEND_ResponseSend(responses[r], TRITONSERVER_RESPONSE_COMPLETE_FINAL, nullptr),
                         "mojolearn backend: failed to send a response");
        }
    }
    const uint64_t exec_end = NowNs();
    uint64_t batch = 0;
    for (uint32_t r = 0; r < request_count; ++r) {  // driver-loop: over the batch's requests
        uint64_t size = 1;
        if (s->model->max_batch_size > 0 && !s->model->inputs.empty()) {
            TRITONBACKEND_Input *in = nullptr;
            const int64_t *shape = nullptr;
            uint32_t dims = 0;
            TRITONSERVER_Error *err = TRITONBACKEND_RequestInputByIndex(requests[r], 0, &in);
            if (err == nullptr) err = TRITONBACKEND_InputProperties(in, nullptr, nullptr, &shape, &dims, nullptr, nullptr);
            if (err == nullptr && dims > 0) size = static_cast<uint64_t>(shape[0]);
            if (err != nullptr) TRITONSERVER_ErrorDelete(err);
        }
        batch += size;
        LOG_IF_ERROR(TRITONBACKEND_ModelInstanceReportStatistics(instance, requests[r], ok[r], exec_start,
                                                                 compute_start, compute_end, exec_end),
                     "mojolearn backend: failed to report request statistics");
    }
    LOG_IF_ERROR(TRITONBACKEND_ModelInstanceReportBatchStatistics(instance, batch, exec_start, compute_start,
                                                                  compute_end, exec_end),
                 "mojolearn backend: failed to report batch statistics");
    for (uint32_t r = 0; r < request_count; ++r) {  // driver-loop: over the batch's requests
        LOG_IF_ERROR(TRITONBACKEND_RequestRelease(requests[r], TRITONSERVER_REQUEST_RELEASE_ALL),
                     "mojolearn backend: failed to release a request");
    }
    return nullptr;
}

}  // extern "C"

}}}  // namespace triton::backend::mojolearn_triton

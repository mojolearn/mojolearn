# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A REFUSAL IS, FOR A PROGRAM (lane w1212, 2026-12-31): the stable identifier of every error that leaves the core and
its fields, beside the human text, which stays as it is.

    error      the identifier (ERROR_ROWS: INVALID_ARGUMENT, NO_DEVICE_FORM, ...)
    operation  what was called: a function's path (linalg.solve), a class (Ridge), a method (Ridge.fit); "" unknown
    argument   the argument the refusal names, "" where it names none or more than one (`_argument_of`)
    reason     the human words without their class word
    supported  what is taken instead: an argument's allowed values, the arguments that have a derivative rule, the device
               that runs the operation; "" where the refusal states none
    see        the command that says more; "" none
    given      the value the caller gave, as the refusal writes it ("-1.0", "'tpu'"), or its type where that is what is wrong
               ("int"); "" where the refusal does not say
    nearest    the accepted word that the given one is nearest to ("gpu" for "'gpuu'"), and of an argument the operation does not
               have, the one it has; "" where none is near (core/near_word.mojo)
    instead    the operation the refusal names to call instead ("linalg.eigh"); "" where it names none

ONE MECHANISM, WHERE A REFUSAL IS READ. Every refusal is one text, "<Class>: <message>" (core/last_error.mojo), and every
language reads it as the RESULT of mojolearn_core_last_error_result, whose fields core/refusal_result.mojo mints. The
identity is worked out there, from what the site already says: a field line the site or its helper wrote ("@error: ...",
core/refusal_fields.mojo) stands as given; else the words a shared helper always writes (`error_marks`); else the class
word (`ERROR_KINDS`); an unknown class word is INTERNAL. No refusal site changes, and a call that succeeds runs nothing here.
INTERNAL IS A STATEMENT: the caller can do nothing about it. A RuntimeError about what the caller did (SciPy's and PyTorch's
wrong shapes, a closed object, a step out of order, an iteration that ended early) has a mark that says so; what no mark knows
is one part of the library contradicting another.

WARNINGS (`notice_identity`): the same fields, read from a warning's words by `notice_marks` when a caller asks
(mojolearn_notice_details): a fit that stopped before it converged answers, and warns NOT_CONVERGED.

LIBRARY_NOT_FOUND is also what a program says itself when it finds no library to load (the `mojolearn` command), with the
places it looked in as `searched`: no core is loaded then to say it.

THE TABLES are read by tools/ops/gen_member_schema.py (`error_identifier_rows`) into the manifest's "error_identifiers"
and the header's MOJOLEARN_ERROR_<NAME>. A new identifier is a row of `error_rows`; its number is never reused. The
generator refuses a mark whose words are no longer in the file the row names, so a helper cannot be reworded without the
row following it.

A leaf over core/near_word.mojo: imported by core/refusal_result.mojo alone, which the C library's front and the forms test's
stand-in compile; no unit's key reads it. No state. Unsafe memory operations: none."""
from core.near_word import near_word


def error_rows() -> List[String]:
    """The identifiers: "<name>|<number>|<the fields it can carry besides error and reason>|<see>|<meaning>"."""
    var rows: List[String] = [
        "INVALID_ARGUMENT|1|operation argument supported see given nearest instead|mojolearn describe {operation}|An argument's value, type or shape is not one the operation takes.",
        "UNSUPPORTED_OPERATION|2|operation argument see given instead|mojolearn describe {operation}|The operation does not exist here, or not for this request.",
        "NO_DEVICE_FORM|3|operation argument supported see|mojolearn installed|The operation or this installation does not run on the device asked for; supported names the device that runs it.",
        "UNSUPPORTED_GRADIENT|4|operation argument supported see|mojolearn describe {operation}|A backward needs a derivative the operation has no rule for; supported says which arguments have one.",
        "NOT_CONVERGED|5|operation see|mojolearn describe {operation}|An iteration ended without reaching its tolerance.",
        "OUT_OF_MEMORY|6|operation|-|The answer or its working memory does not fit in the memory there is.",
        "NOT_FITTED|7|operation see|mojolearn describe {operation}|The estimator has to be fitted before this call.",
        "NO_VERIFICATION_EVIDENCE|8|operation see|mojolearn verify|There is no recorded reference to verify this against.",
        "INTERNAL|9|operation see|mojolearn installed|The library met a condition it does not expect; please report it.",
        "IO_ERROR|10|operation|-|A file or a connection could not be opened, read or written.",
        "WRONG_STATE|11|operation see|mojolearn describe {operation}|The object is not in the state this call needs: closed, in use, or an earlier call is missing.",
        "VERIFICATION_FAILED|12|operation|-|A check ran and its results disagree.",
        "LIBRARY_NOT_FOUND|13|searched|-|The program could not find or load the Mojolearn library; searched says where it looked.",
    ]
    return rows^


#: What a refusal's class word says of it: " <word>=<identifier> ...". A word that is not here is INTERNAL.
comptime ERROR_KINDS = (
    " ValueError=INVALID_ARGUMENT TypeError=INVALID_ARGUMENT KeyError=INVALID_ARGUMENT IndexError=INVALID_ARGUMENT"
    + " LookupError=INVALID_ARGUMENT OverflowError=INVALID_ARGUMENT ZeroDivisionError=INVALID_ARGUMENT"
    + " ArithmeticError=INVALID_ARGUMENT FloatingPointError=INVALID_ARGUMENT LinAlgError=INVALID_ARGUMENT"
    + " UNURANError=INVALID_ARGUMENT BufferError=INVALID_ARGUMENT SyntaxError=INVALID_ARGUMENT UnicodeError=INVALID_ARGUMENT"
    + " UnicodeDecodeError=INVALID_ARGUMENT UnicodeEncodeError=INVALID_ARGUMENT RecursionError=INVALID_ARGUMENT"
    + " NotImplementedError=UNSUPPORTED_OPERATION AttributeError=UNSUPPORTED_OPERATION"
    + " UnsupportedModel=UNSUPPORTED_OPERATION ImportError=UNSUPPORTED_OPERATION"
    + " ModuleNotFoundError=UNSUPPORTED_OPERATION NotFittedError=NOT_FITTED MemoryError=OUT_OF_MEMORY"
    + " FitError=NOT_CONVERGED CrossVendorMismatch=VERIFICATION_FAILED GradcheckError=VERIFICATION_FAILED"
    + " StopIteration=WRONG_STATE OdrError=WRONG_STATE InterruptedError=IO_ERROR OSError=IO_ERROR IOError=IO_ERROR"
    + " FileNotFoundError=IO_ERROR FileExistsError=IO_ERROR PermissionError=IO_ERROR IsADirectoryError=IO_ERROR"
    + " NotADirectoryError=IO_ERROR EOFError=IO_ERROR TimeoutError=IO_ERROR ConnectionError=IO_ERROR"
    + " ConnectionAbortedError=IO_ERROR ConnectionRefusedError=IO_ERROR ConnectionResetError=IO_ERROR"
    + " BrokenPipeError=IO_ERROR EnvironmentError=IO_ERROR LibraryError=LIBRARY_NOT_FOUND"
    + " RocmRuntimeConflict=LIBRARY_NOT_FOUND FortranFormattingError=INVALID_ARGUMENT MatReadError=INVALID_ARGUMENT"
    + " MatWriteError=INVALID_ARGUMENT ParseArffError=INVALID_ARGUMENT NegativeCycleError=INVALID_ARGUMENT"
    + " QhullError=INVALID_ARGUMENT ArpackNoConvergence=NOT_CONVERGED ClusterError=NOT_CONVERGED NoConvergence=NOT_CONVERGED "
)


def error_marks() -> List[String]:
    """The words a shared helper always writes: "<identifier>|<class word, or - for any>|<supported, or ->|<the file under
    src that writes them, or - for a driver's own words>|<the words>". The first row that is found decides."""
    var marks: List[String] = [
        "INTERNAL|-|-|autograd/function_rules_expr.mojo|internal error in ",
        "INTERNAL|-|-|cluster/clext_trees.mojo|internal error (please report it)",
        "INTERNAL|-|-|core/function_schema_rows_evidence.mojo|(an internal error: ",
        # (what one part of the library asks of another, whatever class word it got: no caller's argument)
        "INTERNAL|-|-|transformer/causal_session_entry.mojo| ABI: ",
        "INTERNAL|-|-|autograd/ops_api.mojo|: unknown operation",
        "INTERNAL|-|-|geostat/host_entry.mojo|the request layout differs",
        "INTERNAL|-|-|core/state_registry.mojo|state layout differs",
        "INTERNAL|-|-|umap/ops_entry_host.mojo|UMAP returned an unexpected",
        "INTERNAL|-|-|spectral/umap_spectral_init.mojo|UMAP spectral solver returned a",
        "LIBRARY_NOT_FOUND|RuntimeError|-|core/split_unit.mojo|could not be loaded (",
        "LIBRARY_NOT_FOUND|RuntimeError|-|core/split_unit.mojo|own file could not be located (dladdr)",
        "UNSUPPORTED_GRADIENT|-|-|autograd/function_node.mojo|has no derivative rule ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/function_node.mojo|cannot carry a gradient",
        "UNSUPPORTED_GRADIENT|-|-|autograd/constant_operand.mojo|no derivative with respect to ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/nn_scatter.mojo|no gradient is defined through ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/nn_block_kinds.mojo|has no backward",
        "UNSUPPORTED_GRADIENT|-|-|gaussian_process/gp_member.mojo|Gradient of log-marginal-likelihood not implemented",
        "NO_DEVICE_FORM|-|cpu|core/device_route.mojo|device='gpu' needs a GPU build of mojolearn",
        "NO_DEVICE_FORM|-|cpu|core/column_metal_rule.mojo|device='gpu' cannot run here",
        "NO_DEVICE_FORM|-|cpu|core/column_metal_rule.mojo|this fast Metal library cannot run here",
        "NO_DEVICE_FORM|-|gpu|core/member_route_rule.mojo|device='cpu' runs in the CPU column's library",
        "NO_DEVICE_FORM|RuntimeError|gpu|core/device_route.mojo|device='cpu' requires the CPU identical binding",
        "NO_DEVICE_FORM|RuntimeError|gpu|gemm/host/linalg_dispatch.mojo|training device arrays need a GPU installation",
        "NO_DEVICE_FORM|RuntimeError|gpu|training/host/optimizer_kernels.mojo|a CPU-only install has no device tensor allocation",
        "NO_DEVICE_FORM|RuntimeError|gpu|training/host/optimizer_kernels.mojo|the CPU library reads host arrays only",
        "NO_DEVICE_FORM|RuntimeError|gpu|training/optimizer_device_mean.mojo|the CPU library combines host gradients only",
        "NO_DEVICE_FORM|RuntimeError|-|training/optimizer_native_api.mojo|this build has no training device arrays",
        "NO_DEVICE_FORM|RuntimeError|-|training/optimizer_native_api.mojo|no fast kernels for training device arrays",
        "NO_DEVICE_FORM|RuntimeError|-|training/optimizer_public.mojo|this build steps host arrays only",
        "NO_DEVICE_FORM|RuntimeError|-|training/optimizer_public.mojo|this build has no device-resident parameter entries",
        "NO_DEVICE_FORM|RuntimeError|-|training/optimizer_public_common.mojo|this optimizer has no device-resident parameter ",
        "NO_DEVICE_FORM|-|gpu|core/function_route.mojo|a GPU column: load libmojolearn_core_",
        "NO_DEVICE_FORM|-|cpu|core/function_route.mojo|the CPU column: load libmojolearn_core ",
        "NO_DEVICE_FORM|-|cpu|ensemble/meta_union_run.mojo|has no device transform",
        # (what Program.validate reports before a run, said by the run's own refusal too: autograd/program_validate.mojo)
        "NO_DEVICE_FORM|-|gpu|autograd/ops_api.mojo| runs in a GPU session",
        "NO_DEVICE_FORM|-|gpu|autograd/ops_api.mojo| runs on a GPU session",
        "UNSUPPORTED_OPERATION|-|-|autograd/op_refusals.mojo| runs in an inference session",
        "INVALID_ARGUMENT|-|-|autograd/program_runtime.mojo|program parameter was freed or changed shape",
        "NO_VERIFICATION_EVIDENCE|-|-|core/member_digest.mojo|exists in identical mode only: fast mode promises no identical ",
        "NO_VERIFICATION_EVIDENCE|-|-|core/member_digest.mojo|has no digest_ through the C library",
        "NO_VERIFICATION_EVIDENCE|-|-|core/verify_documents.mojo|is a fast library, which makes no promise about bits",
        "NO_VERIFICATION_EVIDENCE|-|-|core/verify_data.mojo|this package's verify tables were not found",
        "NO_VERIFICATION_EVIDENCE|-|-|autograd/model_verify_entry.mojo|cannot read the expected report ",
        "IO_ERROR|-|-|autograd/model_verify_entry.mojo|verify-model: no file ",
        "VERIFICATION_FAILED|-|-|core/verify_documents.mojo|DIVERGENT pair: lane ",
        "OUT_OF_MEMORY|-|-|-|CUDA_ERROR_OUT_OF_MEMORY",
        "OUT_OF_MEMORY|-|-|-|cudaErrorMemoryAllocation",
        "OUT_OF_MEMORY|-|-|-|hipErrorOutOfMemory",
        "OUT_OF_MEMORY|-|-|-|hipErrorMemoryAllocation",
        "OUT_OF_MEMORY|-|-|-|HIP_ERROR_OUT_OF_MEMORY",
        "OUT_OF_MEMORY|-|-|-|out of memory",
        "OUT_OF_MEMORY|-|-|-|kIOGPUCommandBufferCallbackErrorOutOfMemory",
        "OUT_OF_MEMORY|-|-|-|MTLCommandBufferErrorOutOfMemory",
        "NOT_FITTED|-|-|core/member_refusals.mojo|is not fitted",
        "NOT_FITTED|-|-|neighbors/neighbors_kde_run.mojo|call fit() first",
        "NOT_FITTED|-|-|signal/csp_member.mojo|call fit first",
        "NOT_FITTED|-|-|cluster/neighbors_member.mojo|call fit before ",
        "NOT_FITTED|-|-|tsa/forecast_member.mojo|call fit() before ",
        "NOT_FITTED|-|-|cluster/neighbors_member.mojo|call fit or load before ",
        "NOT_FITTED|-|-|cluster/neighbors_member.mojo|call fit (or load) before ",
        "NOT_FITTED|-|-|gaussian_process/gp_member.mojo|call fit() or load() first",
        "NOT_FITTED|-|-|sequence/sequential_member.mojo|call fit, train_step or load_state_dict before ",
        "NOT_FITTED|-|-|conformal/conformal_member.mojo|call fit_conformalize first",
        "NOT_FITTED|-|-|gbdt/archive_member_gbdt.mojo|save() before fit()",
        "NOT_FITTED|RuntimeError|-|embedding/archive_member_embedding.mojo|this Embedding has no table",
        "NOT_FITTED|RuntimeError|-|survival/scorecard_fn_entry.mojo|this LogisticRegression instance has no classes_",
        "NOT_CONVERGED|-|-|decomposition/tridiag_fn_run.mojo|did not converge",
        "NOT_CONVERGED|-|-|optimize/root_fn_entry.mojo|ailed to converge",
        "NOT_CONVERGED|-|-|x_decomp/pca_randomized.mojo|No convergence (",
        "NOT_CONVERGED|RuntimeError|-|decomposition/sparse_spectral_run.mojo|did not settle",
        "NOT_CONVERGED|RuntimeError|-|optimize/lsq_fn_entry.mojo|Optimal parameters not found",
        "NOT_CONVERGED|RuntimeError|-|optimize/lsq_fn_entry.mojo|Maximum number of iterations reached",
        "NOT_CONVERGED|RuntimeError|-|optimize/scalar_fn_entry.mojo|No valid bracket was found",
        "NOT_CONVERGED|RuntimeError|-|optimize/legacy_fn_entry.mojo|terminated without finding a valid bracket",
        "NOT_CONVERGED|RuntimeError|-|x_prep/stats_shares_entry.mojo|was not solved within its limit of ",
        "NOT_CONVERGED|RuntimeError|-|signal/analog_design.mojo|Root-finding calculation failed",
        "NOT_CONVERGED|RuntimeError|-|x_prep/stats_transforms_entry.mojo|Could not find endpoint.",
        "NOT_CONVERGED|RuntimeError|-|survival/cox.mojo|the Newton loop ended without a result",
        "NOT_CONVERGED|RuntimeError|-|optimize/words.mojo|the GPU ended the work of a linear program before it was done (",
        "NOT_CONVERGED|RuntimeError|-|x_decomp/pca_randomized.mojo|found no further start vector",
        "NOT_CONVERGED|RuntimeError|-|x_prep/stats_matrices_entry.mojo|Failed to generate a valid correlation matrix",
        "NOT_CONVERGED|RuntimeError|-|nlme/saem_driver.mojo|SAEM: ",
        "WRONG_STATE|RuntimeError|-|core/member_schema_types.mojo| has been closed",
        "WRONG_STATE|-|-|mamba/nn_block_member.mojo|the session is closed",
        "WRONG_STATE|-|-|autograd/session_member.mojo|ession is closed",
        "WRONG_STATE|-|-|autograd/session_owned_member.mojo| is closed: it has no fitted state",
        "WRONG_STATE|-|-|autograd/session_member.mojo|program is closed",
        "WRONG_STATE|-|-|autograd/session_member.mojo|reader is closed",
        "WRONG_STATE|-|-|autograd/distributed_entries.mojo|handle is closed",
        "WRONG_STATE|-|-|parallel/parallel_byte_native_run.mojo|is closed or lost",
        "WRONG_STATE|-|-|autograd/session_store.mojo|this neural session state was released or never created",
        "WRONG_STATE|RuntimeError|-|parallel/parallel_byte_native_run.mojo|has no open session",
        "WRONG_STATE|-|-|training/byte_lm_session_ops.mojo|byte LM: session is not open",
        "WRONG_STATE|-|-|training/byte_lm_session_ops.mojo|byte LM: session is busy",
        "WRONG_STATE|-|-|training/byte_lm.mojo|byte LM: session lost",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_member.mojo|Byte-LM session lost",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_trainer_core.mojo|requires an open resident session",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_member.mojo|Byte-LM parameters were not given",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_member.mojo|Byte-LM parameters are given once, at construction",
        "WRONG_STATE|RuntimeError|-|mamba/nn_block_member.mojo|is held by an open decode session",
        "WRONG_STATE|RuntimeError|-|mamba/nn_block_member.mojo|its weights are not loaded (",
        "WRONG_STATE|RuntimeError|-|transformer/causal_member.mojo|its layers are not loaded (",
        "WRONG_STATE|RuntimeError|-|transformer/causal_member.mojo|the model is generating",
        "WRONG_STATE|RuntimeError|-|sequence/model_train_session_device.mojo|training session is in use by another call",
        "WRONG_STATE|RuntimeError|-|sequence/model_train_session_device.mojo|training session on the device was lost",
        "WRONG_STATE|RuntimeError|-|sequence/seq_wide.mojo|training session was lost",
        "WRONG_STATE|RuntimeError|-|sequence/sequential_member.mojo|model an optimizer was bound to ",
        "WRONG_STATE|RuntimeError|-|autograd/distributed_program.mojo|already joined a Coordinator",
        "WRONG_STATE|RuntimeError|-|autograd/distributed_program.mojo|leave() without join()",
        "WRONG_STATE|RuntimeError|-|training/optimizer_cross_worker.mojo|the Coordinator has driven all its steps",
        "WRONG_STATE|RuntimeError|-|training/optim_member.mojo|call params_to_device() first",
        "WRONG_STATE|RuntimeError|-|training/optimizer_public.mojo|device tensors need the optimizer's state on the device",
        "WRONG_STATE|RuntimeError|-|training/optimizer_public.mojo|this optimizer keeps its state on the host",
        "WRONG_STATE|RuntimeError|-|autograd/amp_scaler.mojo|has already been called ",
        "WRONG_STATE|RuntimeError|-|autograd/amp_scaler.mojo|is being called after step()",
        "WRONG_STATE|RuntimeError|-|autograd/tape.mojo|has been modified by an inplace operation",
        "WRONG_STATE|RuntimeError|-|optimize/ode_solver_entry.mojo|Attempt to step on a failed or finished solver",
        "WRONG_STATE|RuntimeError|-|optimize/ode_solver_entry.mojo|available after a successful step was made",
        "WRONG_STATE|RuntimeError|-|x_neighbors/graph_fn_entry.mojo|incremental mode not enabled or already closed",
        "WRONG_STATE|RuntimeError|-|core/native_archive_repr.mojo|reentrant call inside ",
        "WRONG_STATE|RuntimeError|-|core/member_store.mojo|too many live ",
        "WRONG_STATE|RuntimeError|-|causal/causal_plans.mojo|too many causal estimators being made at once",
        "WRONG_STATE|RuntimeError|-|training/generator_draw_run.mojo|the stream counter is exhausted",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_trainer_core.mojo|the packed parameters changed since they were given",
        "WRONG_STATE|RuntimeError|-|model_selection/meta_admit_search.mojo|changed since its fit",
        "WRONG_STATE|RuntimeError|-|bayes/bayes_member.mojo|call run() first",
        "WRONG_STATE|RuntimeError|-|tsa/autoarima_member.mojo|call search() before fit()",
        "WRONG_STATE|RuntimeError|-|x_cnn/nn_cnn_layers.mojo|needs a prior forward",
        "WRONG_STATE|RuntimeError|-|x_cnn/nn_cnn_layers.mojo|requires forward first",
        "WRONG_STATE|RuntimeError|-|x_cnn/nn_cnn_layers.mojo|requires saved indices",
        "WRONG_STATE|RuntimeError|-|x_cnn/nn_cnn_layers.mojo|call forward before backward",
        "WRONG_STATE|-|-|sequence/nn_layer_member.mojo|call forward first",
        "WRONG_STATE|RuntimeError|-|sequence/nn_graph_layer_member.mojo|requires a prior forward",
        "WRONG_STATE|RuntimeError|-|training/optimizer_public.mojo|no gradient on the device ",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_trainer_core.mojo|no step has completed since open",
        "INVALID_ARGUMENT|RuntimeError|-|decomposition/sparse_lu_plan.mojo|Factor is exactly singular",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|boundary mode not supported",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_move_entry.mojo|spline order not supported",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|output shape not correct",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|data type not supported",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|sequence argument must have length equal to input rank",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|incorrect filter size",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_entry.mojo|rank not within filter footprint size",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_objects_entry.mojo|marker should be of integer type",
        "INVALID_ARGUMENT|RuntimeError|-|training/nn_init_run.mojo|expects to return a [from, to) range",
        "INVALID_ARGUMENT|RuntimeError|-|training/nn_init_run.mojo|uniform_ expects to-from <= ",
        "INVALID_ARGUMENT|RuntimeError|-|training/nn_init_run.mojo|normal expects std >= 0.0",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|) must match len(axes) (",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_binary_entry.mojo|mask and input must have equal sizes",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_binary.mojo|structure must not be empty",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_binary.mojo|structure and input must have ",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_objects_entry.mojo|structure dimensions must be equal to 3",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_objects_entry.mojo|input and markers must have equal shape",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_program_entry.mojo|no footprint or filter size provided",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_program_entry.mojo|invalid filter size",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_program_entry.mojo|input and output rank must be > 0",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_distance_entry.mojo|at least one of return_distances/return_indices must be True",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_distance_entry.mojo|return_distances must be True if ",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_distance_entry.mojo|return_indices must be True if ",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|output must have complex dtype",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|array has wrong shape",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|distances array must be ",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|indices array must be int32",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_entry.mojo|array has incorrect shape",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_entry.mojo|no filter weights given",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_entry.mojo|no footprint provided",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_entry.mojo|invalid percentile",
        "INVALID_ARGUMENT|RuntimeError|-|autograd/session_op_admit.mojo|expand: -1 is not allowed in ",
        "INVALID_ARGUMENT|RuntimeError|-|autograd/tensor_ops.mojo|value cannot be converted to type int without overflow",
        "INVALID_ARGUMENT|RuntimeError|-|autograd/tape.mojo|written-to tensor refers to a single memory location",
        "INVALID_ARGUMENT|RuntimeError|-|autograd/clip_norm_call.mojo|the total norm of the gradients is not finite",
        "INVALID_ARGUMENT|RuntimeError|-|sequence/sequential_member.mojo|Error(s) in loading state_dict",
        "INVALID_ARGUMENT|RuntimeError|-|training/optim_member.mojo|The source state dict is empty",
        "INVALID_ARGUMENT|RuntimeError|-|sequence/sequence_ops_dispatch.mojo|pass host weights",
        "INVALID_ARGUMENT|RuntimeError|-|sequence/model_train_session_device.mojo|an optimizer given model.parameters() steps ",
        "INVALID_ARGUMENT|RuntimeError|-|neighbors/spatial_run.mojo|the planar Delaunay graph takes distinct points",
        "INVALID_ARGUMENT|RuntimeError|-|spectral/sparse_block_fn_entry.mojo|B is not positive definite",
        "INVALID_ARGUMENT|RuntimeError|-|spectral/krylov_flexible.mojo|Preconditioner returned a zero vector",
        "INVALID_ARGUMENT|RuntimeError|-|x_prep/prep_member.mojo|pass threshold= explicitly",
        "INVALID_ARGUMENT|RuntimeError|-|core/native_archive_zip.mojo|encrypted ZIP members require a password",
        "INVALID_ARGUMENT|RuntimeError|-|core/native_archive_write.mojo|File size too large, try using force_zip64",
        "INVALID_ARGUMENT|RuntimeError|-|tokenizer/lm_corpus_files_run.mojo|corpus path contains a symbolic-link loop",
        "INVALID_ARGUMENT|OSError|-|geostat/geostat_member.mojo|Must specify boolean masking array",
        "UNSUPPORTED_OPERATION|RuntimeError|-|x_prep/prep_member.mojo|PowerTransformer was fitted without standardize",
        "UNSUPPORTED_OPERATION|RuntimeError|-|ensemble/decisiontree/decisiontree.mojo|split_criterion=MAE (absolute error) is not grown by the binned",
        "UNSUPPORTED_OPERATION|RuntimeError|-|core/nested_covariance_entry.mojo|this covariance estimator does not ",
        "UNSUPPORTED_OPERATION|RuntimeError|-|autograd/optim.mojo|does not support sparse gradients",
        "UNSUPPORTED_OPERATION|RuntimeError|-|autograd/optim.mojo|option is not compatible with sparse gradients",
    ]
    return marks^


struct ErrorIdentity(Movable):
    """One refusal's identity (module note); a field the refusal does not state is ""."""
    var error: String
    var operation: String
    var argument: String
    var reason: String
    var supported: String
    var see: String
    var given: String
    var nearest: String
    var instead: String

    def __init__(out self):
        self.error = String("INTERNAL")
        self.operation = String("")
        self.argument = String("")
        self.reason = String("")
        self.supported = String("")
        self.see = String("")
        self.given = String("")
        self.nearest = String("")
        self.instead = String("")


def _word_byte(b: UInt8) -> Bool:
    """A byte of an identifier."""
    return (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95


def _between(text: String, head: String, tail: String) -> String:
    """What stands between `head` and the next `tail` in `text`, "" where either is absent."""
    var at = text.find(head)
    if at < 0:
        return String("")
    var start = at + head.byte_length()
    var end = text.find(tail, start)
    if end < 0:
        return String("")
    return String(text[byte=start:end])


def _until(text: String, start: Int, ends: List[String]) -> String:
    """`text` from byte `start` to the first of `ends` (to its end where none follows)."""
    var stop = text.byte_length()
    for i in range(len(ends)):  # small-loop(a few endings, on a refusal)
        var at = text.find(ends[i], start)
        if at >= 0 and at < stop:
            stop = at
    return String(text[byte=start:stop])


def _name_between(text: String, head: String, tail: String) -> String:
    """`_between` where what stands there is one identifier; "" otherwise."""
    var found = _between(text, head, tail)
    var bytes = found.as_bytes()
    for i in range(len(bytes)):  # small-loop(the bytes of one name)
        if not _word_byte(bytes[i]):
            return String("")
    return found^


def _begins_with(text: String, name: String) -> Int:
    """Where the words begin with the argument `name`, as the shared argument checks write them: "p must be ...",
    "Ridge: p must be ...", "mojolearn core C API: solve: `p` takes ..."; -1 where they do not."""
    if name.byte_length() == 0:
        return -1
    var bytes = text.as_bytes()
    var says: List[String] = ["=", " must ", " should ", " takes ", " has ", " contains ", " is "]
    var start = 0
    for _ in range(4):  # small-loop(at most three prefixes, each ended by ": ")
        var at = start
        if at < len(bytes) and (bytes[at] == 39 or bytes[at] == 96):
            at += 1
        if text.find(name, at) == at:
            var end = at + name.byte_length()
            if end < len(bytes) and (bytes[end] == 39 or bytes[end] == 96):
                end += 1
            for i in range(len(says)):  # small-loop(seven phrases)
                if text.find(says[i], end) == end:
                    return at
        var colon = text.find(": ", start)
        if colon < 0:
            break
        start = colon + 2
    return -1


def _holds_word(text: String, name: String) -> Bool:
    """`text` holds `name` as a whole word: no part of a longer or a dotted name, no call ("fit("). "a" is a word of every
    sentence: it counts where no article stands, in quotes, in "f(a)", before "=", "and" or a comma."""
    if name.byte_length() == 0:
        return False
    if name == "a":
        var forms: List[String] = ["'a'", "`a`", "(a)", " a=", " a and ", " a, "]
        for i in range(len(forms)):  # small-loop(six forms)
            if text.find(forms[i]) >= 0:
                return True
        return False
    var bytes = text.as_bytes()
    var at = text.find(name)
    while at >= 0:  # small-loop(the places of one word in one refusal)
        var end = at + name.byte_length()
        var opens = at == 0 or not (_word_byte(bytes[at - 1]) or bytes[at - 1] == 46)
        var closes = end == len(bytes) or not (_word_byte(bytes[end]) or bytes[end] == 40)
        if opens and closes:
            return True
        at = text.find(name, end)
    return False


def _argument_of(reason: String, names: List[String], mut at: Int) -> String:
    """The argument a refusal names, and where the words about it start (`at`; -1: not known). First where the check that
    refused STATES it: "argument 'p'" (Python's call errors), "The 'p' parameter of Ridge must be", or words that begin with
    it. Last, words that hold exactly ONE of the operation's argument names; where they hold two, none is answered: a
    wrong name is worse than none."""
    at = -1
    var said = _name_between(reason, String("argument '"), String("'"))
    if said.byte_length() == 0:
        said = _name_between(reason, String("argument: '"), String("'"))
    if said.byte_length() > 0:
        return said^
    said = _name_between(reason, String("The '"), String("' parameter of "))
    if said.byte_length() > 0:
        at = reason.find("' parameter of ")
        return said^
    var which = -1
    for i in range(len(names)):  # small-loop(the operation's arguments, on a refusal)
        var here = _begins_with(reason, names[i])
        if here >= 0 and (at < 0 or here < at):
            at = here
            which = i
    if which >= 0:
        return names[which].copy()
    if reason.find("has no attribute ") >= 0:
        return String("")
    # (what follows "got" is the caller's value, not a name)
    var ends: List[String] = [" got ", " Got "]
    var words = _until(reason, 0, ends)
    for i in range(len(names)):  # small-loop(the operation's arguments, on a refusal)
        if (which < 0 or names[which] != names[i]) and _holds_word(words, names[i]):
            if which >= 0:
                return String("")
            which = i
    return names[which].copy() if which >= 0 else String("")


def _operation_of(reason: String) -> String:
    """The operation a refusal's own words begin with: "linalg.solve" of "mojolearn.linalg.solve: ...", "Ridge.fit" of
    "Ridge.fit() got ..."; "" where they begin with no such name."""
    var bytes = reason.as_bytes()
    var end = 0
    var dots = 0
    while end < len(bytes) and (_word_byte(bytes[end]) or bytes[end] == 46):  # small-loop(one leading name)
        dots += 1 if bytes[end] == 46 else 0
        end += 1
    if end == 0 or end + 1 >= len(bytes):
        return String("")
    if not ((bytes[end] == 58 and bytes[end + 1] == 32) or (bytes[end] == 40 and bytes[end + 1] == 41)):
        return String("")
    var name = String(reason[byte=0:end])
    if name.startswith("mojolearn."):
        return String(name[byte=10:end])
    if name.endswith("Error"):  # (a class word inside the words: "InvalidParameterError: The 'p' parameter of ...")
        return String("")
    if dots > 0 or (bytes[0] >= 65 and bytes[0] <= 90):
        return name^
    return String("")


def _shape_taken(reason: String, start: Int) -> String:
    """The shape a refusal says an array has to have, in the two ways the families write it: "(samples, states), or ..." of "x is
    (samples, states), or ...; got shape (3,)", and "(2, n), a row for each variable" of "nodes has shape (3, 4); it is (2, n), a row
    for each variable"; "" where it says none."""
    var whole: List[String] = ["\n"]
    var at = reason.find("; it is (", start)
    if at >= 0:
        return _until(reason, at + 8, whole)
    at = reason.find(" is (", start)
    if at < 0:
        return String("")
    var ends: List[String] = ["; got shape ", ", got shape "]
    var words = _until(reason, at + 4, ends)
    if at + 4 + words.byte_length() == reason.byte_length():  # (no shape given behind it: no statement of what is taken)
        return String("")
    return words^


def _allowed(reason: String, start: Int) -> String:
    """What an argument refusal says is taken: "a float in the range [0, inf)" of "... must be a float in the range [0,
    inf). Got -1 instead."; "" where it says none."""
    var at = -1
    var phrase = 0
    var says: List[String] = [" must be ", " should be ", " must hold ", " takes ", " is not one of ", ": use "]
    for i in range(len(says)):  # small-loop(six phrases)
        var found = reason.find(says[i], start)
        if found >= 0 and (at < 0 or found < at):
            at = found
            phrase = says[i].byte_length()
    if at < 0:
        return _shape_taken(reason, start)
    var ends: List[String] = [", got", "; got", ". ", " Got ", " (got", "; ", ", not ", "\n"]
    if reason.find(" is not one of ", at) == at:
        ends.append(String(": "))  # (what follows the list there says why: "... 'cityblock' and 'minkowski': on a line ...")
    var words = _until(reason, at + phrase, ends)
    if words.endswith("."):
        return String(words[byte=0:words.byte_length() - 1])
    return words^


def _quoted_at(text: String, start: Int) -> String:
    """The quoted word that begins at byte `start`, its quotes included; "" where it does not end."""
    var close = text.find("'", start + 1)
    return String(text[byte=start:close + 1]) if close > start else String("")


def _given(reason: String) -> String:
    """What the caller gave, as the words write it after "got": "-1.0" of ", got -1.0", "'tpu'", or a type, "int"; "" where they
    say none. (Python's "got an unexpected keyword argument" and "got multiple values" speak of a name.)"""
    var heads: List[String] = [" got ", " Got ", "(got "]
    var at = -1
    for i in range(len(heads)):  # small-loop(three phrases)
        var found = reason.find(heads[i])
        if found >= 0 and (at < 0 or found < at):
            at = found
    if at < 0:
        # ("nodes has shape (3, 4); it is (2, n)": the shape is what was given)
        var shaped = reason.find(" has shape (")
        var close = reason.find(")", max(shaped, 0))
        return String(reason[byte=shaped + 5:close + 1]) if shaped >= 0 and close > shaped else String("")
    var start = at + 5  # (each of the three is five bytes)
    if reason.find("an unexpected ", start) == start or reason.find("multiple values ", start) == start:
        return String("")
    if reason.find("'", start) == start:
        return _quoted_at(reason, start)
    var ends: List[String] = [" instead", "; ", ": ", ". ", "\n"]
    if reason.find("(got ") == at:
        ends.append(String(")"))
    var words = _until(reason, start, ends)
    if words.endswith("."):
        return String(words[byte=0:words.byte_length() - 1])
    return words^


def _refused_word(reason: String, mut after: Int) -> String:
    """The word a refusal quotes as the one it does not take, its quotes included, and where the words go on behind it: "'mle'" of
    "method 'mle' is not available: use ...", "no facet is named 'gpus': the facets are ...", "unknown objective 'x' (...)". ""
    where no quoted word stands so; the name of an argument ("argument 'p' is not ...") is none."""
    var follows: List[String] = [" is not ", ": use ", ": the "]
    var start = reason.find("'")
    for _ in range(4):  # small-loop(the first quoted words of one refusal)
        if start < 0:
            break
        var word = _quoted_at(reason, start)
        if word.byte_length() == 0:
            break
        var end = start + word.byte_length()
        var before = String(reason[byte=0:start])
        if reason.find(" (it has: ", end) == end:  # ("the program has no input or parameter 'x' (it has: input0)")
            after = end
            return word^
        if not (before.endswith("argument ") or before.endswith("parameter ")):
            var stands = reason.find(" (", end) == end and before.find("nknown ") >= 0
            for i in range(len(follows)):  # small-loop(three phrases)
                stands = stands or reason.find(follows[i], end) == end
            if stands:
                after = end
                return word^
        start = reason.find("'", end)
    return String("")


def _listed(reason: String, after: Int) -> String:
    """What stands behind a refused word as the ones there are: "cpu, gpu" of ": the facets are cpu, gpu", "'a', 'b'" of
    " ('a', 'b')"; "" where neither does."""
    if reason.find(" (", after) == after:
        var inside: List[String] = [")"]
        return _until(reason, after + (10 if reason.find(" (it has: ", after) == after else 2), inside)
    if reason.find(": the ", after) != after:
        return String("")
    var says = reason.find(" are ", after)
    if says < 0:
        return String("")
    var ends: List[String] = ["; ", ". ", "\n"]
    return _until(reason, says + 5, ends)


def _words_of(supported: String) -> List[String]:
    """The words an argument takes, from what a refusal says of them: each quoted one, or, where none is quoted, each of a list
    that is one word ("fast, identical or None")."""
    var words = List[String]()
    var at = supported.find("'")
    if at >= 0:
        while at >= 0:  # small-loop(the quoted words of one refusal)
            var word = _quoted_at(supported, at)
            if word.byte_length() == 0:
                break
            words.append(String(word[byte=1:word.byte_length() - 1]))
            at = supported.find("'", at + word.byte_length())
        return words^
    var parts = supported.replace(" or ", ", ").replace(" and ", ", ").split(",")
    for i in range(len(parts)):  # small-loop(the items of one refusal's list)
        var word = String(String(parts[i]).strip())
        if word.byte_length() > 0 and word.find(" ") < 0:
            words.append(word^)
    return words^


def _instead(reason: String) -> String:
    """The operation the words say to call instead: "linalg.eigh" of "Use mojolearn.linalg.eigh on the dense matrix"; "" none."""
    var heads: List[String] = ["Use mojolearn.", "use mojolearn.", "call mojolearn.", "take mojolearn."]
    var bytes = reason.as_bytes()
    for i in range(len(heads)):  # small-loop(four phrases)
        var at = reason.find(heads[i])
        if at < 0:
            continue
        var start = at + heads[i].byte_length()
        var end = start
        while end < len(bytes) and (_word_byte(bytes[end]) or bytes[end] == 46):  # small-loop(one name's bytes)
            end += 1
        while end > start and bytes[end - 1] == 46:  # small-loop(the sentence's own full stop)
            end -= 1
        return String(reason[byte=start:end])
    return String("")


def _say_alternatives(mut e: ErrorIdentity, names: List[String]):
    """`given`, `nearest` and `instead` of a refusal of an argument or an operation, and `supported` where only the words behind a
    refused word say it. `names`: the operation's arguments."""
    e.instead = _instead(e.reason)
    e.given = _given(e.reason)
    if e.reason.find(" an unexpected keyword argument '") >= 0:
        e.nearest = near_word(e.argument, names)
        if e.supported.byte_length() == 0:
            for i in range(len(names)):  # small-loop(the operation's arguments, on a refusal)
                e.supported += (", " if i > 0 else "") + names[i]
        return
    var after = 0
    if e.given.byte_length() == 0:
        e.given = _refused_word(e.reason, after)
        if after > 0 and e.supported.byte_length() == 0 and e.error == "INVALID_ARGUMENT":
            e.supported = _listed(e.reason, after)
    if e.error == "INVALID_ARGUMENT" and e.given.startswith("'"):
        # (a text was given: the word it is nearest to. A number or a type has none)
        e.nearest = near_word(String(e.given[byte=1:e.given.byte_length() - 1]), _words_of(e.supported))


def _derivable(reason: String) -> String:
    """What a gradient refusal says HAS a derivative rule: the argument names, "x, loc, scale", where the operation's words
    list them (autograd/function_rules_expr.mojo `rule_served_words`), else those words; "" where it has no rule."""
    var listed = String("gradients with respect to ")
    var ends: List[String] = [" only", ";", ". ", "\n"]
    var at = reason.find(listed)
    if at >= 0:
        return _until(reason, at + listed.byte_length(), ends).replace(" and ", ", ")
    var serves = String(". Its rule serves ")
    at = reason.find(serves)
    if at < 0:
        return String("")
    var whole: List[String] = ["\n"]
    return _until(reason, at + serves.byte_length(), whole)


def error_identity(message: String, kind: String, operation: String, names: List[String]) -> ErrorIdentity:
    """The identity of the refusal `message` (no field lines) of class word `kind`. `operation` and `names`: what was called
    and its arguments' names, where the caller knows them ("" and none otherwise: read from the words). Refusal path only."""
    var e = ErrorIdentity()
    var head = kind + ": "
    e.reason = String(message[byte=head.byte_length():]) if message.startswith(head) else message.copy()
    var found = False
    var marks = error_marks()
    for i in range(len(marks)):  # small-loop(the mark rows, once per refusal read)
        var row = marks[i].split("|")
        var only = String(row[1])
        if (only == "-" or only == kind) and e.reason.find(String(row[4])) >= 0:
            e.error = String(row[0])
            var instead = String(row[2])
            if instead != "-":
                e.supported = instead^
            found = True
            break
    if not found:
        var word = _between(String(ERROR_KINDS), " " + kind + "=", String(" "))
        if word.byte_length() > 0:
            e.error = word^
    e.operation = operation.copy() if operation.byte_length() > 0 else _operation_of(e.reason)
    if e.error == "UNSUPPORTED_GRADIENT":
        # (the operation without the derivative, not the backward that met it)
        var function = _between(e.reason, String("the function '"), String("'"))
        if function.byte_length() > 0:
            e.operation = function^
        else:
            var own = _operation_of(e.reason)
            if own.byte_length() > 0:
                e.operation = own^
        e.argument = _between(e.reason, String("no derivative with respect to "), String(" is implemented"))
        if e.argument.byte_length() == 0:
            e.argument = _between(e.reason, String("no gradient with respect to '"), String("'"))
        e.supported = _derivable(e.reason)
    elif e.error == "NO_DEVICE_FORM":
        if e.reason.find("device='") >= 0:  # (a refusal of the column, not of the word device=, names no argument)
            e.argument = String("device")
    elif e.error == "INVALID_ARGUMENT" or e.error == "UNSUPPORTED_OPERATION":
        var at = -1
        e.argument = _argument_of(e.reason, names, at)
        if e.error == "INVALID_ARGUMENT":
            e.supported = _allowed(e.reason, at if at >= 0 else 0)
        _say_alternatives(e, names)
    _say_where(e)
    return e^


def _say_where(mut e: ErrorIdentity):
    """`e.see`: the command its identifier's row names, for its operation."""
    var rows = error_rows()
    for i in range(len(rows)):  # small-loop(the identifiers, once per refusal or warning read)
        var row = rows[i].split("|")
        if String(row[0]) == e.error:
            var see = String(row[3])
            if see != "-" and (see.find("{operation}") < 0 or e.operation.byte_length() > 0):
                e.see = see.replace("{operation}", e.operation)
            break


def notice_marks() -> List[String]:
    """The words of the WARNINGS that say what a refusal's identifier says: "<identifier>|<the file under src that writes
    them>|<the words>". A call that warns so has answered, with the last iterate it reached."""
    var marks: List[String] = [
        "NOT_CONVERGED|core/member_notice_text.mojo|did not converge",
        "NOT_CONVERGED|core/member_notice_text.mojo|Maximum number of iterations ",
        "NOT_CONVERGED|signal/cross_entry.mojo|Convergence not reached",
        "NOT_CONVERGED|optimize/scalar_fn_entry.mojo|ailed to converge",
        "NOT_CONVERGED|optimize/root_fn_entry.mojo|too many function evaluations required",
        "NOT_CONVERGED|optimize/root_fn_entry.mojo|The maximum number of iterations allowed has been reached",
        "NOT_CONVERGED|optimize/quad_fn_entry.mojo|does not converge",
        "NOT_CONVERGED|optimize/quad_fn_entry.mojo|The maximum number of subdivisions (",
        "NOT_CONVERGED|optimize/quad_fn_entry.mojo|The maximum number of cycles allowed has been achieved",
        "NOT_CONVERGED|optimize/quad_fn_entry.mojo|The occurrence of roundoff error is detected",
        "NOT_CONVERGED|spectral/lobpcg_block.mojo|not reaching the requested tolerance ",
        "NOT_CONVERGED|sde/sde_entry.mojo|though their error was above the tolerance",
        "NOT_CONVERGED|sde/network_entry.mojo|needed more than max_steps reactions or leaps",
        "NOT_CONVERGED|flow/darcy.mojo|the iteration stopped above tol",
    ]
    return marks^


def notice_identity(message: String, operation: String) -> ErrorIdentity:
    """The identity of the warning `message` that a call of `operation` ("" unknown) gave: the same fields as a refusal's.
    `error` is "" for a warning that is about none of the identifiers' conditions. Once per warning read."""
    var e = ErrorIdentity()
    e.error = String("")
    e.reason = message.copy()
    e.operation = operation.copy() if operation.byte_length() > 0 else _operation_of(message)
    var marks = notice_marks()
    for i in range(len(marks)):  # small-loop(the mark rows, once per warning read)
        var row = marks[i].split("|")
        if message.find(String(row[2])) >= 0:
            e.error = String(row[0])
            break
    _say_where(e)
    return e^

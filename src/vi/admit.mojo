# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A CALL OF mojolearn.infer ASKS, read and checked once a call: the request's words, a model and a guide out of their
programs, the loss and the optimizer. Host; no state."""
from bayes.common import lg
from checks.numerics import _nd_inf
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_lent, f5_lent_text, f5_rank_shape, f5_shape_text
from vi.packed import ViGuide, ViModel, ViSite, programs_of, sites_copy, sites_free, sites_numbers
from vi.sites import site_unmap
from vi.solve import ViSettings, state_begun, state_of
from vi.words import (
    GK_DELTA, GK_FULL, GK_LAPLACE, GK_LOW_RANK, GK_NORMAL, GK_PROGRAM, LAW_LOGNORMAL, LAW_NONE, LAW_NORMAL, LS_GRAPH, LS_MEAN_FIELD,
    LS_RENYI, OP_MOMENTUM, SEED_HALF, SUP_INTERVAL, SUP_ORDERED, SUP_POSITIVE, SUP_REAL, SUP_SIMPLEX, SUP_UNIT, VN_ALPHA, VN_B1, VN_B2, VN_CLIP, VN_EPS,
    VN_MOMENTUM, VN_SCALE, VN_STEP, tri_place,
)

# ---- the request: an array k has address k, its rank int k, its extents from int 16 + 8 k, its dtype word int 120 + k
comptime A_MODEL = 0        # int32
comptime A_GUIDE = 1
comptime A_PARAMS = 2       # float32 from here on
comptime A_STATE = 3
comptime A_ARGS = 4
comptime A_SAMPLES = 5
comptime A_GIVEN = 6
comptime A_LOWER = 7
comptime A_UPPER = 8
comptime A_PRIOR_LOC = 9
comptime A_PRIOR_SCALE = 10
comptime A_INIT = 11
comptime A_QUANTILES = 12   # float64
comptime A_SUPPORT = 13     # texts, chr(31) between them
comptime A_PRIOR = 14
comptime I_EXTENTS = 16
comptime I_DTYPE = 120
comptime I_DENSITY = 133    # the programs' handles, 0: none
comptime I_LOG_PRIOR = 134
comptime I_SAMPLE = 135
comptime I_LOG_PROB = 136
comptime I_PROGRAM = 137
comptime I_SUPPORT_LEN = 138
comptime I_SUPPORT_COUNT = 139
comptime I_PRIOR_LEN = 140
comptime I_PRIOR_COUNT = 141
comptime I_DATA_SIZE = 142  # 0: none
comptime I_SUBSAMPLE = 143
comptime I_RANK = 144
comptime I_NOISE = 145      # 0 none, 1 'normal', 2 'uniform'
comptime I_REPARAM = 146
comptime I_KIND = 147
comptime I_LOSS = 148
comptime I_OPTIM = 149
comptime I_PARTICLES = 150
comptime I_STEPS = 151
comptime I_SEED = 152
comptime I_STABLE = 153
comptime I_SAMPLES = 154
comptime I_OF = 155         # guide_vjp: 0 the samples, 1 the median, 2 the quantiles, 3 the parameters of a state
comptime I_KEEPS = 155      # svi_run: 1, the caller keeps answers on the device, though it lent no array there (the schema's "device_answers")
comptime F_INIT_SCALE = 0
comptime F_STEP = 1
comptime F_B1 = 2
comptime F_B2 = 3
comptime F_EPS = 4
comptime F_CLIP = 5
comptime F_MOMENTUM = 6
comptime F_ALPHA = 7
#: mass when it was not given (core/schema/functions/infer.json, its "none")
comptime _NO_MASS = -1.0


def vi_shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, k, I_EXTENTS + 8 * k)


def vi_there(a: F5IntPtr, q: F5IntPtr, k: Int) -> Bool:
    """Whether array k was lent where it lies on the device."""
    return a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=I_DTYPE + k])


def vi_count(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> Int:
    """The numbers of array k; 0 where it was not given."""
    return 0 if a[unsafe_offset=k] == 0 else f5_count(vi_shape(q, k))


def vi_counted(a: F5IntPtr, q: F5IntPtr, k: Int, wanted: Int, name: String, what: String, where: String) raises:
    """Array k is required and holds `wanted` numbers."""
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required: " + what)
    if vi_count(a, q, k) != wanted:
        raise Error("ValueError: " + where + ": " + name + " must hold " + String(wanted) + " numbers, " + what + ", got shape "
                    + f5_shape_text(vi_shape(q, k)))


def _finite(values: List[Float32], name: String, where: String) raises:
    for k in range(len(values)):  # admission: a setting's numbers, once an object
        if not (values[k] - values[k] == Float32(0)):
            raise Error("ValueError: " + where + ": " + name + " must hold finite numbers")


def _numbers(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, where: String) raises -> List[Float32]:
    """The numbers of a setting, host words; none where it was not given."""
    if a[unsafe_offset=k] == 0:
        return List[Float32]()
    var values = f5_lent[DType.float32](a[unsafe_offset=k], vi_count(a, q, k))
    _finite(values, name, where)
    return values^


def _texts(address: Int, length: Int, count: Int) raises -> List[String]:
    """A text, or the texts of a list."""
    var made = List[String]()
    if address == 0 or (length == 0 and count == 0):
        return made^
    var joined = f5_lent_text(address, length)
    for part in joined.split("\x1f"):  # small-loop(the sites' words)
        made.append(String(part))
    return made^


# ---------------------------------------------------------------- the model


def _support(word: String, where: String) raises -> Int:
    var names: List[String] = ["real", "positive", "unit_interval", "interval", "ordered_vector", "simplex"]
    var codes: List[Int] = [SUP_REAL, SUP_POSITIVE, SUP_UNIT, SUP_INTERVAL, SUP_ORDERED, SUP_SIMPLEX]
    for k in range(len(names)):  # small-loop(the supports)
        if word == names[k]:
            return codes[k]
    # (NumPyro's names of the supports of whole numbers)
    var whole: List[String] = ["boolean", "integer_interval", "nonnegative_integer", "positive_integer", "integer_greater_than", "multinomial",
                               "boolean_vector", "discrete"]
    if word in whole:
        raise Error("ValueError: " + where + ": support '" + word + "' is that of a discrete site, which has no gradient, and such sites are not "
                    + "summed out for you: write the sum over the site's values in the program of log_density and leave the site out, or, "
                    + "to draw it, give it the support 'real' and an infer.Guide with reparameterized=False, trained by 'TraceGraph_ELBO'")
    raise Error("ValueError: " + where + ": support '" + word + "' is not one of 'real', 'positive', 'unit_interval', 'interval', "
                + "'ordered_vector' and 'simplex'")


def _ends(a: F5IntPtr, q: F5IntPtr, mut model: ViModel, where: String) raises:
    """lower and upper: a number for each site of support 'interval'."""
    var wanted = 0
    for k in range(len(model.sites)):  # small-loop(the sites)
        if model.sites[k].support == SUP_INTERVAL:
            wanted += 1
    if wanted == 0:
        if a[unsafe_offset=A_LOWER] != 0 or a[unsafe_offset=A_UPPER] != 0:
            raise Error("ValueError: " + where + ": lower and upper are the ends of the sites of support 'interval', and there is none")
        return
    vi_counted(a, q, A_LOWER, wanted, "lower", "one for each site of support 'interval'", where)
    vi_counted(a, q, A_UPPER, wanted, "upper", "one for each site of support 'interval'", where)
    var lower = _numbers(a, q, A_LOWER, "lower", where)
    var upper = _numbers(a, q, A_UPPER, "upper", where)
    var at = 0
    for k in range(len(model.sites)):  # small-loop(the sites)
        if model.sites[k].support != SUP_INTERVAL:
            continue
        if not (lower[at] < upper[at]):
            raise Error("ValueError: " + where + ": lower must be less than upper, got " + String(lower[at]) + " and " + String(upper[at]))
        model.sites[k].lower = lower[at]
        model.sites[k].upper = upper[at]
        at += 1


def _priors(a: F5IntPtr, q: F5IntPtr, mut model: ViModel, where: String) raises:
    """prior, prior_loc and prior_scale: the declared laws, in the places of the unconstrained numbers."""
    var words = _texts(a[unsafe_offset=A_PRIOR], q[unsafe_offset=I_PRIOR_LEN], q[unsafe_offset=I_PRIOR_COUNT])
    var sites = len(model.sites)
    if len(words) == 1 and q[unsafe_offset=I_PRIOR_COUNT] == 0:  # (one word for every site)
        while len(words) < sites:  # small-loop(the sites)
            words.append(words[0].copy())
    if len(words) != 0 and len(words) != sites:
        raise Error("ValueError: " + where + ": prior must have a word for each of the " + String(sites) + " sites, got " + String(len(words)))
    var declared = 0
    for k in range(len(words)):  # small-loop(the sites)
        if words[k] == "normal":
            model.sites[k].law = LAW_NORMAL
        elif words[k] == "lognormal":
            model.sites[k].law = LAW_LOGNORMAL
        elif words[k] != "none":
            raise Error("ValueError: " + where + ": prior '" + words[k] + "' is not one of 'normal', 'lognormal' and 'none': write another law "
                        + "in log_prior's program")
        if model.sites[k].law == LAW_NONE:
            continue
        var wanted = SUP_REAL if model.sites[k].law == LAW_NORMAL else SUP_POSITIVE
        if model.sites[k].support != wanted:
            raise Error("ValueError: " + where + ": prior '" + words[k] + "' is a law on the support '"
                        + ("real" if wanted == SUP_REAL else "positive") + "', and site " + String(k) + " has another")
        declared += model.sites[k].size
    var locs = _numbers(a, q, A_PRIOR_LOC, "prior_loc", where)
    var scales = _numbers(a, q, A_PRIOR_SCALE, "prior_scale", where)
    for which in range(2):  # small-loop(the two)
        var count = len(locs) if which == 0 else len(scales)
        if count != 0 and declared == 0:
            raise Error("ValueError: " + where + ": prior_loc and prior_scale belong to sites with a declared prior, and there is none")
        if count > 1 and count != declared:
            raise Error("ValueError: " + where + ": " + ("prior_loc" if which == 0 else "prior_scale") + " must be one number or hold one for each of "
                        + "the " + String(declared) + " numbers of the sites with a declared prior, got " + String(count))
    var at = 0
    for k in range(sites):  # small-loop(the sites)
        for _ in range(model.sites[k].free()):  # small-loop(their numbers, once an object)
            if model.sites[k].law == LAW_NONE:
                model.prior_loc.append(Float32(0))
                model.prior_scale.append(Float32(0))
                continue
            var spread = Float32(1) if len(scales) == 0 else scales[at if len(scales) > 1 else 0]
            if not (spread > Float32(0)):
                raise Error("ValueError: " + where + ": prior_scale must hold positive numbers")
            model.prior_loc.append(Float32(0) if len(locs) == 0 else locs[at if len(locs) > 1 else 0])
            model.prior_scale.append(spread)
            at += 1


def admit_model(a: F5IntPtr, q: F5IntPtr, where: String) raises -> ViModel:
    """make_model's arguments."""
    if q[unsafe_offset=I_DENSITY] == 0:
        raise Error("TypeError: " + where + ": give log_density, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of the "
                    + "latent sites, then the data, that answers one log density")
    var programs = programs_of([q[unsafe_offset=I_DENSITY], q[unsafe_offset=I_LOG_PRIOR]], ["log_density", "log_prior"], where)
    var model = ViModel()
    swap(model.density, programs[0])
    swap(model.prior, programs[1])
    var inputs = len(model.density.inputs)
    var words = _texts(a[unsafe_offset=A_SUPPORT], q[unsafe_offset=I_SUPPORT_LEN], q[unsafe_offset=I_SUPPORT_COUNT])
    var listed = q[unsafe_offset=I_SUPPORT_COUNT] > 0
    var sites = len(words) if listed else inputs
    if sites > inputs:
        raise Error("ValueError: " + where + ": support names " + String(sites) + " sites, and the program of log_density has " + String(inputs)
                    + " inputs")
    for k in range(sites):  # small-loop(the sites)
        var support = SUP_REAL if len(words) == 0 else _support(words[k if listed else 0], where)
        var site = ViSite(support, model.density.inputs[k])
        if site.free() < 1:
            raise Error("ValueError: " + where + ": site " + String(k) + " of support 'simplex' needs two numbers or more")
        model.sites.append(site^)
    if model.density.outputs != 1:
        raise Error("ValueError: " + where + ": the program of log_density must answer one number, got " + String(model.density.outputs))
    if model.prior.given:
        var same = len(model.prior.inputs) == sites
        for k in range(min(sites, len(model.prior.inputs))):  # small-loop(the sites)
            same = same and model.prior.inputs[k] == model.sites[k].size
        if not same or model.prior.outputs != 1:
            raise Error("ValueError: " + where + ": the program of log_prior takes the sites, as log_density's does, and nothing else, and answers "
                        + "one number")
    _ends(a, q, model, where)
    _priors(a, q, model, where)
    model.data_size = q[unsafe_offset=I_DATA_SIZE]
    model.subsample = q[unsafe_offset=I_SUBSAMPLE]
    if (model.data_size == 0) != (model.subsample == 0):
        raise Error("ValueError: " + where + ": data_size and subsample_size are given together: the rows of the data, and those of a minibatch")
    if model.data_size != 0:
        if model.subsample < 1 or model.subsample > model.data_size:
            raise Error("ValueError: " + where + ": subsample_size must be from 1 to data_size, got " + String(model.subsample) + " of "
                        + String(model.data_size))
        var data = model.data_inputs()
        if len(data) == 0:
            raise Error("ValueError: " + where + ": the program of log_density has no input behind the sites to subsample")
        for k in range(len(data)):  # small-loop(the data's inputs)
            if data[k] % model.subsample != 0:
                raise Error("ValueError: " + where + ": input " + String(sites + k) + " of the program of log_density holds " + String(data[k])
                            + " numbers, which are not subsample_size = " + String(model.subsample) + " rows")
    return model^


# ---------------------------------------------------------------- the guide


def admit_guide(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, model: ViModel, where: String) raises -> ViGuide:
    """A guide of the model's sites."""
    var guide = ViGuide(q[unsafe_offset=I_KIND])
    guide.sites = sites_copy(model.sites)
    if guide.kind == GK_PROGRAM:
        _own_guide(a, q, guide, where)
        return guide^
    var d = sites_free(guide.sites)
    if a[unsafe_offset=A_INIT] != 0:
        vi_counted(a, q, A_INIT, sites_numbers(guide.sites), "init_loc", "the sites' numbers one behind another", where)
        var start = _numbers(a, q, A_INIT, "init_loc", where)
        var at = 0
        for k in range(len(guide.sites)):  # small-loop(the sites)
            var site = guide.sites[k].copy()
            if not site_unmap(site.support, site.free(), site.lower, site.upper, start, at, guide.init):
                raise Error("ValueError: " + where + ": init_loc puts site " + String(k) + " outside its support, or on its edge")
            at += site.size
    else:
        guide.init = List[Float32](length=d, fill=Float32(0))
    if guide.kind == GK_DELTA or guide.kind == GK_LAPLACE:
        return guide^
    var scale = f[unsafe_offset=F_INIT_SCALE]
    if not (scale > 0.0) or not (Float32(scale) < _nd_inf()) or not (Float32(scale) > Float32(0)):
        raise Error("ValueError: " + where + ": init_scale must be a positive finite number, got " + String(scale))
    guide.scale = Float32(scale)
    if guide.kind == GK_LOW_RANK:
        guide.rank = q[unsafe_offset=I_RANK]
        if guide.rank == 0:  # (NumPyro's: about the square root of the number of unconstrained numbers)
            guide.rank = 1
            while (2 * guide.rank + 1) * (2 * guide.rank + 1) <= 4 * d:  # small-loop(the root of d, to the nearest whole number)
                guide.rank += 1
        if guide.rank < 1 or guide.rank > d:
            raise Error("ValueError: " + where + ": rank must be from 1 to the " + String(d) + " unconstrained numbers of the sites, got "
                        + String(guide.rank))
    return guide^


def _own_guide(a: F5IntPtr, q: F5IntPtr, mut guide: ViGuide, where: String) raises:
    """Guide: the caller's two programs and their parameters' start."""
    if q[unsafe_offset=I_SAMPLE] == 0 or q[unsafe_offset=I_LOG_PROB] == 0:
        raise Error("TypeError: " + where + ": give sample and log_prob, each a mojolearn.optimize.UserObjective over a saved mojolearn.ops "
                    + "program: the draw out of the parameters and the noise, and its log density out of the parameters and the sites")
    var programs = programs_of([q[unsafe_offset=I_SAMPLE], q[unsafe_offset=I_LOG_PROB]], ["sample", "log_prob"], where)
    swap(guide.draw, programs[0])
    swap(guide.density, programs[1])
    var inputs = len(guide.draw.inputs)
    if inputs < 2:
        raise Error("ValueError: " + where + ": the program of sample takes the guide's parameters, then its noise as its last input")
    guide.noise = guide.draw.inputs[inputs - 1]
    var parameters = guide.draw.words() - guide.noise
    var x = sites_numbers(guide.sites)
    if guide.draw.outputs != x:
        raise Error("ValueError: " + where + ": the program of sample must answer the " + String(x) + " numbers of the sites, got "
                    + String(guide.draw.outputs))
    var before = 0
    var whole = False
    for k in range(len(guide.density.inputs)):  # small-loop(the program's inputs)
        before += guide.density.inputs[k]
        whole = whole or before == parameters
    if before != parameters + x or not whole or guide.density.outputs != 1:
        raise Error("ValueError: " + where + ": the program of log_prob takes sample's " + String(parameters) + " parameters, then the " + String(x)
                    + " numbers of the sites, and answers one number")
    vi_counted(a, q, A_INIT, parameters, "init_params", "the start of the guide's parameters", where)
    guide.init = _numbers(a, q, A_INIT, "init_params", where)
    guide.uniform = q[unsafe_offset=I_NOISE] == 2
    guide.score = q[unsafe_offset=I_REPARAM] == 0


# ---------------------------------------------------------------- the loss and the optimizer


def _between(value: Float64, low: Float64, high: Float64, name: String, says: String, where: String) raises -> Float32:
    if not (value >= low) or not (value < high):
        raise Error("ValueError: " + where + ": " + name + " must be " + says + ", got " + String(value))
    return Float32(value)


def admit_loss(q: F5IntPtr, f: F5FloatPtr, model: ViModel, guide: ViGuide, where: String) raises -> ViSettings:
    """The loss of a guide of a model."""
    var made = ViSettings()
    made.loss = q[unsafe_offset=I_LOSS]
    made.particles = q[unsafe_offset=I_PARTICLES]
    var draws = guide.kind != GK_DELTA and guide.kind != GK_LAPLACE
    if made.particles == 0:  # (not given: NumPyro's counts, 2 of RenyiELBO and 1 of the others)
        made.particles = 2 if made.loss == LS_RENYI and draws else 1
    if made.particles < 1 or made.particles > 16777216:
        raise Error("ValueError: " + where + ": num_particles must be from 1 to 16777216, got " + String(made.particles))
    if not draws and made.particles != 1:
        raise Error("ValueError: " + where + ": num_particles must be 1 for a guide that draws one point (AutoDelta, AutoLaplaceApproximation)")
    if guide.score != (made.loss == LS_GRAPH):
        if guide.score:
            raise Error("ValueError: " + where + ": a guide with reparameterized=False is trained by the score function: loss='TraceGraph_ELBO'")
        raise Error("ValueError: " + where + ": loss='TraceGraph_ELBO' is the score function's, for a Guide with reparameterized=False: this "
                    + "guide's draws have derivatives, which the other losses use")
    if made.loss == LS_MEAN_FIELD and guide.kind != GK_NORMAL:
        raise Error("ValueError: " + where + ": loss='TraceMeanField_ELBO' takes the mean-field guide, AutoNormal")
    var alpha = f[unsafe_offset=F_ALPHA]
    if made.loss == LS_RENYI:
        if not (alpha - alpha == 0.0) or Float32(alpha) == Float32(1):
            raise Error("ValueError: " + where + ": alpha must be a finite number other than 1 (at 1 the bound is Trace_ELBO's), got " + String(alpha))
        made.numbers[VN_ALPHA] = Float32(alpha)
    elif alpha != 0.0:
        raise Error("ValueError: " + where + ": alpha belongs to loss='RenyiELBO'")
    if model.data_size > 0:
        made.numbers[VN_SCALE] = Float32(Float64(model.data_size) / Float64(model.subsample))
    return made^


def admit_optimizer(q: F5IntPtr, f: F5FloatPtr, mut made: ViSettings, where: String) raises:
    """optim and its numbers."""
    made.optim = q[unsafe_offset=I_OPTIM]
    made.stable = q[unsafe_offset=I_STABLE] != 0
    var step = f[unsafe_offset=F_STEP]
    if not (step > 0.0) or not (Float32(step) < _nd_inf()):
        raise Error("ValueError: " + where + ": step_size must be a positive finite number, got " + String(step))
    made.numbers[VN_STEP] = Float32(step)
    made.numbers[VN_B1] = _between(f[unsafe_offset=F_B1], 0.0, 1.0, "b1", "in [0, 1)", where)
    made.numbers[VN_B2] = _between(f[unsafe_offset=F_B2], 0.0, 1.0, "b2", "in [0, 1)", where)
    made.numbers[VN_EPS] = _between(f[unsafe_offset=F_EPS], 0.0, 1e30, "eps", "at least 0", where)
    made.numbers[VN_CLIP] = _between(f[unsafe_offset=F_CLIP], 1e-30, 3e38, "clip_norm", "a positive finite number", where)
    var mass = f[unsafe_offset=F_MOMENTUM]
    if mass == _NO_MASS:
        if made.optim == OP_MOMENTUM:
            raise Error("TypeError: " + where + ": optim='Momentum' requires mass, the part of the last step's direction that is kept, in [0, 1)")
        mass = 0.0
    made.numbers[VN_MOMENTUM] = _between(mass, 0.0, 1.0, "mass", "in [0, 1)", where)


def start_of(a: F5IntPtr, q: F5IntPtr, k: Int, guide: ViGuide, wanted: Int, seed: Int, where: String) raises -> List[Float32]:
    """The optimizer before a run's first step: from init_params, the guide's parameters as get_params answers them (array k, `wanted`
    of them), or from the guide's own start. Once a call."""
    if a[unsafe_offset=k] == 0:
        return state_of(guide, seed)
    vi_counted(a, q, k, wanted, "init_params", "the guide's parameters, as run and get_params answer them", where)
    var given = _numbers(a, q, k, "init_params", where)
    var numbers = List[Float32]()
    var d = sites_free(guide.sites)
    if guide.kind == GK_DELTA:
        var at = 0
        for i in range(len(guide.sites)):  # small-loop(the sites)
            var site = guide.sites[i].copy()
            if not site_unmap(site.support, site.free(), site.lower, site.upper, given, at, numbers):
                raise Error("ValueError: " + where + ": init_params puts site " + String(i) + " outside its support, or on its edge")
            at += site.size
        return state_begun(numbers^, seed)
    if guide.kind == GK_LAPLACE:  # (it is trained as the mode alone: the scale is the curvature there)
        for j in range(d):  # small-loop(the start: once a call)
            numbers.append(given[j])
        return state_begun(numbers^, seed)
    swap(numbers, given)
    var scales = List[Int]()
    if guide.kind == GK_NORMAL or guide.kind == GK_LOW_RANK:
        for j in range(len(numbers) - d, len(numbers)):  # small-loop(as above)
            scales.append(j)
    elif guide.kind == GK_FULL:
        for i in range(d):  # small-loop(as above)
            scales.append(d + tri_place(i, i))
    for i in range(len(scales)):  # small-loop(as above)
        var j = scales[i]
        if not (numbers[j] > Float32(0)):
            raise Error("ValueError: " + where + ": a deviation in init_params must be above 0, got " + String(numbers[j]))
        numbers[j] = lg(numbers[j])  # (the optimizer moves a deviation by its logarithm)
    return state_begun(numbers^, seed)


def vi_seed(q: F5IntPtr, where: String) raises -> Int:
    """rng_key: below 2^48, what a state holds of it."""
    var seed = q[unsafe_offset=I_SEED]
    if seed < 0 or seed >= SEED_HALF * SEED_HALF:
        raise Error("ValueError: " + where + ": rng_key must be a whole number from 0 to 2**48 - 1, got " + String(seed))
    return seed

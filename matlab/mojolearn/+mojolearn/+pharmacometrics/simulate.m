function varargout = simulate(varargin)
%SIMULATE  Simulate compartment amounts from NONMEM-style dosing and observation records. The records and the model's rates are read where they lie; the state indices of terms, which say how the model is laid out, are read on the host, one copy of a tensor.
%   [amounts, subject_starts, nfev, njev, nlu, nsteps, sensitivities] = mojolearn.pharmacometrics.simulate(time, amt, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     time: an array (F32). The time of each record.
%     amt: an array (F32), optional. The amount of each dose record (AMT); None makes every amount 0.
%     id: an array (I64), optional. The subject of each record (ID); a new subject starts wherever the value changes. None puts every record in one subject, numbered 1.
%     evid: an array (I32), optional. The event of each record (EVID): 0 an observation, 1 a dose, 2 another event, 3 a reset, 4 a reset and a dose. None makes a record whose amt is not 0 a dose and every other record an observation.
%     cmt: an array (I32), optional. The compartment of each record (CMT), counted from 1; 0 or None is the first.
%     rate: an array (F32), optional. The infusion rate of each dose record (RATE); 0 or None is a bolus, -1 takes the rate from modeled_rate and -2 the duration from modeled_duration.
%     ii: an array (F32), optional. The interval between repeated doses (II); None is 0.
%     ss: an array (I32), optional. The steady state of each dose record (SS): 0 or None is none, 1 starts the dose from the steady state of its regimen, 2 adds that steady state to the current amounts.
%     addl: an array (I32), optional. The number of further doses, each ii after the last (ADDL); None is 0.
%     params: an array (F32), optional. (width,) for every subject or (subjects, width), by its rank.
%     rate_matrix: an array (F32), optional. (n, n) for every subject or (subjects, n, n), by its rank.
%     bioavailability: an array (F32), optional. (n,), (subjects, n) or for one state (subjects,); absent (None) is 1.
%     lag: an array (F32), optional. (n,), (subjects, n) or for one state (subjects,); absent (None) is 0.
%     modeled_rate: an array (F32), optional. The modelled infusion rates (RATE -1), per state; absent (None) is 0.
%     modeled_duration: an array (F32), optional. The modelled infusion durations (RATE -2), per state; absent (None) is 0.
%     initial: an array (F32), optional. The initial amounts per state; absent (None) is 0.
%     model: 'linear', 'three_compartment', 'three_compartment_oral', 'one_compartment', 'one_compartment_oral', 'two_compartment' or 'two_compartment_oral' (str, default "linear").
%     route: 'iv' or 'oral' (three-compartment models) (str, default "iv").
%     terms: The terms' kinds as a TEXT list ('michaelis_menten', 'indirect_response', 'tmdd', 'zero_order', 'transit'), with term_shapes, term_indices and term_values; absent is Python's () (list, default null).
%     method: 'expm', 'RK45', 'BDF' or 'analytic'; None picks the model's method (str|None, default null).
%     rtol: Relative tolerance, positive (float, default 0.001).
%     atol: Absolute tolerance, non-negative (float, default 1e-06).
%     max_step: The largest step of 'RK45' and 'BDF', positive (Python's default float('inf')); 'expm' takes none (float, default Inf).
%     first_step: The first step of 'RK45' and 'BDF', positive; None lets the solver choose (float|None, default null).
%     dense_output: Read as a truth value (bool, default true).
%     max_steps: The most integration steps of 'RK45' and 'BDF', positive (int, default 100000).
%     ss_rtol: Steady-state relative tolerance (float, default 1e-06).
%     ss_atol: Steady-state absolute tolerance (float, default 1e-09).
%     max_ss_iter: The most dosing intervals to reach steady state, positive (int, default 1000).
%     sensitivity: The parameters whose sensitivities are answered: 'params' (a compartment model's), 'rate_matrix' or 'terms' (a linear model's), 'initial', 'bioavailability', 'lag', 'modeled_rate' or 'modeled_duration' (one value per compartment); None answers none (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: amounts, subject_starts, nfev, njev, nlu, nsteps, sensitivities
%     amounts: The amounts, (records, states).
%     subject_starts: The first record of each subject, (subjects,).
%     nfev: Right-hand-side evaluations per subject, (subjects,).
%     njev: Jacobian evaluations per subject, (subjects,).
%     nlu: LU factorizations per subject, (subjects,).
%     nsteps: Accepted steps per subject, (subjects,).
%     sensitivities: With sensitivity given: the derivative of every amount with respect to each of the named parameters, (records, states, parameters), a subject's records with respect to that subject's own values; absent otherwise. The parameters are counted as the caller gave them: params in its order, rate_matrix row by row, the terms' values one term after another, the initial amounts, bioavailabilities, lag times, modelled rates and modelled durations by compartment. A bioavailability's sensitivity follows what it scales: a bolus's amount, the duration of an infusion given by its rate, the rate of an infusion given by its duration. A modelled rate moves the rate and the duration of the infusions that take it (rate -1), a modelled duration those of the infusions that take it (rate -2); the amount they deliver does not move. A lag time's sensitivity is taken where a dose's arrival can move both ways; at a lag of 0 it is the derivative for an increasing lag, and a record at exactly a lagged dose's arrival or an infusion's end reads the value from before that event. With method 'RK45' and with the linear models' exponential the values are the exact derivatives of the amounts as computed (the same steps). With method 'BDF' the derivatives are integrated beside the amounts under the solver's own step and Newton tests, so they are accurate to the call's tolerances, each within about atol + rtol times its own size, and are not the exact derivative of the answered amounts.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent entry;
if isempty(entry), entry = mojolearn.internal.ml_function_spec('pharmacometrics.simulate'); end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('pharmacometrics.simulate', entry.spec, varargin{:});
end

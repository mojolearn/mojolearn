function varargout = pbpk_simulate(varargin)
%PBPK_SIMULATE  Simulate a flow-limited whole-body PBPK model from NONMEM-style dosing and observation records.
%   [amounts, concentrations, nfev, njev, nlu, nsteps, subject, sensitivities, concentration_sensitivities] = mojolearn.pharmadev.pbpk_simulate(time, amt, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     time: an array (F32). The time of each sample or record.
%     amt: an array (F32), optional. The amount of each dose record (AMT); None makes every amount 0.
%     id: an array (I64), optional. The subject of each record (ID); a new subject starts wherever the value changes. None puts every record in one subject, numbered 1.
%     evid: an array (I32), optional. The event of each record (EVID): 0 an observation, 1 a dose, 2 another event, 3 a reset, 4 a reset and a dose. None makes a record whose amt is not 0 a dose and every other record an observation.
%     cmt: an array (I32), optional. The compartment of each record (CMT), counted from 1: 1 is the gut (an oral dose) and 2 the venous blood; 0 or None is 1.
%     rate: an array (F32), optional. The infusion rate of each dose record (RATE); 0 or None is a bolus.
%     ii: an array (F32), optional. The interval between repeated doses (II); None is 0.
%     ss: an array (I32), optional. The steady state of each dose record (SS): 0 or None is none, 1 starts the dose from the steady state of its regimen, 2 adds that steady state to the current amounts.
%     addl: an array (I32), optional. The number of further doses, each ii after the last (ADDL); None is 0.
%     volumes: an array (F32), optional. The 14 compartment volumes (L): a number, (14,), (subjects, 14); absent (None) the reference adult.
%     flows: an array (F32), optional. The 11 blood flows (L/h); absent (None) the reference adult.
%     partition_coefficients: an array (F32), optional. The 12 tissue-to-plasma partition coefficients; absent (None) is 1.
%     blood_to_plasma: an array (F32), optional. The blood-to-plasma ratio, a number or (subjects,); absent is Python's default 1.0.
%     fraction_unbound: an array (F32), optional. The fraction unbound in plasma; absent is Python's default 1.0.
%     hepatic_clint: an array (F32), optional. The hepatic intrinsic clearance (L/h); absent is Python's default 0.0.
%     renal_clearance: an array (F32), optional. The renal clearance (L/h); absent is Python's default 0.0.
%     ka: an array (F32), optional. The absorption rate from the gut lumen (1/h); absent is Python's default 1.0.
%     vmax: an array (F32), optional. The saturable hepatic Vmax (with km); absent (None): no saturable term.
%     km: an array (F32), optional. The saturable term's Km (with vmax).
%     bioavailability: an array (F32), optional. The bioavailability of gut-lumen doses; absent (None) is 1.
%     lag: an array (F32), optional. The lag time of gut-lumen doses; absent (None) is 0.
%     initial: an array (F32), optional. The 15 initial amounts; absent (None) is 0.
%     method: 'BDF', 'RK45' or 'expm' (str, default "BDF").
%     rtol: The relative tolerance, positive (float, default 0.001).
%     atol: The absolute tolerance, non-negative (float, default 1e-06).
%     max_step: The largest step, positive (Python's default float('inf')) (float, default Inf).
%     first_step: The first step, positive; None: chosen by the solver (float|None, default null).
%     dense_output: Interpolate the outputs at the record times (Python's bool() of the value) (bool, default true).
%     max_steps: The most steps of one subject, positive (int, default 100000).
%     ss_rtol: The steady state's relative tolerance (float, default 1e-06).
%     ss_atol: The steady state's absolute tolerance (float, default 1e-09).
%     max_ss_iter: The most dosing intervals of the steady-state search, positive (int, default 1000).
%     sensitivity: The parameter whose sensitivities are answered: 'volumes', 'flows', 'partition_coefficients', 'blood_to_plasma', 'fraction_unbound', 'hepatic_clint', 'renal_clearance', 'ka', 'vmax', 'km', 'bioavailability', 'lag' or 'initial'; None answers none (str|None, default null).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: amounts, concentrations, nfev, njev, nlu, nsteps, subject, sensitivities, concentration_sensitivities
%     amounts: The 15 compartment amounts at each record, (records, 15).
%     concentrations: The 16 concentrations at each record (venous plasma last), (records, 16).
%     nfev: Right-hand-side evaluations of each subject, (subjects,).
%     njev: Jacobian evaluations, (subjects,).
%     nlu: LU decompositions, (subjects,).
%     nsteps: Steps, (subjects,).
%     subject: The identifier of each subject, (subjects,).
%     sensitivities: With sensitivity given: the derivative of every amount with respect to each value of the named parameter, (records, 15, values), a subject's records with respect to that subject's own values; absent otherwise. The oral dose's bioavailability and lag time are one value each; a lag time's sensitivity at a lag of 0 is the derivative for an increasing lag, and a record at exactly a lagged dose's arrival reads the value from before it.
%     concentration_sensitivities: With sensitivity given: the derivative of every concentration with respect to each value of the named parameter, (records, 16, values); absent otherwise.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('pharmadev.pbpk_simulate');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('pharmadev.pbpk_simulate', spec, varargin{:});
end

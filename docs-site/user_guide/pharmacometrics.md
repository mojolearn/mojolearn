# Pharmacometrics

`mojolearn.pharmacometrics` fits population pharmacokinetic models to NONMEM-style data, reads NONMEM
control streams, simulates dosing regimens, and computes the usual model diagnostics.

| Use | Names |
|---|---|
| Fit a population model (FO, FOCE, FOCEI, Laplace, SAEM) | `NonlinearMixedEffects` |
| Start from a NONMEM control stream | `read_nmtran`, `NonlinearMixedEffects.from_nmtran` |
| Simulate amounts from dosing records | `simulate` |
| Visual predictive check | `vpc` |
| Normalised prediction distribution errors | `npde` |
| Matrix exponentials of linear compartment systems | `expm`, `expm_multiply` |

The data follow NONMEM's conventions: one row per record, each subject's rows together and in time
order, with the columns `ID`, `TIME`, `DV`, `AMT`, `EVID`, `MDV`, `RATE`, `CMT`, `SS`, `II` and `ADDL`
passed as arrays of the same length.

## Fit a population model

```python
import numpy as np
from mojolearn import pharmacometrics as pmx

ids = np.repeat(np.arange(1, 9), 5).astype(np.float32)
time = np.tile([0, 1, 2, 4, 8], 8).astype(np.float32)
amt = np.where(time == 0, 100, 0).astype(np.float32)

model = pmx.NonlinearMixedEffects(theta=[2.0, 20.0], omega=[0.1, 0.1], sigma=[0.01])
dv = model.simulate(ids, time, AMT=amt, seed=1)     # simulated observations for this example
model.fit(ids, time, dv, AMT=amt)

print(model.theta_, model.omega_, model.sigma_)
print(model.ofv_, model.theta_se_)
print(model.eta_)                                    # each subject's random effects
```

`model=` chooses the structural model: one, two or three compartments, given intravenously or orally
(`"one_compartment"`, `"one_compartment_oral"`, `"two_compartment"`, `"two_compartment_oral"`,
`"three_compartment"`, `"three_compartment_oral"`). `method=` is `"focei"` (the default), `"foce"`,
`"fo"`, `"laplace"` or `"saem"`. `covariates=` adds covariate effects on the parameters, and `error=`
chooses the residual error model. After a fit the estimator holds the standard errors of the
covariance step, the objective function value, population and individual predictions (`pred_`,
`ipred_`), residuals (`iwres_`, `cwres_`) and shrinkage.

## Start from a NONMEM control stream

```python
spec = pmx.read_nmtran(open("run1.mod").read())          # the specification, as a dict
model = pmx.NonlinearMixedEffects.from_nmtran(open("run1.mod").read(), max_iter=500)
```

`from_nmtran` takes the model, the estimation method and every initial estimate, bound and `FIX` from
`$SUBROUTINES`, `$PK`, `$ERROR`, `$THETA`, `$OMEGA`, `$SIGMA` and `$ESTIMATION`; keyword arguments set
the other constructor parameters, such as `device` and `max_iter`.

## Simulate a dosing regimen

`simulate` runs dosing and observation records through a structural model and returns the amount in
every compartment at every record.

```python
r = pmx.simulate([0, 1, 2, 4, 8], amt=[100, 0, 0, 0, 0],
                 model="one_compartment_oral", params=[1.5, 2.0, 20.0])   # KA, CL, V
amounts = np.asarray(r.amounts)                                          # (records, compartments)
```

Besides the models of `NonlinearMixedEffects`, `model="linear"` takes any linear compartment system as a
matrix of rates (`rate_matrix=`), solved exactly with matrix exponentials, plus nonlinear processes
(`terms=`: Michaelis-Menten elimination, indirect response, target-mediated binding, zero-order input
and transit chains), integrated with Dormand-Prince 5(4) (`method="RK45"`). Infusions, additional doses,
steady state, bioavailability and lag times follow NONMEM.

The dose records take NONMEM's forms in `simulate` and in `NonlinearMixedEffects` alike:

| Record | Meaning |
| --- | --- |
| `RATE=0` | A bolus of `F * AMT`. |
| `RATE>0` | An infusion at that rate lasting `F * AMT / RATE`. |
| `RATE=-1` | An infusion at the model's rate `R` lasting `F * AMT / R`. |
| `RATE=-2` | An infusion lasting the model's duration `D` at the rate `F * AMT / D`. |
| `ADDL`, `II` | `ADDL` more doses like the record's, `II` apart. |
| `SS=1`, `II>0` | The subject starts at the steady state of the record's dose repeated every `II`; an infusion may last longer than `II`. |
| `SS=2`, `II>0` | That steady state is added to the amounts already there. |
| `SS=1` or `2`, `AMT=0`, `RATE>0`, `II=0`, `EVID=1` | The subject is at the steady state of an infusion at that rate; the infusion ends at the record. Pass `EVID=1` for it: a record with no amount is an observation when `EVID` is not given. |

An infusion may last longer than the dosing interval. With `SS`, the closed-form models of `simulate` and
`NonlinearMixedEffects` serve any number of overlapping infusions. The doses of an `ADDL` series are held one
by one, at most 32 running at once for a subject. When a modelled duration or rate makes them overlap beyond
that at a point the search tries, `NonlinearMixedEffects` rejects that point and warns once, naming the subject;
bounds on `D1` or `R1` keep the search away from such values.

In `simulate` the rate and the duration of the model are `modeled_rate=` and `modeled_duration=`, one value
per compartment. In `NonlinearMixedEffects` they are the parameters `R1` and `D1` of doses into compartment
1, named in `dose_parameters` beside `ALAG1` and `F1` and estimated with the model's own parameters:

```python
model = pmx.NonlinearMixedEffects("one_compartment_oral", theta=[1.5, 2.0, 20.0, 2.0],
                                  omega=[0.1], sigma=[0.01], eta=["CL"], dose_parameters=["D1"])
model.fit(ids, time, dv, AMT=amt, RATE=np.where(amt > 0, -2, 0))   # each dose lasts D1
```

## Diagnostics

Simulate replicates of the data set, then compare them with the observations.

```python
obs = amt == 0
observed = np.asarray(dv)[obs]
replicates = np.asarray(model.simulate(ids, time, AMT=amt, seed=2, n_replicates=200))[:, obs]

check = pmx.vpc(time[obs], observed, replicates, bins=4)
print(check["obs_quantiles"].shape, check["sim_quantiles_ci"].shape)

errors = pmx.npde(observed, replicates, ids[obs])
print(errors["npde_tests"]["p_global"])
```

`vpc` follows the `vpc` R package and PsN: percentiles of the observations and of each replicate per
time bin, with prediction intervals; `stratify=`, prediction correction (`pred_corr=True`) and censoring
limits (`lloq=`, `uloq=`) are supported. `npde` follows the `npde` R package, including its summary
tests. Both return arrays and leave plotting to you.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs: the estimates,
the simulated replicates and the diagnostics. See [Numeric modes](numeric_modes.md).

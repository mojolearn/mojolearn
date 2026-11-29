# SPDX-License-Identifier: Apache-2.0
"""Loaders of the published pharmacometrics datasets in ``data/`` (test tooling, lane pmx-e2e-1, 2026-11-29).

Each loader returns a :class:`Records` with the NONMEM-style arrays
``NonlinearMixedEffects.fit`` takes (ID, TIME, DV, AMT, EVID, MDV, CMT, RATE as float32, COV as float32
(n_records, n_covariates)), in the file's row order with dose records inserted before the observations they precede.
Dose records are built only by the rule the dataset's own documentation states (``data/*.README.md``); where a README
says the rule is not documented, the loader refuses and the dataset that ships explicit dose records is used instead.

Plain ``csv`` and numpy only: no pandas, no SciPy. Nothing here computes a model quantity.
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# The published datasets and control streams are THIRD-PARTY material (R / nlme / saemix / Pharmpy / nonmem2rx /
# vendor documentation, under their own licences) and are NOT kept in this repository. The harness reads them from
# MOJOLEARN_E2E_PMX_DIR (a directory holding data/*.csv and ctl/*.ctl, staged by the operator; their sources are
# listed in PUBLISHED_ESTIMATES.md and ctl/README.md beside this file).
EXTERNAL = os.environ.get("MOJOLEARN_E2E_PMX_DIR", "")
DATA = os.path.join(EXTERNAL, "data") if EXTERNAL else os.path.join(HERE, "data")
CTL = os.path.join(EXTERNAL, "ctl") if EXTERNAL else os.path.join(HERE, "ctl")

EVID_OBS, EVID_DOSE = 0, 1


class Records:
    """One dataset's records (all float32) and what was done to build them."""

    def __init__(self, name, rows, cov_names, rule, oral):
        # rows: list of (ID, TIME, DV, AMT, EVID, COV tuple) in record order
        self.name = name
        self.cov_names = list(cov_names)
        self.rule = rule
        n = len(rows)
        self.ID = np.array([r[0] for r in rows], np.float32)
        self.TIME = np.array([r[1] for r in rows], np.float32)
        self.DV = np.array([r[2] for r in rows], np.float32)
        self.AMT = np.array([r[3] for r in rows], np.float32)
        self.EVID = np.array([r[4] for r in rows], np.float32)
        self.MDV = (self.EVID != EVID_OBS).astype(np.float32)
        # CMT: doses into compartment 1 (an oral model's depot, an IV model's central), observations in the central
        # compartment (2 for an oral model, 1 for an IV model): the estimator's numbering (NONMEM ADVAN2 / ADVAN1)
        central = 2.0 if oral else 1.0
        self.CMT = np.where(self.EVID == EVID_DOSE, 1.0, central).astype(np.float32)
        self.RATE = np.zeros(n, np.float32)
        self.COV = (np.array([r[5] for r in rows], np.float32).reshape(n, len(self.cov_names))
                    if self.cov_names else None)
        self.n_records = n
        self.n_observations = int((self.EVID == EVID_OBS).sum())
        self.n_subjects = int(np.unique(self.ID).size)

    def fit_args(self):
        """(positional, keyword) arguments of NonlinearMixedEffects.fit."""
        kw = dict(AMT=self.AMT, EVID=self.EVID, MDV=self.MDV, CMT=self.CMT, RATE=self.RATE)
        if self.COV is not None:
            kw["COV"] = self.COV
        return (self.ID, self.TIME, self.DV), kw

    def summary(self):
        return (f"{self.name}: {self.n_subjects} subjects, {self.n_records} records, {self.n_observations} "
                f"observations; {self.rule}")


def _read(name):
    with open(os.path.join(DATA, name), newline="") as handle:
        return list(csv.reader(handle))


def _num(text):
    """A CSV field as a float; '' and '.' (NONMEM's missing) are None."""
    text = text.strip()
    return None if text in ("", ".") else float(text)


def theoph(dose="mg"):
    """R ``datasets::Theoph`` (``data/theoph_Rdatasets.csv``): 12 subjects x 11 observations, no dose rows.

    Its README: Dose is the oral dose in mg/kg and Time is hours since that dose. One dose record per subject at
    TIME 0, before the subject's TIME-0 observation (observations at TIME 0 are kept, as the source keeps them):
    ``dose='mg'`` gives AMT = Dose * Wt (the body dose in mg, the rule theo.saemix's README states and the encoding of
    nlmixr2data ``theo_sd``, whose first subject's AMT prints as 320 = 4.02 x 79.6); ``dose='mg/kg'`` gives AMT = Dose
    (R nlme's ``SSfol(Dose, Time, ...)`` fits, Pinheiro and Bates chapter 6). Covariate column 0: Wt (kg).
    """
    if dose not in ("mg", "mg/kg"):
        raise ValueError("dose is 'mg' or 'mg/kg'")
    table = _read("theoph_Rdatasets.csv")
    head = table[0]
    ix = {c: head.index(c) for c in ("Subject", "Wt", "Dose", "Time", "conc")}
    rows, seen = [], set()
    for line in table[1:]:
        sid = float(line[ix["Subject"]])
        wt = float(line[ix["Wt"]])
        dpk = float(line[ix["Dose"]])
        if sid not in seen:
            seen.add(sid)
            amt = dpk * wt if dose == "mg" else dpk
            rows.append((sid, 0.0, 0.0, amt, EVID_DOSE, (wt,)))
        rows.append((sid, float(line[ix["Time"]]), float(line[ix["conc"]]), 0.0, EVID_OBS, (wt,)))
    rule = ("one dose record per subject at TIME 0 before its observations, AMT = Dose (mg/kg) x Wt (kg) = mg"
            if dose == "mg" else "one dose record per subject at TIME 0 before its observations, AMT = Dose (mg/kg)")
    return Records(f"Theoph (dose in {dose})", rows, ["Wt"], rule, oral=True)


def theophylline_dose_check():
    """The body doses Theoph's rule gives (Dose x Wt) against theo.saemix's own Dose column (the saemix authors'
    "body doses in mg"): (subjects compared, largest absolute difference in mg)."""
    a = theoph("mg")
    mine = {float(i): float(v) for i, v, e in zip(a.ID, a.AMT, a.EVID) if e == EVID_DOSE}
    table = _read("theo_saemix.csv")
    head = table[0]
    theirs = {}
    for line in table[1:]:
        theirs[float(line[head.index("Id")])] = float(line[head.index("Dose")])
    common = sorted(set(mine) & set(theirs))
    return len(common), max(abs(mine[s] - theirs[s]) for s in common) if common else float("nan")


def theo_saemix():
    """saemix ``theo.saemix`` (``data/theo_saemix.csv``): 120 observations, time-0 rows removed by the saemix authors,
    Dose already the body dose in mg (README). The saemix model function (Comets et al. 2017, eq. 7 and its
    ``model1cpt``) gives subject i its dose D_i at time 0: one dose record per subject at TIME 0. Covariates:
    column 0 Weight (kg), column 1 Sex (0/1)."""
    table = _read("theo_saemix.csv")
    head = table[0]
    ix = {c: head.index(c) for c in ("Id", "Dose", "Time", "Concentration", "Weight", "Sex")}
    rows, seen = [], set()
    for line in table[1:]:
        sid = float(line[ix["Id"]])
        cov = (float(line[ix["Weight"]]), float(line[ix["Sex"]]))
        if sid not in seen:
            seen.add(sid)
            rows.append((sid, 0.0, 0.0, float(line[ix["Dose"]]), EVID_DOSE, cov))
        rows.append((sid, float(line[ix["Time"]]), float(line[ix["Concentration"]]), 0.0, EVID_OBS, cov))
    return Records("theo.saemix", rows, ["Weight", "Sex"], "one dose record per subject at TIME 0 (AMT = Dose, mg)",
                   oral=True)


def pheno(per_kg=False):
    """The NONMEM PHENO data (``data/pheno_pharmpy_nonmem.csv``, Pharmpy's pheno.dta): 59 neonates, 744 records, the
    dose records explicit. NONMEM's own rule for a data set without EVID / MDV columns: a record with AMT > 0 is a
    dose (EVID 1, MDV 1), every other record an observation (README: 155 observations, FA1 = 1 on the dose rows).
    Covariates: column 0 WGT (kg), column 1 the indicator APGR < 5 (the model's ``IF(APGR.LT.5)`` switch).

    ``per_kg=True`` divides every AMT by the subject's WGT. With CL = THETA(1) * WGT and V = THETA(2) * WGT (the
    PHENO model, ctl/pheno_pharmpy_example.ctl) the one-compartment concentration (AMT / V) exp(-CL / V t) equals
    the one of dose AMT / WGT with CL' = THETA(1), V' = THETA(2): the same likelihood for every parameter value, so the
    estimator fits the published model exactly with THETA(1), THETA(2) in L/h/kg and L/kg (WGT is constant within
    each subject: checked here)."""
    table = _read("pheno_pharmpy_nonmem.csv")
    head = table[0]
    ix = {c: head.index(c) for c in ("ID", "TIME", "AMT", "WGT", "APGR", "DV")}
    rows, wgt = [], {}
    for line in table[1:]:
        sid = float(line[ix["ID"]])
        w = float(line[ix["WGT"]])
        if wgt.setdefault(sid, w) != w:
            raise ValueError(f"PHENO subject {sid}: WGT changes within the subject; the per-kg identity needs it fixed")
        apgr = float(line[ix["APGR"]])
        amt = _num(line[ix["AMT"]]) or 0.0
        dv = _num(line[ix["DV"]]) or 0.0
        dose = amt > 0.0
        if per_kg and dose:
            amt = amt / w
        rows.append((sid, float(line[ix["TIME"]]), 0.0 if dose else dv, amt, EVID_DOSE if dose else EVID_OBS,
                     (w, 1.0 if apgr < 5.0 else 0.0)))
    rule = "AMT > 0 is a dose (NONMEM's rule without EVID/MDV)"
    if per_kg:
        rule += "; AMT divided by WGT (the exact per-kg identity of CL = THETA*WGT, V = THETA*WGT)"
    return Records("PHENO" + (" (dose per kg)" if per_kg else ""), rows, ["WGT", "APGR<5"], rule, oral=False)


def bauer402():
    """Bauer 2019 NONMEM Tutorial Part I, supplement 1, run 402 (``data/bauer2019_402_iv2cpt.csv``): simulated IV
    bolus data, ``$INPUT C ID TIME DV AMT`` with ``IGNORE=C`` (rows whose first field is ``C`` are skipped). A row with
    AMT is a dose (DV ``.``), a row with DV an observation (AMT ``.``): NONMEM's rule without EVID / MDV."""
    rows = []
    for line in _read("bauer2019_402_iv2cpt.csv"):
        if not line or line[0].strip().upper().startswith("C"):
            continue
        sid, t, dv, amt = float(line[1]), float(line[2]), _num(line[3]), _num(line[4])
        if amt is not None and amt > 0.0:
            rows.append((sid, t, 0.0, amt, EVID_DOSE, ()))
        if dv is not None:
            rows.append((sid, t, dv, 0.0, EVID_OBS, ()))
    return Records("Bauer 2019 run 402", rows, [], "AMT > 0 is a dose, a DV value an observation (IGNORE=C)",
                   oral=False)


def warfarin_pk():
    """The warfarin PK records of the Monolix demo (``data/warfarin_Rsmlx_monolix_demo.csv``): explicit dose rows
    (amt, dv ``.``) and the concentrations (dvid 1); the PCA rows (dvid 2) are left out. Covariates: wt, sex, age.
    Loaded for completeness: no published fit of a PK-only model on these data was found (PUBLISHED_ESTIMATES.md 2a)."""
    table = _read("warfarin_Rsmlx_monolix_demo.csv")
    head = table[0]
    ix = {c: head.index(c) for c in ("id", "time", "amt", "dv", "dvid", "wt", "sex", "age")}
    rows = []
    for line in table[1:]:
        cov = (float(line[ix["wt"]]), float(line[ix["sex"]]), float(line[ix["age"]]))
        sid, t = float(line[ix["id"]]), float(line[ix["time"]])
        amt, dv = _num(line[ix["amt"]]), _num(line[ix["dv"]])
        if amt is not None and amt > 0.0:
            rows.append((sid, t, 0.0, amt, EVID_DOSE, cov))
        elif dv is not None and line[ix["dvid"]].strip() == "1":
            rows.append((sid, t, dv, 0.0, EVID_OBS, cov))
    return Records("warfarin PK (Monolix demo)", rows, ["wt", "sex", "age"], "explicit dose rows; dvid 1 only",
                   oral=True)


def warfarin_npde():
    """npde's warfarin file carries the dose as a column on every observation row; its README says no dose-event rows
    exist and the dose time is not documented. Not reconstructed (no rule is invented): use :func:`warfarin_pk`."""
    raise ValueError("warfarin_npde: the dose time is not documented in its README; use warfarin_pk (explicit "
                     "dose records)")


LOADERS = {
    "theoph_mg": lambda: theoph("mg"),
    "theoph_mgkg": lambda: theoph("mg/kg"),
    "theo_saemix": theo_saemix,
    "pheno": lambda: pheno(per_kg=False),
    "pheno_per_kg": lambda: pheno(per_kg=True),
    "bauer402": bauer402,
    "warfarin_pk": warfarin_pk,
}

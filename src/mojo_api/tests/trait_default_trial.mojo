# SPDX-License-Identifier: Apache-2.0
"""THE TRAIT-DEFAULT TRIAL (lane thin6-g3; docs/plans/WAITING_ON_2026-12-09.md section 1c, eighth item). The Mojo API's
compact generated form (tools/ops/adapter_templates/mojo_template.py COMPACT_COMMON, default OFF) puts the methods every
generated estimator struct repeats into ONE trait whose methods have bodies. This standalone program exercises exactly
the forms that template uses, so the compile round learns in one build whether the pinned toolchain takes them:
  1. a required method answering a REFERENCE into the struct (`held`: the template's `member`),
  2. a default method calling it (`twice`: digest, clone, save, ...),
  3. a required keyword initializer and a default STATIC method answering Self (`make`: the template's `load`),
  4. a required static method (`class_name`: the class the core checks a model file against),
  5. a struct overriding a default (`Overrides.twice`), and the defaults reached through a generic function,
  6. a trait refining another (`Named(Wrapped)`), adopted beside Movable as the generated structs are.
Build and run (orchestrator, compile round): `pixi run mojo build -j 1 -o <bin> src/mojo_api/tests/trait_default_trial.mojo
&& <bin>`; expected output, two lines: "Plain 8 8" and "Overrides 12 12". If it does not compile or prints anything
else: record the ask for Modular (AGENTS.md "Wait for Mojo and Modular") and leave COMPACT_COMMON off.
"""


trait Wrapped:
    def __init__(out self, *, var wrapped: Int):
        ...

    def held(ref self) -> ref [self] Int:
        ...

    def twice(self) -> Int:
        return 2 * self.held()


# 6. a trait refining another (the template's MojolearnModelFile over MojolearnModel)
trait Named(Wrapped):
    @staticmethod
    def class_name() -> String:
        ...

    @staticmethod
    def make(value: Int) -> Self:
        return Self(wrapped=value)


struct Plain(Named, Movable):
    var v: Int

    def __init__(out self, *, var wrapped: Int):
        self.v = wrapped

    @staticmethod
    def class_name() -> String:
        return String("Plain")

    def held(ref self) -> ref [self] Int:
        return self.v


struct Overrides(Named, Movable):
    var v: Int

    def __init__(out self, *, var wrapped: Int):
        self.v = wrapped

    @staticmethod
    def class_name() -> String:
        return String("Overrides")

    def held(ref self) -> ref [self] Int:
        return self.v

    def twice(self) -> Int:
        return 3 * self.held()


def twice_of[T: Wrapped](x: T) -> Int:
    return x.twice()


def main():
    var a = Plain.make(4)
    var b = Overrides.make(4)
    print(Plain.class_name(), a.twice(), twice_of(a))
    print(Overrides.class_name(), b.twice(), twice_of(b))

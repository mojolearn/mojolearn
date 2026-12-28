# SPDX-License-Identifier: Apache-2.0
"""THE TRAIT-DEFAULT TRIAL (lanes thin6-g3 and mojo-compact; docs/plans/WAITING_ON_2026-12-09.md section 1c, eighth
item). The Mojo API's generated estimator structs write their common methods ONCE, as default methods of two traits
(tools/ops/adapter_templates/mojo_template.py COMPACT_TRAITS: MojolearnModel, MojolearnModelFile; the one generated form
since 2026-12-10). This standalone program exercises exactly the forms that template writes, each named by the
template's own, so one build tells whether the pinned toolchain takes them:
  1. a required method answering a small copyable struct BY VALUE (`words` -> `Words`: the template's
     `core_words(self) -> MemberWords`, read from the owned member's `words()`), and defaults calling that value's
     methods (`twice`, `checked`, `save`: digest, training_digest, save),
  2. a default answering a NEW Self from a Movable-only owner the value makes (`clone`: `Self(wrapped=
     self.core_words().clone())`), and a non-raising default reading a list the value answers through a free function
     (`mode`: runtime_numeric_mode's `member_used_mode_name(self.core_words().used()[2])`),
  3. a required keyword initializer taking the Movable-only owner (`__init__(out self, *, var wrapped: Owned)`: the
     template's `var wrapped: Member`) and a default STATIC method answering Self through a required static method
     (`make` over `class_name`: the template's `load` over `class_name`),
  4. a struct writing a default over (`Overrides.clone`: a lending struct's clone over its Member, `lends_f32`) and a
     STATIC default written over beside an overload of the same name (`Overrides.make(value)` beside
     `Overrides.make(text)`: Sequential's `load(bytes)` beside its core constructor `load(keys, values)`,
     STRUCT_OVERLOADS),
  5. the defaults reached through generic functions, an instance one and a static one (`twice_of`, `made`: the
     conformance runner's and the check suites' calls),
  6. a trait refining another (`Named(Wrapped)`: MojolearnModelFile over MojolearnModel), each adopted beside Movable as
     the generated structs are, and a struct adopting only the base trait (`Unfiled`: a class the model file does not
     serve).
(The first form, a required method answering a REFERENCE into the struct, `-> ref [self] Member`, is refused by this
toolchain: "cannot return reference with incompatible origin"; ~/mojolearn-evidence/briefs-20261210/
trait-trial-original.log.)
Build and run (orchestrator): `pixi run mojo build -j 1 -o <bin> src/mojo_api/tests/trait_default_trial.mojo && <bin>`;
expected output, three lines: "Plain 8 8 8 even", "Overrides 12 12 14 odd" and "6 10 4 2 104". If it does not compile
or prints anything else: record the ask for Modular (AGENTS.md "Wait for Mojo and Modular").
"""


def mode_name(code: Int) -> String:
    """The free function a default reads through (the template's member_used_mode_name)."""
    return String("odd") if code == 1 else String("even")


struct Words(Copyable, Movable):
    """The by-value borrow (the template's MemberWords): two words read from the owner."""

    var v: Int
    var w: Int

    def __init__(out self, v: Int, w: Int):
        self.v = v
        self.w = w

    def twice(self) -> Int:
        return 2 * self.v

    def used(self) -> List[Int]:
        var out: List[Int] = [self.v % 2]
        return out^

    def save(self) raises -> Int:
        return self.w

    def clone(self) -> Owned:
        return Owned(self.v)


struct Owned(Movable):
    """The Movable-only owner (the template's Member): owned by one struct, freed once."""

    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    @always_inline
    def words(self) -> Words:
        return Words(self.v, 100 + self.v)

    def __deinit__(deinit self):
        pass


trait Wrapped:
    def __init__(out self, *, var wrapped: Owned):
        ...

    def words(self) -> Words:
        ...

    def twice(self) -> Int:
        return self.words().twice()

    def checked(self) raises -> Int:
        if self.words().v < 0:
            raise Error("negative")
        return self.words().v

    def clone(self) -> Self:
        return Self(wrapped=self.words().clone())

    def mode(self) -> String:
        return mode_name(self.words().used()[0])


# 6. a trait refining another (the template's MojolearnModelFile over MojolearnModel)
trait Named(Wrapped):
    @staticmethod
    def class_name() -> String:
        ...

    @staticmethod
    def make(value: Int) raises -> Self:
        if Self.class_name().byte_length() == 0:
            raise Error("no class")
        return Self(wrapped=Owned(value))

    def save(self) raises -> Int:
        return self.words().save()


struct Plain(Named, Movable):
    var member: Owned

    def __init__(out self, *, var wrapped: Owned):
        self.member = wrapped^

    def words(self) -> Words:
        return self.member.words()

    @staticmethod
    def class_name() -> String:
        return String("Plain")


struct Overrides(Named, Movable):
    var member: Owned

    def __init__(out self, *, var wrapped: Owned):
        self.member = wrapped^

    def words(self) -> Words:
        return self.member.words()

    @staticmethod
    def class_name() -> String:
        return String("Overrides")

    def clone(self) -> Self:
        return Self(wrapped=Owned(self.member.v + 1))

    @staticmethod
    def make(value: Int) raises -> Self:
        return Self(wrapped=Owned(value + 2))

    @staticmethod
    def make(text: String) raises -> Self:
        return Self(wrapped=Owned(text.byte_length()))


struct Unfiled(Wrapped, Movable):
    var member: Owned

    def __init__(out self, *, var wrapped: Owned):
        self.member = wrapped^

    def words(self) -> Words:
        return self.member.words()


def twice_of[T: Wrapped](x: T) -> Int:
    return x.twice()


def made[T: Named](value: Int) raises -> T:
    return T.make(value)


def main() raises:
    var a = Plain.make(4)
    var b = Overrides.make(4)
    print(Plain.class_name(), a.twice(), twice_of(a), a.clone().twice(), a.mode())
    print(Overrides.class_name(), b.twice(), twice_of(b), b.clone().twice(), b.clone().mode())
    var c = Overrides.make(String("abc"))
    var u = Unfiled(wrapped=Owned(2))
    print(c.twice(), made[Plain](5).twice(), twice_of(u), u.checked(), a.save())

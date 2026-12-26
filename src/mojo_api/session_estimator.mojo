# SPDX-License-Identifier: Apache-2.0
"""An estimator of a `Session` in the Mojo API (lane w897, 2026-12-25; written, not compiled): the class's name and the
id of the session's tensor that is the estimator now. Every member is one `Session.function` call by its path ("PCA",
"PCA.fit", "PCA.components_"); the core binds the arguments and answers which tensor the estimator is from there on."""
from mojo_api.estimators_generated import Session
from mojo_api.member import NamedOutputs, TreeValue, Value
from mojo_api.values import MemberMatrix


struct SessionEstimator(Movable):
    """An estimator whose methods take and answer the tensors of a session: `SessionEstimator(session, "PCA", settings)`,
    `pca.call(session, "fit", [x])`, `pca.call(session, "transform", [x])`, `pca.attribute(session, "components_")`.
    `settings` and `arguments` are a `TreeValue` dict of names and values (`Value(tree.value())`)."""

    var class_name: String
    var state: Int

    def __init__(out self, mut session: Session, class_name: String, arguments: Optional[Value] = None,
                 positional: Optional[Value] = None) raises:
        """An estimator of class `class_name` made in `session`, a value not given the class's own default. `positional`, a
        `TreeValue` list, holds the settings its reference takes by position (`KMeans(4)`); another estimator of the session
        is given in either by its tensor, `tree.tensor(ridge.state)`, and goes as it is, its fit with it."""
        var words = List[Int64]()
        var answer = session.function(words, List[MemberMatrix](), function=class_name, positional=positional,
                                      arguments=arguments)
        # (a named constructor, make_pipeline, answers another class: the one "classes" names)
        self.class_name = answer.texts("classes")[0].copy()
        self.state = answer.ints("outputs")[0]

    def call(mut self, mut session: Session, member: String, tensors: List[Int], arguments: Optional[Value] = None,
             arrays: Optional[List[MemberMatrix]] = None) raises -> NamedOutputs:
        """Method `member` with the session's tensors `tensors` (their ids) by position and `arguments` by name, an array
        node of which names its place in `arrays`. The answer: "outputs" (tensor ids), "names" and "classes"."""
        var given = TreeValue()
        given.list(1 + len(tensors))
        given.tensor(self.state)
        for k in range(len(tensors)):  # small-loop(one call's tensors)
            given.tensor(tensors[k])
        var block = arrays.value().copy() if arrays else List[MemberMatrix]()
        var words = List[Int64]()
        var answer = session.function(words, block, function=self.class_name + "." + member,
                                      positional=Value(given.value()), arguments=arguments)
        if words[4] > 0:  # ("state", the fifth output: the place, from 1, of the tensor that is the estimator now)
            self.state = answer.ints("outputs")[Int(words[4]) - 1]
        return answer^

    def attribute(mut self, mut session: Session, name: String) raises -> NamedOutputs:
        """Fitted attribute `name` ("components_"), read at once: "outputs" its tensor's id (its parts', "names")."""
        return self.call(session, name, List[Int]())

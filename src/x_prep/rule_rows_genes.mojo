# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE TABLES OF COUNTS (lane w1250; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_genes(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form | the
fitted attribute | the parameters | the statement's word). The statements:

  genes   x_prep/rules_variable_genes.mojo   HighlyVariableGenes' tables through its fit; its transform is a selection of columns
  terms   tokenizer/rules_tfidf.mojo         TfidfTransformer's weights

WHICH UNIT COMPILES IT: `prepsel`, which holds HighlyVariableGenes' family PREP; TfidfTransformer, a member of the unit lmtok, is asked
here too (capi/split/front/autograd/rule_rows.mojo `_beside`): one statement of the counts' kind, and no other rule in that unit. The
single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from tokenizer.rules_tfidf import tfidf_reads, tfidf_state
from x_prep.rules_variable_genes import genes_reads, genes_state

comptime GENE_LINES: StaticString = """
HighlyVariableGenes.transform|matrix|||identity
HighlyVariableGenes.fit_transform|stated|||chosen
HighlyVariableGenes.means_,HighlyVariableGenes.dispersions_,HighlyVariableGenes.dispersions_norm_,HighlyVariableGenes.variances_|fitted||flavor,n_bins|genes
TfidfTransformer.transform,TfidfTransformer.fit_transform|stated||norm,use_idf,smooth_idf,sublinear_tf|terms
"""


struct GeneRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 32 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return GENE_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name.startswith("HighlyVariableGenes."):
            return String(". Its rule serves X, for transform, fit_transform, means_, dispersions_, dispersions_norm_ and variances_: which ") + (
                "genes are kept is a decision. Not the tables joined over several batches, nor variances_norm_, whose regression is a "
                "local fit of every gene")
        if name.startswith("TfidfTransformer."):
            return String(". Its rule serves X, a dense matrix of counts, for the values (data) of transform and fit_transform")
        return String("")

    @staticmethod
    def through() -> String:
        return String("HighlyVariableGenes' tables in the counts")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return word == "genes"

    @staticmethod
    def output_of(word: String) -> Int:
        return 2 if word == "terms" else 0

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return genes_reads(call, names, dims) if word == "genes" else tfidf_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return genes_state(call, s) if word == "genes" else tfidf_state(call, s)


def rule_rows_genes(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the counts' classes to one question of the rule door (module note)."""
    return member_rows_of[GeneRules](operation, ask, made)

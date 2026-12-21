# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scikit-learn's English stop list (`sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`, sklearn/feature_extraction/
_stop_words.py of scikit-learn 1.9.1, BSD-3-Clause, the scikit-learn developers; taken there from the Glasgow
Information Retrieval Group's list): the 318 words, sorted, one space between, as DATA the vectorizers read for
`stop_words='english'` (lane w550-a17). Compiled in as the Unicode tables are, and NOT a package file (audit
w550-a17a, against the decision that bundled data are package files): it is a constant of the algorithm, like a
table, not a dataset a user loads; it is 2.6 kB; and a package file would make CountVectorizer(stop_words='english')
fail on any install whose models directory is missing, through a lookup (core/verify_scratch.mojo
`verify_models_path`) that is verify's. Checked against the installed scikit-learn 1.9.1 `_stop_words.py`: the same
318 words, byte for byte. The licence notice is this comment. A change of scikit-learn's list is a change here."""

comptime ENGLISH_STOP_WORD_COUNT = 318
comptime ENGLISH_STOP_WORDS_TEXT = (
    "a about above across after afterwards again against all almost alone along already also although always am "
    + "among amongst amoungst amount an and another any anyhow anyone anything anyway anywhere are around as at back "
    + "be became because become becomes becoming been before beforehand behind being below beside besides between "
    + "beyond bill both bottom but by call can cannot cant co con could couldnt cry de describe detail do done down "
    + "due during each eg eight either eleven else elsewhere empty enough etc even ever every everyone everything "
    + "everywhere except few fifteen fifty fill find fire first five for former formerly forty found four from front "
    + "full further get give go had has hasnt have he hence her here hereafter hereby herein hereupon hers herself him "
    + "himself his how however hundred i ie if in inc indeed interest into is it its itself keep last latter latterly "
    + "least less ltd made many may me meanwhile might mill mine more moreover most mostly move much must my myself "
    + "name namely neither never nevertheless next nine no nobody none noone nor not nothing now nowhere of off often "
    + "on once one only onto or other others otherwise our ours ourselves out over own part per perhaps please put "
    + "rather re same see seem seemed seeming seems serious several she should show side since sincere six sixty so "
    + "some somehow someone something sometime sometimes somewhere still such system take ten than that the their "
    + "them themselves then thence there thereafter thereby therefore therein thereupon these they thick thin third "
    + "this those though three through throughout thru thus to together too top toward towards twelve twenty two un "
    + "under until up upon us very via was we well were what whatever when whence whenever where whereafter whereas "
    + "whereby wherein whereupon wherever whether which while whither who whoever whole whom whose why will with "
    + "within without would yet you your yours yourself yourselves"
)


def english_stop_words() -> List[String]:
    """The 318 words (sorted), read once per fit that asks for them."""
    var words = List[String](capacity=ENGLISH_STOP_WORD_COUNT)
    var text = String(ENGLISH_STOP_WORDS_TEXT)
    for part in text.split(" "):  # small-loop(the 318 words, once per fit)
        words.append(String(part))
    return words^

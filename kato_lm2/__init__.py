"""kato_lm2: the next iteration of kato-lm.

Text is learned as spans that follow its structure (segment, merged segments,
sentence, sentence group, paragraph), all as token sequences in one KATO node,
and a question is observed whole. Everything is deterministic: the same input
in the same order gives the same patterns, and no random numbers are used.
"""

__version__ = "0.1.0"

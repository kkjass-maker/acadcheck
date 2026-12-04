"""Sample corpus and demo submissions shipped with AcadCheck.

The texts are original, written for this project; they imitate the register of
academic writing without reproducing any published work.
"""

from __future__ import annotations

__all__ = ["SAMPLE_SOURCES", "SAMPLE_SUBMISSIONS"]

SAMPLE_SOURCES = [
    {
        "filename": "attention_mechanisms.txt",
        "title": "Efficient Attention Mechanisms for Low-Resource Language Models",
        "author": "Okonkwo, R. and Lindqvist, M.",
        "year": "2022",
    },
    {
        "filename": "urban_heat.txt",
        "title": "Urban Heat Islands and Adaptive Cooling Strategies in Mid-Size Cities",
        "author": "Haddad, L. and Ferreira, J.",
        "year": "2021",
    },
    {
        "filename": "microplastics.txt",
        "title": "Microplastic Retention in Freshwater Sediments: A Mesocosm Study",
        "author": "Nakamura, S., Duarte, P. and Ali, M.",
        "year": "2023",
    },
    {
        "filename": "supply_chain.txt",
        "title": "Resilience in Regional Food Supply Chains after Extreme Weather Events",
        "author": "Bauer, K. and Mensah, A.",
        "year": "2020",
    },
]

SAMPLE_SUBMISSIONS = [
    {
        "filename": "submission_partial_copy.txt",
        "title": "Cooling Strategies for Growing Cities",
        "description": (
            "Mixed sample: a verbatim passage and a lightly paraphrased passage "
            "from the sample corpus, plus original writing."
        ),
    },
    {
        "filename": "submission_original.txt",
        "title": "Attention Efficiency in Small Language Models",
        "description": (
            "Independently written text on the same topic as the attention "
            "source. At the default thresholds it has no exact or TF-IDF "
            "passages, though semantic detection reports one sentence as "
            "shared meaning."
        ),
    },
]

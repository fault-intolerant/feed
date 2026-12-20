"""Compare all three generators on one code-capacity syndrome."""

import numpy as np

from feed import FEEDDecoder
from feed.codes import BIVARIATE_BICYCLE_CODES

problem = BIVARIATE_BICYCLE_CODES["[[72,12,6]]"].code_capacity_problem(0.08)
# A sampled error whose syndrome gives candidates in several logical classes for every generator.
error = problem.sample_error(np.random.default_rng(13))
syndrome = problem.syndrome_of(error)

for name in ("perturbed_bp", "relay_bp", "hybrid"):
    decoder = FEEDDecoder(problem, generator=name)
    result = decoder.decode_detailed(syndrome)
    labels = problem.logical_classes_of_supports(result.candidates.supports)
    print(
        name,
        "candidates",
        len(labels),
        "classes",
        len(set(labels)),
        "fallback",
        result.candidates.fallback_used,
        "winner",
        result.logical_class,
    )
    np.testing.assert_array_equal(problem.syndrome_of(result.correction), syndrome)
    np.testing.assert_array_equal(result.correction, decoder.decode(syndrome))
    if result.estimate:
        for v in result.estimate.classes:
            print(
                "  class",
                v.logical_class,
                "E",
                v.saddle_energy,
                "S",
                v.local_entropy,
                "F",
                v.local_free_energy,
            )

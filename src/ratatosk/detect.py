"""
Detect the dQ/dV peaks of every half-cycle and choose the reference cycle that defines them.

Where are the features, and which cycle defines them? Detection has to happen before fitting and it cannot be undone by it. The peak
list taken from ONE cycle is fitted and tracked in every cycle of the dataset,
so a bad reference cycle is not a bad cycle — it is a bad dataset. On P3 cell C
the 1.8.6 default (cycle 2, hardcoded, checked only for existence) landed on a
half-cycle that put in 580.9 mAh/g and got 115.8 back: coulombic efficiency
19.9%, 1301 records against a median of 290, R2 0.074. Its peak list

    P3 A    3.220*, 3.301, 3.643, 3.700*
    P3 B            3.306, 3.648, 3.703*
    P3 C            3.640, 3.879, 3.901, 4.193      <- the same cell chemistry

then set the fit for all 220 cycles, missing the 3.30 V feature the other two
cells track for a hundred cycles at 2-3 mV per cycle and carrying a 4.193 V
ghost instead. Nothing in the output said so.

Notes
-----
WHAT IS PORTED AND WHAT IS NEW. PORTED from 1.8.7 Module 3, extracted programmatically rather than retyped:

    _voltage_to_samples   _deduplicate_peaks   _assess_truncation
    detect_peaks_single

with exactly one edit, marked in place: the charge/discharge flip now reads the
MEASURED direction rather than the step label. See the comment on that line.

NEW:

    DetectSpec            the detection parameters as a value object
    Detection             one dataset's peaks, its reference cycle, and why
    detect_all()          orchestration over `signal.HalfCycleSignal`
    choose_reference_cycle()

`choose_reference_cycle` takes the integrity check as an ARGUMENT. 1.8.7
reached into notebook globals for `integrity_band`, which meant the selector
could not be tested without a notebook and — separately — that its sibling
`ref_user_set` test had to guess at intent from a parameters dict that Cell 3
populates with defaults for every dataset. The first version of that cell was
inert on every real run for exactly this reason. Here an explicit reference
cycle is an explicit argument, and there is nothing to guess.

SERIAL BY DESIGN. Detection is find_peaks plus one Savitzky-Golay pass: about a millisecond per
half-cycle, a few seconds for a 220-cycle dataset. That is far below
`fitting.PARALLEL_MIN_SECONDS`, and a worker pool would cost more to start than
the whole module costs to run.
"""

# pylint: disable=too-many-lines

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from scipy.signal import find_peaks, peak_prominences, peak_widths, savgol_filter

from .compat import trapezoid
from .style import bullet, entry, verdict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .signal import HalfCycleSignal

# NOT `from scipy.signal import PeakPropertyWarning` — SciPy raises it but
# does not re-export it from the package namespace (checked on 1.17), so that
# import silently falls through to a stand-in class that catches nothing and
# the warnings keep printing. It lives in the private module; the try/except
# is for the day that moves, and the message filter below is the backstop
# that works whatever the class is called.
try:  # A compiled module, so pylint cannot see the name in it.
    from scipy.signal._peak_finding_utils import (  # pylint: disable=no-name-in-module
        PeakPropertyWarning,
    )
except ImportError:  # pragma: no cover - layout changed
    PeakPropertyWarning = RuntimeWarning


__all__ = [
    "CE_SETTLED_MAX_PCT",
    "CE_SETTLED_MIN_LATER",
    "CE_SETTLED_RUN",
    "CE_SETTLED_TOLERANCE_PP",
    "DEFAULT_REFERENCE_CYCLE",
    "NOISE_FLOOR",
    "NOISE_SHARE_MIN",
    "NOISE_SNR_MIN",
    "PHASE_INVARIANCE",
    "PROFILE_MIN_DISTANCE_MV",
    "PROFILE_MIN_WIDTH_BY_CLASS",
    "PROFILE_MIN_WIDTH_MV",
    "RECURRENCE_MIN_OCCUPANCY",
    "RECURRENCE_MIN_SHARE",
    "RECURRENCE_SEEDS",
    "REFERENCE_CYCLE_AUTO",
    "REFERENCE_CYCLE_CEILING",
    "REFERENCE_CYCLE_FALLBACK",
    "REFERENCE_CYCLE_FLOOR",
    "SOUND_BANDS",
    "DetectSpec",
    "Detection",
    "InferredSeeds",
    "add_recurrent_seeds",
    "choose_reference_cycle",
    "detect_all",
    "detect_half_cycle",
    "detect_peaks_single",
    "detect_spec_for_profile",
    "formation_end",
    "infer_missing_seeds",
    "local_noise",
    "phase_stable",
    "recurrent_maxima",
]


# =============================================================================
# DEFAULTS — the 1.8.7 values, unchanged. Changing one changes every peak list.
# =============================================================================

DEFAULT_REFERENCE_CYCLE = 2
REFERENCE_CYCLE_AUTO = True

# --- WHEN IS FORMATION OVER? ---------------------------------------------
# There is no consensus number, and the 2024 Energy & Environmental Science
# review of cell formation says so directly: protocols run from a single
# 1.7 h cycle to multi-day multi-cycle schedules, and "it is not possible to
# draw general conclusions and make direct comparisons between different
# studies ... cycling strategy must be adjusted to material and cell design".
# What the field DOES agree on is the criterion rather than the count:
# coulombic efficiency approaching and then holding near 100% is "a commonly
# used indicator of this stabilisation" and "useful in defining a target
# criterion for the end of formation".
#
# So this is MEASURED per cell rather than assumed. The reference cycle is
# the first one whose CE sits within CE_SETTLED_TOLERANCE_PP of the median CE
# of the cycles after it, and which is followed by CE_SETTLED_RUN - 1 more
# that also do. On the LTO triplicate that is cycle 4, 5 and 4 — where all
# three cells give one primary charge peak. At the old default of 2 it was
# cycle 2 for all three, which is the ONLY cycle in eleven where two of them
# split the plateau into two components, and where cell A's peak is
# classified a shoulder and therefore silently dropped from the replicate
# drift statistic. A triplicate reported n = 2 for that reason alone.
#
# Set REFERENCE_CYCLE_FLOOR to impose a house rule — 6 is a defensible
# conservative choice for "formation is certainly over" — and the measured
# criterion then applies at or above it.
CE_SETTLED_TOLERANCE_PP = 0.1
CE_SETTLED_RUN = 3

# TWO DIFFERENT SETTINGS, and they are easy to confuse.
#
#   REFERENCE_CYCLE_FLOOR     a hard minimum. Never use a reference below
#                             this, EVEN IF CE HAS ALREADY SETTLED. Raising
#                             it overrides a successful measurement — set it
#                             to 6 and a cell that settled at cycle 4 is
#                             still fingerprinted at 6. Left at the 1.8.7
#                             default, where it does nothing.
#
#   REFERENCE_CYCLE_FALLBACK  what to use when the measurement FAILS — when
#                             CE never holds within tolerance for long enough
#                             to say formation finished. Six is a defensible
#                             conservative choice: more conservative than
#                             most published protocols, and the point is that
#                             it only applies when nothing better is known.
#
# The distinction matters because the first silently discards a measurement
# and the second only fills a hole. If in doubt, move the fallback.
REFERENCE_CYCLE_FLOOR = DEFAULT_REFERENCE_CYCLE
REFERENCE_CYCLE_FALLBACK = 6

# FORMATION CANNOT END LATE. `formation_end` had a floor and no ceiling, and
# the P3/NNM triplicate showed why that is not a symmetric omission.
#
# The CE test asks whether CE sits within `tolerance_pp` of the median of the
# LATER cycles for `run` cycles running. Read that at the two ends of a
# record:
#
#   * early — "later" is hundreds of cycles of a fading cell, its median is
#     far from the current value, and the test is hard to pass;
#   * late  — "later" is a handful of adjacent cycles, its median is almost
#     the current value, and the test is nearly free.
#
# So the criterion gets EASIER the further in it looks, which is exactly
# backwards, and on a cell whose CE never really settles the first thing it
# passes is near the end of the file. On NNM cell C it returned **cycle 96 of
# 100**, quoting a settled CE of 80.59% for a cell that had lost 56% of its
# capacity; on cell B it returned 68, one cycle after the cell died at 67.
# Every cycle was then fitted with a peak list taken from a dead or
# exhausted cell, which is why that run inferred 208, 681 and 432 seeds and
# reported drift over a four-cycle baseline as 1.23 +/- 4.18 mV/cycle.
#
# Two guards, because there are two separate faults:
#
# CEILING — formation is a physical process that finishes in the first
# handful of cycles. A "formation end" beyond this is not a late formation,
# it is a false positive, and the honest report is that formation could not
# be measured. 15 is deliberately generous against the literature's "five or
# six" so that a genuinely slow-forming cell is not overruled.
REFERENCE_CYCLE_CEILING = 15
# MINIMUM LATER CYCLES — the median has to be a median of something. Below
# this many cycles after the candidate, the comparison is not evidence and
# the scan stops rather than accepting the easiest window in the record.
CE_SETTLED_MIN_LATER = 5
# A SETTLED CE HAS TO BE A POSSIBLE ONE. NNM cell B, which died at cycle 67,
# was reported by 1.9.0.24 as having finished formation at cycle 80 because
# its CE held steady against a later median of **150.00%** — a cell returning
# half again as much charge as it was given. That is not a settled cell, it
# is a broken measurement holding still, and nothing downstream should treat
# it as the end of formation. A little over 100 is ordinary noise on a good
# cell; well over is not.
CE_SETTLED_MAX_PCT = 105.0


def formation_end(
    efficiency: Mapping[int, float] | None,
    *,
    tolerance_pp: float | None = None,
    run: int | None = None,
    floor: int | None = None,
    ceiling: int | None = None,
    min_later: int | None = None,
    max_ce_pct: float | None = None,
) -> tuple[int | None, str]:
    """
    Find the first cycle at which coulombic efficiency has settled, and why.

    The test is against the MEDIAN OF THE LATER CYCLES, not against a fixed target, because a cell that settles at 99.5%
    has settled just as much as one that settles at 99.9% and neither is 100%. Half-cycles the run has already judged not
    to be measurements should be left out by the caller; an unfinished final cycle reads as CE 52% and would otherwise
    drag the median it is being compared against.

    Parameters
    ----------
    efficiency : Mapping[int, float] | None
        Coulombic efficiency in percent by cycle; non-finite values are ignored.
    tolerance_pp : float | None
        Percentage points from the later median within which CE counts as settled; ``CE_SETTLED_TOLERANCE_PP`` when
        None.
    run : int | None
        Consecutive settled cycles required; ``CE_SETTLED_RUN`` when None.
    floor : int | None
        Earliest cycle returned; ``REFERENCE_CYCLE_FLOOR`` when None.
    ceiling : int | None
        Latest cycle at which formation may end; ``REFERENCE_CYCLE_CEILING`` when None.
    min_later : int | None
        Fewest later cycles the median is taken over; ``CE_SETTLED_MIN_LATER`` when None.
    max_ce_pct : float | None
        A later median above this is impossible and skipped; ``CE_SETTLED_MAX_PCT`` when None.

    Returns
    -------
    cycle : int | None
        The first settled cycle, or the floor if CE settled before it. None where the record is too short or CE never
        settles in time — an answer, not a failure: the caller falls back to the floor saying so.
    reason : str
        Why, in a sentence.
    """
    tolerance_pp = CE_SETTLED_TOLERANCE_PP if tolerance_pp is None else tolerance_pp
    run = CE_SETTLED_RUN if run is None else run
    floor = REFERENCE_CYCLE_FLOOR if floor is None else floor
    ceiling = REFERENCE_CYCLE_CEILING if ceiling is None else ceiling
    min_later = CE_SETTLED_MIN_LATER if min_later is None else min_later
    max_ce_pct = CE_SETTLED_MAX_PCT if max_ce_pct is None else max_ce_pct

    pairs = sorted(
        (int(c), float(v))
        for c, v in (efficiency or {}).items()
        if v is not None and np.isfinite(v)
    )
    if len(pairs) < run + 1:
        return None, (
            f"only {len(pairs)} cycles with a coulombic efficiency "
            f"— too few to say when formation ended"
        )
    cycles = [c for c, _ in pairs]
    ce = np.array([v for _, v in pairs], float)
    for i in range(len(cycles) - run + 1):
        later = ce[i + 1 :]
        # The median must be a median OF SOMETHING. Without this the test
        # gets easier the later it looks — see REFERENCE_CYCLE_CEILING — and
        # the first window it accepts is the last one in the file.
        if later.size < max(1, int(min_later)):
            break
        # Formation does not end at cycle 96. Past the ceiling the scan is
        # no longer measuring formation, so it stops and says so rather than
        # returning the first thing that happens to be flat.
        if cycles[i] > ceiling:
            # Nothing at or below the ceiling settled. Say exactly that —
            # this loop has not tested the window at `cycles[i]`, so it must
            # not claim CE settled there.
            return None, (
                f"CE never held within {tolerance_pp:g} points of the later "
                f"median for {run} cycles at or below cycle {ceiling} — "
                f"formation does not end later than that, so anything flat "
                f"beyond it is a quiet stretch of a noisy CE series and not "
                f"a measurement of formation"
            )
        median = float(np.median(later))
        if median > max_ce_pct:
            # Steady, and impossible. Keep looking rather than accepting it.
            continue
        if all(abs(ce[j] - median) <= tolerance_pp for j in range(i, i + run)):
            if cycles[i] < floor:
                return floor, (
                    f"CE settled by cycle {cycles[i]}; using the floor of {floor}"
                )
            return cycles[i], (
                f"CE within {tolerance_pp:g} points of the later median "
                f"({median:.2f}%) from here for {run} cycles running"
            )
    return None, (
        f"CE never held within {tolerance_pp:g} points of the "
        f"later median for {run} cycles — formation may not have "
        f"finished inside this record"
    )


DEFAULT_PROMINENCE_FRACTION = 0.05
DEFAULT_MIN_DISTANCE_MV = 30
# Two maxima closer than this are one feature. It is really a statement about
# peak WIDTH, so it is allowed to vary with the profile — 30 mV apart is one
# peak on a broad layered oxide whose FWHM is over 100 mV, and might not be on
# a sharp two-phase material whose FWHM is nearer 20.
#
# Every profile is nevertheless set to 30, and the reason is worth recording,
# because 1.9.0.4 briefly set "sharp" to 15 and that was WRONG.
#
# The case was LTO cell B cycle 2 charge, whose dQ/dV carries two maxima about
# 22 mV apart. They survive a six-fold change of the rebin width, and at 15 mV
# separation the fit improves from R2 0.937 to 0.999. All of that is true and
# none of it is evidence:
#
#   * Grid stability rules out the BINNING as the cause. It does not rule out
#     any other fixed stage of the pipeline, so it is necessary and nowhere
#     near sufficient.
#   * A large R2 gain from adding a free component is what overfitting looks
#     like. It is the thing to be suspicious of, not reassured by.
#
# The test that settles it is the voltage curve itself. A second dQ/dV peak
# REQUIRES a second plateau in V(Q) — the voltage must flatten, steepen and
# flatten again — and V(Q) needs no smoothing to read, because Q is a
# monotonic integral where V is a quantised measurement. Read that way:
#
#   * The "flattest point" of cell B's charge plateau sits at 1.546 +/- 1 mV
#     in cycles 3-10, and the second-flattest is 1-3 mV from it. One plateau,
#     sampled twice.
#   * Across the triplicate, local minima of |dV/dQ| appear 2-8 per half-cycle
#     at DIFFERENT voltages every cycle and every cell. A phase transition
#     does not move.
#
# And the thermodynamics agreed all along: Li4Ti5O12 -> Li7Ti5O12 is a
# first-order two-phase transition, so at fixed T and P the potential is
# invariant and there is exactly ONE peak. That is why LTO is the textbook
# flat-plateau anode.
#
# The apparent doublet is the reciprocal of a gently sloping plateau sampled
# at the cycler's 0.1 mV voltage resolution: dQ/dV = 1/(dV/dQ), and where
# dV/dQ is small its quantisation is amplified into structure.
# HOW CLOSE MAY TWO PEAKS BE. Was 30 mV on every profile, which is a
# statement about a BROAD layered oxide's features and nothing else. Swept on
# the LTO triplicate, 64 half-cycles, every value from 30 mV to 2 mV:
#
#     min_distance   detected/hc   median R2   height   fits below 0.85
#         30 mV          1.30        0.9829     0.94        10 of 64
#         12 mV          1.70        0.9850     0.94         9 of 64
#          8 mV          2.11        0.9865     0.94         8 of 64
#          5 mV          2.48        0.9867     0.95         7 of 64
#          2 mV          2.66        0.9867     0.95         7 of 64
#
# The answer stops moving at 5 mV — below it the extra detections change no
# fitted number — so that is where the floor goes rather than at the smallest
# value that still runs. It is also about one FWHM on the narrowest cell in
# hand (2.6-4.7 mV on LTO cell C) and five histogram bins at the sharp
# profile's 1 mV binning, so it is a measurement floor and not a preference.
# Costs 25 s against 5 s to fit the triplicate.
#
# Moderate and broad stay at 30 mV: no moderate dataset exists to measure on,
# and on broad the 30 mV rule is what stopped a pair 24 mV apart with a
# 30-fold height difference from collapsing into each other (see
# `_deduplicate_peaks`).
# NOT LOWERED, AND THE REASON IS THE PHASE RULE, NOT THE FIT.
#
# Lowering this to 5 mV on `sharp` lets the detector resolve the LTO cycle-1
# "doublet", and the fit then improves a great deal: on cell C cycle 1 charge
# R2 0.9161 -> 0.9951, height 0.77 -> 1.03, max residual 31% -> 7%. Swept over
# 64 half-cycles, median R2 0.9829 -> 0.9867 and the fits shorter than 0.85 of
# the data fall from 10 to 7.
#
# **That evidence is inadmissible and the change is reverted.** Appendix A7 of
# this notebook settles the same question against exactly this argument:
# Li4Ti5O12 -> Li7Ti5O12 is a first-order two-phase transition, so by the
# Gibbs phase rule the two-phase field is invariant at fixed T and P — one
# plateau, therefore ONE dQ/dV peak. V(Q), which is processing-free, shows no
# second plateau. The pair appears in one cycle of one cell and not in the
# replicates. And the literature that most threatens the claim (the 2024
# three-phase alpha/beta/gamma study) puts its third phase at 0.53-0.63 V,
# which a cell cycled 1.2-2.5 V never reaches.
#
# A7's rule is: before adding a component, ask what process it would
# correspond to; if the phase diagram does not offer one, the component is
# describing noise or a baseline, and the fit will happily accommodate it. An
# R2 gain from adding a component is what overfitting looks like. So the
# 5 mV floor stays out, and the height the fit is short by on those
# half-cycles stays in the report as a fault rather than being fitted away.
#
# The `_deduplicate_peaks` bug found while measuring this is real and IS
# fixed: for two primaries the rule was `max(shoulder_separation,
# min_distance)`, so a caller asking for anything below the 20 mV shoulder
# threshold was silently refused. At 30 mV that is a no-op (`max(20, 30) ==
# 30`), verified by re-running both broad chemistries to identical numbers —
# but it means this constant now does what it says, and a chemistry that
# genuinely has features closer than 20 mV can be given a floor that works.
PROFILE_MIN_DISTANCE_MV = {"sharp": 30, "moderate": 30, "broad": 30}
DEFAULT_MIN_WIDTH_MV = 5

# MINIMUM WIDTH, BY PROFILE — and the sharp value is the one that mattered.
#
# `DEFAULT_MIN_WIDTH_MV = 5` applied to every profile, and on LTO the measured
# FWHMs are 2.6-4.7 mV (cell C) and 12.6-22.9 mV (cell A). So on cell C the
# primary pass rejected EVERY real peak, and detection ran entirely on the
# curve-maximum rescue path — which returns exactly one component and can
# therefore never find a doublet. That is why the cycle-1 doublet Nik spotted
# on the waterfall is invisible to the pipeline.
#
# The floor a peak-finder needs is set by the MEASUREMENT: a feature narrower
# than the histogram cannot be resolved, and one at the bin width is a single
# sample. Two bins is the least that can be called a peak, and at the sharp
# profile's 1 mV bin that is 2 mV, which admits every LTO feature measured.
#
# Left at 5 mV for moderate and broad deliberately: no moderate dataset exists
# to measure on, and on broad the 5 mV floor is currently the thing standing
# between the fit and needle components (2 of 87 on NMC111 reach it and take
# the composite to 3.4x the data's height). Lowering it there is untested and
# would loosen the one guard that case has.
PROFILE_MIN_WIDTH_BY_CLASS = {"sharp": 2, "moderate": 5, "broad": 5}

# MINIMUM PEAK WIDTH, BY PROFILE. `min_distance` has been profile-dependent
# since 1.9.0 on the argument that peak separation is a statement about peak
# width; the width threshold itself was left at one global 5 mV, which on a
# sharp two-phase material is WIDER THAN THE FEATURES.
#
# What that cost, measured on LTO cell A cycle 4 delithiation: the real peak
# is 5.2 mV FWHM and 22,505 tall, and `find_peaks` rejected it for being
# narrower than the threshold. The second-derivative pass then picked up a
# shoulder at 1.5825 — a third the height, 7,662 — and that is what the run
# reported, fitted, tracked and exported. Because it was flagged a shoulder
# it also carried a FABRICATED prominence (0.1 x height, see the note in
# `detect_peaks_single`) and was excluded from every replicate statistic:
# the LTO discharge drift was reported as "—" for a triplicate where all
# three cells have a clean, tall, well-resolved delithiation peak.
#
# LOWERING THE THRESHOLD IS THE WRONG FIX and this table is not used. Measured
# on the LTO triplicate over its settled cycles: the discharge peak is only
# found as primary at 2.5 mV or below, and at 2.5 mV the CHARGE side admits
# two or three peaks per cycle where there is one. No single width serves
# both, because width is not what is actually wrong.
#
# What is wrong is that the CURVE'S OWN MAXIMUM was not in the peak list at
# all. See `_ensure_curve_maximum`.
PROFILE_MIN_WIDTH_MV = {"sharp": 2, "moderate": 4, "broad": 5}  # unused
SHOULDER_DETECTION = True
SHOULDER_MIN_SEPARATION_MV = 20
SHOULDER_HEIGHT_FRACTION = 0.10
SHOULDER_D2_PROMINENCE_FRACTION = 0.08
# THE PARENT MUST BE A FEATURE. Replaces SHOULDER_D2_ABSOLUTE_FLOOR in
# 1.9.0.57, one gate out and one gate in — the parameter count is unchanged.
#
# What the old floor was for is still right: local gates alone have a failure
# mode that is the mirror image of the global ones they replaced. On a long,
# almost-flat, slowly-rising tail — NNM below 3.0 V — the parent's local
# height is small, so a fraction of it is a very low bar and every noise
# ripple clears it. The first build of the local pass put four markers in
# that tail (2.48, 2.57, 2.67 V and friends).
#
# What was wrong was the QUANTITY chosen to say so. The old floor asked
# whether the CANDIDATE's curvature was large compared with the whole curve's
# d2 range — and the whole curve's d2 range is set by the tallest, sharpest
# feature, which may be 400 mV away and has nothing to do with the candidate.
# That is the same fault the local height gate was built to cure, left in
# place on the one test that kept a global denominator.
#
# It shows as three symptoms, all measured on the NNM triplicate (40 cycles
# per cell, 247 candidates, labelled by their PARENT: a candidate hanging off
# the 3.2/3.3 V redox peak is REAL, one hanging off the sub-2.6 V
# polarisation tail is RIPPLE):
#
#   1. The two populations do not separate on d2 share. REAL runs from 0.001
#      to 0.209 (p25 0.040); RIPPLE runs to 0.100 (p75 0.027). The threshold
#      0.04 sits inside both. It kept 76% of the real shoulders and admitted
#      8.7% of the ripples.
#
#   2. IT IS NOT EVEN ACROSS CELLS. Real shoulders kept: cell A 73.6%, cell B
#      67.2%, cell C 86.7%. Cell B's 3.15 V discharge shoulder scores
#      0.035-0.040 against a threshold of 0.040 — it is half its parent's
#      height, plainly visible in the raw trace, and rejected in 58 of 67
#      cycles, so cell B fitted one component where A and C fitted two.
#
#   3. IT FADES WITH CYCLE, which is worse than either. On discharge the old
#      gate kept 90.9% of real shoulders in cycles 1-5, then 60.0%, 60.9%,
#      50.0% through cycles 6-40. A gate that loses a feature more often as
#      the cell ages manufactures a decline that is not in the data. This is
#      the mechanism behind the P3 structural claim retracted in 1.9.0.56.
#
# The parent's own significance separates them cleanly, because that is what
# actually differs: a shoulder sits on a redox peak, a ripple sits on a
# polarisation tail. Parent local height as a share of the curve's range:
#
#     population    n     min      p25     median    p75      max
#     REAL        171   0.022    0.421    0.499    0.534    0.723
#     RIPPLE       46   0.011    0.056    0.085    0.120    0.139
#
# RIPPLE never exceeds 0.139; REAL's quartile is 0.421. 0.20 sits above the
# whole ripple population with margin and well below the real one:
#
#     rule                     REAL kept   ripple kept   per cell (A/B/C)
#     d2_frac    >= 0.04         76.0%        8.7%       73.6 / 67.2 / 86.7
#     parent_share >= 0.20       88.3%        0.0%       84.9 / 89.7 / 90.0
#
# and on discharge the new rule keeps 100% in every cycle band, 1-5 through
# 21-40 — the fade is gone. On NMC it admits two more candidates (real
# shoulders at 3.65 V on the 3.77 V charge peak, scored 0.037 and 0.038 by
# the old gate) and drops none. On LTO it changes nothing: LTO produces no
# shoulder candidates at all in 30 half-cycles.
#
# A d2 floor was tried ALONGSIDE this at 0.010, 0.015 and 0.020 and changed
# not one candidate at any of them — parent_share already excludes everything
# the noise floor existed to exclude. A parameter that does not pay for
# itself does not go in (Appendix A6), so the old gate is removed rather than
# demoted.
#
# The threshold is not a knife edge in either direction: 0.15, 0.20, 0.25 and
# 0.30 all admit zero ripples and keep 88.9%, 88.3%, 87.7%, 87.7% of the real
# shoulders.
SHOULDER_PARENT_SHARE_MIN = 0.20
# A peak's prominence must clear DEFAULT_PROMINENCE_FRACTION of the
# half-cycle's FULL RANGE. That rule has a failure mode, inherited from 1.8.x
# and visible on P3 cell A: where one feature dominates, it sets the threshold
# for everything else. On cycle 10 discharge the 3.539 V two-phase peak is
# 2075 mAh/V/g and the floor is therefore 104, so the 3.156 V feature —
# prominence 44.5, and a peak this cell tracks for a hundred cycles — is
# invisible. On the same cycle's CHARGE the range is 383, the floor is 19, and
# all four peaks are found. One half-cycle, not the other, for no reason to do
# with the chemistry.
#
# Worse, it flickers: 1.8.7 found 3.148 V on cycle 9 and 3.151 V on cycle 11
# and missed it on cycle 10. A feature that appears and disappears between
# consecutive cycles is precisely what corrupts tracking and area retention.
#
# So a peak is also kept if it is a distinct feature ON ITS OWN SCALE: its
# prominence is at least LOCAL_PROMINENCE_FRACTION of its own height (it is a
# peak, not a ripple on somebody's flank) AND its height is at least
# MIN_HEIGHT_FRACTION of the largest (it is not noise). Both are ratios, so
# neither can be dominated by an unrelated feature elsewhere in the window.
# A FLOOR REFERENCED TO THE NOISE, NOT TO THE TALLEST FEATURE.
#
# `MIN_HEIGHT_FRACTION` below is a fraction of the curve's maximum, which says
# nothing about whether a bump is above the noise. On the LTO triplicate that
# admitted 19 components that are not features at all: 2-5% of their
# half-cycle's largest, 31-87 mV away from it, and — the decisive test — NOT
# REPRODUCIBLE. Same 64 half-cycles, only the processing changed:
#
#     1.0 mV bin, unsmoothed (the run's own setting)   19 extras
#     0.5 mV bin                                        0 extras
#     2.0 mV bin                                        3 extras
#     1.0 mV bin, smoothed x3                           4 extras
#
# ...while the main peak's mean position moved by 0.2 mV across all four. The
# extras' own potentials scatter over 150 mV across cells and cycles. A process
# sits at a potential; these do not. Appendix A7's caution is that bin-width
# stability is NECESSARY BUT NOT SUFFICIENT — these fail necessity.
#
# WHY NOT KEY IT TO THE MECHANISM. The obvious alternative is a stricter floor
# on a `two_phase` run, since the Gibbs phase rule allows one peak in the
# two-phase field. Rejected, for three reasons. The phase rule constrains the
# FIELD, and `PROFILE_MIN_DISTANCE_MV = 30` already forbids a second component
# within 30 mV of the plateau — every one of these 19 is 31-87 mV away, outside
# what the phase rule speaks about. The mechanism is classified from ONE
# reference half-cycle before anything is fitted, so keying detection to it
# would silently delete the features most worth catching later — a second phase
# emerging on ageing, surface pseudocapacitance, an additive or electrolyte
# process. And it would encode a thermodynamic EXPECTATION as a measurement
# THRESHOLD, which makes the tool assert the phase rule rather than test
# against it. The expectation belongs on the page as a finding; see
# `report._phase_rule_sentence`.
#
# THE RULE IS A CONJUNCTION, because neither half separates on its own.
# Measured over 320 components and 112 half-cycles, all three chemistries:
#
#                          n     min SNR   5th pct    median
#     LTO main peaks      64        38.5      44        63
#     LTO extras          19         1.5       -         6.0  (max 10.0)
#     NMC, all           126        16.5      21.2      39.9
#     NNM, all           111        10.5      15.0     165
#
# A single SNR floor cannot work: LTO's worst artefact is 10.0 and NNM's
# weakest REAL component is 10.5. But those populations are nothing alike on
# the other axis — the artefacts are 2-5% of their half-cycle's largest, the
# low-SNR NNM components 28-41%. Substantial features on a noisy curve, not
# bumps on a clean one. So a candidate is rejected only when it is BOTH below
# the noise floor AND a small share of its own half-cycle:
#
#     k = 12, f = 0.10   ->  19 of 19 artefacts removed, 0 of 301 real
#     k = 12, f = 0.15   ->  19 of 19,                   0 of 301
#     k = 15, f = 0.10   ->  19 of 19,                   0 of 301
#     k = 20, f = 0.10   ->  19 of 19,                   1 of 301
#
# Not a knife edge — anything in k = 12-15, f = 0.10-0.20 gives the same split,
# with margin on both axes (worst artefact 10.0 against 12 and 5.0% against
# 10%; closest real component 10.5 but 27.7% of its curve).
#
# Mechanism-blind, chemistry-blind and scale-free: a statement about what the
# measurement can support, in the same family as `sigma_min` from the histogram
# bin and `WIDTH_MIN_SAMPLES` from the sampling interval.
NOISE_FLOOR = True
NOISE_SNR_MIN = 12.0  # prominence / local noise
NOISE_SHARE_MIN = 0.10  # ...unless it is this much of the largest
NOISE_WINDOW_BINS = 30  # half-width of the local noise estimate


def local_noise(
    signal: npt.ArrayLike, index: int | None = None, half: int = NOISE_WINDOW_BINS
) -> float:
    """
    Estimate the high-frequency noise near ``index``, from the curve itself.

    ``d = y[j] - (y[j-1] + y[j+1]) / 2`` has variance 1.5 sigma^2 for independent noise and is blind to a smooth peak, so
    it measures scatter without being fooled by curvature.

    Two departures from the textbook estimator, both forced by the data: the scale comes from ``mean(|d|)`` (times
    sqrt(pi/2)) rather than the MAD, because a histogram dQ/dV is heavily quantised — long runs of identical values,
    including exact zeros — so the MAD is frequently exactly 0 and the estimate collapses; and it is LOCAL, because
    dQ/dV noise scales with the signal rather than being constant across the window, so a whole-curve estimate is set by
    whichever region happens to be quietest.

    Parameters
    ----------
    signal : npt.ArrayLike
        The curve.
    index : int | None
        Sample to estimate around; the whole curve when None, or when the window there holds fewer than seven samples.
    half : int
        Half-width of the window in samples.

    Returns
    -------
    float
        The noise standard deviation; NaN where there is too little to measure, which the caller must read as "no
        opinion" rather than as "no noise".
    """
    y = np.asarray(signal, float)
    if y.size < 7:
        return np.nan
    if index is None:
        seg = y
    else:
        lo = max(0, int(index) - int(half))
        hi = min(y.size, int(index) + int(half) + 1)
        seg = y[lo:hi]
        if seg.size < 7:
            seg = y
    d = seg[1:-1] - 0.5 * (seg[:-2] + seg[2:])
    if d.size == 0:
        return np.nan
    # E|N(0, s)| = s * sqrt(2/pi), so s = mean|d| * sqrt(pi/2); then divide
    # through by sqrt(1.5) for the Laplacian's own variance inflation.
    return float(np.mean(np.abs(d)) * 1.2533141 / np.sqrt(1.5))


LOCAL_PROMINENCE_FRACTION = 0.25
MIN_HEIGHT_FRACTION = 0.02
LOCAL_PROMINENCE = True  # set False to restore 1.8.x exactly

EDGE_EXCLUSION_MV = 50
# Minimum visible fraction of a truncated peak (estimated from half-width
# asymmetry) to retain it for fitting. 0.60 means at least 60% of the peak's
# expected full width must be visible. Below this the peak is discarded: only
# one flank is present and a fitted centre would be an extrapolation.
TRUNCATION_VISIBLE_FRACTION = 0.60
# ...but do not DISCARD on it. The visible fraction is a geometric estimate,
# made before the fit, of a quantity the fit measures directly — and it is
# measured from the half-maximum crossing on a flank that is partly outside
# the window, which is the noisiest place on the curve to measure anything.
# Discarding on it removes a component from the model, which changes the fit
# of every other component in the half-cycle; flagging it costs nothing and
# the post-fit test (`analyse.TRUNCATION_SIGMAS`) then answers the question
# properly, in the same units as everything else in the parameter table.
# Set True to restore 1.8.7's behaviour.
TRUNCATION_DROP = False

# Bands from `Module 1b` / `analyse` that a reference cycle may carry. A band
# outside this set — 'ANOMALOUS', 'unknown', 'too few records' — disqualifies
# a cycle from anchoring a dataset. 'too few records' is excluded deliberately:
# it does not mean the half-cycle was fine, it means we could not tell.
SOUND_BANDS = ("clean", "suspect")

# --- neighbour-informed seeding ------------------------------------------
# Detection is a threshold test on one half-cycle, so a peak that is genuinely
# present can fall below the prominence floor in a single cycle — noise, a
# slightly shallower feature, a rate step — and reappear in the next. Left
# alone, that cycle contributes a "disappeared" to the peak's history and a
# gap to its area trend, and the gap looks like degradation.
#
# So where a reference peak has no detected counterpart in a half-cycle that
# was otherwise fitted, a seed is placed at the position that peak occupied in
# the NEAREST cycle that did detect it. The fit then either finds something
# there or does not; either answer is informative, and neither is a gap.
#
# A component seeded this way is a DIFFERENT KIND OF NUMBER from one detected
# in the cycle it is reported for, and the parameter table says so:
# `is_inferred` is True and `reliable` is False, so it appears in the table and
# in the tracked history but never in a headline trend. An always-False
# provenance flag would be worse than none, because it reads as an assurance.
# --- a detection that finds this many peaks has not found peaks -----------
# Thirty-five components on a curve with four features is not a hard fitting
# problem, it is a detection failure — and left alone it is an EXPENSIVE one:
# every component adds four correlated parameters, and a half-cycle seeded
# that way took minutes to converge onto an answer that meant nothing. It
# happens when detection runs on an unsmoothed curve, so the guard also says
# what to check.
#
# The cap keeps the strongest peaks by prominence, which is the right ordering
# — a shoulder's placeholder prominence is 10% of its height, so genuine
# shoulders survive alongside their parents — and says how many it dropped.
MAX_PEAKS_PER_HALF_CYCLE = 12
INFER_MISSING_SEEDS = True
SEED_INFERENCE_TOLERANCE_MV = 80.0


# =============================================================================
# PORTED FROM 1.8.7 MODULE 3 — do not edit without a bit-identity regression
# =============================================================================


def _voltage_to_samples(
    span_mV: float,  # pylint: disable=invalid-name
    voltage: npt.ArrayLike,
) -> int:
    """
    Convert a span in millivolts to the approximate number of samples it covers.

    Parameters
    ----------
    span_mV : float
        The span in millivolts.
    voltage : npt.ArrayLike
        The voltage grid, in volts; its mean absolute step is the sample spacing.

    Returns
    -------
    int
        At least 1; 1 where the grid has fewer than two points or no spacing.
    """
    v = np.asarray(voltage, float)
    if v.size < 2:
        return 1
    avg_step = np.abs(np.diff(v)).mean()
    return max(1, round((span_mV / 1000.0) / avg_step)) if avg_step > 0 else 1


def _ensure_curve_maximum(
    peaks_df: pd.DataFrame | None,
    voltage: npt.ArrayLike | None,
    signal: npt.ArrayLike | None,
    *,
    min_distance_mV: float,  # pylint: disable=invalid-name
) -> pd.DataFrame | None:
    """
    Make sure the tallest point of a half-cycle's dQ/dV is in the peak table.

    ``find_peaks`` gates on WIDTH, and on a sharp two-phase material the real feature can fail that gate: LTO's
    delithiation peak is 22,505 tall and about 5 mV wide against a 5 mV minimum, so it was rejected outright. The
    second-derivative pass then picked up an inflection 3 mV away, a third the height, and THAT was reported as the
    dataset's discharge feature — fitted, tracked, and (being flagged a shoulder) excluded from every replicate
    statistic.

    1.9.0.18 tried to fix this by promoting any shoulder that was the tallest row IN THE PEAK TABLE. That was wrong twice
    over. A lone shoulder is trivially the tallest row in a one-row table, so it was always promoted; and it promoted the
    INFLECTION rather than finding the peak beside it, so the reported feature was still the wrong one — now mislabelled
    primary, with a prominence of 0, and admitted to the statistics it had rightly been excluded from.

    The rule here is the one that is true by construction: whatever else a half-cycle contains, the global maximum of
    |dQ/dV| is a feature of it. If no detected peak sits within ``min_distance_mV`` of that maximum, it is added, as a
    primary, with its prominence MEASURED. If the peak that does sit there is labelled a shoulder while the maximum is a
    true local maximum, it is moved onto the maximum and relabelled primary. Nothing else is relabelled and no threshold
    is loosened.

    Parameters
    ----------
    peaks_df : pd.DataFrame | None
        The detected peaks, with at least ``voltage`` and ``is_shoulder`` columns when not empty.
    voltage : npt.ArrayLike | None
        The voltage grid, in volts.
    signal : npt.ArrayLike | None
        |dQ/dV| on that grid.
    min_distance_mV : float
        A detected peak this close to the maximum already represents it.

    Returns
    -------
    pd.DataFrame | None
        The peak table, with the maximum added or its representative corrected; ``peaks_df`` itself where nothing
        changes, including where the maximum is at an edge (a truncation, not a peak) or is not a local maximum.
    """
    if voltage is None or signal is None:
        return peaks_df
    y = np.asarray(signal, float)
    v = np.asarray(voltage, float)
    if y.size < 3 or not np.isfinite(y).any():
        return peaks_df
    i = int(np.nanargmax(y))
    if i in {0, len(y) - 1}:
        return peaks_df  # an edge is a truncation, not a peak
    v_max = float(v[i])
    if peaks_df is not None and not peaks_df.empty:
        near = (peaks_df["voltage"] - v_max).abs() < min_distance_mV / 1000.0
        if bool(near.any()):
            # Already represented. If the representative is a SHOULDER but
            # the curve's maximum is a true local maximum, the label is the
            # thing that is wrong, so correct it — measured, not assumed.
            j = peaks_df.index[near][0]
            if bool(peaks_df.loc[j, "is_shoulder"]):
                prom = float(peak_prominences(y, [i])[0][0])
                if prom > 0:
                    peaks_df = peaks_df.copy()
                    peaks_df.loc[
                        j,
                        [
                            "voltage",
                            "height",
                            "prominence",
                            "is_shoulder",
                            "peak_index",
                        ],
                    ] = [v_max, float(y[i]), prom, False, i]
                    if "prominence_estimated" in peaks_df.columns:
                        peaks_df.loc[j, "prominence_estimated"] = False
            return peaks_df

    prom = float(peak_prominences(y, [i])[0][0])
    if prom <= 0:
        # Not a local maximum at all — a monotonic run or a flat top. Adding
        # it would be inventing a peak, which is the failure this whole
        # module is written against.
        return peaks_df
    row = dict.fromkeys(
        peaks_df.columns if peaks_df is not None and not peaks_df.empty else [], np.nan
    )
    row.update(
        voltage=v_max,
        height=float(y[i]),
        height_original=float(y[i]),
        prominence=prom,
        prominence_estimated=False,
        peak_index=i,
        is_shoulder=False,
        is_truncated=False,
        peaks_capped=False,
        width_V=np.nan,
        left_voltage=np.nan,
        right_voltage=np.nan,
    )
    if peaks_df is None or peaks_df.empty:
        out = pd.DataFrame([row])
    else:
        out = pd.concat([peaks_df, pd.DataFrame([row])], ignore_index=True)
    out["peak_id"] = range(1, len(out) + 1)
    return out.sort_values("voltage").reset_index(drop=True)


def _deduplicate_peaks(
    peaks_df: pd.DataFrame,
    min_separation_mV: float = 20,  # pylint: disable=invalid-name
    primary_min_separation_mV: float | None = None,  # pylint: disable=invalid-name
) -> pd.DataFrame:
    """
    Remove peaks closer than the separation rules allow after the detection passes are merged.

    When both ``find_peaks`` and the second-derivative pass detect the same physical feature at nearly identical
    voltages, this keeps the detection with higher prominence and drops the duplicate. Generalises to any system — LIB,
    NIB, or otherwise.

    ``primary_min_separation_mV`` is the rule applied when NEITHER peak is a shoulder: ``min_distance_mV``, the parameter
    that defines what counts as two distinct peaks in the first place. A peak from the scale-free rescue pass and one
    from the primary pass were once only compared at the 20 mV shoulder threshold; on P3 cell A cycle 10 Discharge that
    admitted a pair 24 mV apart whose heights differ 30-fold, which the fit could not resolve. Two primaries are held to
    exactly this separation, even below the shoulder threshold: taking the wider of the two rules hid a 6 mV doublet in
    LTO cell C cycle 1 charge. A shoulder legitimately sits close to its parent and keeps the narrow threshold.

    Parameters
    ----------
    peaks_df : pd.DataFrame
        The merged peaks, with ``voltage`` and ``prominence`` columns and optionally ``is_shoulder``.
    min_separation_mV : float
        Separation below which a pair involving a shoulder (or any pair, without ``is_shoulder``) is a duplicate.
    primary_min_separation_mV : float | None
        Separation below which two primaries are duplicates; ``min_separation_mV`` when None or 0.

    Returns
    -------
    pd.DataFrame
        The surviving peaks sorted by voltage and renumbered from 1; ``peaks_df`` itself when it has fewer than two
        rows.
    """
    if peaks_df.empty or len(peaks_df) < 2:
        return peaks_df

    df = peaks_df.sort_values("voltage").reset_index(drop=True)
    min_sep_v = min_separation_mV / 1000.0 + 1e-9  # float tolerance
    primary_sep_v = (
        (primary_min_separation_mV / 1000.0 + 1e-9)
        if primary_min_separation_mV
        else min_sep_v
    )

    def _sep(i: int, j: int) -> float:
        """
        Separation that rows ``i`` and ``j`` must keep.

        Parameters
        ----------
        i, j : int
            Row positions in the sorted table.

        Returns
        -------
        float
            The separation in volts.
        """
        # TWO PRIMARIES ARE SEPARATED BY `min_distance_mV`, FULL STOP.
        #
        # This was `max(min_sep_v, primary_sep_v)`, and the reasoning behind
        # it was sound while `min_distance_mV` was 30 mV on every profile:
        # a primary pair should not be held to the NARROW shoulder rule, so
        # take the wider of the two. The moment a profile asks for a
        # separation below the 20 mV shoulder threshold, the `max` silently
        # refuses it — two genuine primaries could not be closer than 20 mV
        # whatever the caller set.
        #
        # Measured cost, on the clearest data we own: LTO cell C cycle 1
        # charge is a visible doublet at 1.5815 V (15,200) and 1.5875 V
        # (11,183), 6 mV apart, with a valley at 4,985 between them. Both
        # passes find both peaks; `_ensure_curve_maximum` keeps both; and
        # this line then dropped the second at every `min_distance_mV` from
        # 30 mV down to 3 mV. One component was fitted across the pair, at
        # 77% of the data's height and with the asymmetry ratio driven to
        # 17.8 — a lineshape parameter standing in for a peak. That is the
        # doublet that has been invisible to the pipeline since 1.8.7.
        #
        # `min_sep_v` still governs any pair involving a shoulder, which is
        # what it was written for: a shoulder legitimately sits close to its
        # parent, and the 20 mV rule stops the second-derivative pass
        # re-reporting a feature the primary pass already has.
        if shoulder is not None and not (shoulder[i] or shoulder[j]):
            return primary_sep_v
        return min_sep_v

    volts = df["voltage"].to_numpy(float)
    prominence = df["prominence"].to_numpy(float)
    shoulder = (
        [bool(x) for x in df["is_shoulder"]] if "is_shoulder" in df.columns else None
    )
    keep = [True] * len(df)
    for i in range(len(df) - 1):
        if not keep[i]:
            continue
        for j in range(i + 1, len(df)):
            if not keep[j]:
                continue
            if volts[j] - volts[i] < _sep(i, j):
                # Too close — drop lower prominence
                if prominence[i] >= prominence[j]:
                    keep[j] = False
                else:
                    keep[i] = False
                    break
            elif volts[j] - volts[i] >= max(min_sep_v, primary_sep_v):
                # Past the WIDEST threshold any later pair could use, so
                # nothing further can be a duplicate of i. Breaking on the
                # pair's own threshold would skip a non-shoulder pair that
                # follows a nearer shoulder.
                break

    result = df[keep].reset_index(drop=True)
    result["peak_id"] = range(1, len(result) + 1)
    return result


def _assess_truncation(
    centre_v: float,
    left_v: float,
    right_v: float,
    data_v_min: float,
    data_v_max: float,
    visible_fraction_threshold: float,
    edge_tol_v: float = 0.002,
) -> tuple[bool, bool]:
    """
    Assess whether a peak is truncated by the edge of the voltage window.

    Uses half-width asymmetry: for a symmetric peak the full width would be twice the unclipped half-width, so the
    visible fraction is estimated as ``(left_hw + right_hw) / (2 * reference_hw)``, where ``reference_hw`` is the
    half-width on the unclipped side. A peak clipped on BOTH flanks has no measurable visible fraction; it is flagged
    truncated and kept, since certifying it as whole was the one case where the most severely truncated peak got the most
    confident label, and its fitted area is a lower bound.

    Parameters
    ----------
    centre_v : float
        Peak centre voltage.
    left_v : float
        Left half-maximum voltage (from ``peak_widths``).
    right_v : float
        Right half-maximum voltage (from ``peak_widths``).
    data_v_min : float
        Lowest voltage of the data.
    data_v_max : float
        Highest voltage of the data.
    visible_fraction_threshold : float
        Minimum visible fraction to retain the peak (e.g. 0.60).
    edge_tol_v : float
        Tolerance, in volts, for deciding whether a half-maximum is at the edge.

    Returns
    -------
    is_truncated : bool
        True if the peak is retained but flagged as truncated.
    drop : bool
        True if the peak should be discarded (less than the threshold visible).
    """
    left_hw = centre_v - left_v
    right_hw = right_v - centre_v
    near_upper = right_v >= data_v_max - edge_tol_v
    near_lower = left_v <= data_v_min + edge_tol_v
    if near_lower and near_upper:
        return True, False
    if near_lower == near_upper:
        return False, False
    # Clipped on one side: the other side's half-width is the reference.
    reference = left_hw if near_upper else right_hw
    visible = (left_hw + right_hw) / (2.0 * reference) if reference > 0 else 0.0
    if visible >= visible_fraction_threshold:
        return True, False  # truncated but usable
    return False, True  # discard


def _shoulder_sigma(neg_d2: npt.ArrayLike, i: int) -> float:
    """
    Measure a shoulder's width from the inflection points either side of it.

    ``peak_widths`` cannot help here: a shoulder is not a local maximum, so scipy never measured a width for it and
    detection left the value at zero. That zero was then printed in a results table beside measured widths, and (worse)
    it meant the fit had no starting width for the majority of components on a broad profile, where most reference peaks
    are shoulders.

    But the second derivative already knows. For a Gaussian of width sigma, d2 changes sign exactly at the inflection
    points, which sit at centre +/- sigma. ``neg_d2`` is positive across the top of a feature and goes negative outside
    it, so walking out from the candidate to the first sign change on each side measures 2*sigma directly. It is the
    same array the shoulder was found in, so nothing new is assumed.

    Parameters
    ----------
    neg_d2 : npt.ArrayLike
        The negated second derivative of the curve.
    i : int
        The shoulder's sample index.

    Returns
    -------
    float
        Sigma in samples (the caller converts to volts), or NaN if ``i`` is at an end or either crossing runs off the
        end of the curve.
    """
    d2 = np.asarray(neg_d2, float)
    n = d2.size
    if i <= 0 or i >= n - 1:
        return np.nan
    left = i
    while left > 0 and d2[left] > 0:
        left -= 1
    right = i
    while n - 1 > right and d2[right] > 0:
        right += 1
    if d2[left] > 0 or d2[right] > 0:
        return np.nan  # never crossed: the lobe runs off the window
    half = (right - left) / 2.0
    return half if half > 0 else np.nan


# THE SECOND-DERIVATIVE WINDOW, IN VOLTS RATHER THAN IN SAMPLES.
#
# `_flank_shoulders` smooths with `savgol_filter(signal, w, 3, deriv=2)` and
# `w` was `min(21, max(7, n // 5))` — a count of SAMPLES, fixed, whatever the
# bin width or the chemistry. At the bin widths this build actually produces
# that window spans:
#
#     LTO   327 bins at 2.41 mV  ->  21 samples =  51 mV, against a  10 mV FWHM
#     NNM   334 bins at 6.33 mV  ->  21 samples = 133 mV, against a  70 mV FWHM
#     NMC   205 bins at 6.82 mV  ->  21 samples = 143 mV, against a 200 mV FWHM
#
# So it is five times the feature on LTO, twice on NNM, and about right on
# NMC — which is the one chemistry it was never a problem for. A cubic fitted
# over five times a peak's width cannot see structure on that peak's flank;
# that is the whole complaint behind item 38.
#
# The scale that matters is the FEATURE's, not the curve's and not the grid's,
# and detection already knows it: `peak_widths` measured every primary before
# this function is called. The window is set from the NARROWEST primary,
# because a window wide enough to blur the sharpest feature present will blur
# everything narrower than it too, and a shoulder is by definition narrower
# than its parent.
#
# `SHOULDER_D2_WINDOW_FRACTION` is the fraction of that width the window
# spans. Half of it is the natural choice: a Savitzky-Golay cubic reproduces a
# curve faithfully over a span where the curve is close to cubic, and half a
# peak width is about where that holds. The result is flat over 0.25-1.0 on
# every chemistry, so the exact value is not doing the work — the clamp is.
#
# WHAT IT RECOVERS. NNM's 3.15 V discharge shoulder, the labelled true
# positive, detected in 30 half-cycles of 30 (cell A) and 28 of 30 (cell C)
# at every floor from 7 to 13 samples, against 18 and 19 under the old rule.
# In the pipeline that feature's coherence goes from 18 pairs and a split
# reference set to 125 pairs and a single one — see the note in
# `Ratatosk_1_9_0_61`. LTO is bit-for-bit unchanged: it produces no shoulder
# candidates at any window.
#
# WHY THE FLOOR IS 11 AND NOT 7. Differentiating over a shorter span passes
# more noise, and the synthetic ground truth is where that shows. Failures on
# `tests/test_synthetic_recovery.py`, and the time it takes:
#
#     floor        failures    total time    NNM shoulder (A / C)
#     old rule         9          75 s          18/30, 19/30
#     13              12         254 s          30/30, 28/30
#     11              12         189 s          30/30, 28/30
#      7              15         721 s          30/30, 28/30
#
# At 7 samples the 1.0%-noise scenario alone goes from 34 s and 3 failures to
# 575 s and 7, fitting nine components where the truth has four: the window is
# short enough to differentiate the noise. 11 keeps the whole real-data gain,
# costs three synthetic failures rather than six, and halves the time penalty.
# The existing noise floor cannot help here — it tests prominence against the
# noise of the SIGNAL, and what degrades is the prominence in the second
# DERIVATIVE. A d2-referenced floor is what would let this go narrower, and
# is the next thing to build rather than a reason to hold the window wide.
#
# The clamps can only ever NARROW the window relative to the old rule.
SHOULDER_D2_WINDOW_FRACTION = 0.5
SHOULDER_D2_WINDOW_MIN = 11
SHOULDER_D2_WINDOW_MAX = 21


def _d2_window(signal: npt.ArrayLike, peak_indices: Iterable[int], n: int) -> int:
    """
    Choose the odd sample count for the shoulder second derivative.

    Scaled to the narrowest primary's measured width (``SHOULDER_D2_WINDOW_FRACTION`` of it), clamped to
    ``SHOULDER_D2_WINDOW_MIN``..``SHOULDER_D2_WINDOW_MAX`` and made odd. Falls back to the old sample-count rule,
    ``n // 5`` clamped, when no width can be measured.

    Parameters
    ----------
    signal : npt.ArrayLike
        The curve.
    peak_indices : Iterable[int]
        Sample indices of the primary peaks.
    n : int
        Number of samples, for the fallback rule.

    Returns
    -------
    int
        The window length, odd.
    """
    w_old = min(SHOULDER_D2_WINDOW_MAX, max(SHOULDER_D2_WINDOW_MIN, n // 5))
    w = w_old
    try:
        idx = np.asarray(sorted(int(i) for i in peak_indices), dtype=int)
        if idx.size:
            widths = peak_widths(np.asarray(signal, float), idx, rel_height=0.5)[0]
            widths = widths[np.isfinite(widths) & (widths > 0)]
            if widths.size:
                w = round(SHOULDER_D2_WINDOW_FRACTION * float(np.min(widths)))
    except ValueError, TypeError:
        w = w_old
    w = int(min(SHOULDER_D2_WINDOW_MAX, max(SHOULDER_D2_WINDOW_MIN, w)))
    if w % 2 == 0:
        w += 1
    return min(
        w,
        (
            SHOULDER_D2_WINDOW_MAX
            if SHOULDER_D2_WINDOW_MAX % 2
            else SHOULDER_D2_WINDOW_MAX - 1
        ),
    )


def _flank_shoulders(
    voltage: npt.ArrayLike,
    signal: npt.ArrayLike,
    peak_indices: Sequence[int],
    *,
    min_separation_mV: float = SHOULDER_MIN_SEPARATION_MV,  # pylint: disable=invalid-name
    height_fraction: float = SHOULDER_HEIGHT_FRACTION,
    d2_prominence_fraction: float = SHOULDER_D2_PROMINENCE_FRACTION,
    parent_share_min: float = SHOULDER_PARENT_SHARE_MIN,
    v_min_edge: float = -np.inf,
    v_max_edge: float = np.inf,
) -> list[tuple[int, float]]:
    """
    Find shoulders ON THE FLANKS OF PRIMARY PEAKS, judged locally.

    The primaries are found first. For each one, each flank is walked out to the trough separating it from its neighbour
    (or to the window edge), and the search for a shoulder happens INSIDE that span, against that span's own baseline and
    that peak's own height.

    This replaces a global pass that had three faults, all of which follow from asking the question of the whole curve
    at once:

    1. It placed shoulders IN VALLEYS. A trough is a maximum of the negative second derivative just as a shoulder is,
       so the trough between two peaks was detected in most cycles of the NNM triplicate, and being at the same voltage
       every cycle it scored as highly "persistent". Here a candidate must lie strictly between a primary and its
       trough, at least ``min_separation_mV`` from both, so the trough is not a candidate at all.
    2. BOTH GATES WERE GLOBAL: the height floor was a fraction of the TALLEST peak in the curve and the d2 prominence
       was scaled to the whole curve's d2 range, so a clear shoulder on a small feature was judged against a peak seven
       times taller. Both gates are now measured against the parent peak: its height above its own local baseline, and
       the d2 range within its own flank.
    3. A REAL FEATURE FLICKERED between primary, shoulder and absent across cycles, because its prominence sat near two
       global thresholds and crossed them when a DIFFERENT peak grew. A local gate moves with its own parent.

    A fourth global gate — a noise floor scaled to the whole curve's d2 range — had all three faults over again and is
    replaced by ``parent_share_min``, which asks whether the PARENT is a feature or a bump on a flat tail.

    Parameters
    ----------
    voltage : npt.ArrayLike
        The voltage grid, in volts.
    signal : npt.ArrayLike
        The oriented dQ/dV on that grid (peaks positive).
    peak_indices : Sequence[int]
        Sample indices of the primary peaks.
    min_separation_mV : float
        Least distance of a shoulder from its parent and from the flank's ends.
    height_fraction : float
        Least height of a shoulder above the flank's baseline, as a fraction of the parent's.
    d2_prominence_fraction : float
        Least prominence in the negated second derivative, as a fraction of its range over the flank.
    parent_share_min : float
        Least height of the parent above the flank's baseline, as a fraction of the curve's range.
    v_min_edge : float
        Shoulders below this voltage are ignored.
    v_max_edge : float
        Shoulders above this voltage are ignored.

    Returns
    -------
    list[tuple[int, float]]
        ``(index, sigma)`` for each shoulder in index order: its position, and a width in samples MEASURED FROM THE SAME
        CONSTRUCTION that found it (see ``_shoulder_sigma``), or NaN where that could not be measured. Empty for a curve
        shorter than 20 samples or without primaries.
    """
    out: list[tuple[int, float]] = []
    v = np.asarray(voltage, float)
    y = np.asarray(signal, float)
    n = y.size
    if n < 20 or len(peak_indices) == 0:
        return out
    pk = np.asarray(sorted(int(i) for i in peak_indices), dtype=int)
    min_sep = max(3, _voltage_to_samples(min_separation_mV, v))

    v_step = float(np.mean(np.abs(np.diff(v))))
    w = _d2_window(y, peak_indices, n)
    try:
        neg_d2 = -savgol_filter(y, w, 3, deriv=2, delta=v_step)
    except ValueError:
        return out  # the window is longer than the curve
    curve_range = float(np.nanmax(y) - np.nanmin(y))

    # The trough between each adjacent pair of primaries, and the window
    # ends outside the outermost pair. These are the flank boundaries.
    bounds = [0]
    for a, b in itertools.pairwise(pk):
        bounds.append(int(a + np.argmin(y[a : b + 1])) if b > a else int(a))
    bounds.append(n - 1)

    for i, p in enumerate(pk):
        left_edge, right_edge = bounds[i], bounds[i + 1]
        for lo, hi in ((left_edge, p), (p, right_edge)):
            if hi - lo < 2 * min_sep + 3:
                continue
            span = slice(lo, hi + 1)
            # The parent's height above the baseline of THIS flank — the
            # trough (or window edge) the flank runs down to.
            base = float(min(y[lo], y[hi]))
            local_height = float(y[p]) - base
            if not np.isfinite(local_height) or local_height <= 0:
                continue
            # IS THE PARENT A FEATURE? The local gates below say whether a
            # candidate matters to its parent; this says whether the parent
            # is worth having shoulders on. Without it, a flat tail whose
            # parent is barely a rise admits every ripple — the local gates'
            # own failure mode. Asked of the parent, not of the candidate,
            # and once per flank rather than once per candidate.
            if curve_range > 0 and local_height / curve_range < parent_share_min:
                continue
            seg = neg_d2[span]
            seg_range = float(np.nanmax(seg) - np.nanmin(seg))
            if not np.isfinite(seg_range) or seg_range <= 0:
                continue
            cand, _props = find_peaks(
                seg, prominence=d2_prominence_fraction * seg_range, distance=min_sep
            )
            for c in cand:
                idx = int(lo + c)
                # ON THE FLANK, not at either end of it: away from the
                # parent, and away from the trough. This is the check whose
                # absence put markers in valleys.
                if abs(idx - p) < min_sep:
                    continue
                if min(abs(idx - left_edge), abs(idx - right_edge)) < min_sep:
                    continue
                if not lo < idx < hi:
                    continue
                if v[idx] < v_min_edge or v[idx] > v_max_edge:
                    continue
                # LOCAL height gate: a fraction of the parent's own rise,
                # measured from this flank's own baseline.
                if (float(y[idx]) - base) < height_fraction * local_height:
                    continue
                # And it must sit on the descending side: the curve at the
                # candidate is below the parent and above the flank's foot.
                if not base <= y[idx] <= y[p]:
                    continue
                out.append((idx, _shoulder_sigma(neg_d2, idx)))
    _seen, _uniq = set(), []
    for _i, _sg in sorted(out):
        if _i not in _seen:
            _seen.add(_i)
            _uniq.append((_i, _sg))
    return _uniq


def detect_peaks_single(
    voltage: npt.ArrayLike,
    dqdv: npt.ArrayLike,
    orientation: float | None = None,
    prominence_fraction: float = DEFAULT_PROMINENCE_FRACTION,
    min_distance_mV: float = DEFAULT_MIN_DISTANCE_MV,  # pylint: disable=invalid-name
    min_width_mV: float = DEFAULT_MIN_WIDTH_MV,  # pylint: disable=invalid-name
    shoulder_detection: bool = SHOULDER_DETECTION,
    shoulder_min_separation_mV: float = SHOULDER_MIN_SEPARATION_MV,  # pylint: disable=invalid-name
    shoulder_height_fraction: float = SHOULDER_HEIGHT_FRACTION,
    shoulder_d2_prominence_fraction: float = SHOULDER_D2_PROMINENCE_FRACTION,
    edge_exclusion_mV: float = EDGE_EXCLUSION_MV,  # pylint: disable=invalid-name
    truncation_visible_fraction: float = TRUNCATION_VISIBLE_FRACTION,
    local_prominence: bool = LOCAL_PROMINENCE,
    local_prominence_fraction: float = LOCAL_PROMINENCE_FRACTION,
    min_height_fraction: float = MIN_HEIGHT_FRACTION,
) -> pd.DataFrame:
    """
    Detect the peaks of a single half-cycle's dQ/dV, with shoulders, deduplication and truncation handling.

    The curve is oriented by the sign of its own area (the net charge passed), not by its step label. Primaries come
    from ``find_peaks`` on a fraction of the curve's range, rescued where a feature is prominent relative to its own
    height (``local_prominence``); shoulders come from the flanks of those primaries (``_flank_shoulders``). Peaks near
    the voltage window edge are assessed by half-width asymmetry and flagged ``is_truncated``. The tallest point of the
    curve is always a peak (``_ensure_curve_maximum``), duplicates are removed, candidates indistinguishable from noise
    are dropped (``NOISE_FLOOR``) and at most ``MAX_PEAKS_PER_HALF_CYCLE`` are kept, the most prominent.

    Parameters
    ----------
    voltage : npt.ArrayLike
        The voltage grid, in volts.
    dqdv : npt.ArrayLike
        The dQ/dV on that grid.
    orientation : float | None
        Positive to take peaks of ``dqdv`` as they are, negative to negate it first; measured from the curve when None.
    prominence_fraction : float
        Least prominence of a primary, as a fraction of the curve's range.
    min_distance_mV : float
        Least separation of two primaries.
    min_width_mV : float
        Least width of a primary.
    shoulder_detection : bool
        Whether to look for shoulders at all.
    shoulder_min_separation_mV : float
        Least separation of a shoulder from its parent, from the flank's ends, and from any peak it is deduplicated
        against.
    shoulder_height_fraction : float
        Least height of a shoulder, as a fraction of its parent's (see ``_flank_shoulders``).
    shoulder_d2_prominence_fraction : float
        Least second-derivative prominence of a shoulder (see ``_flank_shoulders``).
    edge_exclusion_mV : float
        Shoulders within this distance of either end of the window are ignored.
    truncation_visible_fraction : float
        Least visible fraction of an edge peak not to be counted as mostly missing (see ``_assess_truncation``).
    local_prominence : bool
        Whether to run the scale-free rescue pass.
    local_prominence_fraction : float
        Least prominence of a rescued peak, as a fraction of its own height.
    min_height_fraction : float
        Least height of a rescued peak, as a fraction of the curve's maximum.

    Returns
    -------
    pd.DataFrame
        One row per peak, sorted by voltage and numbered from 1, with columns ``peak_id``, ``voltage``, ``height`` (of
        the oriented curve), ``height_original`` (of ``dqdv``), ``prominence``, ``prominence_estimated``, ``width_V``,
        ``left_voltage``, ``right_voltage``, ``peak_index``, ``is_shoulder``, ``is_truncated`` and ``peaks_capped``.
        Empty for a curve shorter than 10 samples or with no range.
    """
    voltage = np.asarray(voltage, float)
    dqdv = np.asarray(dqdv, float)
    if voltage.size < 10:
        return pd.DataFrame()

    # 1.8.7 wrote `-dqdv if step == 'Discharge' else dqdv`, taking the sign
    # of the lobe FROM THE LABEL. That is the same class of assumption that
    # flagged all 64 LTO half-cycles anomalous in Module 1b.
    #
    # It is not, however, the label's DIRECTION that matters here — using
    # `Dataset.step_direction` in its place inverts every LTO half-cycle and
    # moves the 1.53 V peak by 30-40 mV, because for a negative electrode the
    # useful half-cycle is the one where the cell voltage FALLS, and
    # `io._apply_electrode_convention` has already negated dQ/dV to suit.
    # After that convention, label, direction and sign of dQ/dV no longer
    # agree, and only one of the three is a property of the curve.
    #
    # So measure the curve. The signed area under dQ/dV over the half-cycle is
    # the net charge passed: large, unambiguous, and independent of every
    # label and convention upstream. Orienting on it reproduces 1.8.7 exactly
    # wherever 1.8.7's label was right — verified on all 246 fitted P3 cell A
    # half-cycles and all 19 LTO cell A half-cycles — and is right where a
    # label would not have been. `orientation` overrides it for a caller who
    # knows better; nothing in the pipeline passes one.
    if orientation is None:
        m = np.isfinite(voltage) & np.isfinite(dqdv)
        area = (
            float(trapezoid(dqdv[m], voltage[m]))
            if m.sum() > 1
            else float(np.nansum(dqdv))
        )
        orientation = 1.0 if area >= 0 else -1.0
    signal = dqdv.copy() if orientation > 0 else -dqdv
    # NaN-safe. `dqdv` comes from a to_numeric(errors="coerce"), so one NaN
    # made signal_range NaN, `NaN <= 0` False, and every find_peaks
    # prominence comparison silently False — zero peaks from a clean curve.
    signal_range = float(np.nanmax(signal) - np.nanmin(signal))
    if not np.isfinite(signal_range) or signal_range <= 0:
        return pd.DataFrame()

    data_v_min = voltage.min()
    data_v_max = voltage.max()
    v_min_edge = data_v_min + edge_exclusion_mV / 1000.0
    v_max_edge = data_v_max - edge_exclusion_mV / 1000.0
    min_dist_s = _voltage_to_samples(min_distance_mV, voltage)
    min_width_s = _voltage_to_samples(min_width_mV, voltage)

    # === PASS 1: Standard find_peaks ===
    peak_indices, properties = find_peaks(
        signal,
        prominence=prominence_fraction * signal_range,
        distance=min_dist_s,
        width=min_width_s,
    )

    # === PASS 1b: scale-free rescue ===
    # Everything find_peaks can see, then kept on two RATIOS rather than on a
    # fraction of a range one feature may dominate. See LOCAL_PROMINENCE_FRACTION.
    if local_prominence:
        # `prominence=0` asks find_peaks for EVERY local maximum, which on a
        # histogram curve includes single-bin spikes whose width at half
        # prominence is zero — and SciPy warns once per call about it. That is
        # a warning about the sweep's own design, not about the data: the
        # rescue pass exists precisely to look at maxima the first pass
        # rejected, and it then keeps them on two ratios rather than on width.
        # Eleven identical `PeakPropertyWarning: some peaks have a width of 0`
        # lines per dataset, each carrying an ipykernel temp path, buried the
        # profile block they were printed in the middle of. Silenced HERE, at
        # the one call that provokes it, rather than globally — and the fact it
        # was reporting is not lost: `width_undersampled` in the parameter
        # table is the same statement, measured, per component.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="some peaks have a width of 0")
            warnings.filterwarnings("ignore", category=PeakPropertyWarning)
            _all_idx, _all_props = find_peaks(
                signal, prominence=0, distance=min_dist_s, width=min_width_s
            )
        if len(_all_idx):
            _hmax = float(np.nanmax(signal))
            _keep = []
            for _i, _p in zip(_all_idx, _all_props["prominences"], strict=True):
                if _i in peak_indices:
                    continue
                _h = float(signal[_i])
                if _h <= 0 or _hmax <= 0:
                    continue
                if (
                    _p >= local_prominence_fraction * _h
                    and _h >= min_height_fraction * _hmax
                ):
                    _keep.append((_i, _p))
            if _keep:
                _ki = np.array([k[0] for k in _keep])
                _kp = np.array([k[1] for k in _keep])
                _order = np.argsort(np.concatenate([peak_indices, _ki]))
                peak_indices = np.concatenate([peak_indices, _ki])[_order]
                properties = {
                    "prominences": np.concatenate([properties["prominences"], _kp])[
                        _order
                    ]
                }

    # Edge handling (primary pass): genuine local maxima near the window
    # limits are NOT dropped here. They flow into the truncation assessment
    # below, which keeps a fully or sufficiently visible peak (flagging
    # is_truncated only where a flank is actually clipped) and discards a
    # peak only when less than truncation_visible_fraction of it is visible.
    # This stops the hard edge cut from discarding real near-limit features
    # before the truncation logic can judge them. The shoulder pass below
    # keeps its edge guard, since second-derivative detection is noise-prone
    # at the scan reversal.
    # (To reinstate a small primary guard against scan-reversal noise, drop
    #  peaks here whose voltage is within a few mV of data_v_min/data_v_max.)

    # === PASS 2: Second-derivative shoulder detection ===
    # Shoulders, found on the flanks of the primaries just detected, judged
    # against each primary's own height and its own flank. See
    # `_flank_shoulders` for the three faults of the global pass this
    # replaced.
    shoulder_indices = []
    shoulder_sigma_v: dict[int, float] = {}
    if shoulder_detection:
        _pairs = _flank_shoulders(
            voltage,
            signal,
            [int(i) for i in peak_indices],
            min_separation_mV=shoulder_min_separation_mV,
            height_fraction=shoulder_height_fraction,
            d2_prominence_fraction=shoulder_d2_prominence_fraction,
            v_min_edge=v_min_edge,
            v_max_edge=v_max_edge,
        )
        shoulder_indices = [i for i, _ in _pairs]
        # sigma is measured in SAMPLES by `_shoulder_sigma`; convert here,
        # where the voltage axis is in scope.
        _vstep = (
            float(np.mean(np.abs(np.diff(voltage)))) if len(voltage) > 1 else np.nan
        )
        shoulder_sigma_v = {
            i: (sg * _vstep if np.isfinite(sg) else np.nan) for i, sg in _pairs
        }
        # A shoulder that coincides with a primary is not a second feature.
        if len(peak_indices):
            shoulder_indices = [
                i
                for i in shoulder_indices
                if np.min(np.abs(i - np.asarray(peak_indices)))
                >= max(3, _voltage_to_samples(shoulder_min_separation_mV, voltage))
            ]

    # === MERGE ===
    all_indices = sorted(set(list(peak_indices) + shoulder_indices))
    if len(all_indices) == 0:
        # THE CURVE'S OWN MAXIMUM IS NOT NOTHING. `_ensure_curve_maximum`
        # further down is the safety net for a half-cycle whose tallest
        # feature the primary pass rejected, but this early return jumped
        # over it, so a half-cycle that found nothing returned an empty
        # table instead of its own biggest peak.
        #
        # It was invisible because a second accident covered it. On LTO the
        # discharge peak at 1.5795 V carries the ENTIRE signal range
        # (prominence 23,110 of a 23,110 range) and is 2.6 mV wide — below
        # `min_width_mV = 5`, which the sharp profile sets — so the primary
        # pass has always rejected it. The old GLOBAL shoulder pass then
        # found it on the second derivative, and `_ensure_curve_maximum`
        # promoted it back to a primary. Two bugs cancelling: LTO's single
        # most important feature reached the table only because a shoulder
        # pass that was looking for something else happened to trip over it,
        # and it arrived with a fabricated width of 0.0 mV.
        #
        # Replacing the shoulder pass with one that hangs off the primaries
        # removed the accident and exposed the fault. The net is now reached
        # on this path too, so the behaviour no longer depends on it.
        #
        # THE UNDERLYING FAULT IS STILL THERE and is recorded in the audit
        # note: a minimum-width filter that rejects a peak carrying the whole
        # curve is wrong, and `min_width_mV` wants measuring on the sharp
        # profile rather than adjusting on a hunch.
        _rescued = _ensure_curve_maximum(
            pd.DataFrame(), voltage, signal, min_distance_mV=min_distance_mV
        )
        if _rescued is None or len(_rescued) == 0:
            return pd.DataFrame()
        return _rescued

    all_indices = np.array(all_indices)

    # Widths
    try:
        # `import warnings` used to sit HERE, inside the function body, which
        # made `warnings` a local name for the whole of `detect_peaks_single`
        # — so the module-level import could not be used anywhere earlier in
        # it. The module imports it now; this line was the only reason it
        # could not.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wr = peak_widths(signal, all_indices, rel_height=0.5)
        left_v_arr = np.interp(wr[2], np.arange(len(voltage)), voltage)
        right_v_arr = np.interp(wr[3], np.arange(len(voltage)), voltage)
        width_v = right_v_arr - left_v_arr
    except ValueError:
        width_v = np.full(len(all_indices), 0.05)
        left_v_arr = voltage[all_indices] - 0.025
        right_v_arr = voltage[all_indices] + 0.025

    # A SHOULDER'S WIDTH, FROM ITS INFLECTION POINTS.
    # `peak_widths` returns 0 for a shoulder because scipy never saw it as a
    # maximum. That zero was printed in the reference-peak table beside
    # measured widths, and it left the fit with no starting width for the
    # majority of components on a broad profile — where most reference peaks
    # ARE shoulders. `_shoulder_sigma` measures it from the second
    # derivative's own sign changes, which sit at centre +/- sigma for a
    # Gaussian; FWHM = 2*sigma for the pseudo-Voigt this pipeline fits.
    if shoulder_sigma_v:
        width_v = np.asarray(width_v, float).copy()
        for _k, _ix in enumerate(all_indices):
            _sg = shoulder_sigma_v.get(int(_ix), np.nan)
            if (
                np.isfinite(_sg)
                and _sg > 0
                and not (np.isfinite(width_v[_k]) and width_v[_k] > 0)
            ):
                width_v[_k] = 2.0 * _sg
                left_v_arr[_k] = voltage[_ix] - _sg
                right_v_arr[_k] = voltage[_ix] + _sg

    # Prominence array
    # A shoulder has no measured prominence — find_peaks never saw it as a
    # maximum. The placeholder below is what ranks it in deduplication, so
    # it is kept, but `prominence_estimated` says which values are real.
    prom_array, prom_estimated = [], []
    for p in all_indices:
        if p in peak_indices:
            prom_array.append(properties["prominences"][list(peak_indices).index(p)])
            prom_estimated.append(False)
        else:
            prom_array.append(signal[p] * 0.1)
            prom_estimated.append(True)

    is_shoulder = [p in shoulder_indices for p in all_indices]

    # === TRUNCATION ASSESSMENT ===
    # Every clipped peak is FLAGGED and kept — see TRUNCATION_DROP. A peak
    # below the visible-fraction threshold is flagged truncated too, because
    # "we could not measure how much of it is here" is a stronger reason to
    # doubt its area than "we measured, and most of it is".
    is_truncated_list = []
    drop_list = []
    for k, idx in enumerate(all_indices):
        centre_v = voltage[idx]
        truncated, drop = _assess_truncation(
            centre_v,
            left_v_arr[k],
            right_v_arr[k],
            data_v_min,
            data_v_max,
            truncation_visible_fraction,
        )
        is_truncated_list.append(bool(truncated or (drop and not TRUNCATION_DROP)))
        drop_list.append(bool(drop and TRUNCATION_DROP))

    # Filter: keep non-dropped peaks
    keep_mask = np.array([not d for d in drop_list])
    if not keep_mask.any():
        return pd.DataFrame()

    all_indices = all_indices[keep_mask]
    left_v_arr = left_v_arr[keep_mask]
    right_v_arr = right_v_arr[keep_mask]
    width_v = width_v[keep_mask]
    prom_array = [p for p, k in zip(prom_array, keep_mask, strict=True) if k]
    prom_estimated = [e for e, k in zip(prom_estimated, keep_mask, strict=True) if k]
    is_shoulder = [s for s, k in zip(is_shoulder, keep_mask, strict=True) if k]
    is_truncated_list = [
        t for t, k in zip(is_truncated_list, keep_mask, strict=True) if k
    ]

    peaks_df = pd.DataFrame(
        {
            "peak_id": range(1, len(all_indices) + 1),
            "voltage": voltage[all_indices],
            "height": signal[all_indices],
            "height_original": dqdv[all_indices],
            "prominence": prom_array,
            # False = measured by find_peaks; True = a shoulder's placeholder,
            # 10% of its height, kept only so shoulders can be ranked.
            "prominence_estimated": prom_estimated,
            "width_V": width_v,
            "left_voltage": left_v_arr,
            "right_voltage": right_v_arr,
            "peak_index": all_indices,
            "is_shoulder": is_shoulder,
            "is_truncated": is_truncated_list,
        }
    )

    peaks_df = peaks_df.sort_values("voltage").reset_index(drop=True)
    peaks_df["peak_id"] = range(1, len(peaks_df) + 1)

    # A SHOULDER THAT IS THE TALLEST FEATURE HAS NO PARENT. Done before
    # deduplication, because the fabricated shoulder prominence is what ranks
    # a peak there, and a promoted peak's remeasured prominence is the number
    # that should decide.
    with_maximum = _ensure_curve_maximum(
        peaks_df, voltage, signal, min_distance_mV=min_distance_mV
    )
    if with_maximum is not None:
        peaks_df = with_maximum

    # === DEDUPLICATION ===
    peaks_df = _deduplicate_peaks(
        peaks_df, shoulder_min_separation_mV, primary_min_separation_mV=min_distance_mV
    )

    # === THE NOISE FLOOR ===
    # After deduplication, so a candidate is judged once and in its final
    # form, and never applied to the curve's own maximum — `signal` has one
    # largest value and it is a feature by construction. See NOISE_FLOOR.
    if NOISE_FLOOR and len(peaks_df) > 1:
        _h = peaks_df["height"].to_numpy(float)
        _hmax = float(np.nanmax(np.abs(_h))) if _h.size else 0.0
        _tallest = int(np.argmax(np.abs(_h))) if _h.size else -1
        _keep, _why = [], []
        for _k in range(len(peaks_df)):
            if _k == _tallest or _hmax <= 0:
                _keep.append(True)
                _why.append(np.nan)
                continue
            _sd = local_noise(signal, int(peaks_df["peak_index"].iloc[_k]))
            _pr = float(peaks_df["prominence"].iloc[_k])
            _snr = (_pr / _sd) if (np.isfinite(_sd) and _sd > 0) else np.inf
            _share = abs(float(_h[_k])) / _hmax
            _keep.append(not (_snr < NOISE_SNR_MIN and _share < NOISE_SHARE_MIN))
            _why.append(_snr)
        if not all(_keep):
            peaks_df = peaks_df[np.array(_keep)].reset_index(drop=True)
            peaks_df["peak_id"] = range(1, len(peaks_df) + 1)

    if len(peaks_df) > MAX_PEAKS_PER_HALF_CYCLE:
        peaks_df = peaks_df.nlargest(MAX_PEAKS_PER_HALF_CYCLE, "prominence")
        peaks_df = peaks_df.sort_values("voltage").reset_index(drop=True)
        peaks_df["peak_id"] = range(1, len(peaks_df) + 1)
        peaks_df["peaks_capped"] = True
    else:
        peaks_df["peaks_capped"] = False

    return peaks_df


# =============================================================================
# NEW IN 1.9.0
# =============================================================================


class DetectSpec:
    """
    The detection parameters as a value object.

    Same rationale as ``fitting.FitSpec``: no reference to a dataset, a notebook global or a file, so it can be
    constructed in a test, written into a run manifest, and compared between runs. The defaults are 1.8.7's. Each
    parameter is the argument of the same name to ``detect_peaks_single``.

    Parameters
    ----------
    prominence_fraction : float
        Least prominence of a primary, as a fraction of the curve's range.
    min_distance_mV : float
        Least separation of two primaries.
    min_width_mV : float
        Least width of a primary.
    shoulder_detection : bool
        Whether to look for shoulders.
    shoulder_min_separation_mV : float
        Least separation of a shoulder from its parent and from the flank's ends.
    shoulder_height_fraction : float
        Least height of a shoulder, as a fraction of its parent's.
    shoulder_d2_prominence_fraction : float
        Least second-derivative prominence of a shoulder.
    edge_exclusion_mV : float
        Shoulders within this distance of either end of the window are ignored.
    truncation_visible_fraction : float
        Least visible fraction of an edge peak not to be counted as mostly missing.
    """

    # The unit-suffixed names are the arguments of detect_peaks_single and the keys of every run manifest.
    # pylint: disable=invalid-name

    __slots__ = (
        "edge_exclusion_mV",
        "min_distance_mV",
        "min_width_mV",
        "prominence_fraction",
        "shoulder_d2_prominence_fraction",
        "shoulder_detection",
        "shoulder_height_fraction",
        "shoulder_min_separation_mV",
        "truncation_visible_fraction",
    )

    def __init__(
        self,
        prominence_fraction: float = DEFAULT_PROMINENCE_FRACTION,
        min_distance_mV: float = DEFAULT_MIN_DISTANCE_MV,
        min_width_mV: float = DEFAULT_MIN_WIDTH_MV,
        shoulder_detection: bool = SHOULDER_DETECTION,
        shoulder_min_separation_mV: float = SHOULDER_MIN_SEPARATION_MV,
        shoulder_height_fraction: float = SHOULDER_HEIGHT_FRACTION,
        shoulder_d2_prominence_fraction: float = SHOULDER_D2_PROMINENCE_FRACTION,
        edge_exclusion_mV: float = EDGE_EXCLUSION_MV,
        truncation_visible_fraction: float = TRUNCATION_VISIBLE_FRACTION,
    ) -> None:
        """
        Initialise the spec, coercing each parameter to its type.

        Parameters
        ----------
        prominence_fraction : float
            Least prominence of a primary, as a fraction of the curve's range.
        min_distance_mV : float
            Least separation of two primaries.
        min_width_mV : float
            Least width of a primary.
        shoulder_detection : bool
            Whether to look for shoulders.
        shoulder_min_separation_mV : float
            Least separation of a shoulder from its parent and from the flank's ends.
        shoulder_height_fraction : float
            Least height of a shoulder, as a fraction of its parent's.
        shoulder_d2_prominence_fraction : float
            Least second-derivative prominence of a shoulder.
        edge_exclusion_mV : float
            Shoulders within this distance of either end of the window are ignored.
        truncation_visible_fraction : float
            Least visible fraction of an edge peak not to be counted as mostly missing.
        """
        self.prominence_fraction = float(prominence_fraction)
        self.min_distance_mV = float(min_distance_mV)
        self.min_width_mV = float(min_width_mV)
        self.shoulder_detection = bool(shoulder_detection)
        self.shoulder_min_separation_mV = float(shoulder_min_separation_mV)
        self.shoulder_height_fraction = float(shoulder_height_fraction)
        self.shoulder_d2_prominence_fraction = float(shoulder_d2_prominence_fraction)
        self.edge_exclusion_mV = float(edge_exclusion_mV)
        self.truncation_visible_fraction = float(truncation_visible_fraction)

    def replace(self, **kw: Any) -> DetectSpec:
        """
        Copy the spec with some parameters changed.

        Parameters
        ----------
        **kw : Any
            Parameters to change, by name.

        Returns
        -------
        DetectSpec
            The new spec; this one is unchanged.
        """
        merged: dict[str, Any] = {**self.as_dict(), **kw}
        return DetectSpec(**merged)

    def as_dict(self) -> dict[str, Any]:
        """
        Give the parameters by name.

        Returns
        -------
        dict[str, Any]
            Every parameter, keyed by its argument name; floats, and a bool for ``shoulder_detection``.
        """
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self) -> str:
        """
        Summarise the spec in one line.

        Returns
        -------
        str
            The prominence fraction, primary separation, shoulder switch and visible-fraction threshold.
        """
        return (
            f"DetectSpec(prom={self.prominence_fraction}, "
            f"dist={self.min_distance_mV:.0f} mV, "
            f"shoulders={self.shoulder_detection}, "
            f"visible>={self.truncation_visible_fraction:.0%})"
        )


@dataclass
class Detection:
    """
    One dataset's detected peaks, and the reference cycle they anchor to.

    Attributes
    ----------
    name : str
        The dataset's name.
    peaks : dict[tuple[int, str], pd.DataFrame]
        The peaks of each half-cycle, keyed by ``(cycle, step)``, as ``detect_peaks_single`` returns them.
    reference_cycle : int
        The cycle every other is fitted and tracked against.
    reference_reason : str
        Why that cycle, in a sentence.
    reference_severity : str
        How bad the choice was — ``"ok"``, ``"warn"`` or ``"bad"`` (see ``REF_OK``, ``REF_WARN``, ``REF_BAD``) —
        decided where the outcome is known rather than guessed from the sentence.
    reference_peaks : dict[str, pd.DataFrame]
        The reference cycle's peaks, by step.
    spec : DetectSpec | None
        The parameters detection ran with.
    skipped : dict[tuple[int, str], str]
        Why each half-cycle that could not be detected was skipped, keyed by ``(cycle, step)``.
    """

    name: str
    peaks: dict[tuple[int, str], pd.DataFrame] = field(default_factory=dict)
    reference_cycle: int = DEFAULT_REFERENCE_CYCLE
    reference_reason: str = ""
    reference_severity: str = "ok"
    reference_peaks: dict[str, pd.DataFrame] = field(default_factory=dict)
    spec: DetectSpec | None = None
    skipped: dict[tuple[int, str], str] = field(default_factory=dict)

    def counts(self, step: str) -> npt.NDArray[np.int_]:
        """
        Count the peaks detected in each cycle for one step.

        Parameters
        ----------
        step : str
            ``"Charge"`` or ``"Discharge"``.

        Returns
        -------
        npt.NDArray[np.int_]
            Peaks per cycle, in cycle order.
        """
        return np.array(
            [
                len(df)
                for (_, s), df in sorted(self.peaks.items(), key=lambda kv: kv[0])
                if s == step
            ],
            dtype=int,
        )

    def reference_voltages(self, step: str) -> npt.NDArray[np.float64]:
        """
        Give the reference cycle's peak voltages for one step.

        Parameters
        ----------
        step : str
            ``"Charge"`` or ``"Discharge"``.

        Returns
        -------
        npt.NDArray[np.float64]
            The voltages, in volts; empty where the reference has no peaks for that step.
        """
        df = self.reference_peaks.get(step)
        if df is None or df.empty:
            return np.empty(0)
        return df["voltage"].to_numpy(float)

    def summary(self) -> str:
        """
        Render the console block, as a string rather than a side effect.

        The same three-column idiom the rest of the report uses: the reference cycle and why, its peaks per step with
        shoulders and truncated peaks marked, the per-cycle counts, a caution where the reference's peak count differs
        from the median cycle's, and the constants once at the end.

        Returns
        -------
        str
            The block, one line per entry.
        """
        out = [entry("reference cycle", str(self.reference_cycle))]
        out.append(bullet(self.reference_reason))
        for step in ("Charge", "Discharge"):
            rp = self.reference_peaks.get(step)
            if rp is not None and not rp.empty:
                parts = []
                for _, pk in rp.iterrows():
                    tag = ("*" if pk["is_shoulder"] else "") + (
                        "†" if pk["is_truncated"] else ""
                    )
                    parts.append(f"{pk['voltage']:.3f}{tag}")
                notes = []
                if rp["is_shoulder"].any():
                    notes.append("* shoulder, found on the second derivative")
                if rp["is_truncated"].any():
                    notes.append("† truncated, fitted one-sided")
                out.append(
                    entry(
                        f"{step.lower()} peaks",
                        f"{', '.join(parts)} V",
                        "; ".join(notes),
                    )
                )
            c = self.counts(step)
            if c.size:
                extras = []
                nsh = sum(
                    int(df["is_shoulder"].sum())
                    for (cy, s), df in self.peaks.items()
                    if s == step and not df.empty
                )
                ntr = sum(
                    int(df["is_truncated"].sum())
                    for (cy, s), df in self.peaks.items()
                    if s == step and not df.empty
                )
                if nsh:
                    extras.append(f"{nsh} shoulders")
                if ntr:
                    extras.append(f"{ntr} truncated")
                out.append(
                    entry(
                        f"{step.lower()}, all cycles",
                        f"median {np.median(c):.0f}",
                        f"range {c.min()}-{c.max()}"
                        + ((", " + ", ".join(extras)) if extras else ""),
                    )
                )
                # A PEAK LIST THAT ONLY THIS CYCLE HAS is the failure this
                # whole selector exists to avoid: the reference's components
                # are fitted and tracked in every cycle, so one it alone
                # produces is carried through the entire dataset and reported
                # with an empty drift. Said here, where it can still be acted
                # on by setting `reference_cycle` in Cell 3b.
                rn = len(rp) if rp is not None else 0
                if rn and c.size > 2 and rn != int(np.median(c)):
                    out.append(
                        verdict(
                            "caution",
                            f"the reference cycle has {rn} {step.lower()} peak(s) "
                            f"where the median cycle has {int(np.median(c))}",
                        )
                    )
                    out.append(
                        bullet(
                            "Every cycle is fitted with the reference's list, so "
                            "a component only this cycle shows is tracked through "
                            "the whole dataset and reported with no drift."
                        )
                    )
        if self.skipped:
            out.append(entry("not detectable", f"{len(self.skipped)} half-cycle(s)"))
        if self.spec is not None:
            out.append(
                bullet(
                    f"edge exclusion ±{self.spec.edge_exclusion_mV:.0f} mV; "
                    f"truncation threshold "
                    f"{self.spec.truncation_visible_fraction:.0%} visible",
                    indent=2,
                )
            )
        return "\n".join(out)


# --- is this maximum a property of the cell, or of the bin edges? ---------
# THE PHASE TEST. A histogram dQ/dV counts records into voltage bins, and on a
# constant-current step with time-based logging the records arrive at a fixed
# CHARGE interval, so their voltage spacing is dQ_per_record / (dQ/dV): narrow
# on a peak, wide on a shelf. Where the bins are finer than that spacing they
# hold one record or none, the pre-smoothing curve is a telegraph signal
# between integer multiples of dQ_per_record / bin_width, and the kernel turns
# it into a ripple at the BEAT PERIOD between the record spacing and the bin
# width. It looks like a series of shallow, evenly-ish spaced maxima on the
# flattest part of the curve, and it passes every test we had:
#
#   - the noise floor, because it measures point-to-point scatter and the
#     ripple is correlated over several bins (measured SNR 16-30 against a
#     floor of 12);
#   - the height-share exemption, because a shelf at half the main peak's
#     height puts every wiggle on it above 10% of the curve;
#   - the recurrence pass, because a beat recurs -- that is what a beat is.
#
# Measured on NMC111 cell A, cycle 5 charge, 4.10-4.45 V: dQ per record 0.770
# mAh/g constant to 0.45%, dV per record 6.6-7.1 mV, Q(V) a straight line --
# a shelf with nothing in it. Binned at 7.2 mV that is a quantum of 107
# mAh/g/V against a shelf standing at 118, and detection found four maxima on
# it. The same records through the 1.8.7 derivative path, which has no bins to
# beat against, give 6.5% modulation and no maxima at all.
#
# The test needs no model and no threshold on any amplitude: MOVE THE BIN
# EDGES. Shifting them by a fraction of a bin changes nothing about the data,
# the width or the smoothing -- a feature that sits at a potential does not
# care, and a beat slides, because its phase is set by where the edges fall.
# On NMC111 cycles 5 and 6 charge, four phase shifts leave exactly three
# maxima standing (3.66, 3.76, 3.93 V) and move every one above 4.05 V by
# 50-120 mV.
#
# Measured cost across the three chemistries (medians per half-cycle):
#
#            candidates before -> after     persistent features lost
#   LTO           1.0  ->  1.0  (sd 0)              none
#   NNM           5.0  ->  4.0                      none
#   NMC           4.0  ->  2.0  (sd 1.89 -> 0.90)   4.08, 4.24, 4.37 V
#
# Every feature that persists across cycles in LTO and NNM survives, including
# the P3 discharge shoulder at 3.13 V that 1.9.0.55 was built to catch. What
# goes is the NMC shelf, and the count stops swinging between cycles.
#
# The TALLEST candidate is exempt, for the same reason it is exempt from the
# noise floor: the curve has one largest value and it is a feature by
# construction. Its own position can wander by more than the tolerance when
# the maximum is broad and flat, which is a statement about the centre of a
# broad feature, not about whether the feature is there.
PHASE_INVARIANCE = True
PHASE_FRACTIONS = (0.2, 0.4, 0.6, 0.8)
# How far a maximum may move between phases and still count as the same one.
# Three terms, largest wins: a floor in mV, a floor in bins, and -- the term
# that matters -- half the candidate's own width, because the argmax of a
# broad feature is not determined to the same precision as that of a narrow
# one and asking it to hold 20 mV is asking the wrong question.
PHASE_TOLERANCE_MV = 20.0
PHASE_TOLERANCE_BINS = 3.0
PHASE_TOLERANCE_WIDTH_FRACTION = 0.5


def phase_stable(
    sig: HalfCycleSignal,
    peaks_df: pd.DataFrame,
    spec: DetectSpec,
    *,
    fractions: Sequence[float] | None = None,
) -> npt.NDArray[np.bool_]:
    """
    Find which candidates survive moving the bin edges.

    The half-cycle's curve is rebuilt with the histogram's bin edges shifted by each fraction of a bin, and detection
    is run again on each. A candidate that does not reappear within tolerance in every rebuild moves with the grid, not
    the material, and fails. The tolerance is the largest of ``PHASE_TOLERANCE_MV``, ``PHASE_TOLERANCE_BINS`` bins and
    ``PHASE_TOLERANCE_WIDTH_FRACTION`` of the candidate's own width. The tallest candidate always passes. See
    ``PHASE_INVARIANCE``.

    Parameters
    ----------
    sig : HalfCycleSignal
        The half-cycle; only the histogram path can be rebuilt.
    peaks_df : pd.DataFrame
        Its candidates, with ``voltage`` and ``height`` and optionally ``width_V``.
    spec : DetectSpec
        The parameters to detect with.
    fractions : Sequence[float] | None
        Phase shifts as fractions of a bin; ``PHASE_FRACTIONS`` when None or empty.

    Returns
    -------
    npt.NDArray[np.bool_]
        Whether each candidate is stable, aligned with ``peaks_df``. All True where the test cannot be run — off the
        histogram path, without a bin width, or where a rebuild fails or is too short — because "not measured" is not
        "not there".
    """
    n = len(peaks_df)
    keep = np.ones(n, dtype=bool)
    rebin = sig.rebin_at_phase
    if not PHASE_INVARIANCE or n == 0 or rebin is None:
        return keep
    fractions = tuple(fractions or PHASE_FRACTIONS)
    if not fractions:
        return keep

    binw = float(sig.bin_width_mV)
    if not np.isfinite(binw) or binw <= 0:
        return keep

    seen = []
    for frac in fractions:
        try:
            v2, y2 = rebin(frac)
        except ValueError:
            return keep  # cannot test: do not judge
        if v2 is None or len(v2) < 10:
            return keep
        try:
            pk2 = detect_peaks_single(
                np.asarray(v2, float), np.abs(np.asarray(y2, float)), **spec.as_dict()
            )
        except ValueError:
            return keep
        seen.append(np.asarray(pk2["voltage"], float) if len(pk2) > 0 else np.empty(0))

    h = np.abs(peaks_df["height"].to_numpy(float))
    tallest = int(np.argmax(h)) if h.size else -1
    v_pk = peaks_df["voltage"].to_numpy(float)
    w_pk = (
        peaks_df["width_V"].to_numpy(float) * 1000.0
        if "width_V" in peaks_df
        else np.zeros(n)
    )
    for j in range(n):
        if j == tallest:
            continue  # a curve's own maximum is a feature
        tol_mv = max(
            PHASE_TOLERANCE_MV,
            PHASE_TOLERANCE_BINS * binw,
            PHASE_TOLERANCE_WIDTH_FRACTION * float(w_pk[j]),
        )
        tol = tol_mv / 1000.0
        for other in seen:
            if other.size == 0 or np.min(np.abs(other - v_pk[j])) > tol:
                keep[j] = False
                break
    return keep


def detect_half_cycle(
    sig: HalfCycleSignal, spec: DetectSpec | None = None
) -> pd.DataFrame:
    """
    Detect the peaks in one half-cycle, keeping only those stable under a shift of the bin edges.

    The number of candidates ``phase_stable`` dropped is recorded in the result's ``attrs["phase_unstable_dropped"]``,
    for the caller to total before anything rebuilds the frame (``pd.concat`` does not carry ``attrs``).

    Parameters
    ----------
    sig : HalfCycleSignal
        The half-cycle.
    spec : DetectSpec | None
        The parameters to detect with; the defaults when None.

    Returns
    -------
    pd.DataFrame
        The peaks, as ``detect_peaks_single`` returns them. Empty if the half-cycle carries no usable curve — a
        half-cycle that failed preprocessing is not an absence of peaks, and the caller records that separately in
        ``Detection.skipped``.
    """
    spec = spec or DetectSpec()
    if sig.voltage.size < 10:
        return pd.DataFrame()
    peaks = detect_peaks_single(sig.voltage, sig.dqdv, **spec.as_dict())
    if len(peaks) == 0:
        return peaks
    keep = phase_stable(sig, peaks, spec)
    n_dropped = int((~keep).sum())
    if n_dropped:
        peaks = peaks[keep].reset_index(drop=True)
        peaks["peak_id"] = range(1, len(peaks) + 1)
    peaks.attrs["phase_unstable_dropped"] = n_dropped
    return peaks


# --- how bad is the reference-cycle choice? --------------------------------
# `choose_reference_cycle` returns a sentence, and for a while the per-cell
# report derived its severity from that sentence with
# `"warn" if "failed" in reason else "ok"`. The mapping was exactly inverted:
# the mild outcomes are the ones that say "failed" ("cycle 5 failed the
# integrity check; 6 is the first at or above it that passes" — a sound cycle
# WAS found), and the severe ones contain no such word, so
# "NO cycle passes the integrity check — using 3 unchecked" and
# "FLAGGED ANOMALOUS by the integrity check" both rendered as a green tick.
# The severity is therefore decided HERE, where the outcome is known, and
# carried as a value. A verdict inferred from prose is not a verdict.
REF_OK = "ok"  # a cycle that passed the integrity check
REF_WARN = "warn"  # a fallback, or a cycle that could not be checked
REF_BAD = "bad"  # nothing passed, or the chosen cycle is ANOMALOUS


def _every_step(_cycle: int, _step: str) -> bool:
    """
    Treat every half-cycle as present.

    Parameters
    ----------
    _cycle : int
        Ignored.
    _step : str
        Ignored.

    Returns
    -------
    bool
        Always True.
    """
    return True


def choose_reference_cycle(
    available_cycles: Iterable[int],
    exists: Callable[[int], bool],
    *,
    integrity: Callable[[int, str], str] | None = None,
    default: int = DEFAULT_REFERENCE_CYCLE,
    auto: bool = REFERENCE_CYCLE_AUTO,
    exists_step: Callable[[int, str], bool] | None = None,
    efficiency: Mapping[int, float] | None = None,
) -> tuple[int, str, str]:
    """
    Pick the cycle whose peak list will anchor the whole dataset, and say why.

    The rule is LOWEST SOUND AND SETTLED, not best. A fingerprint should come from early in the life of the cell —
    moving further in means tracking against a peak list that has already aged — but not from inside formation, where
    the feature has not stopped moving. On the LTO triplicate the charge peak sits at 1.520, 1.524, then 1.548 V and
    stays there: a 24 mV jump between cycle 2 and cycle 3 against a measured drift of about 1 mV per cycle.

    The search starts from the cycle at which CE settled (``formation_end``), or from ``default`` without an efficiency,
    or from ``REFERENCE_CYCLE_FALLBACK`` where CE never settled. Only if nothing at or above the start passes does it
    look below, and it takes the highest such cycle — the closest it can get.

    Parameters
    ----------
    available_cycles : Iterable[int]
        The cycles, in ascending order.
    exists : Callable[[int], bool]
        Whether the cycle has at least one half-cycle to detect on.
    integrity : Callable[[int, str], str] | None
        The integrity band of a half-cycle; a cycle is sound when every half-cycle it has is in ``SOUND_BANDS``. Absent
        (or ``auto`` False) restores 1.8.6 behaviour exactly: the default cycle if present, else the second available
        one. Passed in rather than looked up, so this function is testable.
    default : int
        The cycle to use, and the earliest to start from, when nothing says otherwise.
    auto : bool
        Whether to choose at all; False takes ``default`` as above.
    exists_step : Callable[[int, str], bool] | None
        Whether that particular half-cycle exists, so a cycle is judged only on the half-cycles it has; absent, both
        are judged, which is 1.8.6 behaviour.
    efficiency : Mapping[int, float] | None
        Coulombic efficiency in percent by cycle. Where given, the search starts from the end of formation: integrity
        asks "is this cycle clean?", and a cycle can be perfectly clean and still be the wrong fingerprint because the
        cell was still forming.

    Returns
    -------
    cycle : int
        The reference cycle.
    reason : str
        Why, in a sentence.
    severity : str
        ``REF_OK`` for a cycle that passed the integrity check, ``REF_WARN`` for a fallback or an unchecked cycle,
        ``REF_BAD`` where no cycle passes or none is available.
    """
    cycles = list(available_cycles)
    if not cycles:
        return default, "no cycles available", REF_BAD
    has_step = exists_step if exists_step is not None else _every_step

    start, settled_why, settled_ok = default, None, False
    if auto and efficiency:
        settled, settled_why = formation_end(efficiency)
        if settled is not None:
            start, settled_ok = max(default, int(settled)), True
        else:
            # CE never settled. Fall back to the conservative cycle rather
            # than to the 1.8.7 default of 2, which is the case this whole
            # mechanism exists to avoid: a fingerprint taken from inside
            # formation. If the record is too short to reach the fallback,
            # the search below drops to the highest sound cycle it has and
            # says so.
            start = max(default, int(REFERENCE_CYCLE_FALLBACK))

    def _fallback() -> tuple[int, str]:
        """
        Take the default cycle if present, else the second available one.

        Returns
        -------
        tuple[int, str]
            The cycle, and ``"default"`` or why the default was not used.
        """
        if default in cycles:
            return default, "default"
        c = cycles[1] if len(cycles) > 1 else cycles[0]
        return c, f"default cycle {default} not present"

    if not auto or integrity is None:
        c, why = _fallback()
        if why == "default":
            why = "default (no integrity check available)"
        # Unchecked is not sound. This branch is reached whenever no
        # integrity callable was supplied, and the sentence says so; the
        # severity has to say so too.
        return c, why, REF_WARN

    band = integrity

    def _sound(c: int) -> bool:
        """
        Judge a cycle on the half-cycles it ACTUALLY HAS.

        Requiring both meant a dataset with one step direction, or a truncated final cycle, could never pass: the
        missing half returns "unknown".

        Parameters
        ----------
        c : int
            The cycle.

        Returns
        -------
        bool
            Whether it has a half-cycle and every one it has is sound.
        """
        bands = [band(c, s) for s in ("Charge", "Discharge") if has_step(c, s)]
        return bool(bands) and all(b in SOUND_BANDS for b in bands)

    candidates = [c for c in cycles if c >= start and exists(c) and _sound(c)]
    if candidates:
        c = candidates[0]
        if settled_why and not settled_ok:
            return (
                c,
                (
                    f"formation could not be measured — {settled_why}; "
                    f"fell back to cycle {REFERENCE_CYCLE_FALLBACK} and "
                    f"{c} is the first at or above it that passes"
                ),
                REF_WARN,
            )
        if settled_why and start > default:
            if c == start:
                return (
                    c,
                    (
                        f"formation ended here — {settled_why} — and it "
                        f"passes the integrity check"
                    ),
                    REF_OK,
                )
            return (
                c,
                (
                    f"formation ended at cycle {start} ({settled_why}), "
                    f"which failed the integrity check; {c} is the first "
                    f"after it that passes"
                ),
                REF_OK,
            )
        why_settled = f"; {settled_why}" if settled_why else ""
        if c == start:
            return (
                c,
                f"default, and it passes the integrity check{why_settled}",
                REF_OK,
            )
        return (
            c,
            (
                f"cycle {start} failed the integrity check; "
                f"{c} is the first at or above it that passes"
            ),
            REF_OK,
        )

    below = [c for c in cycles if c < start and exists(c) and _sound(c)]
    if below:
        c = below[-1]
        if settled_why and not settled_ok:
            return (
                c,
                (
                    f"formation could not be measured — {settled_why}; "
                    f"the record does not reach cycle "
                    f"{REFERENCE_CYCLE_FALLBACK}, so {c} is the latest "
                    f"sound cycle available"
                ),
                REF_WARN,
            )
        return (
            c,
            (
                f"no cycle at or above {start} passes the integrity "
                f"check; fell back to {c}"
            ),
            REF_WARN,
        )

    c, why = _fallback()
    return (
        c,
        f"NO cycle passes the integrity check — using {c} unchecked ({why})",
        REF_BAD,
    )


def detect_spec_for_profile(
    profile: Mapping[str, object] | str, **overrides: Any
) -> DetectSpec:
    """
    Build a ``DetectSpec`` matching the profile of this dataset's own curve.

    The profile sets the primary separation (``PROFILE_MIN_DISTANCE_MV``) and the minimum width
    (``PROFILE_MIN_WIDTH_BY_CLASS``); an unknown class takes the defaults.

    Parameters
    ----------
    profile : Mapping[str, object] | str
        ``signal.classify_dqdv_profile``'s result, or its class string; a mapping without a ``class`` is ``"broad"``.
    **overrides : Any
        ``DetectSpec`` parameters that override the profile's, so an operator setting ``peak_min_distance_mV`` still
        wins; None means "not set" and is ignored.

    Returns
    -------
    DetectSpec
        The spec.
    """
    cls = (
        str(profile.get("class", "broad"))
        if isinstance(profile, Mapping)
        else str(profile)
    )
    kw: dict[str, Any] = {
        "min_distance_mV": PROFILE_MIN_DISTANCE_MV.get(cls, DEFAULT_MIN_DISTANCE_MV),
        "min_width_mV": PROFILE_MIN_WIDTH_BY_CLASS.get(cls, DEFAULT_MIN_WIDTH_MV),
    }
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return DetectSpec(**kw)


# =============================================================================
# RECURRENCE — a feature is what comes back at the same potential
# =============================================================================
#
# A shoulder on a flank has, by construction, a large HEIGHT and a small
# PROMINENCE, so every prominence gate in this module is hostile to it. The
# NNM discharge shoulder at 3.15 V is the case that proved it. Measured over
# 40 half-cycles of cell A, with no gates applied at all:
#
#     prominence                     median 1.30   (real peaks: 89 and 157)
#     prominence / curve range       median 0.006  (gate wants 0.05)
#     prominence / its own height    median 0.016  (gate wants 0.25)
#     prominence / local noise       median 2.24   (the .52 floor wants 12)
#     height / curve max             median 0.449
#
# It is a genuine local maximum in 28 of those 40 half-cycles and it fails
# every gate. That is not a threshold set badly; prominence is the wrong
# quantity for this feature. At 2.24x the local noise it is, on any ONE
# half-cycle, indistinguishable from noise — and it is obviously real to the
# eye, because it comes back in the same place every cycle.
#
# So this pass asks the question the eye is actually asking. Collect every
# local maximum from every half-cycle of a step, cluster by voltage, and keep
# the clusters that RECUR. It is the same argument that rejected the LTO flank
# bumps (their potentials scattered over 150 mV) and accepted the main peak
# (stable to 0.2 mV): a redox process happens at a potential.
#
# TWO CLAUSES, because recurrence alone is not enough. On NNM cell C a band of
# noise at 2.6-2.7 V recurs in 50-65% of cycles — MORE often than the shoulder
# does — but it is 15% of the curve's height where the shoulder is 46%:
#
#     V       occupancy   share       verdict
#     2.61      0.50       0.15       rejected
#     2.69      0.65       0.15       rejected  (occupancy alone would keep it)
#     3.15      0.55       0.46       KEPT      <- the shoulder
#
# Occupancy >= 0.5 AND share >= 0.25 returns exactly four features on each NNM
# cell independently — 2.09, 3.15, 3.21, 3.53 — with the shoulder among them at
# a prominence two orders of magnitude below the real peaks. The same pair of
# clauses as the `.52` noise floor, used to ADMIT rather than to reject.
#
# THE DENSITY GATE, and why it is not a profile rule. The method needs the
# curve's local maxima to mean something:
#
#     NMC111     7 local maxima per half-cycle
#     NNM       13
#     LTO      110
#
# On LTO it saturates — 70 "recurrent features" over a 1.2 V window — because
# that curve is built from bins holding 0 or 1 raw record, so its local maxima
# are quantisation rather than structure. A noise pre-filter does not rescue it
# (110 -> 96 at 5 sigma, because the quantisation is locally self-similar) and
# it kills the NNM shoulder (lost at 2 sigma). So the pass declines where the
# density says the curve cannot support it. That is a statement about the
# MEASUREMENT, not about the material or the mechanism — the same discipline as
# the noise floor and the width floors. 7-13 against 110 leaves the gate room.
RECURRENCE_SEEDS = True
RECURRENCE_TOLERANCE_MV = 15.0  # how close two maxima must be to be "the same"
RECURRENCE_MIN_OCCUPANCY = 0.50  # in at least half the half-cycles
RECURRENCE_MIN_SHARE = 0.25  # ...and this much of the curve's own height
RECURRENCE_MAX_DENSITY = 30.0  # maxima per half-cycle above which we decline
# A seed must not merely sit NEAR the recurrent voltage; it must be a
# plausible instance of the feature. With noise there is almost always some
# local maximum within the tolerance, so position alone would place a seed on
# every half-cycle whether the feature is there or not. Half the feature's
# usual share is a wide allowance — the shoulder varies 24-42% of the curve
# across the NNM run — and still excludes a half-cycle where the feature is
# genuinely absent.
RECURRENCE_SEED_SHARE_FRACTION = 0.5
# CHECK THE SEPARATION GUARD WHERE THE SEED LANDS. Built and measured in
# 1.9.0.59, and OFF: the bug is real, the repair is one line, and the repair
# costs more than the bug does.
#
# THE BUG. `add_recurrent_seeds` tests `min_distance_mV` against `fv`, the
# dataset-level feature voltage, and then places the seed at that half-cycle's
# own nearest maximum — which its docstring says explicitly, and which can be
# a whole `tolerance_mV` away. So a seed can clear the guard and then land
# inside the peak the guard exists to protect. NNM cell A cycle 6 discharge
# had detected the shoulder at 3.1224 V; the recurrent feature sits at 3.1534,
# 31.0 mV away, clearing the 30 mV guard by one millivolt; the seed was placed
# at 3.1482, which is 25.8 mV from the shoulder already there. Cycle 6 is the
# reference cycle, so both entered the reference list and the split propagated
# to every cycle.
#
# Measured over 152 recurrent seeds on seven cells, the repair is surgical:
#
#     seeds the guard passes at `fv` but would refuse at the placement:  11
#     of those, landing on a neighbour that is ALREADY a shoulder:       11
#     their separations at the placement:                     20.5-28.4 mV
#     legitimate shoulder seeds in NNM's 3.05-3.30 V region, kept:      120
#     their separations:                     30.2-74.5 mV (median 61.6)
#
# The populations do not overlap and the boundary is the existing
# `min_distance_mV`. No new constant, no new threshold.
#
# WHAT IT DOES, AND WHY IT IS OFF. Cells B and C are bit-for-bit unchanged, as
# are LTO and NMC. On cell A it does exactly what it was built to do:
#
#     discharge references                     6 -> 5, matching B and C
#     the shoulder reference   0 pairs "never in consecutive cycles" + 19
#                              "questionable"  ->  58 pairs "coherent"
#     total coherence pairs                          494 -> 518
#     cycles with a component in the shoulder band   127/128 -> 128/128
#     cycles with TWO components in that band         41 -> 10
#
# and then loses more than that elsewhere:
#
#     cycles resolving the MAIN peak (3.185-3.32 V)  125/128 -> 102/128
#     discharge R2                    better on 37/128, median -0.0026
#
# The 26 lost cycles are 102-128, the end of the run, and they are the same
# cycle in every case: 1.9.0.58 fits 3.1375 and 3.2045 with the higher of the
# two REPORTED AS RELIABLE, and 1.9.0.59 fits one component at 3.1692 sitting
# between them, at R2 0.968 against 0.983. The R2 gap says the data supports
# the pair; detection in those late cycles finds only one maximum, and the
# second reference — a duplicate in cycle 6 — was what held them apart at the
# other end of the run.
#
# So the entry at 3.1482 is a duplicate early and load-bearing late, which is
# the same shape as the P3 structural claim retracted in 1.9.0.56: something
# that looks like an artefact in one regime is doing real work in another.
# The honest repair is not this guard but a reference that carries a feature's
# RANGE rather than one voltage, so a feature that migrates 45 mV over 128
# cycles is one entry that moves instead of two entries that do not. That is a
# design change, not a line, and it is not being improvised on the back of
# this one.
RECURRENCE_SEED_GUARD_AT_PLACEMENT = False


class RecurrentFeature(TypedDict):
    """
    A voltage at which a local maximum recurs across a step's half-cycles.

    Attributes
    ----------
    voltage : float
        The cluster's centre, in volts.
    occupancy : float
        Fraction of the step's half-cycles with a maximum in the cluster.
    share : float
        Median height of those maxima as a fraction of their own curve's maximum.
    n_cycles : int
        Number of cycles with a maximum in the cluster.
    """

    voltage: float
    occupancy: float
    share: float
    n_cycles: int


class Recurrence(TypedDict):
    """
    One step's recurrent features, or why recurrence could not be measured.

    Attributes
    ----------
    features : list[RecurrentFeature]
        The features that pass both clauses, in voltage order.
    density : float
        Local maxima per half-cycle.
    declined : str | None
        Why the pass declined (the maxima are too dense to be structure), or None.
    n_half_cycles : int
        Half-cycles long enough to measure.
    """

    features: list[RecurrentFeature]
    density: float
    declined: str | None
    n_half_cycles: int


def recurrent_maxima(
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    *,
    tolerance_mV: float = RECURRENCE_TOLERANCE_MV,  # pylint: disable=invalid-name
    min_occupancy: float = RECURRENCE_MIN_OCCUPANCY,
    min_share: float = RECURRENCE_MIN_SHARE,
    max_density: float = RECURRENCE_MAX_DENSITY,
    edge_exclusion_mV: float = EDGE_EXCLUSION_MV,  # pylint: disable=invalid-name
    enabled: bool = RECURRENCE_SEEDS,
) -> dict[str, Recurrence]:
    """
    Find the voltages at which a local maximum recurs across a dataset.

    Every local maximum of every half-cycle of a step is collected (half-cycles under 20 samples are skipped, and
    maxima within ``edge_exclusion_mV`` of the window's ends are artefacts of where the scan stopped), clustered by
    voltage within ``tolerance_mV`` of a settled local median, and kept where it recurs in at least ``min_occupancy``
    of the half-cycles AND stands at least ``min_share`` of its curve's height. Clusters that settle closer than the
    tolerance keep only the better occupied. Nothing is added to any peak table here — see ``add_recurrent_seeds``.

    Parameters
    ----------
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        The half-cycles, keyed by ``(cycle, step)``.
    tolerance_mV : float
        How close two maxima must be to be the same feature.
    min_occupancy : float
        Least fraction of half-cycles a feature must appear in.
    min_share : float
        Least median height of a feature, as a fraction of its curve's maximum.
    max_density : float
        Local maxima per half-cycle above which the pass declines.
    edge_exclusion_mV : float
        Maxima within this distance of either end of a half-cycle's window are ignored.
    enabled : bool
        Whether to run at all; an empty result when False.

    Returns
    -------
    dict[str, Recurrence]
        By step, for each step with a measurable half-cycle and at least one maximum.
    """
    out: dict[str, Recurrence] = {}
    if not enabled:
        return out
    tol = float(tolerance_mV) / 1000.0
    for step in ("Charge", "Discharge"):
        keys = [k for k in signals if k[1] == step]
        rows, n_hc = [], 0
        for k in sorted(keys):
            sig = signals[k]
            v = np.asarray(sig.voltage, float)
            y = np.abs(np.asarray(sig.dqdv, float))
            if v.size < 20:
                continue
            n_hc += 1
            idx, _ = find_peaks(y)
            if len(idx) == 0:
                continue
            hmax = float(np.nanmax(y))
            if not np.isfinite(hmax) or hmax <= 0:
                continue
            # THE WINDOW EDGE, excluded here as it is in
            # `detect_peaks_single`. A curve that rises to its limit puts a
            # maximum at the last sample of every half-cycle, which recurs
            # perfectly and is an artefact of where the scan stopped.
            _lo = float(v[0]) + float(edge_exclusion_mV) / 1000.0
            _hi = float(v[-1]) - float(edge_exclusion_mV) / 1000.0
            for j in idx:
                if not _lo <= v[j] <= _hi:
                    continue
                rows.append((int(k[0]), float(v[j]), float(y[j]) / hmax))
        if not n_hc or not rows:
            continue
        density = len(rows) / float(n_hc)
        result: Recurrence = {
            "features": [],
            "density": density,
            "declined": None,
            "n_half_cycles": n_hc,
        }
        if density > float(max_density):
            result["declined"] = (
                f"{density:.0f} local maxima per half-cycle — this curve's "
                f"maxima are sampling noise rather than structure, so "
                f"recurrence cannot be measured on it"
            )
            out[step] = result
            continue
        vs = np.array([r[1] for r in rows], float)
        order = np.argsort(vs)
        vs_sorted = vs[order]
        claimed = np.zeros(vs_sorted.size, bool)
        feats: list[RecurrentFeature] = []
        for i in range(vs_sorted.size):
            if claimed[i]:
                continue
            c = float(vs_sorted[i])
            for _ in range(3):  # settle on the local mode
                m = (vs >= c - tol) & (vs <= c + tol)
                if not m.any():
                    break
                c = float(np.median(vs[m]))
            m = (vs >= c - tol) & (vs <= c + tol)
            grp = [rows[j] for j in np.flatnonzero(m)]
            if not grp:
                continue
            occ = len({g[0] for g in grp}) / float(n_hc)
            share = float(np.median([g[2] for g in grp]))
            claimed |= (vs_sorted >= c - tol) & (vs_sorted <= c + tol)
            if occ >= float(min_occupancy) and share >= float(min_share):
                feats.append(
                    {
                        "voltage": c,
                        "occupancy": occ,
                        "share": share,
                        "n_cycles": len({g[0] for g in grp}),
                    }
                )
        # Two clusters can settle on centres closer than the tolerance; keep
        # the better-occupied one so a feature is not seeded twice.
        feats.sort(key=lambda d: -d["occupancy"])
        keep: list[RecurrentFeature] = []
        for f in feats:
            if all(abs(f["voltage"] - g["voltage"]) > tol for g in keep):
                keep.append(f)
        result["features"] = sorted(keep, key=lambda d: d["voltage"])
        out[step] = result
    return out


def add_recurrent_seeds(
    peaks: dict[tuple[int, str], pd.DataFrame],
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    recurrent: Mapping[str, Recurrence],
    *,
    tolerance_mV: float = RECURRENCE_TOLERANCE_MV,  # pylint: disable=invalid-name
    min_distance_mV: float = DEFAULT_MIN_DISTANCE_MV,  # pylint: disable=invalid-name
    share_tolerance: float = RECURRENCE_SEED_SHARE_FRACTION,
) -> int:
    """
    Seed each half-cycle with the recurrent features it did not detect itself.

    The seed is placed at the local maximum nearest the recurrent voltage IN
    THAT HALF-CYCLE, not at the run's median — so it is a measurement of this
    curve, not a value copied from another cycle. Where this half-cycle has no
    local maximum near the feature at all, nothing is added: the feature is
    genuinely absent here and inventing it would be fabricating data.

    THE SEPARATION GUARD IS CHECKED WHERE THE SEED LANDS, added 1.9.0.59.
    ``min_distance_mV`` was tested against ``fv``, the dataset-level feature
    voltage — and the paragraph above says in as many words that the seed is
    NOT placed there. The two can differ by up to ``tolerance_mV``, and that is
    enough to let a seed through the guard and then land inside the peak the
    guard was protecting.
    The check at the placement is behind ``RECURRENCE_SEED_GUARD_AT_PLACEMENT``, which is OFF: the note beside it
    records the measurement and why the repair costs more than the bug.

    It is the phantom reference at 3.1224 V that has been costing the NNM
    shoulder its coherence verdict since 1.9.0.56. Cell A cycle 6 discharge
    had already detected the shoulder at 3.1224. The recurrent feature sits at
    3.1534, which is 31.0 mV away — clear of the 30 mV guard by one
    millivolt — so a seed was placed at that half-cycle's nearest maximum,
    3.1482, which is 25.8 mV from the shoulder already there. Two components
    on one shoulder. Cycle 6 is the reference cycle, so both entered the
    reference list, and from there the split propagated to every cycle: the
    real feature was left with 19 coherence pairs and a ``questionable``
    verdict across 128 discharge cycles, where cell C got 30 pairs and
    ``coherent`` across 122 and cell B 17 and ``coherent`` across 67.

    Measured over 152 recurrent seeds on seven cells:

        seeds the guard passes at ``fv`` and would refuse at the placement: 11
        of those, landing on a neighbour that is ALREADY a shoulder:      11
        their separations at the placement:                    20.5-28.4 mV

        legitimate shoulder seeds in the NNM 3.05-3.30 V region kept:    120
        their separations:                    30.2-74.5 mV (median 61.6)
        of those, seeded beside a PRIMARY rather than a shoulder:    114/120

    The two populations do not overlap and the boundary between them is the
    existing ``min_distance_mV``, which was not chosen for this. No new constant
    and no new threshold: the rule was always right, it was applied to the
    wrong voltage.

    A WIDTH-RATIO RULE WAS TRIED FIRST AND IS WRONG, recorded so it is not
    tried again. Comparing the separation to the neighbour's FWHM looks
    decisive in aggregate — NNM's seeds sit at a median 0.49 of the
    neighbour's width against NMC's 8.83 — but any threshold in that gap
    refuses 115 of NNM's 131 seeds. It has to: a shoulder legitimately sits
    at about half its parent's FWHM from the parent's centre, so "close
    relative to the width" is the definition of a shoulder, not the signature
    of a duplicate. It would have deleted the shoulder seeding wholesale.

    Parameters
    ----------
    peaks : dict[tuple[int, str], pd.DataFrame]
        The detected peaks, keyed by ``(cycle, step)``; modified in place, and every non-empty table gains a boolean
        ``is_recurrent`` column.
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        The half-cycles the peaks were detected in.
    recurrent : Mapping[str, Recurrence]
        ``recurrent_maxima``'s result.
    tolerance_mV : float
        How far this half-cycle's nearest maximum may sit from the feature's voltage and still be it.
    min_distance_mV : float
        A half-cycle with a peak this close to the feature already has it.
    share_tolerance : float
        Least height of the seed, as a fraction of the feature's usual share of its curve.

    Returns
    -------
    int
        The number of seeds added.
    """
    if not recurrent:
        return 0
    tol = float(tolerance_mV) / 1000.0
    sep = float(min_distance_mV) / 1000.0
    added = 0
    for step, result in recurrent.items():
        for feat in result.get("features", []):
            fv = float(feat["voltage"])
            for (c, st), df in list(peaks.items()):
                if st != step or df is None or df.empty:
                    continue
                if (df["voltage"] - fv).abs().min() <= sep:
                    continue  # already has it
                if len(df) >= MAX_PEAKS_PER_HALF_CYCLE:
                    continue
                sig = signals.get((c, st))
                if sig is None:
                    continue
                v = np.asarray(sig.voltage, float)
                y = np.abs(np.asarray(sig.dqdv, float))
                if v.size < 20:
                    continue
                idx, _ = find_peaks(y)
                if len(idx) == 0:
                    continue
                near = idx[int(np.argmin(np.abs(v[idx] - fv)))]
                if abs(float(v[near]) - fv) > tol:
                    continue  # not present on this curve
                # THE GUARD AGAIN, AT THE PLACEMENT — see
                # RECURRENCE_SEED_GUARD_AT_PLACEMENT for the measurement and
                # for why this is off. The check above was made against `fv`;
                # this seed is going to `v[near]`, which can be a whole
                # `tolerance_mV` away.
                if (
                    RECURRENCE_SEED_GUARD_AT_PLACEMENT
                    and (df["voltage"] - float(v[near])).abs().min() <= sep
                ):
                    continue  # already has it, really
                # ...and it has to LOOK like the feature, not merely sit near
                # where the feature is. With noise there is almost always some
                # maximum within the tolerance; a half-cycle where the nearest
                # one is a fraction of the feature's usual height does not have
                # the feature, and seeding it there would be inventing data.
                _hmax = float(np.nanmax(y))
                _share = (float(y[near]) / _hmax) if _hmax > 0 else 0.0
                if _share < float(share_tolerance) * float(feat["share"]):
                    continue
                prom = float(peak_prominences(y, [int(near)])[0][0])
                row = dict.fromkeys(df.columns, np.nan)
                row.update(
                    voltage=float(v[near]),
                    height=float(y[near]),
                    height_original=float(np.asarray(sig.dqdv, float)[near]),
                    prominence=prom,
                    prominence_estimated=False,
                    peak_index=int(near),
                    peak_id=int(df["peak_id"].max()) + 1,
                    is_shoulder=False,
                    is_truncated=False,
                    is_recurrent=True,
                )
                out = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                out = out.sort_values("voltage").reset_index(drop=True)
                out["peak_id"] = range(1, len(out) + 1)
                peaks[(c, step)] = out
                added += 1
    # NaN IS NOT False, AND bool(nan) IS True.
    # `row = {col: np.nan for col in df.columns}` then `row.update(...,
    # is_recurrent=True)` adds a column the existing frame does not have, so
    # `pd.concat` back-fills NaN for every peak that was genuinely detected in
    # that half-cycle. This loop only acted when the column was ABSENT, so
    # those NaNs survived to the parameter table and to
    # `*_fitted_parameters.csv` — and `analyse.parameters_frame` reads them as
    # `bool(d.get("is_recurrent", False))`, which is True for NaN. Every
    # detected peak in a seeded half-cycle was therefore published as having
    # been seeded by recurrence rather than found. `infer_missing_seeds` has
    # handled the identical situation correctly since it was written; this
    # function did not.
    for df in peaks.values():
        if df is None or df.empty:
            continue
        if "is_recurrent" not in df.columns:
            df["is_recurrent"] = False
        else:
            df["is_recurrent"] = df["is_recurrent"].fillna(False).astype(bool)
    return added


class InferredSeeds(NamedTuple):
    """
    What ``infer_missing_seeds`` did.

    Attributes
    ----------
    added : int
        Seeds placed.
    refused : int
        Seeds refused because the neighbour's position lies outside this half-cycle's own voltage range.
    """

    added: int
    refused: int


def _normalise_flags(df: pd.DataFrame) -> None:
    """
    Give every seeding flag a boolean value, in place.

    Rows appended by a seeding pass leave every column they do not set NaN, and ``bool(nan)`` is True, so each flag
    is filled with False and made boolean; ``is_inferred`` and ``is_recurrent`` are added as False (and
    ``inferred_from_cycle`` as NaN) where absent, so a reader never has to tell "not inferred" from "not recorded".

    Parameters
    ----------
    df : pd.DataFrame
        One half-cycle's peak table.
    """
    if "is_inferred" not in df.columns:
        df["is_inferred"] = False
        df["inferred_from_cycle"] = np.nan
    else:
        df["is_inferred"] = df["is_inferred"].fillna(False).astype(bool)
    if "is_recurrent" not in df.columns:
        df["is_recurrent"] = False
    else:
        df["is_recurrent"] = df["is_recurrent"].fillna(False).astype(bool)
    for flag in ("is_shoulder", "is_truncated"):
        if flag in df.columns:
            df[flag] = df[flag].fillna(False).astype(bool)


def infer_missing_seeds(
    peaks: dict[tuple[int, str], pd.DataFrame],
    reference_peaks: Mapping[str, pd.DataFrame],
    *,
    tolerance_mV: float = SEED_INFERENCE_TOLERANCE_MV,  # pylint: disable=invalid-name
    windows: Mapping[tuple[int, str], tuple[float, float]] | None = None,
    enabled: bool = INFER_MISSING_SEEDS,
) -> InferredSeeds:
    """
    Fill single-cycle detection gaps with seeds from the nearest cycle.

    For each reference peak, the cycles where a detected peak answers for it — within ``tolerance_mV`` and nearer to it
    than to any other reference peak, since one detected maximum can only stand for one reference peak — record where
    it was. Every other half-cycle of that step is seeded at the position from the nearest such cycle. Half-cycles with
    NO detected peaks at all are left alone: nothing was fitted there, and inventing a whole peak list for a half-cycle
    whose curve failed preprocessing would be fabricating data rather than bridging a gap.

    A SEED MUST LIE INSIDE THE HALF-CYCLE IT IS PLACED IN. The position comes from a NEIGHBOUR, and half-cycles do not
    all cover the same range — a cell that starts a cycle part-charged has a charge curve beginning 850 mV above the
    others. NNM cell B cycle 1 charge spans 2.897-4.200 V and was given a seed at 2.207 V from cycle 2; the fitter
    cannot refuse a seed, so it put a component there with an analytic area of 2791 mAh/g on a cell that holds 110.

    See ``INFER_MISSING_SEEDS`` for why these rows are marked and demoted rather than merged in silently.

    Parameters
    ----------
    peaks : dict[tuple[int, str], pd.DataFrame]
        The detected peaks, keyed by ``(cycle, step)``; modified in place. Seeded rows carry ``is_inferred`` True,
        ``inferred_from_cycle`` and an estimated prominence, and every non-empty table leaves with boolean flags (see
        ``_normalise_flags``).
    reference_peaks : Mapping[str, pd.DataFrame]
        The reference cycle's peaks, by step.
    tolerance_mV : float
        How far a detected peak may be from a reference peak and still answer for it.
    windows : Mapping[tuple[int, str], tuple[float, float]] | None
        Each half-cycle's voltage range; a seed outside its half-cycle's range is refused. Unchecked where absent.
    enabled : bool
        Whether to seed at all.

    Returns
    -------
    InferredSeeds
        The seeds added and the seeds refused for falling outside their half-cycle.
    """
    if not enabled or not reference_peaks:
        return InferredSeeds(0, 0)
    tol = float(tolerance_mV) / 1000.0
    added = refused = 0
    windows = windows or {}
    for step in ("Charge", "Discharge"):
        ref = reference_peaks.get(step)
        if ref is None or getattr(ref, "empty", True):
            continue
        cycles = sorted({c for (c, s) in peaks if s == step})
        for _, rp in ref.iterrows():
            rv = float(rp["voltage"])
            # Where the peak WAS, cycle by cycle, so a seed can be placed at
            # its neighbour's position rather than at the reference position
            # it may have drifted 40 mV away from by cycle 200.
            found: dict[int, float] = {}
            for c in cycles:
                df = peaks.get((c, step))
                if df is None or df.empty:
                    continue
                volts = df["voltage"].to_numpy(float)
                d = np.abs(volts - rv)
                j = int(np.nanargmin(d))
                if float(d[j]) > tol:
                    continue
                # A DETECTED PEAK CAN ONLY STAND FOR ONE REFERENCE PEAK.
                #
                # A fixed radius alone cannot be right when two reference
                # peaks are closer together than the radius: the same detected
                # maximum then satisfies both, and the weaker of the pair is
                # recorded as present in a cycle that never found it, so no
                # seed is inferred and it is never fitted.
                #
                # Measured on NNM cell A discharge. The reference list carries
                # 3.151 V (the shoulder) and 3.207 V, 56 mV apart against an
                # 80 mV radius. In cycles 1-5 and 8-10 the only maximum near
                # either is at ~3.204, and it was answering for both — so the
                # shoulder was fitted in 2 of the first 10 cycles and inferred
                # in NONE of them, while `infer_missing_seeds` was firing 222
                # times elsewhere on the same dataset. That absence was then
                # read as the feature dying, and written up as chemistry.
                #
                # So the peak has to be NEARER to this reference peak than to
                # any other. 3.204 belongs to 3.207 (3 mV), not to 3.151
                # (53 mV), and the shoulder is correctly a gap to be filled.
                _rv_all = ref["voltage"].to_numpy(float)
                _dv = float(volts[j])
                if np.min(np.abs(_rv_all - _dv)) < abs(_dv - rv) - 1e-12:
                    continue  # that maximum is someone else's
                found[c] = _dv
            if not found:
                continue  # never seen; not a gap
            for c in cycles:
                if c in found:
                    continue
                df = peaks.get((c, step))
                if df is None or df.empty:
                    continue  # nothing fitted here at all
                near = min(found, key=lambda k, c=c: (abs(k - c), k))
                # INSIDE THIS HALF-CYCLE'S OWN WINDOW, or not at all. See the
                # docstring: the position comes from a neighbour, and a
                # neighbour's voltage range is not this one's.
                _w = windows.get((c, step))
                if _w is not None:
                    _lo, _hi = float(_w[0]), float(_w[1])
                    if not _lo <= float(found[near]) <= _hi:
                        refused += 1
                        continue
                row = dict.fromkeys(df.columns, np.nan)
                row.update(
                    voltage=found[near],
                    peak_id=int(df["peak_id"].max()) + 1,
                    is_shoulder=bool(rp.get("is_shoulder", False)),
                    is_truncated=bool(rp.get("is_truncated", False)),
                    prominence_estimated=True,
                    is_inferred=True,
                    inferred_from_cycle=int(near),
                )
                out = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                out = out.sort_values("voltage").reset_index(drop=True)
                out["peak_id"] = range(1, len(out) + 1)
                peaks[(c, step)] = out
                added += 1
    for df in peaks.values():
        if df is not None and not df.empty:
            _normalise_flags(df)
    return InferredSeeds(added, refused)


def _explicit_reference(
    ref: int,
    cycles: Sequence[int],
    has_step: Callable[[int, str], bool],
    integrity: Callable[[int, str], str] | None,
) -> tuple[int, str, str]:
    """
    Honour, check and grade a reference cycle the operator chose.

    An explicit choice is never overridden. A cycle that is not present is moved to the NEAREST one available, not
    the second in the record. Only the half-cycles the cycle has are judged, exactly as the automatic path does
    (asking for both meant a one-sided cycle could never pass), and anything outside ``SOUND_BANDS`` is "we could not
    tell", which is said rather than accepted with a bare "set explicitly".

    Parameters
    ----------
    ref : int
        The requested cycle.
    cycles : Sequence[int]
        The cycles available, in ascending order; at least one.
    has_step : Callable[[int, str], bool]
        Whether a half-cycle exists.
    integrity : Callable[[int, str], str] | None
        The integrity band of a half-cycle; unchecked when None.

    Returns
    -------
    cycle : int
        The reference cycle.
    reason : str
        What was done with the choice, and what the integrity check said.
    severity : str
        ``REF_OK`` if every half-cycle it has is sound, ``REF_BAD`` if any is ANOMALOUS, else ``REF_WARN``: an
        operator-chosen cycle has not been checked unless the check is present and passes.
    """
    reason = "set explicitly"
    severity = REF_WARN
    if ref not in cycles:
        ref = min(cycles, key=lambda c: (abs(c - ref), c))
        reason = f"requested cycle not present; adjusted to {ref}"
    if integrity is None:
        return ref, reason, severity
    bands = [integrity(ref, s) for s in ("Charge", "Discharge") if has_step(ref, s)]
    if not bands:
        bands = [integrity(ref, s) for s in ("Charge", "Discharge")]
    if all(b in SOUND_BANDS for b in bands):
        return ref, reason + "; it passes the integrity check", REF_OK
    if "ANOMALOUS" in bands:
        return ref, reason + "; FLAGGED ANOMALOUS by the integrity check", REF_BAD
    return (
        ref,
        reason
        + "; the integrity check could not assess it ("
        + ", ".join(str(b) for b in bands)
        + ")",
        severity,
    )


def _half_cycle_windows(
    signals: Mapping[tuple[int, str], HalfCycleSignal],
) -> dict[tuple[int, str], tuple[float, float]]:
    """
    Give each half-cycle's own voltage range.

    An inferred seed is checked against the data it is about to be fitted to rather than against the neighbour it was
    copied from.

    Parameters
    ----------
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        The half-cycles.

    Returns
    -------
    dict[tuple[int, str], tuple[float, float]]
        Lowest and highest voltage by ``(cycle, step)``, for half-cycles with a curve.
    """
    windows = {}
    for key, sig in signals.items():
        v = np.asarray(sig.voltage, float)
        if v.size:
            windows[key] = (float(np.nanmin(v)), float(np.nanmax(v)))
    return windows


def _log_recurrence(
    name: str, recurrent: Mapping[str, Recurrence], n_seeded: int
) -> None:
    """
    Log what the recurrence pass found and how many seeds it added.

    Parameters
    ----------
    name : str
        The dataset, to label the messages.
    recurrent : Mapping[str, Recurrence]
        ``recurrent_maxima``'s result.
    n_seeded : int
        ``add_recurrent_seeds``'s count.
    """
    for step in ("Charge", "Discharge"):
        result = recurrent.get(step)
        if not result:
            continue
        if result.get("declined"):
            logger.info(
                f"[{name}] : recurrence ({step.lower()}): not measured — {result['declined']}"
            )
        elif result["features"]:
            features = ", ".join(
                f"{d['voltage']:.3f} V ({d['occupancy']:.0%} of cycles, {d['share']:.0%} of the curve)"
                for d in result["features"]
            )
            logger.info(f"[{name}] : recurrence ({step.lower()}): {features}")
    if n_seeded:
        logger.info(
            f"[{name}] : {n_seeded} recurrent seed(s) added to half-cycles that did not detect them on their own"
        )


def detect_all(
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    *,
    name: str = "",
    spec: DetectSpec | None = None,
    reference_cycle: int | None = None,
    integrity: Callable[[int, str], str] | None = None,
    verbose: bool = True,
    efficiency: Mapping[int, float] | None = None,
) -> Detection:
    """
    Detect across a dataset and choose its reference cycle.

    Each half-cycle is detected on its own (``detect_half_cycle``); features that recur across the dataset are seeded
    where a half-cycle missed them (``recurrent_maxima``, ``add_recurrent_seeds``); the reference cycle is chosen
    (``choose_reference_cycle``) or the operator's is checked; and single-cycle gaps at the reference's peaks are
    bridged from the nearest cycle (``infer_missing_seeds``).

    Parameters
    ----------
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        The half-cycles, keyed by ``(cycle, step)``; those under 10 samples are recorded in ``Detection.skipped``.
    name : str
        The dataset, to label the result and the messages.
    spec : DetectSpec | None
        The parameters to detect with; the defaults when None.
    reference_cycle : int | None
        An EXPLICIT choice. Supplying it means the operator chose it, so it is honoured, checked and warned about —
        never overridden. There is no sentinel value and no defaults dict to disambiguate: 1.8.7 inferred intent from
        ``'reference_cycle' in params``, which Cell 3 makes true for every dataset, and the selector was therefore
        inert on every real run.
    integrity : Callable[[int, str], str] | None
        The integrity band of a half-cycle, to judge the reference cycle with.
    verbose : bool
        Whether to log what was dropped, seeded, capped and chosen, and the summary block.
    efficiency : Mapping[int, float] | None
        Coulombic efficiency in percent by cycle, passed to ``choose_reference_cycle`` to find the end of formation.

    Returns
    -------
    Detection
        The peaks, the reference cycle and why.
    """
    spec = spec or DetectSpec()
    peaks: dict[tuple[int, str], pd.DataFrame] = {}
    skipped: dict[tuple[int, str], str] = {}
    # Totalled HERE, as each half-cycle is detected: the seeding passes below rebuild seeded frames with a concat,
    # which drops `attrs`.
    n_phase = 0
    for key in sorted(signals):
        sig = signals[key]
        if sig.voltage.size < 10:
            skipped[key] = sig.note or "no usable curve"
            peaks[key] = pd.DataFrame()
            continue
        peaks[key] = detect_half_cycle(sig, spec)
        n_phase += int(peaks[key].attrs.get("phase_unstable_dropped", 0))
    # SAID OUT LOUD: how many candidates moved with the bin grid is a statement about the binning.
    if verbose and n_phase:
        logger.info(
            f"[{name}] : phase invariance: {n_phase} candidate(s) dropped — they moved with the bin grid when it was "
            "shifted, so they are the binning and not the curve"
        )

    # RECURRENCE runs across the whole dataset, after every half-cycle has been detected on its own, because that is
    # the only level at which the question can be asked.
    recurrent = recurrent_maxima(signals)
    n_seeded = add_recurrent_seeds(
        peaks, signals, recurrent, min_distance_mV=spec.min_distance_mV
    )
    if verbose:
        _log_recurrence(name, recurrent, n_seeded)

    n_capped = sum(
        1
        for d in peaks.values()
        if not d.empty and bool(d.get("peaks_capped", pd.Series([False])).any())
    )
    if n_capped and verbose:
        logger.warning(
            f"[{name}] : {n_capped} half-cycle(s) detected more than {MAX_PEAKS_PER_HALF_CYCLE} peaks and were capped "
            "to the strongest. That many features on one dQ/dV curve is a detection failure, not a rich material — "
            "check the smoothing window and the prominence fraction."
        )

    cycles = sorted({int(c) for c, _ in signals})

    def _exists(cycle: int) -> bool:
        """
        Say whether a cycle has something to DETECT ON.

        Not "appears in the dict": every candidate is drawn from the keys of ``signals``, so that test was
        tautologically true. A reference cycle with no peaks fixes an empty peak list for the whole dataset.

        Parameters
        ----------
        cycle : int
            The cycle number.

        Returns
        -------
        bool
            Whether either half-cycle found a peak.
        """
        return any(
            not peaks.get((cycle, step), pd.DataFrame()).empty
            for step in ("Charge", "Discharge")
        )

    def _has_step(cycle: int, step: str) -> bool:
        """
        Say whether a half-cycle exists.

        Parameters
        ----------
        cycle : int
            The cycle.
        step : str
            The step.

        Returns
        -------
        bool
            Whether ``signals`` has it.
        """
        return (cycle, step) in signals

    if reference_cycle is not None:
        if not cycles:
            return Detection(
                name=name,
                peaks=peaks,
                skipped=skipped,
                spec=spec,
                reference_cycle=int(reference_cycle),
                reference_reason="no cycles available",
                reference_severity=REF_BAD,
                reference_peaks={},
            )
        ref, reason, severity = _explicit_reference(
            int(reference_cycle), cycles, _has_step, integrity
        )
        if severity == REF_BAD and verbose:
            logger.warning(
                f"[{name}] : reference cycle {ref} is flagged ANOMALOUS. Its peak list will be fitted and tracked in "
                "every cycle of this dataset; pass reference_cycle=None to let Ratatosk choose."
            )
    else:
        ref, reason, severity = choose_reference_cycle(
            cycles,
            _exists,
            integrity=integrity,
            efficiency=efficiency,
            exists_step=_has_step,
        )

    ref_peaks = {
        s: peaks.get((ref, s), pd.DataFrame()) for s in ("Charge", "Discharge")
    }
    n_inferred, n_refused = infer_missing_seeds(
        peaks, ref_peaks, windows=_half_cycle_windows(signals)
    )
    if verbose and n_refused:
        logger.warning(
            f"[{name}] : {n_refused} inferred seed(s) REFUSED: the neighbouring cycle's position lies outside that "
            "half-cycle's own voltage range. A seed outside the data is not a gap to bridge; the component it would "
            "have produced is not a measurement."
        )
    if verbose and n_inferred:
        logger.info(
            f"[{name}] : {n_inferred} seed(s) inferred from neighbouring cycles where detection found nothing at a "
            "reference peak. They are fitted and tracked, marked is_inferred, and excluded from headline trends."
        )

    det = Detection(
        name=name,
        peaks=peaks,
        reference_cycle=int(ref),
        reference_reason=reason,
        reference_severity=severity,
        spec=spec,
        skipped=skipped,
        reference_peaks=ref_peaks,
    )
    if verbose:
        logger.info(f"[{name}] : peak detection\n{det.summary()}")
    return det

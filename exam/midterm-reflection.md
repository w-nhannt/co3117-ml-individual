# W08 - Midterm Reflection
**Exam date:** 16 Oct 2026. **Reviewed:** 20 Oct 2026.

## What I got right

Every midterm question outside of the C4.5 question was answered correctly (self-assessed from notes, not yet checked against an official answer key).

## What I got wrong / couldn't answer

The question on C4.5's attribute-selection and split procedure. I could not work through how C4.5 picks which attribute to split on or how it chooses a threshold for a continuous attribute.

## Root cause

Decision Tree was covered in the W01-W04 pre-release catch-up at Depth B (dissect a reference implementation, not build one from scratch), and that catch-up focused on impurity/split routines and pruning in general rather than C4.5's specific Gain Ratio mechanics. My exam sheet (`exam/a4-notes-part1-midterm.pdf`) already has the Gain Ratio and SplitInfo formulas written down, but I had not worked through applying them by hand before the exam, so I couldn't execute the formula under exam conditions.

## What I still need to learn

- Why Gain Ratio is used instead of raw Information Gain (bias toward high-arity attributes).
- How SplitInfo is computed, and what it means when it is zero/undefined.
- How C4.5 handles a continuous attribute, by sorting values, evaluating midpoint thresholds.

## Plan

Work through one C4.5 split-selection example by hand (small toy dataset with at least one continuous attribute) before starting W09 (HMM), and link the worked example from here.

## Status

DONE

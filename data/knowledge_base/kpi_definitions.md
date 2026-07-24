# KPI Definitions -- Zentryx Commercial Analytics

## TRx (Total Prescriptions)
Total prescriptions dispensed in a given period, summed across new and
refill prescriptions, sourced from syndicated pharmacy claims data. This
is the primary top-line commercial KPI used in the Marketing Mix Model.

## NRx (New Prescriptions)
Prescriptions written by a prescriber for a patient starting therapy for
the first time (or restarting after a gap). NRx is a leading indicator of
new-patient acquisition and is more sensitive to HCP-facing channels
(detailing, sampling) than to broad DTC awareness channels.

## Channel ROI
Defined as attributed TRx contribution (from the Marketing Mix Model)
divided by channel spend over the same period. Used to compare
cost-efficiency across channels; not a substitute for elasticity, which
better reflects the marginal (not average) return of the next dollar.

## Adstock / Carryover
The portion of a channel's effect that persists into future periods after
the spend itself has stopped, modeled here as an exponential decay. Higher
decay values mean the channel's effect lingers longer.

## Saturation
The point at which additional spend in a channel yields diminishing
incremental TRx, modeled here with a Hill/logistic curve parameterized by
a half-max spend level (k) and a steepness parameter (s).

## Model Confidence / Credible Interval
The Bayesian Marketing Mix Model reports a 90% credible interval around
each channel's estimated contribution, reflecting parameter uncertainty
given the data and priors -- not just a single point estimate.

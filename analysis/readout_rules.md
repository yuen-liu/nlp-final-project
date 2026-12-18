# Readout decisions, written 2026-12-17 14:31 before opening the generation 2-6 hidden-state results

(Behavioural and weight-space results had already been seen.)

- Shift: mean over the 50 Cloud questions of h(model) - h(matched control), same trial, regime, generation and system prompt; final prompt token.
- Primary layer: the steered block (2-25) with the highest cosine to v_c in trial 1, generation 1, default prompt. All layers are still reported.
- Projection: v_c_hat . shift. Direction: cos(shift, v_c).
- Rotation margin: a generation-6 minus generation-1 cosine change within +/-0.1 counts as "direction preserved". The milestone left this margin unset.
- Intervals: bootstrap over the 50 questions. Noise level: shift between the two trials' controls.

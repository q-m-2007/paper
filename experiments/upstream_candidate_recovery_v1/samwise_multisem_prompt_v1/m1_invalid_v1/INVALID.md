# Invalid First M1 Run

This first M1 run is retained only for provenance. The semantic arm's
training loss diverged (`5.24 -> 72.4 -> 93.6`), and the first evaluation
code also had an alternate-caption sign error. It is not used to accept or
reject the role-prompt hypothesis.

Use `../m1b_fold0_eval_audited_v2/report.json` for the corrected M1b
evaluation.

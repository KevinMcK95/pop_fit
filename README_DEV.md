# src_v14p_dev — merged production candidate for the final Gaia-only pop-fit rerun (built 2026-11-30, NOT frozen)
Parents (sha lists before the build: dev_1123/v14p_build/*_sha256_before.txt; audit: dev_1123/MERGE_AUDIT_1130.md):
- base = cp -a src_v11c_dev (= src_v9_dev + v10 --member-cmd-weight [not adopted, opt-in] + v11 --qso-gaiaonly-budget + v11f --mw-flag-rate)
- + src_v9_dev -> src_v13t2_dev delta (--bg-annulus-tail / --bg-annulus-min-stars / --bg-annulus-threshold / --bg-train-weight tail), diff3; one argparse conflict resolved by keeping both blocks
- + src_v9_dev -> src_v12h_dev delta (--host-class-file option, --bg-host-shape not adopted; both opt-in), fit.py + joint.py, no conflicts
- NOT merged: src_v10u_dev template LF (user 11-30: --completeness OFF in production; the v8 --completeness flag stays opt-in, unused)
User decisions 11-30 (the ONLY behavioural edits beyond the port; marked '# v14p (user 11-30)' in fit.py):
- --bg-annulus-tail: default annulus < --bg-annulus-min-stars, or chosen threshold = default -> INERT, default threshold kept, loud
  'BG-ANNULUS-TAIL INERT' line; run_metadata.json bg_annulus_tail_status = applied:<T> | inert_small_annulus | inert_small_tail
  (| inert_bad_rhalf, record only).  --fix-spatial prior still a hard error.
- --qso-gaiaonly-budget with < 5 zero-motion Gaia-only annulus sources -> budget term INERT for the target ('QSO-GAIAONLY-BUDGET INERT');
  qso_gaiaonly_budget_status = applied:<n> | inert_lt5:<n>; --mw-flag-rate unaffected.
Production flags (adopted): --qso-gaiaonly-budget --mw-flag-rate residual --bg-annulus-tail 10; --thin-pm-box 30 per target.

Development copy of pop_fit for the GP correlated-systematics work (2026-09-30).
Kept separate so the running eight-galaxy baseline (which imports ../pop_fit live) is unaffected.
Merge back into pop_fit (branch membership-prior-fixes) once the baseline finishes.

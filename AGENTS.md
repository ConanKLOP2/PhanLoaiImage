# Agent rules for PhanLoaiImage

## Clean up every process a test or script starts

- Whatever a test or script starts (headless browser, dev server, helper) is stopped on every path: pass, fail, timeout, Ctrl+C, and a hard kill of the runner (a detached watcher or a job object).
- Do not trust the spawned PID. Edge and Chrome relaunch themselves and the first process exits at once, so a tree kill of that PID finds nothing. Give each launch a unique `--user-data-dir`, stop every process whose command line holds that name, then delete the profile.
- After a test run, check that nothing it started is left (search command lines for the run's temp prefix) and report leftovers. Stop only processes you started.

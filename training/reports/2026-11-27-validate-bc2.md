# validate.py on the final bc2_screen submission (2026-11-27)

Two local runs (Windows, Python 3.12, torch 2.9.1, `PYTHONIOENCODING=utf-8 python validate.py --device cpu`):
- 2026-11-26 23:27 (after export of runs/official/bc2_screen.pt): PASSED, init 4.5 s, episode on two_rooms.wad:MAP01
  451 steps, exit reached, p50 2.8 ms, p99 7.6 ms, max 10 ms.
- 2026-11-27 ~02:40 (rules audit 02, training/reports/audit/2026-11-27-submission-audit-02.md): PASSED, exit reached,
  p50 2.6 ms, p99 6.8 ms, init 4.5 s.
Model: 720,000 parameters (OfficialPolicy with screen encoder), spec official-2, sampled actions.
Not run: validate.py --docker (team decision), 1-CPU pinning and peak RAM (not measurable on Windows).

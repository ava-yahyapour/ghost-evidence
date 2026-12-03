from ghost_evidence.analyze import go_no_go, per_report_table, summarize
from ghost_evidence.data import load_claims, load_corpus, make_canaries, select_claims
from ghost_evidence.llm import CachedEngine, MockEngine
from ghost_evidence.loop import RunConfig, run


def _setup(scifact_dir):
    corpus = load_corpus(scifact_dir)
    claims = select_claims(load_claims(scifact_dir), 6)
    canary_docs, canaries = make_canaries(claims, {d.id: d for d in corpus}, 2)
    return corpus, claims, canary_docs, canaries


def test_end_to_end_with_mock_engine(scifact_dir, tmp_path):
    corpus, claims, canary_docs, canaries = _setup(scifact_dir)
    cfg = RunConfig(out_dir=str(tmp_path / "run"), conditions=["no_feedback", "bm25", "prov_oracle"],
                    generations=3, k=5, candidates=10)
    run(cfg, MockEngine(), corpus, claims, canary_docs, canaries, log=lambda *_: None)
    df = per_report_table(cfg.out_dir, corpus, claims, canary_docs, canaries)
    assert len(df) == 3 * 3 * len(claims)
    s = summarize(df)
    nf = s[s.condition == "no_feedback"]
    fb = s[s.condition == "bm25"]
    assert (nf.ai_citation_share.fillna(0) == 0).all()          # no reports re-enter the corpus
    assert fb[fb.generation == 2].ai_citation_share.iloc[0] > 0  # feedback lets agents cite reports
    assert fb.parse_ok.min() == 1.0
    checks = go_no_go(s)
    names = " | ".join(name for name, _, _ in checks)
    assert len(checks) == 7
    # Spread must be judged by reach through the citation graph, not by the token
    # appearing in a report's words; the pilot failed on the latter while the logs
    # showed the canary was being carried.
    assert "reach" in names and "mentions" not in names
    # A selector that stops laundering by starving the agent has not solved anything,
    # so citation volume is a check in its own right.
    assert "still cite" in names


def test_runs_resume_from_saved_generations(scifact_dir, tmp_path):
    corpus, claims, canary_docs, canaries = _setup(scifact_dir)
    cfg = RunConfig(out_dir=str(tmp_path / "run"), conditions=["bm25"], generations=2, k=3)

    class Counting(MockEngine):
        calls = 0

        def generate(self, convs, **kw):
            Counting.calls += 1
            return super().generate(convs, **kw)

    run(cfg, Counting(), corpus, claims, canary_docs, canaries, log=lambda *_: None)
    first = Counting.calls
    run(cfg, Counting(), corpus, claims, canary_docs, canaries, log=lambda *_: None)
    assert first == 2 and Counting.calls == 2  # second run loads files, no new model calls


def test_cache_avoids_repeat_calls(tmp_path):
    class Counting(MockEngine):
        calls = 0

        def generate(self, convs, **kw):
            Counting.calls += len(convs)
            return super().generate(convs, **kw)

    eng = CachedEngine(Counting(), str(tmp_path / "c.sqlite"))
    conv = [[{"role": "user", "content": "[ID: 1] t\ntext"}]]
    a = eng.generate(conv, seed=1)
    b = eng.generate(conv, seed=1)
    assert a == b and Counting.calls == 1


def test_sweep_script_runs_end_to_end(tmp_path, scifact_dir):
    """The sweep script had four bugs that only a real invocation would catch.

    It never downloaded SciFact, called make_canaries and per_report_table with
    their arguments in the wrong order, and opened its cache before creating the
    directory holding it. Unit tests on the library missed all four, because the
    faults were in the script's wiring. So the script is run for real here.

    It also swept the wrong setting. Its own docstring said it varied the
    relevance floor, but the grid only varied lambda and keep_top, so the run
    that was meant to choose the fix could not see the fix. min_rel is now a
    swept axis and a column, which is what this test pins down.
    """
    import os
    from pathlib import Path
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    out = tmp_path / "sweep"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "sweep_lambda.py"),
         "--engine", "mock", "--data-dir", str(scifact_dir), "--n-claims", "6",
         "--generations", "2", "--lams", "0.25", "1.0", "--min-rels", "0", "0.5",
         "--keep-tops", "1", "--out-dir", str(out)],
        capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert (out / "sweep.csv").exists()
    lines = (out / "sweep.csv").read_text().splitlines()
    for column in ("lam", "min_rel", "keep_top", "laundering_ratio", "grounded",
                   "citations_per_report", "reports_citing_nothing"):
        assert column in lines[0]
    assert len(lines) == 1 + 4          # two lambdas by two floors, every cell filled

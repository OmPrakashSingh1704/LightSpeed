from lightspeed.cli import main


def test_cli_demo_runs_and_reports_error(capsys):
    exit_code = main(["--demo", "--noise", "0.01", "--seed", "7"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "ideal" in out.lower()
    assert "simulator" in out.lower()
    assert "relative error" in out.lower()


def test_cli_rejects_unknown_backend():
    exit_code = main(["--demo", "--backend", "nonsense"])
    assert exit_code == 2

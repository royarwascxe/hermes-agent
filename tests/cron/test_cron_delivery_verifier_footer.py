"""Cron deliveries to humans must not carry the turn-end File-mutation verifier footer."""
from cron.scheduler import _compose_run_delivery

FOOTER = (
    "⚠️ File-mutation verifier: 2 file edit(s) FAILED this turn despite any wording above that may "
    "suggest otherwise. Run `git status` or `read_file` to confirm what actually landed.\n"
    "  • `/tmp/a.py` — [patch] Could not find old_string\n"
    "  • … and 1 more"
)


def _deliver(resp):
    return _compose_run_delivery({"id": "j", "name": "j"}, success=True, error=None,
                                 final_response=resp, output_file=None)[0]


def test_footer_stripped_from_delivery():
    assert _deliver("Report: all good.\n\n" + FOOTER) == "Report: all good."


def test_footer_only_response_becomes_empty():
    assert _deliver(FOOTER).strip() == ""


def test_plain_and_mid_text_untouched():
    assert _deliver("Report: all good.") == "Report: all good."
    mid = "He wrote ⚠️ File-mutation verifier: in the doc.\nMore text after."
    assert _deliver(mid) == mid

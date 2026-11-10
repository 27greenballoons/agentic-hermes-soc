"""Read-only Nous Portal balance for spend.py: one account call, no inference. Run with Hermes' own interpreter:
~/.hermes/tools/python-3.14.7+20260901-linux-x64/bin/python3 -I tools/portal_balance.py  -> one JSON line."""
import json
import os
import sys

sys.path.insert(0, os.path.expanduser("~/.hermes/hermes-agent"))
from hermes_constants import get_default_hermes_root  # noqa: E402

os.environ["HERMES_HOME"] = os.environ.get("HERMES_HOME") or str(get_default_hermes_root())
import hermes_bootstrap  # noqa: E402,F401
from agent.account_usage import _fetch_portal_account  # noqa: E402

info = _fetch_portal_account(20)
p = getattr(info, "paid_service_access_info", None)
print(json.dumps({"logged_in": getattr(info, "logged_in", None), "error": getattr(info, "error", None),
                  "total_usable_credits": getattr(p, "total_usable_credits", None),
                  "purchased_credits_remaining": getattr(p, "purchased_credits_remaining", None),
                  "reason": getattr(p, "reason", None)}))

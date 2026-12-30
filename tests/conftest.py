"""Read by pytest before any test file: the settings every test runs with, set before the app is loaded.

Set here, not at the top of each test file: pytest loads all test files before it runs any, and the first one to load the app
fixes the settings read at load (app/config.py, app/answer_cache.py). 15 Dec 2026: test_api_login came first, so the app took
maia-be/.env's database (the pipeline and offline tests searched the full local data), kept answers on (a question asked twice
came back from the cache) and the relevance check on (test_pipeline's TOPIC_JUDGE=0 never applied). A setting one file needs
differently is set in that file's fixture, on app.config, never in the environment at load."""
import os
import re

# No paid calls (15 Dec 2026). The test files used os.environ.setdefault("OPENAI_API_KEY", ...), which keeps a real key when one
# is set: the offline tests' tool loop (the planner, not stubbed there) then made paid calls during check_scope.sh, which is meant
# to be free. With this key a call that is not stubbed fails (401) and the test shows it, instead of spending.
os.environ["OPENAI_API_KEY"] = "stub-key-tests-never-call-openai"
# and maia-be/.env is not read at all (app/shared.py): its key wins over the environment (over the shell's older key), which put the
# real key back for the tests too; its database is the full local data
os.environ["NO_DOTENV"] = "1"
# the tests' own database (maia-db: bash local_db.sh test-db), never the real data in maia
os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL",
                                                 "postgresql://maia_read:local-read@localhost:5433/maia_test")
# kept answers off: a question asked again would be replayed (on only in its own test, test_offline)
os.environ["CACHE"] = "0"


def meps_rows(sql):
    """A test's own SQL over the tables, on the MEPs' rows only. The tables hold the Commissioners too (ids from 990001, maia-db
    027), and MAIA answers about the MEPs unless its filter says Commissioners, so an expected number counts MEPs."""
    return re.sub(r"public\.(comments|posts|platform_posts)\b", r"(SELECT * FROM public.\1 WHERE mep_id < 990001)", sql)

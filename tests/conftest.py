"""For all tests."""
import pytest


@pytest.fixture(scope="session", autouse=True)
def a_projector_of_our_own(tmp_path_factory):
    """The file that says who has the projector is in the temporary folder. A test must not meet a real command, or
    another test run on this computer, there, and must not hold it against them."""
    folder = str(tmp_path_factory.mktemp("temp"))
    with pytest.MonkeyPatch.context() as m:
        for name in ("TMPDIR", "TMP"):                        # TMP on Windows
            m.setenv(name, folder)
        yield

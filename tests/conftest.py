import pytest


@pytest.fixture(scope="session", autouse=True)
def drawings_folder(tmp_path_factory):
    """Drawings the tests open are not saved among the user's own."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SCAN2CAD_DATA", str(tmp_path_factory.mktemp("drawings")))
        yield

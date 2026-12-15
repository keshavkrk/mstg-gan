import hashlib
import io

import pytest

from mstg import resources


class Reply(io.BytesIO):
    def __init__(self, body, status, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


@pytest.mark.parametrize("partial", [True, False])
def test_resume_after_disconnect(tmp_path, monkeypatch, partial):
    # The first response ends early. A server may ignore the next Range request.
    calls = []

    def request(req, timeout):
        calls.append(req.get_header("Range"))
        if len(calls) == 1:
            return Reply(b"abc", 200, **{"Content-Length": "6"})
        if partial:
            return Reply(b"def", 206, **{"Content-Range": "bytes 3-5/6"})
        return Reply(b"abcdef", 200, **{"Content-Length": "6"})

    monkeypatch.setattr(resources.urllib.request, "urlopen", request)
    monkeypatch.setattr(resources.time, "sleep", lambda delay: None)
    dest = tmp_path / "data"
    resources._download("https://example.invalid/test", dest)
    assert dest.read_bytes() == b"abcdef" and calls == [None, "bytes=3-"]


def test_never_publish_bad_download(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "FILES", {"pose": "weights.pth"})
    monkeypatch.setattr(resources, "SHA", {"pose": hashlib.sha256(b"expected").hexdigest()})
    monkeypatch.setattr(resources, "_download", lambda url, path: path.write_bytes(b"invalid"))
    with pytest.raises(ValueError, match="Failed to verify"):
        resources.install(tmp_path)
    assert not list(tmp_path.iterdir())
    target = tmp_path / "weights.pth"
    target.write_bytes(b"private")
    with pytest.raises(ValueError, match="overwrite"):
        resources.install(tmp_path)
    assert target.read_bytes() == b"private"

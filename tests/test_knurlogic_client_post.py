"""knurlogic_client.post: a refused request raises with the server's own reason,
not urllib's bare "Bad Request"."""
import io
import urllib.error

import pytest

from vqlab.core.box import knurlogic_client as kc


def test_a_refusal_carries_the_servers_reason(monkeypatch):
    body = b'{"error": {"message": "reasoning_effort \'auto\' is not one of none, low"}}'

    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))

    monkeypatch.setattr(kc.urllib.request, "urlopen", refuse)
    want = r"400 from http://fake/v1/chat/completions: .*reasoning_effort 'auto'"
    with pytest.raises(RuntimeError, match=want):
        kc.post("http://fake", {"model": "m"})

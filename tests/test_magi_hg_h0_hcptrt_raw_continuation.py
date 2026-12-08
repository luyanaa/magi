from hashlib import sha256
from io import BytesIO

import pytest

from experiments.magi_hg_round import h0_hcptrt_raw_continue as recovery
from experiments.magi_hg_round.h0_hcptrt_projection import AuditError


class Reply(BytesIO):
    def __init__(self, data, *, status=206, span="bytes 4-7/8"):
        super().__init__(data)
        self.status = status
        self.fields = {"Content-Range": span, "Content-Length": "4"}

    def getheader(self, name, default=None):
        return self.fields.get(name, default)


def test_exact_resume_tracks_the_whole_parent_and_suffix_identity():
    prior = b"head"
    rest = b"tail"
    out = BytesIO(prior)
    out.seek(0, 2)
    hash_suffix = recovery.append_exact_suffix(Reply(rest), out, sha256(prior), 4, 8,
                                               sha256(prior + rest).hexdigest())
    assert out.getvalue() == b"headtail"
    assert hash_suffix == sha256(rest).hexdigest()


@pytest.mark.parametrize("status,span", [(200, "bytes 4-7/8"), (206, "bytes 3-6/8"), (206, "bytes 4-7/9")])
def test_bad_resume_route_is_rejected_before_reading_image(status, span):
    reply = Reply(b"tail", status=status, span=span)
    sink = BytesIO()
    with pytest.raises(AuditError, match="did not honor"):
        recovery.append_exact_suffix(reply, sink, sha256(b"head"), 4, 8, sha256(b"headtail").hexdigest())
    assert reply.tell() == 0 and sink.getbuffer().nbytes == 0


@pytest.mark.parametrize("rest,reason", [(b"tai", "Truncated"), (b"FAIL", "Combined raw SHA-256")])
def test_untrusted_bytes_cannot_promote_the_staged_object(rest, reason):
    with pytest.raises(AuditError, match=reason):
        recovery.append_exact_suffix(Reply(rest), BytesIO(), sha256(b"head"), 4, 8, sha256(b"headtail").hexdigest())

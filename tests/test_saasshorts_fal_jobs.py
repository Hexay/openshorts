"""A clip bought at fal.ai is collected by a retry, never bought twice, and an
error page is never stored as the clip."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

saasshorts = pytest.importorskip("saasshorts")

ERROR_PAGE = b"<html>502 Bad Gateway</html>"
DROP = "drop the connection"


class FakeFal:
    """The queue and the media host on 127.0.0.1. `faults` maps a kind of request
    (submit, status, result, file) to the answers it gives first; None is a good one."""

    def __init__(self):
        self.faults = {"submit": [], "status": [], "result": [], "file": []}
        self.bought = []
        self.forgotten = set()
        self.clock = 0.0
        self.ready_at = 0.0
        fal = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, code, body, content_type="application/json"):
                body = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def faulty(self, kind):
                if not fal.faults[kind]:
                    return False
                fault = fal.faults[kind].pop(0)
                if fault is None:
                    return False
                if fault == DROP:
                    self.close_connection = True
                elif isinstance(fault, dict):
                    self.answer(200, fault)
                else:
                    self.answer(fault, ERROR_PAGE, "text/html")
                return True

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fal.bought.append((self.path, body))
                if self.faulty("submit"):
                    return
                job = f"{fal.url}/jobs/{len(fal.bought)}"
                self.answer(200, {"request_id": str(len(fal.bought)),
                                  "status_url": f"{job}/status", "response_url": job})

            def do_GET(self):
                parts = self.path.split("?")[0].strip("/").split("/")
                kind = {"files": "file"}.get(parts[0], "status" if parts[-1] == "status" else "result")
                if self.faulty(kind):
                    return
                if parts[1] in fal.forgotten:
                    self.answer(404, {"status": "NOT_FOUND"})
                elif kind == "status":
                    done = fal.clock >= fal.ready_at
                    self.answer(200, {"status": "COMPLETED" if done else "IN_PROGRESS"})
                elif kind == "result":
                    media = {"url": f"{fal.url}/files/{parts[1]}"}
                    self.answer(200, {"video": media, "images": [media]})
                else:
                    self.answer(200, f"clip {parts[1]}".encode(), "video/mp4")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def sleep(self, seconds):
        self.clock += seconds


@pytest.fixture
def fal(monkeypatch):
    fake = FakeFal()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(saasshorts, "FAL_QUEUE_BASE", fake.url)
    monkeypatch.setattr(saasshorts, "time",
                        SimpleNamespace(time=lambda: fake.clock, sleep=fake.sleep))
    uploads = iter(range(1000))
    # Like fal, a new address for every upload of the same file.
    monkeypatch.setattr(saasshorts, "_fal_upload_file",
                        lambda path, key: f"https://upload.invalid/{next(uploads)}")
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture
def make(fal, tmp_path, monkeypatch):
    """The whole pipeline with actor and voice ready; ffmpeg and ASR stubbed."""
    (tmp_path / "t_actor.png").write_bytes(b"actor")
    (tmp_path / "t_voice.mp3").write_bytes(b"voice")
    monkeypatch.setattr(saasshorts, "generate_tiktok_subs", lambda *a, **k: None)
    monkeypatch.setattr(saasshorts, "composite_video", lambda *a, **k: None)
    monkeypatch.setattr(saasshorts, "mark_ai_generated", lambda *a, **k: None)
    monkeypatch.setattr(saasshorts, "_get_media_duration", lambda path: 30.0)

    def run(mode="premium"):
        saasshorts.generate_full_video(
            {"title": "t", "full_narration": "hi"},
            {"fal_key": "test", "elevenlabs_key": "test", "video_mode": mode},
            str(tmp_path))
        return (tmp_path / "t_head.mp4").read_bytes()
    return run


def _leftovers(folder):
    return [p.name for p in folder.iterdir() if p.name.startswith(".") or p.name.endswith(".tmp")]


def test_an_undisturbed_clip_is_bought_once_and_leaves_no_note(fal, make, tmp_path):
    assert make() == b"clip 1"
    path, body = fal.bought[0]
    assert path == "/fal-ai/kling-video/ai-avatar/v2/standard"
    assert set(body) == {"prompt", "image_url", "audio_url"}
    assert len(fal.bought) == 1 and _leftovers(tmp_path) == []


@pytest.mark.parametrize("kind", ["status", "result", "file"])
@pytest.mark.parametrize("fault", [502, 429, DROP])
def test_one_bad_read_costs_nothing(fal, make, kind, fault):
    fal.faults[kind] = [fault]
    assert make() == b"clip 1"
    assert len(fal.bought) == 1


@pytest.mark.parametrize("kind", ["result", "file"])
def test_a_retry_after_an_outage_collects_the_same_clip(fal, make, tmp_path, kind):
    fal.faults[kind] = [502] * 4
    with pytest.raises(Exception, match="502"):
        make()
    assert not (tmp_path / "t_head.mp4").exists()
    assert make() == b"clip 1"
    assert len(fal.bought) == 1 and _leftovers(tmp_path) == []


def test_a_retry_after_the_time_limit_waits_for_the_same_job(fal, make):
    fal.ready_at = 700
    with pytest.raises(Exception, match="timed out"):
        make()
    assert make() == b"clip 1"
    assert len(fal.bought) == 1


def test_the_low_cost_clips_are_collected_too(fal, make):
    fal.faults["result"] = [502] * 4
    with pytest.raises(Exception, match="502"):
        make("lowcost")
    fal.faults["file"] = [None] + [502] * 4
    with pytest.raises(Exception, match="502"):
        make("lowcost")
    assert make("lowcost") == b"clip 2"
    assert [path for path, _ in fal.bought] == [
        "/fal-ai/minimax/hailuo-2.3-fast/standard/image-to-video", "/veed/lipsync"]


def test_a_broll_picture_is_collected_by_a_retry(fal, tmp_path, monkeypatch):
    monkeypatch.setattr(saasshorts.subprocess, "run", lambda *a, **k: None)
    out = str(tmp_path / "t_broll_0.mp4")
    fal.faults["result"] = [502] * 4
    with pytest.raises(Exception, match="502"):
        saasshorts.generate_broll("a desk", "test", out)
    saasshorts.generate_broll("a desk", "test", out)
    assert len(fal.bought) == 1
    fal.faults["result"] = [502] * 4
    with pytest.raises(Exception, match="502"):
        saasshorts.generate_broll("a lamp", "test", out)
    saasshorts.generate_broll("a chair", "test", out)
    assert len(fal.bought) == 3


@pytest.mark.parametrize("name", ["t_actor.png", "t_voice.mp3"])
def test_a_changed_picture_or_voice_buys_its_own_clip(fal, make, tmp_path, name):
    fal.faults["result"] = [502] * 4
    with pytest.raises(Exception):
        make()
    (tmp_path / name).write_bytes(b"another")
    assert make() == b"clip 2"


def test_another_model_buys_its_own_clip(fal, make):
    fal.faults["result"] = [502] * 4
    with pytest.raises(Exception):
        make("premium")
    assert make("lowcost") == b"clip 3"


@pytest.mark.parametrize("answer", [
    {"status": "COMPLETED", "error": "Internal error"}, {"status": "FAILED"}])
def test_a_failed_job_is_bought_again_by_the_retry_only(fal, make, answer):
    fal.faults["status"] = [answer]
    with pytest.raises(Exception, match="failed"):
        make()
    assert len(fal.bought) == 1
    assert make() == b"clip 2"


@pytest.mark.parametrize("kind", ["status", "result"])
def test_a_rejected_or_expired_job_is_replaced_once(fal, make, kind):
    fal.faults["file"] = [502] * 4
    with pytest.raises(Exception, match="502"):
        make()
    if kind == "status":
        fal.forgotten.add("1")
    else:
        fal.faults["result"] = [404]
    assert make() == b"clip 2"
    assert len(fal.bought) == 2


def test_one_stray_404_does_not_give_up_the_job(fal, make):
    fal.faults["status"] = [{"status": "IN_PROGRESS"}, 404, 404]
    assert make() == b"clip 1"
    assert len(fal.bought) == 1


def test_a_file_deleted_at_fal_does_not_block_every_retry(fal, make):
    fal.faults["file"] = [404]
    with pytest.raises(Exception, match="404"):
        make()
    assert make() == b"clip 2"


def _fail_once(fal, make, kind="result"):
    fal.faults[kind] = [500] * 4
    with pytest.raises(Exception, match="500"):
        make()


def test_a_job_that_never_finishes_is_given_up_after_an_hour(fal, make, capsys):
    fal.ready_at = float("inf")
    runs = 0
    while (runs := runs + 1) and "Giving up on job 1:" not in capsys.readouterr().out:
        assert runs < 10 and len(fal.bought) <= 1
        with pytest.raises(Exception, match="timed out"):
            make()
    assert fal.clock >= 3600
    fal.ready_at = 0
    assert make() == b"clip 2"


@pytest.mark.parametrize("kind", ["result", "file"])
def test_a_lasting_error_gives_up_an_old_job_only(fal, make, capsys, kind):
    _fail_once(fal, make, kind)
    fal.clock += 1800
    _fail_once(fal, make, kind)
    assert "Giving up" not in capsys.readouterr().out
    fal.clock += 1800
    _fail_once(fal, make, kind)
    assert len(fal.bought) == 1
    assert capsys.readouterr().out.count("Giving up on job 1:") == 1
    assert make() == b"clip 2"


def test_an_old_job_that_did_finish_is_still_collected(fal, make):
    _fail_once(fal, make)
    fal.clock += 86400
    assert make() == b"clip 1"
    assert len(fal.bought) == 1


@pytest.mark.parametrize("submitted", [None, "soon", float("nan"), 10 ** 400, 1e12])
def test_a_senseless_submit_time_does_not_block_for_ever(fal, make, tmp_path, submitted):
    _fail_once(fal, make)
    note = tmp_path / ".t_head.mp4.fal.json"
    job = json.loads(note.read_text())
    note.write_text(json.dumps({**job, "submitted": submitted}))
    _fail_once(fal, make)
    assert not note.exists()
    assert make() == b"clip 2"


def test_a_note_without_a_submit_time_is_still_collected(fal, make, tmp_path):
    _fail_once(fal, make)
    note = tmp_path / ".t_head.mp4.fal.json"
    job = json.loads(note.read_text())
    del job["submitted"]
    note.write_text(json.dumps(job))
    assert make() == b"clip 1"


def test_a_clock_set_back_a_little_keeps_a_fresh_job(fal, make):
    fal.clock = 1000.0
    _fail_once(fal, make)
    fal.clock = 0.0
    _fail_once(fal, make)
    assert make() == b"clip 1"


def test_a_result_without_an_address_does_not_block_every_retry(fal, make):
    fal.faults["result"] = [{"video": {}}]
    with pytest.raises(Exception, match="without media"):
        make()
    assert make() == b"clip 2"


def test_a_json_answer_is_not_a_clip(fal, make, tmp_path):
    fal.faults["file"] = [{"detail": "busy"}]
    with pytest.raises(Exception, match="application/json"):
        make()
    assert not (tmp_path / "t_head.mp4").exists()
    assert make() == b"clip 1"


@pytest.mark.parametrize("age", [0, 86400])
@pytest.mark.parametrize("code", [401, 403])
@pytest.mark.parametrize("kind", ["status", "result"])
def test_a_refused_key_keeps_the_job(fal, make, kind, code, age):
    _fail_once(fal, make)
    fal.clock += age
    fal.faults[kind] = [code]
    with pytest.raises(Exception, match=str(code)):
        make()
    assert make() == b"clip 1"
    assert len(fal.bought) == 1


def test_an_error_page_sent_as_200_is_not_a_clip(fal, make, tmp_path):
    fal.faults["file"] = [200]
    with pytest.raises(Exception, match="text/html"):
        make()
    assert not (tmp_path / "t_head.mp4").exists()
    assert make() == b"clip 1"


@pytest.mark.parametrize("fault", [502, DROP])
def test_a_submit_is_never_repeated(fal, make, fault):
    fal.faults["submit"] = [fault]
    with pytest.raises(Exception):
        make()
    assert len(fal.bought) == 1


def test_a_damaged_note_is_ignored(fal, make, tmp_path):
    (tmp_path / ".t_head.mp4.fal.json").write_text('{"inputs"')
    assert make() == b"clip 1"


def test_a_full_disk_leaves_no_half_clip_and_keeps_the_job(fal, make, tmp_path, monkeypatch):
    def full(src, dst):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        real = saasshorts.os.replace
        m.setattr(saasshorts.os, "replace",
                  lambda src, dst: full(src, dst) if dst.endswith(".mp4") else real(src, dst))
        with pytest.raises(OSError):
            make()
    assert not (tmp_path / "t_head.mp4").exists()
    assert make() == b"clip 1"
    assert len(fal.bought) == 1


def test_an_actor_picture_is_never_an_error_page(fal, tmp_path):
    fal.faults["file"] = [403]
    with pytest.raises(Exception, match="403"):
        saasshorts.generate_actor_images("a person", "test", str(tmp_path), "t", num_options=1)
    assert list(tmp_path.iterdir()) == []

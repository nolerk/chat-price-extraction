from pricex.candgen.regex import message_candidates
from pricex.models.features import dialog_features, parse_value
from pricex.utils.data import Dialog, Message
from pricex.utils.metric import macro_f1, score
from pricex.utils.submit import read, write


def _d(cid, vert, target):
    return Dialog(cid, vert, [Message(True, "x")], target)


def test_metric_matches_stepik_example():
    ds = [_d("007", "Goods", "13 тысяч"), _d("008", "Goods", "NONE"), _d("009", "Goods", "8.5к"),
          _d("010", "Goods", "шесть сотен"), _d("011", "Goods", "NONE")]
    preds = {"007": "13 тысяч", "008": "1 лям", "009": "8к", "010": "NONE", "011": "NONE"}
    s = score(preds, ds)["Goods"]
    assert (s.P, s.T, s.C) == (3, 3, 1)
    assert abs(s.f1 - 1 / 3) < 1e-9
    assert abs(macro_f1(score(preds, ds)) - 1 / 3) < 1e-9


def _texts(t):
    return {c.text for c in message_candidates(t)}


def test_candidates_keep_original_form():
    assert "12,5к" in _texts("отдадите за 12,5к?")
    assert "2 000 000" in _texts("в пределах 2 000 000.")
    assert "1000 руб" in _texts("за 1000 руб. отдадите")
    assert "10 т.р." in _texts("за 10 т.р. возьму")
    assert "сотку" in _texts("за сотку отдадите?")
    assert "1500р" in _texts("продают 1200-1500р.")
    assert "2.6" in _texts("2.6 рассмотрите?") and "2" in _texts("2.6 рассмотрите?")


def test_submit_roundtrip(tmp_path):
    ds = [_d("007", "Goods", "x"), _d("012", "Goods", "x"), _d("013", "Goods", "x")]
    preds = {"007": "13 тысяч", "012": "12,5к"}
    p = tmp_path / "answer.csv"
    write(preds, ds, p)
    assert read(p) == {"007": "13 тысяч", "012": "12,5к", "013": "NONE"}
    assert '"12,5к"' in p.read_text(encoding="utf-8")


def test_parse_value():
    assert parse_value("12,5к") == 12500
    assert parse_value("2 000 000") == 2e6
    assert parse_value("сотку") == 100
    assert parse_value("одна тысяча") == 1000
    assert parse_value("abc") != parse_value("abc")


def test_dialog_features_neighbours():
    d = Dialog("1", "Goods", [Message(False, "сколько?"), Message(True, "за 10 т.р. возьму")], "10 т.р.")
    rows = {r["text"]: r for r in dialog_features(d)}
    r = rows["10 т.р."]
    assert r["label"] == 1 and r["buyer"] == 1
    assert (r["prev_kind"], r["next_kind"]) == ("OTHER", "OTHER")
    assert (r["prev_ch"], r["next_ch"]) == (" ", " ")
    first = dialog_features(Dialog("2", "Goods", [Message(True, "5000")], "NONE"))[0]
    assert (first["prev_kind"], first["next_kind"]) == ("BOS", "EOS")
    assert (first["prev_ch"], first["next_ch"]) == ("", "")


def test_gliner_spans_and_cleanup():
    from pricex.candgen import gliner as G

    words = [w for w, _, _ in G.FineSplitter()("за380.000 12,5к?")]
    assert words == ["за", "380", ".", "000", "12", ",", "5", "к", "?"]
    ex = G.example("отдадите за 12,5к?", "12,5к")
    assert ex["ner"] == [[2, 5, G.LABEL]]
    assert "1.200" in G.variants("за 1.150-1.200?")
    assert "380.000" in G.variants("за380.000")
    assert "т.р." in G.variants("т.р.")


def _clean_env(monkeypatch):
    for k in ("CUDA_VISIBLE_DEVICES", "PRICEX_DEVICE", "PRICEX_GPU_IDS"):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)


def test_device_configure(monkeypatch):
    import os

    import pytest

    from pricex.utils import device

    _clean_env(monkeypatch)
    assert device.configure("cpu") == "cpu" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert device.configure("cuda:0, 2") == "cuda"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,2" and os.environ["PRICEX_GPU_IDS"] == "0,2"
    assert device.configure("cuda") == "cuda" and "PRICEX_GPU_IDS" not in os.environ
    for bad in ("gpu", "mps", "cuda:", "cuda:0,0", "cuda:a"):
        with pytest.raises(ValueError):
            device.configure(bad)


def test_device_cuda_without_gpu_fails_loudly(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from catboost.utils import get_gpu_device_count

    from pricex.models import ranker
    from pricex.utils import device

    _clean_env(monkeypatch)
    if torch.cuda.is_available() or get_gpu_device_count():
        pytest.skip("есть GPU")
    device.configure("cpu")
    assert device.get() == "cpu" and ranker._gpu_params() == {}
    device.configure("cuda:0")
    with pytest.raises(RuntimeError):
        device.get()
    with pytest.raises(RuntimeError):
        ranker._gpu_params()

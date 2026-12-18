"""End-to-end UI verification tests for `app.py` using Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _collect_all_text(at: AppTest) -> str:
    chunks = []
    for elem in list(at.markdown) + list(at.subheader) + list(at.caption) + list(at.info) + list(at.warning):
        chunks.append(str(getattr(elem, "value", "")))
    return "\n".join(chunks).lower()


def test_streamlit_app_renders_tr_and_switches_to_en() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception, f"Unexpected exception on TR render: {at.exception}"
    assert not at.error, f"Unexpected error box on TR render: {at.error}"
    assert at.session_state["lang"] == "tr"
    assert "scibert" not in _collect_all_text(at), "SciBERT should be completely removed from UI"

    # Verify 4 main tabs rendered in Turkish
    tab_labels_tr = [tab.label for tab in at.tabs]
    assert len(tab_labels_tr) == 4
    assert any("Canlı Tahmin" in lbl for lbl in tab_labels_tr)
    assert any("Model Karşılaştırması" in lbl for lbl in tab_labels_tr)
    assert any("Hata Analizi" in lbl for lbl in tab_labels_tr)
    assert any("Proje & Veri Hakkında" in lbl for lbl in tab_labels_tr)

    # Click a preset citation button (Result comparison example)
    preset_btn = at.button(key="preset_result_1")
    preset_btn.click().run()
    assert not at.exception
    assert "74.9%" in at.session_state["citation_input"]

    # Switch language to English using top-right EN toggle button
    en_btn = at.button(key="top_lang_en")
    en_btn.click().run()
    assert not at.exception
    assert not at.error
    assert at.session_state["lang"] == "en"
    assert "scibert" not in _collect_all_text(at), "SciBERT should be completely removed from EN UI"

    # Verify all 4 tabs translated cleanly to English
    tab_labels_en = [tab.label for tab in at.tabs]
    assert any("Live Prediction" in lbl for lbl in tab_labels_en)
    assert any("Model Comparison" in lbl for lbl in tab_labels_en)
    assert any("Error Analysis" in lbl for lbl in tab_labels_en)
    assert any("About Project" in lbl for lbl in tab_labels_en)

    # Switch back to Turkish via sidebar button
    sb_tr_btn = at.button(key="sb_lang_tr")
    sb_tr_btn.click().run()
    assert not at.exception
    assert at.session_state["lang"] == "tr"

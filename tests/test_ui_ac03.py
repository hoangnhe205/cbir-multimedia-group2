"""Kiểm thử tích hợp UI (AC03) trên `app.py` qua `streamlit.testing.v1.AppTest`.

Kịch bản AC03 (README Mục 7):
    1. Kéo cả 3 slider trọng số về 0 -> hiển thị `ERR_INVALID_WEIGHT` và chặn tìm kiếm.
    2. Tích cả Relevant & Irrelevant cho cùng 1 ảnh rồi bấm "Cập nhật tìm kiếm (Rocchio)"
       -> hiển thị `ERR_FEEDBACK_INVALID` và giữ nguyên kết quả cũ (BR04).

Ghi chú:
    - `app.py` tự nạp `data/index/cbir.faiss` nếu có, nếu không sẽ fallback sang 6 ảnh mẫu.
      Cả hai chế độ đều dùng được cho test này (test không ghi gì vào `data/`).
    - Kịch bản "tải file sai định dạng" của AC03 được chặn bởi `st.file_uploader(type=[...])`
      ở phía trình duyệt nên không giả lập được bằng AppTest; xem `tests/make_ac03_bad_files.py`
      và `docs/DEMO_SCRIPT.md` để kiểm tra thủ công. Phần logic lõi đã được kiểm tra
      trong `tests/test_trang_utils_color.py`.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = ROOT / "app.py"
TIMEOUT_S = 60  # Lần chạy đầu phải nạp FAISS + matplotlib, mặc định 3s của AppTest là không đủ

WEIGHT_SLIDER_LABELS = ("Màu sắc (HSV Histogram)", "Kết cấu (LBP)", "Hình dạng (HOG)")
SAMPLE_SELECT_LABEL = "Hoặc chọn nhanh ảnh mẫu:"
SAMPLE_NAME = "sample_red.png"
SEARCH_BUTTON_LABEL = "Tìm kiếm ảnh tương tự (Vòng 0)"
ROCCHIO_BUTTON_LABEL = "Cập nhật tìm kiếm (Rocchio)"


class TestUiAC03(unittest.TestCase):
    # ------------------------------------------------------------------ #
    # Tiện ích
    # ------------------------------------------------------------------ #
    def _run(self, at: AppTest) -> AppTest:
        at.run(timeout=TIMEOUT_S)
        self.assertFalse(at.exception, f"app.py bị crash: {[e.value for e in at.exception]}")
        return at

    def _new_app(self) -> AppTest:
        at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S)
        return self._run(at)

    def _button(self, at: AppTest, label: str):
        matches = [b for b in at.button if b.label == label]
        self.assertTrue(matches, f"Không tìm thấy nút '{label}'")
        return matches[0]

    def _select_sample_and_search(self, at: AppTest) -> AppTest:
        select = [s for s in at.selectbox if s.label == SAMPLE_SELECT_LABEL]
        self.assertTrue(select, "Không tìm thấy selectbox chọn ảnh mẫu")
        select[0].set_value(SAMPLE_NAME)
        self._run(at)
        self._button(at, SEARCH_BUTTON_LABEL).click()
        return self._run(at)

    @staticmethod
    def _all_error_texts(at: AppTest):
        texts = [e.value for e in at.error]
        texts += [e.value for e in at.sidebar.error]
        return texts

    # ------------------------------------------------------------------ #
    # AC03 - Kịch bản 1: cả 3 trọng số = 0
    # ------------------------------------------------------------------ #
    def test_all_weights_zero_shows_err_invalid_weight(self):
        at = self._new_app()
        sliders = [s for s in at.sidebar.slider if s.label in WEIGHT_SLIDER_LABELS]
        self.assertEqual(len(sliders), 3, "Phải có đúng 3 slider trọng số HSV/LBP/HOG trên sidebar")
        for slider in sliders:
            slider.set_value(0.0)
        self._run(at)

        sidebar_errors = [e.value for e in at.sidebar.error]
        self.assertTrue(
            any("ERR_INVALID_WEIGHT" in msg for msg in sidebar_errors),
            f"Sidebar không báo ERR_INVALID_WEIGHT. Lỗi hiện có: {sidebar_errors}",
        )

        # Thử tìm kiếm khi trọng số không hợp lệ -> phải bị chặn, không có kết quả.
        self._select_sample_and_search(at)
        self.assertTrue(
            any("ERR_INVALID_WEIGHT" in msg for msg in self._all_error_texts(at)),
            "Bấm tìm kiếm với trọng số 0 phải báo ERR_INVALID_WEIGHT",
        )
        self.assertEqual(at.session_state["search_results"], [], "Không được trả kết quả khi trọng số = 0")

    # ------------------------------------------------------------------ #
    # AC03 - Kịch bản 2: tích trùng Relevant & Irrelevant (BR04)
    # ------------------------------------------------------------------ #
    def test_conflicting_feedback_shows_err_feedback_invalid_and_keeps_results(self):
        at = self._new_app()
        self._select_sample_and_search(at)

        results_before = [dict(item) for item in at.session_state["search_results"]]
        self.assertTrue(results_before, "Vòng 0 phải trả về kết quả để thử phản hồi")
        query_before = np.array(at.session_state["query_vector"], copy=True)
        round_before = at.session_state["feedback_round"]

        first = results_before[0]
        key_suffix = f"r{round_before}_img{first['image_id']}_1"
        at.checkbox(key=f"rel_{key_suffix}").check()
        at.checkbox(key=f"irrel_{key_suffix}").check()
        self._run(at)

        self._button(at, ROCCHIO_BUTTON_LABEL).click()
        self._run(at)

        errors = self._all_error_texts(at)
        self.assertTrue(
            any("ERR_FEEDBACK_INVALID" in msg for msg in errors),
            f"Không báo ERR_FEEDBACK_INVALID. Lỗi hiện có: {errors}",
        )
        self.assertEqual(at.session_state["feedback_round"], round_before, "Không được tăng vòng phản hồi")
        self.assertEqual(at.session_state["search_results"], results_before, "Kết quả cũ phải được giữ nguyên")
        np.testing.assert_array_equal(at.session_state["query_vector"], query_before)


if __name__ == "__main__":
    unittest.main()

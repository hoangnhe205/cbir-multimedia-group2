"""Định nghĩa hệ thống mã lỗi và Custom Exception chuẩn cho dự án CBIR.

Phụ trách: Dương Quỳnh Trang (2351160559) - nhánh `feature/color-utils`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class CBIRError(Exception):
    """Lớp ngoại lệ cơ sở cho toàn bộ hệ thống CBIR.

    Attributes:
        code: Mã lỗi chuẩn (VD: 'ERR_INVALID_IMAGE').
        message: Thông điệp lỗi dễ hiểu bằng tiếng Việt.
        details: Thông tin bổ sung phục vụ debug/log (tùy chọn).
    """

    default_code: str = "ERR_CBIR_INTERNAL"
    default_message: str = "Đã xảy ra lỗi nội bộ trong hệ thống CBIR."

    def __init__(
        self,
        message: Optional[str] = None,
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.code: str = code or self.default_code
        self.message: str = message or self.default_message
        self.details: Dict[str, Any] = details or {}
        super().__init__(f"[{self.code}] {self.message}")

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi ngoại lệ thành dictionary chuẩn hóa để ghi log hoặc hiển thị UI."""
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


class InvalidImageError(CBIRError):
    """Ném ra khi file ảnh không tồn tại, bị hỏng hoặc sai định dạng (không phải JPG/PNG)."""

    default_code = "ERR_INVALID_IMAGE"
    default_message = "Ảnh đầu vào không hợp lệ. Hệ thống chỉ hỗ trợ định dạng JPG/JPEG và PNG."


class ImageSizeLimitError(CBIRError):
    """Ném ra khi dung lượng file ảnh vượt quá giới hạn cho phép (BR02: tối đa 10MB)."""

    default_code = "ERR_IMAGE_TOO_LARGE"
    default_message = "Dung lượng ảnh vượt quá giới hạn cho phép (tối đa 10MB)."


class FeatureExtractionError(CBIRError):
    """Ném ra khi xảy ra lỗi trong quá trình trích xuất đặc trưng HSV, LBP, HOG hoặc ghép vector."""

    default_code = "ERR_FEATURE_EXTRACTION"
    default_message = "Không thể trích xuất đặc trưng từ ảnh đầu vào."


class InvalidWeightError(CBIRError):
    """Ném ra khi bộ trọng số đặc trưng không hợp lệ (âm hoặc tổng bằng 0)."""

    default_code = "ERR_INVALID_WEIGHT"
    default_message = "Trọng số đặc trưng không hợp lệ (phải >= 0 và có ít nhất một trọng số > 0)."


class IndexNotFoundError(CBIRError):
    """Ném ra khi không tìm thấy file chỉ mục FAISS (.faiss) hoặc metadata (.pkl)."""

    default_code = "ERR_INDEX_NOT_FOUND"
    default_message = "Không tìm thấy dữ liệu chỉ mục FAISS. Vui lòng chạy lập chỉ mục offline trước."


class IndexDimensionMismatchError(CBIRError):
    """Ném ra khi số chiều vector truy vấn không khớp với số chiều của chỉ mục FAISS."""

    default_code = "ERR_INDEX_DIMENSION_MISMATCH"
    default_message = "Số chiều vector truy vấn không khớp với chỉ mục FAISS hiện tại."


class InvalidFeedbackError(CBIRError):
    """Ném ra khi lựa chọn phản hồi tương tác (Relevant/Irrelevant) không hợp lệ."""

    default_code = "ERR_FEEDBACK_INVALID"
    default_message = (
        "Dữ liệu phản hồi không hợp lệ (cần chọn ít nhất một ảnh và không được chọn trùng "
        "vừa Relevant vừa Irrelevant)."
    )


class EvaluationDataError(CBIRError):
    """Ném ra khi dữ liệu nhãn ground-truth hoặc danh sách kết quả đánh giá không hợp lệ."""

    default_code = "ERR_EVALUATION_DATA"
    default_message = "Dữ liệu đánh giá không hợp lệ hoặc thiếu nhãn ground-truth."


__all__ = [
    "CBIRError",
    "InvalidImageError",
    "ImageSizeLimitError",
    "FeatureExtractionError",
    "InvalidWeightError",
    "IndexNotFoundError",
    "IndexDimensionMismatchError",
    "InvalidFeedbackError",
    "EvaluationDataError",
]

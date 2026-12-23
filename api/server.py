"""REST API FastAPI cho hệ thống tìm kiếm ảnh tương tự CBIR (v2.0 Phần 2).

Đồ án môn Đa phương tiện - Nhóm 2 (65HTTT).
Chạy dịch vụ:
    uvicorn api.server:app --host 0.0.0.0 --port 8000
Swagger UI mặc định tại:
    http://localhost:8000/docs
"""

from __future__ import annotations

import importlib
import inspect
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.errors import CBIRError, InvalidImageError
from core.features import color as color_module
from core.features import shape as shape_module
from core.features import texture as texture_module
from core.features.fusion import DEFAULT_WEIGHTS, FUSED_DIM, extract_all_features, validate_weights
from core.image_utils import SUPPORTED_EXTENSIONS, load_and_preprocess_image
from core.indexing import indexer as indexer_module
from core.indexing.indexer import FaissIndexer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index"


def crop_rgb_image(
    image_rgb: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    target_size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Cắt vùng ảnh RGB theo tọa độ tỷ lệ [0.0..1.0] và resize về kích thước chuẩn."""
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise InvalidImageError("Ảnh đầu vào để cắt vùng phải là mảng RGB (H, W, 3).")
    h, w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    coords = (float(x1), float(y1), float(x2), float(y2))
    if not all(np.isfinite(c) for c in coords):
        raise InvalidImageError("Tọa độ cắt vùng chứa giá trị không hữu hạn.")
    cx1, cy1, cx2, cy2 = coords
    if not (0.0 <= cx1 < cx2 <= 1.0 and 0.0 <= cy1 < cy2 <= 1.0):
        raise InvalidImageError(
            "Tọa độ cắt vùng không hợp lệ: yêu cầu 0 <= x1 < x2 <= 1 và 0 <= y1 < y2 <= 1."
        )
    px1 = max(0, min(w - 1, int(round(cx1 * w))))
    py1 = max(0, min(h - 1, int(round(cy1 * h))))
    px2 = max(px1 + 1, min(w, int(round(cx2 * w))))
    py2 = max(py1 + 1, min(h, int(round(cy2 * h))))
    cropped = image_rgb[py1:py2, px1:px2]
    resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized, dtype=np.uint8)


class TextSearchRequest(BaseModel):
    """Dữ liệu đầu vào cho endpoint tìm kiếm ngữ nghĩa CLIP Text-to-Image."""

    query: str = Field(..., min_length=1, description="Mô tả văn bản tìm kiếm ảnh (VD: 'a red bus')")
    top_k: int = Field(10, ge=1, le=200, description="Số lượng ảnh trả về tối đa")
    class_filter: Optional[str] = Field(None, description="Tùy chọn lọc kết quả theo nhãn lớp")


class CBIRService:
    """Quản lý vòng đời chỉ mục FAISS (Early, Late Fusion, CLIP) độc lập thư mục dữ liệu.

    Cho phép inject `index_dir` tạm trong kiểm thử để không bao giờ ghi đè `data/index/` thật.
    """

    def __init__(self, index_dir: Optional[Union[str, Path]] = None) -> None:
        self.index_dir = Path(index_dir) if index_dir is not None else DEFAULT_INDEX_DIR
        self.index_file = self.index_dir / "cbir.faiss"
        self.metadata_file = self.index_dir / "metadata.pkl"
        self.late_index_files: Dict[str, Path] = {
            "hsv": self.index_dir / "cbir_hsv.faiss",
            "lbp": self.index_dir / "cbir_lbp.faiss",
            "hog": self.index_dir / "cbir_hog.faiss",
        }
        self.clip_index_file = self.index_dir / "cbir_clip.faiss"
        self.upload_dir = self.index_dir / "uploaded_images"

        self._early_indexer: Optional[FaissIndexer] = None
        self._is_real_index: bool = False
        self._late_indexer: Optional[Any] = None
        self._clip_indexer: Optional[FaissIndexer] = None

    def get_early_indexer(self, force_reload: bool = False) -> FaissIndexer:
        """Nạp hoặc trả về `FaissIndexer` cho chế độ Early Fusion (fallback ảnh mẫu nếu chưa có index)."""
        if self._early_indexer is None or force_reload:
            indexer = FaissIndexer(dimension=FUSED_DIM)
            if self.index_file.exists() and self.metadata_file.exists():
                indexer.load_index(self.index_file, self.metadata_file)
                self._is_real_index = True
            else:
                self._is_real_index = False
            self._early_indexer = indexer
        return self._early_indexer

    def check_late_fusion_status(self) -> Tuple[bool, str, Optional[Any]]:
        """Kiểm tra động `MultiIndexLateFusion` (hoặc `LateFusionIndexer`) và 3 file `.faiss`."""
        late_cls = getattr(indexer_module, "MultiIndexLateFusion", None)
        if late_cls is None:
            late_cls = getattr(indexer_module, "LateFusionIndexer", None)
        if late_cls is None:
            return (
                False,
                "Lớp MultiIndexLateFusion chưa có trong core/indexing/indexer.py.",
                None,
            )
        missing = [p.name for p in self.late_index_files.values() if not p.exists()]
        if not self.metadata_file.exists():
            missing.append(self.metadata_file.name)
        if missing:
            return (
                False,
                f"Thiếu file chỉ mục Late Fusion: {', '.join(missing)}. "
                "Hãy chạy `python -m scripts.build_index --mode late`.",
                None,
            )
        return True, "Sẵn sàng Dynamic Late Fusion (HSV + LBP + HOG).", late_cls

    def check_clip_status(self) -> Tuple[bool, str, Optional[Any]]:
        """Kiểm tra động module CLIP `core.features.deep` và file `cbir_clip.faiss`."""
        try:
            deep_mod = importlib.import_module("core.features.deep")
        except Exception:
            return (
                False,
                "Chế độ CLIP Text-to-Image chưa sẵn sàng: chưa có module `core/features/deep.py`. "
                "Hãy cài `pip install -r requirements-dl.txt` và build `data/index/cbir_clip.faiss`.",
                None,
            )

        is_avail_fn = getattr(deep_mod, "is_clip_available", None)
        try:
            clip_ready = bool(is_avail_fn()) if callable(is_avail_fn) else False
        except Exception:
            clip_ready = False

        if not clip_ready:
            return (
                False,
                "Thư viện Deep Learning cho CLIP chưa được cài đặt. "
                "Vui lòng chạy `pip install -r requirements-dl.txt` và build `cbir_clip.faiss`.",
                None,
            )
        if not self.clip_index_file.exists() or not self.metadata_file.exists():
            return (
                False,
                "CLIP đã cài nhưng chưa tìm thấy file chỉ mục `cbir_clip.faiss` hoặc `metadata.pkl`.",
                None,
            )
        return True, "Sẵn sàng CLIP Text-to-Image.", deep_mod

    def get_health(self) -> Dict[str, Any]:
        """Tổng hợp trạng thái server, số ảnh hiện có và mức độ sẵn sàng của các chế độ tìm kiếm."""
        indexer = self.get_early_indexer()
        total_images = indexer.get_total_images()
        late_ok, late_detail, _ = self.check_late_fusion_status()
        clip_ok, clip_detail, _ = self.check_clip_status()
        early_detail = (
            f"Đã nạp chỉ mục thật ({total_images} ảnh)."
            if self._is_real_index
            else f"Chưa có cbir.faiss, đang chạy dự phòng ảnh mẫu ({total_images} ảnh)."
        )
        return {
            "status": "ok",
            "total_images": total_images,
            "is_real_index": self._is_real_index,
            "modes": {
                "early": {"available": True, "detail": early_detail},
                "late": {"available": late_ok, "detail": late_detail},
                "clip": {"available": clip_ok, "detail": clip_detail},
            },
        }

    def search_image(
        self,
        image_bytes: bytes,
        filename: Optional[str],
        top_k: int = 10,
        mode: str = "early",
        weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
        class_filter: Optional[str] = None,
        rerank: bool = False,
        crop_box: Optional[Tuple[float, float, float, float]] = None,
    ) -> Dict[str, Any]:
        """Thực thi tìm kiếm ảnh theo chế độ `early` hoặc `late` (hỗ trợ crop, filter lớp, rerank)."""
        mode_norm = str(mode or "early").strip().lower()
        if mode_norm not in {"early", "late"}:
            raise HTTPException(
                status_code=400,
                detail="Tham số `mode` chỉ hỗ trợ 'early' hoặc 'late'.",
            )
        if top_k <= 0:
            raise HTTPException(status_code=400, detail="Tham số `top_k` phải lớn hơn 0.")

        norm_weights = validate_weights(weights)
        labels: Optional[Sequence[str]] = (
            [class_filter.strip()] if class_filter and class_filter.strip() else None
        )

        t_start = time.perf_counter()
        img_rgb = load_and_preprocess_image(image_bytes, filename=filename)
        if crop_box is not None:
            img_rgb = crop_rgb_image(img_rgb, *crop_box)

        if mode_norm == "late":
            late_ok, late_msg, late_cls = self.check_late_fusion_status()
            if not late_ok or late_cls is None:
                raise HTTPException(status_code=503, detail=late_msg)

            hsv_vec = color_module.extract_hsv_histogram(img_rgb)
            lbp_vec = texture_module.extract_lbp_features(img_rgb)
            hog_vec = shape_module.extract_hog_features(img_rgb)

            if self._late_indexer is None:
                late_indexer = late_cls()
                if callable(getattr(late_indexer, "load_indices", None)):
                    late_indexer.load_indices(
                        hsv_index_path=self.late_index_files["hsv"],
                        lbp_index_path=self.late_index_files["lbp"],
                        hog_index_path=self.late_index_files["hog"],
                        metadata_path=self.metadata_file,
                    )
                elif callable(getattr(late_indexer, "load_indexes", None)):
                    late_indexer.load_indexes(
                        hsv_index_path=self.late_index_files["hsv"],
                        lbp_index_path=self.late_index_files["lbp"],
                        hog_index_path=self.late_index_files["hog"],
                        metadata_path=self.metadata_file,
                    )
                else:
                    late_indexer.load_index(self.index_dir, self.metadata_file)
                self._late_indexer = late_indexer

            search_late_fn = getattr(self._late_indexer, "search_late_fusion", None)
            if callable(search_late_fn):
                kwargs: Dict[str, Any] = {
                    "query_hsv": hsv_vec,
                    "query_lbp": lbp_vec,
                    "query_hog": hog_vec,
                    "weights": norm_weights,
                    "top_k": top_k,
                }
                if labels is not None and "labels" in inspect.signature(search_late_fn).parameters:
                    kwargs["labels"] = list(labels)
                results = search_late_fn(**kwargs)
            else:
                search_fn = getattr(self._late_indexer, "search")
                results = search_fn(hsv_vec, lbp_vec, hog_vec, weights=norm_weights, top_k=top_k)
        else:
            indexer = self.get_early_indexer()
            query_vec = extract_all_features(img_rgb, weights=norm_weights)
            search_kwargs: Dict[str, Any] = {"top_k": top_k}
            params = inspect.signature(indexer.search).parameters
            if labels is not None and "labels" in params:
                search_kwargs["labels"] = list(labels)
            if rerank and "rerank" in params:
                search_kwargs["rerank"] = True
            results = indexer.search(query_vec, **search_kwargs)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        return {
            "mode": mode_norm,
            "top_k": top_k,
            "elapsed_ms": elapsed_ms,
            "weights": list(norm_weights),
            "class_filter": labels[0] if labels else None,
            "crop_applied": crop_box is not None,
            "total_results": len(results),
            "results": results,
        }

    def search_text(
        self,
        query: str,
        top_k: int = 10,
        class_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Thực thi tìm kiếm ngữ nghĩa CLIP Text-to-Image (trả 503 nếu chưa cài CLIP/chưa có index)."""
        cleaned = str(query or "").strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Câu truy vấn văn bản không được để trống.")

        clip_ok, clip_msg, deep_mod = self.check_clip_status()
        if not clip_ok or deep_mod is None:
            raise HTTPException(status_code=503, detail=clip_msg)

        text_fn = (
            getattr(deep_mod, "extract_clip_text_features", None)
            or getattr(deep_mod, "encode_text", None)
            or getattr(deep_mod, "extract_text_features", None)
        )
        if not callable(text_fn):
            raise HTTPException(
                status_code=503,
                detail="Module `core.features.deep` chưa cung cấp hàm mã hóa văn bản CLIP.",
            )

        t_start = time.perf_counter()
        query_vec = np.asarray(text_fn(cleaned), dtype=np.float32).reshape(-1)
        if self._clip_indexer is None or self._clip_indexer.dimension != int(query_vec.shape[0]):
            clip_indexer = FaissIndexer(dimension=int(query_vec.shape[0]))
            clip_indexer.load_index(self.clip_index_file, self.metadata_file)
            self._clip_indexer = clip_indexer

        labels = [class_filter.strip()] if class_filter and class_filter.strip() else None
        search_kwargs: Dict[str, Any] = {"top_k": top_k}
        if labels is not None and "labels" in inspect.signature(self._clip_indexer.search).parameters:
            search_kwargs["labels"] = labels
        results = self._clip_indexer.search(query_vec, **search_kwargs)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        return {
            "mode": "clip",
            "query": cleaned,
            "top_k": top_k,
            "elapsed_ms": elapsed_ms,
            "total_results": len(results),
            "results": results,
        }

    def add_image(
        self,
        image_bytes: bytes,
        filename: Optional[str],
        label: str,
    ) -> Dict[str, Any]:
        """Thêm 1 ảnh mới kèm nhãn lớp vào chỉ mục động và lưu lại xuống `index_dir`."""
        cleaned_label = str(label or "").strip()
        if not cleaned_label:
            raise HTTPException(status_code=400, detail="Nhãn lớp `label` không được để trống.")

        img_rgb = load_and_preprocess_image(image_bytes, filename=filename)
        fused_vec = extract_all_features(img_rgb, weights=DEFAULT_WEIGHTS)

        indexer = self.get_early_indexer()
        prev_real_count = int(indexer.index.ntotal) if indexer.index is not None else 0
        next_id = (
            0
            if indexer.index is None
            else max((int(item.get("image_id", -1)) for item in indexer.metadata), default=-1) + 1
        )

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename or f"upload_{next_id}.png").name
        ext = Path(safe_name).suffix.lower() or ".png"
        if ext not in SUPPORTED_EXTENSIONS:
            ext = ".png"
        stem = Path(safe_name).stem or f"image_{next_id}"
        saved_path = self.upload_dir / f"{next_id}_{stem}{ext}"
        saved_path.write_bytes(image_bytes)

        meta_entry = {
            "image_id": next_id,
            "image_path": str(saved_path),
            "label": cleaned_label,
        }
        indexer.add_vectors(fused_vec.reshape(1, -1), [meta_entry])
        indexer.save_index(self.index_file, self.metadata_file)
        self._is_real_index = True

        # Đồng bộ 3 chỉ mục Late Fusion nếu tồn tại và khớp số lượng trước khi thêm
        self._sync_late_indices_on_add(img_rgb, meta_entry, prev_real_count)
        self._late_indexer = None

        return {
            "status": "added",
            "image_id": next_id,
            "label": cleaned_label,
            "image_path": str(saved_path),
            "total_images": indexer.get_total_images(),
        }

    def _sync_late_indices_on_add(
        self,
        img_rgb: np.ndarray,
        meta_entry: Dict[str, Any],
        prev_count: int,
    ) -> None:
        if prev_count <= 0 or not all(p.exists() for p in self.late_index_files.values()):
            return
        try:
            hsv_vec = color_module.extract_hsv_histogram(img_rgb).reshape(1, -1)
            lbp_vec = texture_module.extract_lbp_features(img_rgb).reshape(1, -1)
            hog_vec = shape_module.extract_hog_features(img_rgb).reshape(1, -1)
            vecs = {"hsv": hsv_vec, "lbp": lbp_vec, "hog": hog_vec}
            # Đọc lại từ chỉ mục cũ bằng metadata cũ (trước khi thêm phần tử mới)
            early_meta = self.get_early_indexer().metadata
            if len(early_meta) != prev_count + 1:
                return
            for name, path in self.late_index_files.items():
                sub = FaissIndexer()
                faiss = importlib.import_module("faiss")
                raw_idx = faiss.read_index(str(path))
                if int(raw_idx.ntotal) != prev_count:
                    continue
                sub.index = raw_idx
                sub.dim = int(raw_idx.d)
                sub.dimension = int(raw_idx.d)
                sub.metadata = list(early_meta[:-1])
                sub.add_vectors(vecs[name], [meta_entry])
                sub.save_index(path, self.metadata_file)
        except Exception:
            pass

    def delete_image(self, image_id: int) -> Dict[str, Any]:
        """Xóa ảnh theo `image_id` khỏi chỉ mục động và lưu lại xuống `index_dir`."""
        indexer = self.get_early_indexer()
        if indexer.index is None:
            raise HTTPException(
                status_code=404,
                detail="Chưa có chỉ mục FAISS thật để xóa ảnh.",
            )
        removed = indexer.remove_by_ids([int(image_id)])
        if removed == 0:
            raise HTTPException(
                status_code=404,
                detail=f"Không tìm thấy ảnh có image_id={image_id} trong chỉ mục.",
            )
        indexer.save_index(self.index_file, self.metadata_file)
        self._late_indexer = None
        return {
            "status": "deleted",
            "image_id": int(image_id),
            "removed": int(removed),
            "total_images": indexer.get_total_images(),
        }


_DEFAULT_SERVICE = CBIRService()


def get_cbir_service() -> CBIRService:
    """FastAPI dependency trả về `CBIRService` mặc định (có thể override khi test)."""
    return _DEFAULT_SERVICE


def create_app(index_dir: Optional[Union[str, Path]] = None) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI; truyền `index_dir` riêng để cô lập môi trường kiểm thử."""
    service_instance = CBIRService(index_dir=index_dir) if index_dir is not None else _DEFAULT_SERVICE

    def _service_dep() -> CBIRService:
        return service_instance

    fastapi_app = FastAPI(
        title="CBIR Multimedia REST API (Nhóm 2 - 65HTTT)",
        description=(
            "API tìm kiếm ảnh tương tự theo nội dung (Early Fusion, Dynamic Late Fusion, "
            "CLIP Text-to-Image, Crop-to-Search và quản trị chỉ mục FAISS động)."
        ),
        version="2.0.0",
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    dep = get_cbir_service if index_dir is None else _service_dep

    @fastapi_app.get("/health", summary="Kiểm tra trạng thái server & các chế độ tìm kiếm")
    def health(service: CBIRService = Depends(dep)) -> Dict[str, Any]:
        return service.get_health()

    @fastapi_app.post("/search", summary="Tìm kiếm ảnh tương tự (Early / Late Fusion + Crop + Filter)")
    async def search(
        file: UploadFile = File(..., description="Ảnh truy vấn JPG/PNG (tối đa 10MB)"),
        top_k: int = Form(10),
        mode: str = Form("early"),
        w_hsv: float = Form(0.4),
        w_lbp: float = Form(0.3),
        w_hog: float = Form(0.3),
        class_filter: Optional[str] = Form(None),
        rerank: bool = Form(False),
        x1: Optional[float] = Form(None),
        y1: Optional[float] = Form(None),
        x2: Optional[float] = Form(None),
        y2: Optional[float] = Form(None),
        service: CBIRService = Depends(dep),
    ) -> Dict[str, Any]:
        raw_bytes = await file.read()
        crop_box: Optional[Tuple[float, float, float, float]] = None
        if any(coord is not None for coord in (x1, y1, x2, y2)):
            crop_box = (
                0.0 if x1 is None else float(x1),
                0.0 if y1 is None else float(y1),
                1.0 if x2 is None else float(x2),
                1.0 if y2 is None else float(y2),
            )
        try:
            return service.search_image(
                image_bytes=raw_bytes,
                filename=file.filename,
                top_k=top_k,
                mode=mode,
                weights=(w_hsv, w_lbp, w_hog),
                class_filter=class_filter,
                rerank=rerank,
                crop_box=crop_box,
            )
        except CBIRError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message}) from exc

    @fastapi_app.post("/search/text", summary="Tìm kiếm ngữ nghĩa CLIP Text-to-Image")
    def search_text(
        payload: TextSearchRequest,
        service: CBIRService = Depends(dep),
    ) -> Dict[str, Any]:
        try:
            return service.search_text(
                query=payload.query,
                top_k=payload.top_k,
                class_filter=payload.class_filter,
            )
        except CBIRError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message}) from exc

    @fastapi_app.post("/index/add", summary="Thêm ảnh mới kèm nhãn lớp vào chỉ mục động")
    async def add_to_index(
        file: UploadFile = File(..., description="File ảnh JPG/PNG cần thêm vào chỉ mục"),
        label: str = Form(..., description="Nhãn lớp (label) của ảnh"),
        service: CBIRService = Depends(dep),
    ) -> Dict[str, Any]:
        raw_bytes = await file.read()
        try:
            return service.add_image(image_bytes=raw_bytes, filename=file.filename, label=label)
        except CBIRError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message}) from exc

    @fastapi_app.delete("/index/{image_id}", summary="Xóa ảnh theo ID khỏi chỉ mục động")
    def delete_from_index(
        image_id: int,
        service: CBIRService = Depends(dep),
    ) -> Dict[str, Any]:
        try:
            return service.delete_image(image_id=image_id)
        except CBIRError as exc:
            raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message}) from exc

    return fastapi_app


app = create_app()

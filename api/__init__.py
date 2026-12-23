"""Gói REST API FastAPI cho hệ thống tìm kiếm ảnh tương tự CBIR (Nhóm 2 - 65HTTT)."""

from api.server import CBIRService, app, create_app, get_cbir_service

__all__ = ["CBIRService", "app", "create_app", "get_cbir_service"]

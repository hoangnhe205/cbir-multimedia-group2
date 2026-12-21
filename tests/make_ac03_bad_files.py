"""Script tiện ích tạo 3 file lỗi để kiểm thử TAY điều kiện nghiệm thu AC03 trên giao diện.

File được ghi vào thư mục tạm của hệ điều hành (Windows: `%TEMP%\\cbir_ac03_test`),
KHÔNG ghi vào repo nên không làm bẩn Git.

    wrong_format.txt   -> file văn bản (sai định dạng)          -> kỳ vọng ERR_INVALID_IMAGE
    corrupt_image.jpg  -> đuôi .jpg nhưng nội dung hỏng          -> kỳ vọng ERR_INVALID_IMAGE
    oversize_11mb.png  -> PNG hợp lệ được đệm lên ~11MB (>10MB)  -> kỳ vọng ERR_IMAGE_TOO_LARGE

Cách dùng (từ thư mục gốc dự án, đã kích hoạt venv):
    python tests/make_ac03_bad_files.py            # tạo file
    python tests/make_ac03_bad_files.py --clean    # xóa thư mục sau khi demo xong
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict

from PIL import Image

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "cbir_ac03_test"
OVERSIZE_BYTES = 11 * 1024 * 1024


def make_bad_files(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, Path]:
    """Tạo 3 file lỗi trong `out_dir` và trả về dict {tên: đường dẫn}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wrong_format = out_dir / "wrong_format.txt"
    wrong_format.write_text(
        "Day la file van ban, khong phai anh JPG/PNG (AC03 - ERR_INVALID_IMAGE).\n", encoding="utf-8"
    )

    corrupt = out_dir / "corrupt_image.jpg"
    # Header JPEG (SOI + APP0) giả, phần thân là rác -> Pillow không giải mã được.
    corrupt.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x13\x37CORRUPTED" * 200)

    oversize = out_dir / "oversize_11mb.png"
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (200, 30, 30)).save(buf, format="PNG")
    png = buf.getvalue()
    # Đệm byte 0 sau chunk IEND: file vẫn mở được bằng Pillow nhưng dung lượng > 10MB (BR02).
    oversize.write_bytes(png + b"\x00" * (OVERSIZE_BYTES - len(png)))

    return {"wrong_format": wrong_format, "corrupt_image": corrupt, "oversize_11mb": oversize}


def clean(out_dir: Path = DEFAULT_OUT_DIR) -> None:
    shutil.rmtree(out_dir, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Tạo file lỗi phục vụ kiểm thử tay AC03.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Thư mục đích (mặc định %%TEMP%%)")
    parser.add_argument("--clean", action="store_true", help="Xóa thư mục file lỗi rồi thoát")
    args = parser.parse_args(argv)

    if args.clean:
        clean(args.out)
        print(f"Đã xóa thư mục: {args.out}")
        return 0

    files = make_bad_files(args.out)
    print(f"Đã tạo file kiểm thử AC03 trong: {args.out}")
    for name, path in files.items():
        print(f"  - {path.name:<20} {path.stat().st_size:>12,} bytes")
    print("Tải từng file lên app (streamlit run app.py) để kiểm tra mã lỗi hiển thị.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

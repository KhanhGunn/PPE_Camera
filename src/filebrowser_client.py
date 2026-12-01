"""Client kết nối máy chủ File Browser trong mạng LAN qua biến môi trường FB_URL, FB_USER, FB_PASS."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
from pathlib import Path
import threading
from typing import Any
from urllib.parse import quote

from dotenv import load_dotenv
import requests
from tqdm import tqdm

ALLOWED_CAMERAS = [
    "FE01-1F-KIT-01",
    "FE01-1F-KIT-02",
    "FE01-4F-KIT-01",
    "GS01-1F-KIT-01",
    "GS01-1F-KIT-02",
    "GS01-1F-KIT-03",
    "GS02-1F-KIT-01",
    "GS02-1F-KIT-02",
    "GS02-1F-KIT-03",
    "GS03-1F-KIT-01",
    "GS03-1F-KIT-02",
]
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def load_credentials() -> tuple[str, str, str]:
    """Đọc FB_URL, FB_USER, FB_PASS từ biến môi trường (hoặc file .env cục bộ)."""
    load_dotenv()
    url = os.environ.get("FB_URL", "").strip().rstrip("/")
    user = os.environ.get("FB_USER", "").strip()
    password = os.environ.get("FB_PASS", "").strip()

    missing = [
        name
        for name, val in (("FB_URL", url), ("FB_USER", user), ("FB_PASS", password))
        if not val
    ]
    if missing:
        raise EnvironmentError(
            f"Thiếu biến môi trường: {', '.join(missing)}. "
            "Hãy thiết lập trong PowerShell ($env:FB_URL=...) hoặc tạo file .env cục bộ."
        )
    return url, user, password


class FileBrowserClient:
    """Giao tiếp REST API của File Browser để duyệt và tải video song song nhiều luồng."""

    def __init__(self, base_url: str, username: str, password: str, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._thread_local = threading.local()
        self.token = self._login(username, password)

    def _get_session(self) -> requests.Session:
        """Mỗi thread dùng 1 requests.Session riêng để tải song song an toàn."""
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"X-Auth": self.token})
            self._thread_local.session = sess
        return sess

    def _login(self, username: str, password: str) -> str:
        resp = requests.post(
            f"{self.base_url}/api/login",
            json={"username": username, "password": password},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        text = resp.text.strip()
        if text.startswith("{"):
            return str(resp.json().get("token", "")).strip()
        return text

    @staticmethod
    def _encode_remote_path(remote_path: str) -> str:
        clean = "/" + remote_path.strip("/")
        if clean == "/":
            return "/"
        return "/" + "/".join(quote(part, safe="") for part in clean.strip("/").split("/"))

    def list_dir(self, remote_path: str = "/") -> list[dict[str, Any]]:
        """Liệt kê file và thư mục con tại một đường dẫn trên File Browser."""
        encoded = self._encode_remote_path(remote_path)
        resp = self._get_session().get(
            f"{self.base_url}/api/resources{encoded}",
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return list(resp.json().get("items", []))

    def list_camera_videos(self, camera: str, date_str: str) -> list[dict[str, Any]]:
        """Liệt kê trực tiếp toàn bộ video trong /{camera}/{date_str} (không chạm tới ngày khác)."""
        remote_dir = f"/{camera}/{date_str}"
        try:
            items = self.list_dir(remote_dir)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return []
            raise

        videos = [
            {
                "name": item["name"],
                "path": item.get("path") or f"{remote_dir}/{item['name']}",
                "size": int(item.get("size", 0)),
            }
            for item in items
            if not item.get("isDir") and Path(item["name"]).suffix.lower() in VIDEO_EXTS
        ]
        videos.sort(key=lambda x: x["name"])
        return videos

    def download_file(self, remote_path: str, local_path: Path, expected_size: int = 0) -> bool:
        """Tải 1 file vào .part rồi đổi tên khi đủ; bỏ qua nếu file đã tồn tại đủ dung lượng."""
        if local_path.exists() and expected_size > 0 and local_path.stat().st_size == expected_size:
            return False

        local_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = self._encode_remote_path(remote_path)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")

        try:
            with self._get_session().get(
                f"{self.base_url}/api/raw{encoded}",
                stream=True,
                timeout=self.timeout,
            ) as resp:
                resp.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            if expected_size > 0 and tmp_path.stat().st_size != expected_size:
                raise IOError(
                    f"Dung lượng tải về không khớp ({tmp_path.stat().st_size} != {expected_size})"
                )
            tmp_path.replace(local_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return True


def _download_tasks(
    client: FileBrowserClient,
    tasks: list[tuple[str, Path, int]],
    workers: int,
    error_log: Path,
) -> tuple[int, int, int]:
    """Chạy tải song song nhiều luồng và ghi lại các file bị lỗi vào error_log."""
    downloaded = 0
    skipped = 0
    failed = 0
    log_lock = threading.Lock()
    error_log.parent.mkdir(parents=True, exist_ok=True)

    def _run_one(remote_path: str, dest: Path, size: int) -> str:
        did_dl = client.download_file(remote_path, dest, expected_size=size)
        return "downloaded" if did_dl else "skipped"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(_run_one, remote_path, dest, size): (remote_path, dest)
            for remote_path, dest, size in tasks
        }
        with tqdm(total=len(tasks), unit="video", desc="Đang tải video") as pbar:
            for future in as_completed(future_map):
                remote_path, dest = future_map[future]
                try:
                    status = future.result()
                    if status == "downloaded":
                        downloaded += 1
                    else:
                        skipped += 1
                except Exception as exc:
                    failed += 1
                    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    with log_lock, open(error_log, "a", encoding="utf-8") as lf:
                        lf.write(f"[{stamp}] {remote_path} -> {dest} | {exc}\n")
                pbar.update(1)

    return downloaded, skipped, failed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Duyệt và tải video từ File Browser LAN")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ls = sub.add_parser("ls", help="Liệt kê thư mục/file trên File Browser")
    p_ls.add_argument("--path", default="/", help="Đường dẫn thư mục trên server")

    p_dl = sub.add_parser("download", help="Tải video lọc theo ngày/camera/giờ về data/videos/")
    p_dl.add_argument("--date", default="20261116", help="Ngày quay cần lấy (vd: 20261116 hoặc 20261117)")
    p_dl.add_argument("--cameras", nargs="*", default=None, help="Danh sách camera (mặc định cả 11 camera)")
    p_dl.add_argument(
        "--hours",
        nargs="*",
        default=None,
        help="Lọc theo giờ UTC ở đầu tên file (vd: 02 04 11 ứng với 09h, 11h, 18h VN)",
    )
    p_dl.add_argument(
        "--one-per-hour",
        action="store_true",
        help="Chỉ lấy 1 video đại diện mỗi giờ (24 file/camera, nhẹ gấp 6 lần mà vẫn đủ khảo sát 24h)",
    )
    p_dl.add_argument("--limit-per-cam", type=int, default=2, help="Số file tối đa mỗi camera (0 = tải hết)")
    p_dl.add_argument("--workers", type=int, default=4, help="Số luồng tải song song (mặc định 4)")
    p_dl.add_argument("--out-root", type=Path, default=Path("data/videos"), help="Thư mục lưu cục bộ")
    p_dl.add_argument(
        "--error-log",
        type=Path,
        default=Path("results/download_errors.log"),
        help="File ghi log các video tải lỗi",
    )

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    url, user, password = load_credentials()
    client = FileBrowserClient(url, user, password)

    if args.command == "ls":
        items = client.list_dir(args.path)
        print(f"=== {args.path} ({len(items)} mục) ===")
        for item in sorted(items, key=lambda x: (not x.get("isDir", False), x["name"])):
            kind = "[DIR] " if item.get("isDir") else "[FILE]"
            size_mb = item.get("size", 0) / (1024 * 1024)
            suffix = "" if item.get("isDir") else f" ({size_mb:.1f} MB)"
            print(f"  {kind} {item['name']}{suffix}")
        return

    target_cams = args.cameras or ALLOWED_CAMERAS
    hour_prefixes = tuple(args.hours) if args.hours else None
    tasks: list[tuple[str, Path, int]] = []

    for cam in target_cams:
        videos = client.list_camera_videos(cam, args.date)
        if hour_prefixes:
            videos = [v for v in videos if v["name"].startswith(hour_prefixes)]
        if args.one_per_hour:
            seen_hours: set[str] = set()
            sampled: list[dict[str, Any]] = []
            for v in videos:
                hour_key = v["name"][:2]
                if hour_key not in seen_hours:
                    seen_hours.add(hour_key)
                    sampled.append(v)
            videos = sampled
        if args.limit_per_cam > 0:
            videos = videos[: args.limit_per_cam]

        for vid in videos:
            dest = args.out_root / args.date / cam / vid["name"]
            tasks.append((vid["path"], dest, vid["size"]))

    if not tasks:
        print(f"Không tìm thấy video nào khớp điều kiện cho ngày {args.date}.")
        return

    print(f"Chuẩn bị tải {len(tasks)} video ngày {args.date} với {args.workers} luồng song song...")
    downloaded, skipped, failed = _download_tasks(
        client=client,
        tasks=tasks,
        workers=args.workers,
        error_log=args.error_log,
    )
    print(f"Hoàn tất ngày {args.date}: tải mới {downloaded} | bỏ qua {skipped} | lỗi {failed}")
    if failed > 0:
        print(f"Chi tiết file lỗi được ghi tại: {args.error_log}")


if __name__ == "__main__":
    main()

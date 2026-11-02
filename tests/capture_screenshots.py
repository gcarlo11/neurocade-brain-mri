"""
Helper script to start the FastAPI Uvicorn server, capture high-resolution
UI screenshots of the live web application for BAB IV, and shut down cleanly.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time
import httpx


def capture_ui_screenshots() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path("Skripsi_Figures/bab4")
    out_dir.mkdir(parents=True, exist_ok=True)

    python_exe = Path(".venv/Scripts/python.exe").resolve()
    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome_exe.exists():
        chrome_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    port = 8765
    base_url = f"http://127.0.0.1:{port}"

    server_proc = subprocess.Popen(
        [
            str(python_exe),
            "-m",
            "uvicorn",
            "web_app.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        # Wait for server readiness
        ready = False
        for _ in range(40):
            try:
                r = httpx.get(f"{base_url}/api/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            raise RuntimeError("FastAPI server did not become ready in time.")
        print("[OK] Server FastAPI aktif di", base_url)

        targets = [
            (
                "ui_skrining_tumor_glioma.png",
                f"{base_url}/?sample=tumor_01",
            ),
            (
                "ui_skrining_normal_sehat.png",
                f"{base_url}/?sample=normal_01",
            ),
            (
                "ui_validasi_galat_bva_ep.png",
                f"{base_url}/?sample=tumor_01&tau=-0.01",
            ),
        ]

        for filename, url in targets:
            out_path = (out_dir / filename).resolve()
            cmd = [
                str(chrome_exe),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=1640,1150",
                "--virtual-time-budget=6000",
                f"--screenshot={out_path}",
                url,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print(f"[OK] Screenshot disimpan: {out_path} ({out_path.stat().st_size // 1024} KB)")

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()


if __name__ == "__main__":
    capture_ui_screenshots()

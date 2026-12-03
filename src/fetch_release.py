"""Descarga y verifica los pesos publicados de Nexora / fullstack-27m desde GitHub Releases.

Permite ejecutar Nexora en cualquier equipo sin reentrenar:
    python src/fetch_release.py

Si descargaste los .zip manualmente desde la web de GitHub Releases:
    python src/fetch_release.py --from-dir C:\\Users\\<usuario>\\Downloads
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

DEFAULT_REPO = "eduardoevz/fullstack-27m"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_sums(sums_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            out[parts[1].strip()] = parts[0].strip().lower()
    return out


def _safe_extract(zip_path: Path, dest_root: Path) -> list[Path]:
    root = dest_root.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Ruta insegura en {zip_path.name}: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def _download_with_gh(repo: str, tag: str, patterns: list[str], out_dir: Path) -> None:
    gh = shutil.which("gh") or shutil.which("gh.exe")
    if gh is None:
        raise RuntimeError(
            "No se encontró GitHub CLI (`gh`). Instálalo (winget install GitHub.cli) y "
            "ejecuta `gh auth login`, o descarga el .zip manualmente desde "
            f"https://github.com/{repo}/releases/tag/{tag} y pásalo con `--from-dir`."
        )
    cmd = [gh, "release", "download", tag, "--repo", repo, "--dir", str(out_dir)]
    for pat in patterns:
        cmd.extend(["--pattern", pat])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Error descargando {tag}: {(proc.stderr or proc.stdout).strip()}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Descarga y verifica pesos de Nexora / fullstack-27m.")
    ap.add_argument("--tag", default="v2.0.0")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--from-dir", type=Path, default=None)
    ap.add_argument("--include-v1", action="store_true", help="Descarga también el modelo histórico v1.")
    args = ap.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    zips = ["nexora-fullstack-27m-v2.zip"]
    if args.include_v1:
        zips.append("fullstack-27m-v1.zip")
    sums_name = "SHA256SUMS.txt"

    with tempfile.TemporaryDirectory(prefix="nexora_fetch_") as tmp:
        src_dir = args.from_dir.resolve() if args.from_dir is not None else Path(tmp)
        if args.from_dir is None:
            print(f"Descargando artefactos de {args.repo}@{args.tag} vía GitHub CLI...")
            _download_with_gh(args.repo, args.tag, [sums_name, *zips], src_dir)

        sums = _parse_sums(src_dir / sums_name) if (src_dir / sums_name).is_file() else {}
        for zname in zips:
            zpath = src_dir / zname
            if not zpath.is_file():
                raise FileNotFoundError(f"Falta el archivo: {zpath}")
            actual = _sha256_file(zpath)
            if zname in sums and actual != sums[zname]:
                raise ValueError(f"SHA-256 inválido en {zname}: esperado {sums[zname][:16]}..., obtenido {actual[:16]}...")
            print(f"  [OK] {zname} verificado (SHA-256={actual[:16]}...)")
            files = _safe_extract(zpath, repo_root)
            print(f"       Extraídos {len(files)} archivo(s) en {repo_root / 'release'}")

    print("\nNexora lista para usar sin reentrenar. Ejecuta: demo_nexora.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

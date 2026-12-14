Set-Location -Path $PSScriptRoot
$outZip = Join-Path (Split-Path $PSScriptRoot -Parent) "aegis-trade-portable.zip"
if (Test-Path $outZip) { Remove-Item $outZip -Force }

.\.venv\Scripts\python.exe -c @"
import pathlib, zipfile
src = pathlib.Path(r'$PSScriptRoot')
out = pathlib.Path(r'$outZip')
skip_dirs = {'.venv', '.pytest_cache', '__pycache__', 'data', '.git'}
skip_files = {'.env'}
count = 0
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(src.rglob('*')):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.name not in skip_files:
            zf.write(p, pathlib.Path('aegis-trade') / p.relative_to(src))
            count += 1
print(f'Created {out} ({count} files, {out.stat().st_size / 1024:.1f} KB)')
"@

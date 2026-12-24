#!/bin/sh
set -eu
cd "$(dirname "$0")"
for python in .venv/bin/python .cache/gigaam-env/bin/python .cache/python/cpython-3.12*/bin/python3 python3.12 python3.11 python3; do
    # Avoid triggering the macOS developer tools installer on a fresh machine.
    if [ "$(uname -s)" = Darwin ] && [ "$(command -v "$python" || true)" = /usr/bin/python3 ] && ! xcode-select -p >/dev/null 2>&1; then
        continue
    fi
    if "$python" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info[:2] not in [(3,11),(3,12)])' 2>/dev/null; then
        exec "$python" bootstrap.py "$@"
    fi
done
echo "Не найден Python 3.11/3.12 с venv и ensurepip."
for arg in "$@"; do
    [ "$arg" != "--check" ] || exit 1
done
printf 'Скачать uv и Python 3.12 в .cache проекта? [y/N] '
read -r reply
case "$reply" in y|Y|д|Д|yes|да) ;; *) exit 1 ;; esac
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target=aarch64-apple-darwin; hash=fcf0a9ea6599c6ae28a4c854ac6da76f2c889354d7c36ce136ef071f7ab9721f ;;
    Darwin-x86_64) target=x86_64-apple-darwin; hash=171eb8c518313e157c5b4cec7b4f743bc6bab1bd23e09b646679a02d096a047f ;;
    Linux-x86_64) target=x86_64-unknown-linux-gnu; hash=30ccbf0a66dc8727a02b0e245c583ee970bdafecf3a443c1686e1b30ec4939e8 ;;
    Linux-aarch64) target=aarch64-unknown-linux-gnu; hash=f71040c59798f79c44c08a7a1c1af7de95a8d334ea924b47b67ad6b9632be270 ;;
    *) echo "Установите Python 3.12 вручную для этой платформы."; exit 1 ;;
esac
mkdir -p .cache
temp=$(mktemp -d .cache/uv.XXXXXXXX)
url="https://github.com/astral-sh/uv/releases/download/0.9.26/uv-$target.tar.gz"
if command -v curl >/dev/null; then
    curl -fL --retry 2 "$url" -o "$temp/uv.tar.gz"
elif command -v wget >/dev/null; then
    wget -O "$temp/uv.tar.gz" "$url"
else
    echo "Для загрузки нужен curl или wget."
    exit 1
fi
if command -v sha256sum >/dev/null; then
    echo "$hash  $temp/uv.tar.gz" | sha256sum -c -
else
    echo "$hash  $temp/uv.tar.gz" | shasum -a 256 -c -
fi
tar -xzf "$temp/uv.tar.gz" -C "$temp" "uv-$target/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python" UV_CACHE_DIR="$PWD/.cache/uv-cache"
uv="$temp/uv-$target/uv"
"$uv" python install 3.12 --no-bin
python=$("$uv" python find --managed-python 3.12)
exec "$python" bootstrap.py "$@"

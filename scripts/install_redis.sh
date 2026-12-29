#!/bin/bash
# 仅构建项目私有二进制，不安装系统服务。
set -euo pipefail
cd "$(dirname "$0")/.."
version=7.2.17
sha=07c679c013fd82513299733bddf91999bbbc830351ec9ea985a533b09a595d76
mkdir -p .cache/redis/bin
build=$(mktemp -d "$PWD/.cache/redis/build.XXXXXXXX")
cd "$build"
curl -fSL "https://download.redis.io/releases/redis-$version.tar.gz" -o redis.tar.gz
echo "$sha  redis.tar.gz" | shasum -a 256 -c -
tar -xzf redis.tar.gz
make -C "redis-$version" -j4 redis-server redis-cli
cp "redis-$version/src/redis-server" "redis-$version/src/redis-cli" ../bin/
../bin/redis-server --version

"""Local, additive publication of the reviewed P21 gallery. Requires explicit operator approval."""

import argparse
import gzip
import hashlib
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from datetime import UTC, datetime
from tempfile import NamedTemporaryFile

from app.infrastructure.persistence.mysql_catalog import connect, photo
from app.infrastructure.vector.semantic_index import SemanticIndex
from eval.paired21 import validate_delta
from eval.suite import FILES, RUNS, RUNTIME, SQLiteVectorIndex, digest, read, save
from eval.trial import EXPANDED
from scripts.curate_designs import MODEL, accepted

TABLES = {
    "market_media": "id",
    "market_origins": "id",
    "media": "id",
    "embeddings": "id",
    "mysql_image_sync": "asset_id",
}


def backup(db):
    dest = RUNTIME / "backups" / datetime.now(UTC).strftime("design21-%Y%m%dT%H%M%SZ")
    dest.mkdir(mode=0o700)
    with db.cursor() as c:
        c.execute("SELECT DATABASE() as name")
        name = c.fetchone()["name"]
    if not name or not name.replace("_", "").isalnum():
        raise ValueError("database name")
    command = [
        shutil.which("mysqldump") or "/opt/homebrew/opt/mysql@8.4/bin/mysqldump",
        "--no-login-paths",
        "--single-transaction",
        "--quick",
        "--skip-lock-tables",
        "--hex-blob",
        "--no-tablespaces",
        "--set-gtid-purged=OFF",
        "--skip-add-drop-table",
        "--skip-triggers",
        name,
        "products",
        "images",
        "product_images",
    ]
    dump = dest / "catalog.sql.gz"
    # mysqldump reads [client] but only accepts the database as a positional argument.
    with NamedTemporaryFile("w", dir=dest) as cfg:
        for line in (RUNTIME / "mysql/client.cnf").read_text().splitlines():
            if line.partition("=")[0].strip().lower() != "database":
                cfg.write(line + "\n")
        cfg.flush()
        command.insert(1, "--defaults-file=" + cfg.name)
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as process:
            with gzip.open(dump, "wb", compresslevel=1) as f:
                shutil.copyfileobj(process.stdout, f)
            if process.wait():
                raise RuntimeError("MySQL 备份失败，终止发布")
    with gzip.open(dump, "rb") as f:
        present = set()
        for line in f:
            for table in ("products", "images", "product_images"):
                if line.startswith(f"INSERT INTO \x60{table}\x60".encode()):
                    present.add(table)
        if len(present) != 3:
            raise RuntimeError("MySQL 备份不完整")
    with (
        SQLiteVectorIndex(RUNTIME).connect() as src,
        closing(sqlite3.connect(dest / FILES[0])) as dst,
    ):
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("SQLite backup")
    for name in FILES[1:]:
        shutil.copyfile(RUNTIME / name, dest / name)
    save(dest / "checksums.json", {p.name: digest(p) for p in dest.iterdir()})
    print("Backed up", dest, flush=True)
    return dest


def approved_delta():
    rows = validate_delta()
    gallery = {n: digest(EXPANDED / n) for n in FILES}
    for cohort, run in (("dev", "dev-p21"), ("blind", "blind-p21")):
        report = read(RUNS / (cohort + "-report") / "summary.json")
        if (
            report["reasons"]
            or report["manifests"][1]["stamp"]["gallery"] != gallery
            or report["stage21"]["delta_sha256"] != digest(EXPANDED / "additions.json")
            or report["evidence_sha256"][1] != digest(RUNS / run / "complete.json")
        ):
            raise ValueError("未通过隔离回归或结果发生变化")
    original = {r["token"]: r for r in accepted()}
    for row in rows:
        if {**original[row["token"]], "asset": row["asset"]} != row:
            raise ValueError("审核摘要不匹配")
    return rows


def prepare(db, rows, lock=False):
    with db.cursor() as c:
        for row in rows:
            c.execute(
                "SELECT id FROM products WHERE platform='brand' AND product_id=%s AND source_url=%s AND sku_id=''"
                + (" FOR UPDATE" if lock else ""),
                (row["key"].split(":")[1], row["page"]),
            )
            product = c.fetchone()
            if not product:
                raise ValueError("商品来源不匹配")
            row["pk"] = product["id"]
            c.execute(
                "SELECT source_url FROM product_images WHERE product_pk=%s AND image_sha256=%s AND image_role='detail'",
                (row["pk"], bytes.fromhex(row["sha"])),
            )
            link = c.fetchone()
            if link and link["source_url"] != row["url"]:
                raise ValueError("同图其他来源，停止")
            row["linked"] = bool(link)


def write_mysql(db, rows):
    from scripts.expand_designs import CACHE

    with db.cursor() as c:
        for row in rows:
            if row["linked"]:
                continue
            body = (CACHE / row["token"]).read_bytes()
            if hashlib.sha256(body).hexdigest() != row["sha"]:
                raise ValueError("blob hash")
            c.execute(
                "SELECT COALESCE(MAX(sort_order),0) AS num FROM product_images WHERE product_pk=%s AND image_role='detail'",
                (row["pk"],),
            )
            item = photo("detail", c.fetchone()["num"] + 1, row["url"], body)
            c.execute("SELECT 1 FROM images WHERE sha256=%s", (item.digest,))
            if not c.fetchone():
                c.execute(
                    "INSERT INTO images (sha256,mime_type,width,height,content) VALUES (%s,%s,%s,%s,%s)",
                    (item.digest, item.mime, item.width, item.height, item.content),
                )
            c.execute(
                "INSERT INTO product_images(product_pk,image_sha256,image_role,sort_order,source_url) VALUES(%s,%s,%s,%s,%s)",
                (row["pk"], item.digest, item.role, item.position, item.url),
            )


def copy_vectors(conn, rows, *, write):
    conn.execute("ATTACH DATABASE ? AS stage", ((EXPANDED / FILES[0]).as_uri() + "?mode=ro",))
    if write:
        conn.execute("BEGIN IMMEDIATE")
    new = []
    ocr = read(RUNTIME / FILES[2])
    extra = read(EXPANDED / FILES[2])
    for row in rows:
        ident = row["asset"]
        present = conn.execute("SELECT product_id FROM main.media WHERE id=?", (ident,)).fetchone()
        key = conn.execute(
            "SELECT product_id,jpeg FROM stage.media WHERE id=? AND space='design'", (ident,)
        ).fetchone()
        if not key or key[0] != row["key"]:
            raise ValueError("wrong product")
        h = hashlib.sha256(key[1]).hexdigest()
        if h not in extra:
            raise ValueError("缺少 OCR 记录")
        ocr.setdefault(h, extra[h])
        if not present:
            new.append(ident)
        for table, col in TABLES.items():
            sql = f"SELECT * FROM stage.{table} WHERE {col}=?"
            records = conn.execute(sql, (ident,)).fetchall()
            if len(records) != (2 if table == "embeddings" else 1):
                raise ValueError("缺少关联 " + table)
            if write and not present:
                conn.execute(f"INSERT INTO main.{table} " + sql, (ident,))
            if present or write:
                real = conn.execute(
                    f"SELECT * FROM main.{table} WHERE {col}=?", (ident,)
                ).fetchall()
                if set(real) != set(records):
                    raise ValueError("已有记录与离线副本冲突")
    return new, ocr


def verify(db, rows):
    with db.cursor() as c:
        for row in rows:
            c.execute(
                """SELECT SHA2(i.content,256) AS digest FROM product_images p JOIN images i
                       ON i.sha256=p.image_sha256 WHERE p.product_pk=%s AND p.image_role='detail'
                       AND p.source_url=%s AND p.image_sha256=%s""",
                (row["pk"], row["url"], bytes.fromhex(row["sha"])),
            )
            if c.fetchone()["digest"] != row["sha"]:
                raise ValueError("BLOB 校验失败")
    idx = SemanticIndex(RUNTIME, MODEL)
    gallery = idx.current().galleries["design"]
    if {r["asset"] for r in rows} - {a.asset_id for a in gallery.assets}:
        raise ValueError("未进入检索")
    print("Verified", len(rows), idx.counts(), "searchable designs", len(gallery.assets))


def main(apply):
    os.umask(0o077)
    rows = approved_delta() if apply else validate_delta()
    idx = SQLiteVectorIndex(RUNTIME)
    with connect() as db:
        prepare(db, rows)
        with idx.connect() as src:
            pending, _ = copy_vectors(src, rows, write=False)
        print("Pending", sum(not r["linked"] for r in rows), len(pending), flush=True)
        if not apply:
            return
        if pending or not all(r["linked"] for r in rows):
            dest = backup(db)
            with closing(
                sqlite3.connect(idx.path.as_uri() + "?mode=rw", uri=True, timeout=5)
            ) as conn:
                conn.execute("PRAGMA foreign_keys=ON")
                db.begin()
                try:
                    prepare(db, rows, True)
                    write_mysql(db, rows)
                    pending, ocr = copy_vectors(conn, rows, write=True)
                    save(dest / "delta.json", rows)
                    if digest(RUNTIME / FILES[2]) != digest(dest / FILES[2]):
                        raise RuntimeError("并发更新")
                    # MySQL is primary. If publication is interrupted, re-run to fill missing vectors.
                    db.commit()
                    save(RUNTIME / FILES[2], ocr)
                    conn.commit()
                except Exception:
                    conn.rollback()
                    db.rollback()
                    raise
        verify(db, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    main(parser.parse_args().apply)

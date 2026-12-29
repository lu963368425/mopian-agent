CREATE DATABASE IF NOT EXISTS mopian_catalog CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;

USE mopian_catalog;

CREATE TABLE IF NOT EXISTS products (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    platform VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    product_id VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
    sku_id VARCHAR(80) CHARACTER SET ascii COLLATE ascii_bin NOT NULL DEFAULT '',
    title VARCHAR(100) NOT NULL,
    category VARCHAR(32) NOT NULL,
    brand VARCHAR(80) NOT NULL DEFAULT '',
    description VARCHAR(500) NOT NULL DEFAULT '',
    price_text VARCHAR(32) NOT NULL DEFAULT '',
    currency VARCHAR(8) NOT NULL DEFAULT '',
    source_url VARCHAR(200) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    collected_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY product_identity (platform, product_id, sku_id),
    KEY category_platform (category, platform)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS images (
    sha256 BINARY(32) PRIMARY KEY,
    mime_type ENUM('image/jpeg', 'image/png', 'image/webp') NOT NULL,
    width INT UNSIGNED NOT NULL,
    height INT UNSIGNED NOT NULL,
    content LONGBLOB NOT NULL,
    size_bytes INT UNSIGNED GENERATED ALWAYS AS (OCTET_LENGTH(content)) STORED,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT image_size CHECK (size_bytes BETWEEN 1 AND 16777216)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS product_images (
    product_pk BIGINT UNSIGNED NOT NULL,
    image_sha256 BINARY(32) NOT NULL,
    image_role ENUM('main', 'detail') NOT NULL,
    sort_order SMALLINT UNSIGNED NOT NULL,
    source_url VARCHAR(1600) NOT NULL,
    collected_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (product_pk, image_role, image_sha256),
    KEY display_order (product_pk, image_role, sort_order),
    FOREIGN KEY (product_pk) REFERENCES products (id) ON DELETE CASCADE,
    FOREIGN KEY (image_sha256) REFERENCES images (sha256)
) ENGINE=InnoDB;

-- =====================================================================
-- ADB Lab Project: Horizontal Fragmentation of DIP Project Results
-- Husna Rahman | 01-134232-217 | BSCS 7A | Bahria University Islamabad
--
-- Idea:
-- My DIP project (prescription image enhancement + segmentation) gives
-- results from 3 different kinds of images:
--     real      = my 18 prescription photos      (Step 1 + Step 3 results)
--     dibco     = 10 DIBCO 2016 images           (Step 4 Part B results)
--     synthetic = 6 photos with fake shadow+noise (Step 4 Part A results)
-- All results are first kept in ONE global table "results".
-- Then the table is split into 3 horizontal fragments using the
-- predicate on column "source". Each fragment is put on its own "site"
-- (a separate database), like in a distributed database.
-- =====================================================================


-- 1. Create the global database and the global table ------------------
DROP DATABASE IF EXISTS dip_global;
CREATE DATABASE dip_global;
USE dip_global;

-- One row = one number (metric) for one image
CREATE TABLE results (
    id          INT PRIMARY KEY AUTO_INCREMENT,
    image_name  VARCHAR(30)  NOT NULL,
    source      VARCHAR(10)  NOT NULL,   -- real / dibco / synthetic
    step        VARCHAR(30)  NOT NULL,   -- which DIP step made this number
    metric      VARCHAR(20)  NOT NULL,   -- name of the number
    value       DECIMAL(10,2) NOT NULL
);


-- 2. Insert results of REAL photos (Step 1 skew angle, Step 3 lines/words)
INSERT INTO results (image_name, source, step, metric, value) VALUES
('p01_clean','real','step1_enhancement','skew_angle',-2.5),
('p01_dim','real','step1_enhancement','skew_angle',-2.5),
('p01_shadow','real','step1_enhancement','skew_angle',-4.0),
('p02_clean','real','step1_enhancement','skew_angle',-3.5),
('p02_dim','real','step1_enhancement','skew_angle',-7.5),
('p02_shadow','real','step1_enhancement','skew_angle',-4.0),
('p03_clean','real','step1_enhancement','skew_angle',-2.0),
('p03_dim','real','step1_enhancement','skew_angle',0.0),
('p03_shadow','real','step1_enhancement','skew_angle',-2.5),
('p04_clean','real','step1_enhancement','skew_angle',-3.0),
('p04_dim','real','step1_enhancement','skew_angle',-5.0),
('p04_shadow','real','step1_enhancement','skew_angle',-7.5),
('p05_clean','real','step1_enhancement','skew_angle',4.5),
('p05_dim','real','step1_enhancement','skew_angle',2.5),
('p05_shadow','real','step1_enhancement','skew_angle',4.5),
('p06_clean','real','step1_enhancement','skew_angle',34.0),
('p06_dim','real','step1_enhancement','skew_angle',33.0),
('p06_shadow','real','step1_enhancement','skew_angle',32.0);

INSERT INTO results (image_name, source, step, metric, value) VALUES
('p01_clean','real','step3_segmentation','lines',5),
('p01_dim','real','step3_segmentation','lines',4),
('p01_shadow','real','step3_segmentation','lines',5),
('p02_clean','real','step3_segmentation','lines',9),
('p02_dim','real','step3_segmentation','lines',11),
('p02_shadow','real','step3_segmentation','lines',10),
('p03_clean','real','step3_segmentation','lines',12),
('p03_dim','real','step3_segmentation','lines',11),
('p03_shadow','real','step3_segmentation','lines',13),
('p04_clean','real','step3_segmentation','lines',5),
('p04_dim','real','step3_segmentation','lines',4),
('p04_shadow','real','step3_segmentation','lines',6),
('p05_clean','real','step3_segmentation','lines',11),
('p05_dim','real','step3_segmentation','lines',11),
('p05_shadow','real','step3_segmentation','lines',11),
('p06_clean','real','step3_segmentation','lines',10),
('p06_dim','real','step3_segmentation','lines',10),
('p06_shadow','real','step3_segmentation','lines',8);

INSERT INTO results (image_name, source, step, metric, value) VALUES
('p01_clean','real','step3_segmentation','words',18),
('p01_dim','real','step3_segmentation','words',10),
('p01_shadow','real','step3_segmentation','words',10),
('p02_clean','real','step3_segmentation','words',22),
('p02_dim','real','step3_segmentation','words',25),
('p02_shadow','real','step3_segmentation','words',22),
('p03_clean','real','step3_segmentation','words',39),
('p03_dim','real','step3_segmentation','words',35),
('p03_shadow','real','step3_segmentation','words',47),
('p04_clean','real','step3_segmentation','words',29),
('p04_dim','real','step3_segmentation','words',24),
('p04_shadow','real','step3_segmentation','words',33),
('p05_clean','real','step3_segmentation','words',41),
('p05_dim','real','step3_segmentation','words',58),
('p05_shadow','real','step3_segmentation','words',56),
('p06_clean','real','step3_segmentation','words',27),
('p06_dim','real','step3_segmentation','words',28),
('p06_shadow','real','step3_segmentation','words',23);


-- 3. Insert results of DIBCO images (Step 4 Part B: F-measure) --------
INSERT INTO results (image_name, source, step, metric, value) VALUES
('dibco01','dibco','step4_partB','niblack_F',36.45),
('dibco01','dibco','step4_partB','sauvola_F',90.13),
('dibco01','dibco','step4_partB','sauvola_P',84.37),
('dibco01','dibco','step4_partB','sauvola_R',96.75),
('dibco02','dibco','step4_partB','niblack_F',13.12),
('dibco02','dibco','step4_partB','sauvola_F',86.14),
('dibco02','dibco','step4_partB','sauvola_P',85.79),
('dibco02','dibco','step4_partB','sauvola_R',86.49),
('dibco03','dibco','step4_partB','niblack_F',31.35),
('dibco03','dibco','step4_partB','sauvola_F',82.06),
('dibco03','dibco','step4_partB','sauvola_P',69.67),
('dibco03','dibco','step4_partB','sauvola_R',99.82),
('dibco04','dibco','step4_partB','niblack_F',30.48),
('dibco04','dibco','step4_partB','sauvola_F',92.11),
('dibco04','dibco','step4_partB','sauvola_P',92.93),
('dibco04','dibco','step4_partB','sauvola_R',91.30),
('dibco05','dibco','step4_partB','niblack_F',40.69),
('dibco05','dibco','step4_partB','sauvola_F',88.64),
('dibco05','dibco','step4_partB','sauvola_P',79.65),
('dibco05','dibco','step4_partB','sauvola_R',99.92),
('dibco06','dibco','step4_partB','niblack_F',41.06),
('dibco06','dibco','step4_partB','sauvola_F',87.73),
('dibco06','dibco','step4_partB','sauvola_P',80.74),
('dibco06','dibco','step4_partB','sauvola_R',96.05),
('dibco07','dibco','step4_partB','niblack_F',56.69),
('dibco07','dibco','step4_partB','sauvola_F',81.93),
('dibco07','dibco','step4_partB','sauvola_P',99.67),
('dibco07','dibco','step4_partB','sauvola_R',69.55),
('dibco08','dibco','step4_partB','niblack_F',57.76),
('dibco08','dibco','step4_partB','sauvola_F',65.60),
('dibco08','dibco','step4_partB','sauvola_P',94.97),
('dibco08','dibco','step4_partB','sauvola_R',50.10),
('dibco09','dibco','step4_partB','niblack_F',61.80),
('dibco09','dibco','step4_partB','sauvola_F',90.47),
('dibco09','dibco','step4_partB','sauvola_P',90.88),
('dibco09','dibco','step4_partB','sauvola_R',90.07),
('dibco10','dibco','step4_partB','niblack_F',68.20),
('dibco10','dibco','step4_partB','sauvola_F',83.61),
('dibco10','dibco','step4_partB','sauvola_P',73.76),
('dibco10','dibco','step4_partB','sauvola_R',96.50);


-- 4. Insert results of SYNTHETIC images (Step 4 Part A) ---------------
INSERT INTO results (image_name, source, step, metric, value) VALUES
('p01_synthetic','synthetic','step4_partA','mse_before',14777.2),
('p01_synthetic','synthetic','step4_partA','mse_after',251.9),
('p01_synthetic','synthetic','step4_partA','psnr_before',6.43),
('p01_synthetic','synthetic','step4_partA','psnr_after',24.12),
('p01_synthetic','synthetic','step4_partA','ssim_before',0.41),
('p01_synthetic','synthetic','step4_partA','ssim_after',0.67),
('p02_synthetic','synthetic','step4_partA','mse_before',14116.5),
('p02_synthetic','synthetic','step4_partA','mse_after',216.2),
('p02_synthetic','synthetic','step4_partA','psnr_before',6.63),
('p02_synthetic','synthetic','step4_partA','psnr_after',24.78),
('p02_synthetic','synthetic','step4_partA','ssim_before',0.44),
('p02_synthetic','synthetic','step4_partA','ssim_after',0.71),
('p03_synthetic','synthetic','step4_partA','mse_before',15033.9),
('p03_synthetic','synthetic','step4_partA','mse_after',246.1),
('p03_synthetic','synthetic','step4_partA','psnr_before',6.36),
('p03_synthetic','synthetic','step4_partA','psnr_after',24.22),
('p03_synthetic','synthetic','step4_partA','ssim_before',0.43),
('p03_synthetic','synthetic','step4_partA','ssim_after',0.68),
('p04_synthetic','synthetic','step4_partA','mse_before',14150.6),
('p04_synthetic','synthetic','step4_partA','mse_after',236.4),
('p04_synthetic','synthetic','step4_partA','psnr_before',6.62),
('p04_synthetic','synthetic','step4_partA','psnr_after',24.39),
('p04_synthetic','synthetic','step4_partA','ssim_before',0.42),
('p04_synthetic','synthetic','step4_partA','ssim_after',0.68),
('p05_synthetic','synthetic','step4_partA','mse_before',20544.0),
('p05_synthetic','synthetic','step4_partA','mse_after',370.1),
('p05_synthetic','synthetic','step4_partA','psnr_before',5.00),
('p05_synthetic','synthetic','step4_partA','psnr_after',22.45),
('p05_synthetic','synthetic','step4_partA','ssim_before',0.37),
('p05_synthetic','synthetic','step4_partA','ssim_after',0.60),
('p06_synthetic','synthetic','step4_partA','mse_before',19035.9),
('p06_synthetic','synthetic','step4_partA','mse_after',332.2),
('p06_synthetic','synthetic','step4_partA','psnr_before',5.34),
('p06_synthetic','synthetic','step4_partA','psnr_after',22.92),
('p06_synthetic','synthetic','step4_partA','ssim_before',0.38),
('p06_synthetic','synthetic','step4_partA','ssim_after',0.64);

-- Total rows in the global table (should be 54 + 40 + 36 = 130)
SELECT COUNT(*) AS total_rows FROM results;


-- 5. Horizontal fragmentation ----------------------------------------
-- Simple predicates on "source":
--     F1 = SELECT source = 'real'      (results)
--     F2 = SELECT source = 'dibco'     (results)
--     F3 = SELECT source = 'synthetic' (results)
-- Every fragment keeps ALL columns, only the ROWS are divided.
-- Each fragment goes to its own site (database).

DROP DATABASE IF EXISTS site1_real;
DROP DATABASE IF EXISTS site2_dibco;
DROP DATABASE IF EXISTS site3_synthetic;
CREATE DATABASE site1_real;
CREATE DATABASE site2_dibco;
CREATE DATABASE site3_synthetic;

CREATE TABLE site1_real.results_real
    AS SELECT * FROM dip_global.results WHERE source = 'real';

CREATE TABLE site2_dibco.results_dibco
    AS SELECT * FROM dip_global.results WHERE source = 'dibco';

CREATE TABLE site3_synthetic.results_synthetic
    AS SELECT * FROM dip_global.results WHERE source = 'synthetic';

-- See how many rows went to each site
SELECT 'site1_real' AS site, COUNT(*) AS rows_count FROM site1_real.results_real
UNION ALL
SELECT 'site2_dibco', COUNT(*) FROM site2_dibco.results_dibco
UNION ALL
SELECT 'site3_synthetic', COUNT(*) FROM site3_synthetic.results_synthetic;


-- 6. Check the 3 correctness rules of fragmentation -----------------

-- 6a. Completeness: every row of "results" is in some fragment.
--     Rows of global table that are in NO fragment (answer should be 0)
SELECT COUNT(*) AS rows_missing
FROM dip_global.results r
WHERE r.id NOT IN (SELECT id FROM site1_real.results_real)
  AND r.id NOT IN (SELECT id FROM site2_dibco.results_dibco)
  AND r.id NOT IN (SELECT id FROM site3_synthetic.results_synthetic);

-- 6b. Reconstruction: UNION of fragments gives back the global table.
--     Count after union should be 130, same as step 4.
SELECT COUNT(*) AS rows_after_union FROM (
    SELECT * FROM site1_real.results_real
    UNION
    SELECT * FROM site2_dibco.results_dibco
    UNION
    SELECT * FROM site3_synthetic.results_synthetic
) AS rebuilt;

-- 6c. Disjointness: no row is in two fragments (all answers should be 0)
SELECT COUNT(*) AS real_and_dibco
FROM site1_real.results_real a JOIN site2_dibco.results_dibco b ON a.id = b.id;

SELECT COUNT(*) AS real_and_synthetic
FROM site1_real.results_real a JOIN site3_synthetic.results_synthetic b ON a.id = b.id;

SELECT COUNT(*) AS dibco_and_synthetic
FROM site2_dibco.results_dibco a JOIN site3_synthetic.results_synthetic b ON a.id = b.id;


-- 7. Fragmentation transparency ---------------------------------------
-- A view that joins the fragments back, so the user can query
-- "all results" without knowing which site has which rows.
CREATE VIEW dip_global.all_results AS
    SELECT * FROM site1_real.results_real
    UNION ALL
    SELECT * FROM site2_dibco.results_dibco
    UNION ALL
    SELECT * FROM site3_synthetic.results_synthetic;

SELECT source, COUNT(*) AS rows_count FROM dip_global.all_results GROUP BY source;


-- 8. Example queries: each question only needs ONE site ---------------

-- Q1. Average F-measure of Niblack vs Sauvola (only site 2 is used)
SELECT metric, ROUND(AVG(value),2) AS average_F
FROM site2_dibco.results_dibco
WHERE metric IN ('niblack_F','sauvola_F')
GROUP BY metric;

-- Q2. Average PSNR before and after Step 1 (only site 3 is used)
SELECT metric, ROUND(AVG(value),2) AS average_psnr
FROM site3_synthetic.results_synthetic
WHERE metric IN ('psnr_before','psnr_after')
GROUP BY metric;

-- Q3. Photos where Step 3 found the most words (only site 1 is used)
SELECT image_name, value AS words
FROM site1_real.results_real
WHERE metric = 'words'
ORDER BY value DESC
LIMIT 5;
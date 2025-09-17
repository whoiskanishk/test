-- schema.sql
CREATE DATABASE IF NOT EXISTS malware_ml;
USE malware_ml;

CREATE TABLE users (
  user_id INT AUTO_INCREMENT PRIMARY KEY,
  username VARCHAR(80) NOT NULL,
  email VARCHAR(120) UNIQUE,
  registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE files (
  file_id INT AUTO_INCREMENT PRIMARY KEY,
  user_id INT,
  filename VARCHAR(255) NOT NULL,
  uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE runs (
  run_id BIGINT AUTO_INCREMENT PRIMARY KEY,
  file_id INT,
  algorithm ENUM('svm','rf') NOT NULL,
  k_features INT DEFAULT NULL,
  cv_folds INT DEFAULT 0,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (file_id) REFERENCES files(file_id)
);

CREATE TABLE results (
  result_id BIGINT AUTO_INCREMENT PRIMARY KEY,
  run_id BIGINT NOT NULL,
  accuracy DOUBLE, precision DOUBLE, recall DOUBLE, f1 DOUBLE, auc DOUBLE,
  roc_tpr JSON, roc_fpr JSON,
  FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE feature_importance (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  run_id BIGINT NOT NULL,
  feature_name VARCHAR(128) NOT NULL,
  importance DOUBLE NOT NULL,
  FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

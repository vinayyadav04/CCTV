-- Mall Occupancy Monitoring System v2.0 - Initial MySQL 8.0+ Schema
-- Aligned with SDD Sections 5.4 and 6.1 - 6.8

CREATE DATABASE IF NOT EXISTS mall_occupancy
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE mall_occupancy;

CREATE TABLE IF NOT EXISTS Mall (
    MallId BIGINT NOT NULL AUTO_INCREMENT,
    MallName VARCHAR(150) NOT NULL,
    Location VARCHAR(255) NOT NULL,
    CreatedAt DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (MallId)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS Floor (
    FloorId BIGINT NOT NULL AUTO_INCREMENT,
    MallId BIGINT NOT NULL,
    FloorName VARCHAR(100) NOT NULL,
    MaximumCapacity INT NOT NULL DEFAULT 0,
    PRIMARY KEY (FloorId),
    CONSTRAINT fk_floor_mall FOREIGN KEY (MallId) REFERENCES Mall (MallId) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS Camera (
    CameraId BIGINT NOT NULL AUTO_INCREMENT,
    FloorId BIGINT NOT NULL,
    CameraName VARCHAR(150) NOT NULL,
    StreamUrl VARCHAR(512) NOT NULL,
    CameraRole ENUM('ENTRANCE', 'INTER_FLOOR', 'CORRIDOR') NOT NULL DEFAULT 'ENTRANCE',
    IsActive TINYINT(1) NOT NULL DEFAULT 1,
    Resolution VARCHAR(32) NOT NULL DEFAULT '1280x720',
    FrameRate INT NOT NULL DEFAULT 25,
    InferenceFps DECIMAL(4,2) NOT NULL DEFAULT 5.00,
    PRIMARY KEY (CameraId),
    CONSTRAINT fk_camera_floor FOREIGN KEY (FloorId) REFERENCES Floor (FloorId) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS CameraCountingZone (
    ZoneId BIGINT NOT NULL AUTO_INCREMENT,
    CameraId BIGINT NOT NULL,
    ZoneName VARCHAR(150) NOT NULL,
    ZoneType ENUM('EXTERNAL_ENTRY_EXIT', 'ELEVATOR', 'ESCALATOR', 'STAIRCASE') NOT NULL DEFAULT 'EXTERNAL_ENTRY_EXIT',
    LineCoordinates JSON NOT NULL,
    DirectionConfiguration JSON NOT NULL,
    PRIMARY KEY (ZoneId),
    CONSTRAINT fk_zone_camera FOREIGN KEY (CameraId) REFERENCES Camera (CameraId) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS CountingEvent (
    EventId CHAR(36) NOT NULL,
    CameraId BIGINT NOT NULL,
    FloorId BIGINT NOT NULL,
    ZoneId BIGINT NOT NULL,
    TrackingId BIGINT NOT NULL,
    EventType ENUM('ENTRY', 'EXIT', 'TRANSFER_IN', 'TRANSFER_OUT') NOT NULL,
    EventTimestamp DATETIME(3) NOT NULL,
    CreatedAt DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (EventId),
    INDEX idx_counting_floor_ts (FloorId, EventTimestamp),
    INDEX idx_counting_camera_ts (CameraId, EventTimestamp),
    CONSTRAINT fk_event_camera FOREIGN KEY (CameraId) REFERENCES Camera (CameraId),
    CONSTRAINT fk_event_floor FOREIGN KEY (FloorId) REFERENCES Floor (FloorId),
    CONSTRAINT fk_event_zone FOREIGN KEY (ZoneId) REFERENCES CameraCountingZone (ZoneId)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS FloorOccupancy (
    FloorId BIGINT NOT NULL,
    CurrentOccupancy INT NOT NULL DEFAULT 0,
    LastUpdated DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    Version BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (FloorId),
    CONSTRAINT fk_occupancy_floor FOREIGN KEY (FloorId) REFERENCES Floor (FloorId) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS OccupancyHistory (
    HistoryId BIGINT NOT NULL AUTO_INCREMENT,
    FloorId BIGINT NOT NULL,
    OccupancyCount INT NOT NULL,
    RecordedAt DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (HistoryId),
    INDEX idx_history_floor_ts (FloorId, RecordedAt),
    CONSTRAINT fk_history_floor FOREIGN KEY (FloorId) REFERENCES Floor (FloorId) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS CameraHealth (
    CameraId BIGINT NOT NULL,
    ConnectionStatus ENUM('ONLINE', 'OFFLINE', 'DEGRADED') NOT NULL DEFAULT 'OFFLINE',
    LastFrameReceived DATETIME(3) NULL,
    LastSuccessfulInference DATETIME(3) NULL,
    DroppedFrames BIGINT NOT NULL DEFAULT 0,
    LastUpdated DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (CameraId),
    CONSTRAINT fk_health_camera FOREIGN KEY (CameraId) REFERENCES Camera (CameraId) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS OccupancyAuditLog (
    AuditId BIGINT NOT NULL AUTO_INCREMENT,
    FloorId BIGINT NOT NULL,
    PreviousOccupancy INT NOT NULL,
    AdjustedOccupancy INT NOT NULL,
    Reason VARCHAR(500) NOT NULL,
    AdjustedBy VARCHAR(150) NOT NULL,
    CreatedAt DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (AuditId),
    INDEX idx_audit_floor_ts (FloorId, CreatedAt),
    CONSTRAINT fk_audit_floor FOREIGN KEY (FloorId) REFERENCES Floor (FloorId) ON DELETE CASCADE
) ENGINE=InnoDB;

"""
database_manager.py
Production-Grade Database Manager with Risk-Based Learning Thresholds
All PyCharm warnings fixed - Production ready
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
from enum import Enum


class RiskLevel(Enum):
    """Risk classification for different entity types."""
    LOW = "low"  # OTP codes - learn after 3 allows
    MEDIUM = "medium"  # Emails, phone numbers - learn after 5 allows
    HIGH = "high"  # Credit cards, ID numbers - learn after 10 allows
    CRITICAL = "critical"  # Passwords, SSN - NEVER auto-learn


class DatabaseManager:
    """
    Advanced database manager with risk-based learning thresholds.
    Different entity types require different confidence levels before auto-learning.
    """

    # Risk-based learning thresholds
    LEARNING_THRESHOLDS = {
        RiskLevel.LOW: 3,  # OTP: Quick to learn
        RiskLevel.MEDIUM: 5,  # Email/Phone: Moderate caution
        RiskLevel.HIGH: 10,  # Credit Card: Very cautious
        RiskLevel.CRITICAL: 999  # Password: Never auto-learn
    }

    # Entity type to risk level mapping
    ENTITY_RISK_MAP = {
        'OTP': RiskLevel.LOW,
        'EMAIL': RiskLevel.MEDIUM,
        'PHONE': RiskLevel.MEDIUM,
        'CREDIT_CARD': RiskLevel.HIGH,
        'ID_CARD': RiskLevel.HIGH,
        'PERSON': RiskLevel.MEDIUM,
        'PASSWORD': RiskLevel.CRITICAL,
        'SSN': RiskLevel.CRITICAL,
        'PASSPORT': RiskLevel.HIGH
    }

    def __init__(self, db_path: str = "user_history.db"):
        """Initialize database with enhanced schema."""
        self.db_path = db_path
        self._initialize_database()

    def _initialize_database(self) -> None:
        """Create tables with risk tracking."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Main history table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_type TEXT NOT NULL,
                    action TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    entity_content TEXT,
                    confidence REAL,
                    was_undone INTEGER DEFAULT 0
                )
            """)

            # Undo action tracking
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS undo_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_decision_id INTEGER,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    reason TEXT,
                    FOREIGN KEY (original_decision_id) REFERENCES user_history(id)
                )
            """)

            # Indexes for performance
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_entity_type 
                ON user_history(entity_type)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_action 
                ON user_history(action)
            """)

            conn.commit()

        print(f"✓ Secure database initialized: {self.db_path}")

    def get_risk_level(self, entity_type: str) -> RiskLevel:
        """
        Get the risk level for an entity type.

        Args:
            entity_type: Type of entity (e.g., 'CREDIT_CARD', 'OTP')

        Returns:
            RiskLevel enum value
        """
        return self.ENTITY_RISK_MAP.get(
            entity_type.upper(),
            RiskLevel.MEDIUM  # Default to medium risk if unknown
        )

    def save_user_decision(self, entity_type: str, action: str,
                           entity_content: str = "", confidence: float = 0.0) -> None:
        """
        *** FEEDBACK LOOP: Save Decision with Risk Classification ***
        Records user's decision with appropriate risk level.

        Args:
            entity_type: Type of sensitive data (e.g., 'OTP', 'EMAIL', 'CREDIT_CARD')
            action: User's choice ('blur' or 'allow')
            entity_content: The actual detected content (optional, for logging)
            confidence: Detection confidence score
        """
        risk_level = self.get_risk_level(entity_type)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO user_history 
                (entity_type, action, risk_level, entity_content, confidence)
                VALUES (?, ?, ?, ?, ?)
            """, (
                entity_type.upper(),
                action.lower(),
                risk_level.value,
                entity_content,
                confidence
            ))
            conn.commit()

        print(f"✓ SAVED: [{action}] for [{entity_type}] (Risk: {risk_level.value})")

    def check_learned_preference(self, entity_type: str) -> Dict[str, Any]:
        """
        *** CORE LEARNING LOGIC with Risk-Based Thresholds ***

        Different entity types require different levels of confidence:
        - LOW RISK (OTP): Auto-learn after 3 consistent allows
        - MEDIUM RISK (Email/Phone): Auto-learn after 5 allows
        - HIGH RISK (Credit Card): Auto-learn after 10 allows
        - CRITICAL RISK (Password): NEVER auto-learn

        Args:
            entity_type: Type of sensitive data to check

        Returns:
            Dict with 'decision' ('auto_blur', 'auto_allow', 'ask_user'),
            'blur_count', 'allow_count', 'confidence', 'risk_level', and 'threshold'
        """
        entity_type_upper = entity_type.upper()
        risk_level = self.get_risk_level(entity_type_upper)
        threshold = self.LEARNING_THRESHOLDS[risk_level]

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Count blur actions (excluding undone actions)
            cursor.execute("""
                SELECT COUNT(*) FROM user_history 
                WHERE entity_type = ? AND action = 'blur' AND was_undone = 0
            """, (entity_type_upper,))
            blur_count = cursor.fetchone()[0]

            # Count allow actions (excluding undone actions)
            cursor.execute("""
                SELECT COUNT(*) FROM user_history 
                WHERE entity_type = ? AND action = 'allow' AND was_undone = 0
            """, (entity_type_upper,))
            allow_count = cursor.fetchone()[0]

        # *** CORE LEARNING LOGIC ***
        decision = 'ask_user'  # Default: Path C
        confidence = 0.0

        # CRITICAL RISK: Never auto-learn (always ask)
        if risk_level == RiskLevel.CRITICAL:
            print(f"🚨 CRITICAL RISK [{entity_type_upper}]: Always requiring user confirmation")
            decision = 'ask_user'

        # Path B: Learned to BLUR (User consistently blurs this type)
        elif blur_count > threshold:
            decision = 'auto_blur'
            confidence = blur_count / (blur_count + allow_count + 1)
            print(f"🔒 AUTO-BLUR [{entity_type_upper}]: {blur_count}x > threshold({threshold})")

        # Path A: Learned to ALLOW (User consistently allows this type)
        elif allow_count > threshold:
            decision = 'auto_allow'
            confidence = allow_count / (blur_count + allow_count + 1)
            print(f"✓ AUTO-ALLOW [{entity_type_upper}]: {allow_count}x > threshold({threshold})")

        # Path C: Not enough data or mixed signals
        else:
            print(f"❓ ASKING USER [{entity_type_upper}]: blur:{blur_count}, allow:{allow_count}, need:{threshold}")

        return {
            'decision': decision,
            'blur_count': blur_count,
            'allow_count': allow_count,
            'confidence': confidence,
            'risk_level': risk_level.value,
            'threshold': threshold
        }

    def reset_preference(self, entity_type: str, reason: str = "User undo") -> bool:
        """
        *** UNDO FEATURE: Reset learning counter ***
        Called when user clicks "Undo" on the "Just-in-Case" notification.
        Marks the last decision as undone and resets learning.

        Args:
            entity_type: Type of entity to reset
            reason: Reason for reset (for logging)

        Returns:
            True if preference was reset, False if no recent decision found
        """
        entity_type_upper = entity_type.upper()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Find the most recent decision for this entity type
            cursor.execute("""
                SELECT id FROM user_history 
                WHERE entity_type = ? AND was_undone = 0
                ORDER BY timestamp DESC LIMIT 1
            """, (entity_type_upper,))

            result = cursor.fetchone()
            if result:
                decision_id = result[0]

                # Mark as undone
                cursor.execute("""
                    UPDATE user_history 
                    SET was_undone = 1 
                    WHERE id = ?
                """, (decision_id,))

                # Log the undo action
                cursor.execute("""
                    INSERT INTO undo_log (original_decision_id, reason)
                    VALUES (?, ?)
                """, (decision_id, reason))

                conn.commit()

                print(f"⏮️  PREFERENCE RESET: [{entity_type_upper}] - {reason}")
                return True

        return False

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive system statistics.

        Returns:
            Dictionary containing total_decisions, total_undos, and details list
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Total decisions
            cursor.execute("SELECT COUNT(*) FROM user_history WHERE was_undone = 0")
            total_decisions = cursor.fetchone()[0]

            # Total undos
            cursor.execute("SELECT COUNT(*) FROM undo_log")
            total_undos = cursor.fetchone()[0]

            # Breakdown by entity and action
            cursor.execute("""
                SELECT entity_type, risk_level, action, COUNT(*) as count 
                FROM user_history 
                WHERE was_undone = 0
                GROUP BY entity_type, action 
                ORDER BY risk_level DESC, entity_type, action
            """)
            details = cursor.fetchall()

        return {
            'total_decisions': total_decisions,
            'total_undos': total_undos,
            'details': details
        }
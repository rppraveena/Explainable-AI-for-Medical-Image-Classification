"""
Complete Database Setup for ExplainableAI
Chest X-Ray Analysis System with Patient Tracking
"""

import sqlite3
import os
from datetime import datetime
import hashlib
import secrets

# =========================================================
# DATABASE CONFIGURATION
# =========================================================
DB_PATH = os.path.join('database', 'xray_system.db')

def get_db_connection():
    """Get database connection with row factory for named columns"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # This lets us access columns by name (like row['username'])
    return conn

def hash_password(password):
    """Simple password hashing (for demo - use proper bcrypt in production)"""
    return hashlib.sha256(password.encode()).hexdigest()

def generate_patient_id():
    """Generate unique patient ID in format: P-YYYY-XXXX"""
    conn = get_db_connection()
    cursor = conn.cursor()
    year = datetime.now().year
    
    # Get count of patients this year
    cursor.execute('''
        SELECT COUNT(*) FROM patients 
        WHERE patient_id LIKE ?
    ''', (f'P-{year}-%',))
    count = cursor.fetchone()[0] + 1
    conn.close()
    
    return f"P-{year}-{count:04d}"

# =========================================================
# INITIALIZE DATABASE (CREATE ALL TABLES)
# =========================================================
def init_database():
    """Initialize database with all tables and sample data"""
    
    # Create database directory if it doesn't exist
    os.makedirs('database', exist_ok=True)
    
    # Connect to database (creates it if doesn't exist)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    print("="*60)
    print("EXPLAINABLEAI - DATABASE SETUP")
    print("="*60)
    
    # =========================================================
    # 1. USERS TABLE (doctors and administrators)
    # =========================================================
    print("\n📁 Creating users table...")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT UNIQUE,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('admin', 'doctor')),
            specialization TEXT,
            license_number TEXT,
            phone TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP,
            is_active BOOLEAN DEFAULT 1
        )
    ''')
    
    # =========================================================
    # 2. PATIENTS TABLE
    # =========================================================
    print("📁 Creating patients table...")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT CHECK(gender IN ('M', 'F', 'O')),
            date_of_birth DATE,
            phone TEXT,
            email TEXT,
            address TEXT,
            emergency_contact TEXT,
            emergency_phone TEXT,
            blood_group TEXT,
            known_allergies TEXT,
            medical_history TEXT,
            current_medications TEXT,
            created_by INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_active BOOLEAN DEFAULT 1,
            FOREIGN KEY (created_by) REFERENCES users(id)
        )
    ''')
    
    # =========================================================
    # 3. VISITS TABLE (track each patient visit)
    # =========================================================
    print("📁 Creating visits table...")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            visit_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            visit_type TEXT CHECK(visit_type IN ('initial', 'follow-up', 'emergency', 'routine')),
            symptoms TEXT,
            clinical_notes TEXT,
            doctor_id INTEGER,
            vitals TEXT,  -- JSON string for BP, heart rate, etc.
            is_emergency BOOLEAN DEFAULT 0,
            follow_up_date DATE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
            FOREIGN KEY (doctor_id) REFERENCES users(id)
        )
    ''')
    
    # =========================================================
    # 4. X-RAY RECORDS TABLE (AI analysis results)
    # =========================================================
    print("📁 Creating xray_records table...")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS xray_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            visit_id INTEGER,
            patient_id TEXT NOT NULL,
            
            -- Image files
            image_filename TEXT NOT NULL,
            image_path TEXT NOT NULL,
            enhanced_filename TEXT,
            enhanced_path TEXT,
            
            -- Image Quality Metrics (before)
            original_noise REAL,
            original_contrast REAL,
            original_sharpness REAL,
            original_snr REAL,
            
            -- Image Quality Metrics (after)
            enhanced_noise REAL,
            enhanced_contrast REAL,
            enhanced_sharpness REAL,
            enhanced_snr REAL,
            
            -- AI Predictions
            original_prediction TEXT,
            original_confidence REAL,
            enhanced_prediction TEXT,
            enhanced_confidence REAL,
            confidence_delta REAL,
            
            -- Explainability
            heatmap_filename TEXT,
            heatmap_path TEXT,
            heatmap_activation_mean REAL,
            heatmap_iou REAL,  -- Consistency between original/enhanced
            
            -- Severity Assessment
            severity_percent REAL,
            severity_level TEXT CHECK(severity_level IN ('Mild', 'Moderate', 'Severe')),
            
            -- Lung mask (optional)
            lung_mask_filename TEXT,
            lung_mask_path TEXT,
            
            -- Metadata
            analyzed_by INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            notes TEXT,
            
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
            FOREIGN KEY (visit_id) REFERENCES visits(id),
            FOREIGN KEY (analyzed_by) REFERENCES users(id)
        )
    ''')
    
    # =========================================================
    # 5. AUDIT LOG TABLE (track all system activity)
    # =========================================================
    print("📁 Creating audit_log table...")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT,
            action TEXT NOT NULL,
            details TEXT,
            ip_address TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    
    # =========================================================
    # 6. MODEL METRICS TABLE (track AI performance)
    # =========================================================
    print("📁 Creating model_metrics table...")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_version TEXT,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1_score REAL,
            auc_roc REAL,
            evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            notes TEXT
        )
    ''')
    
    # =========================================================
    # CREATE INDEXES (for faster searching)
    # =========================================================
    print("\n🔍 Creating indexes...")
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_patients_id ON patients(patient_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(name)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_xrays_patient ON xray_records(patient_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_xrays_date ON xray_records(created_at)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_visits_patient ON visits(patient_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_visits_date ON visits(visit_date)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_log(user_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_audit_date ON audit_log(timestamp)')
    
    # =========================================================
    # INSERT SAMPLE DATA
    # =========================================================
    print("\n👤 Adding sample users...")
    
    # Insert admin user
    cursor.execute('''
        INSERT OR IGNORE INTO users 
        (username, password, email, full_name, role, phone)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        'admin',
        hash_password('admin123'),
        'admin@explainableai.com',
        'System Administrator',
        'admin',
        '+1-555-0001'
    ))
    
    # Insert sample doctor
    cursor.execute('''
        INSERT OR IGNORE INTO users 
        (username, password, email, full_name, role, specialization, license_number, phone)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        'dr.smith',
        hash_password('doctor123'),
        'dr.smith@cityhospital.com',
        'Dr. Sarah Smith',
        'doctor',
        'Radiologist',
        'LIC-12345',
        '+1-555-0002'
    ))
    
    # Insert second doctor
    cursor.execute('''
        INSERT OR IGNORE INTO users 
        (username, password, email, full_name, role, specialization, license_number, phone)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        'dr.patel',
        hash_password('doctor123'),
        'dr.patel@cityhospital.com',
        'Dr. Raj Patel',
        'doctor',
        'Pulmonologist',
        'LIC-12346',
        '+1-555-0003'
    ))
    
    print("\n🧑 Adding sample patients...")
    
    # Get admin ID for created_by
    cursor.execute("SELECT id FROM users WHERE username = 'admin'")
    admin_id = cursor.fetchone()[0]
    
    # Sample patient 1
    cursor.execute('''
        INSERT OR IGNORE INTO patients 
        (patient_id, name, age, gender, phone, address, medical_history, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        'P-2024-0001',
        'John Doe',
        65,
        'M',
        '+1-555-1001',
        '123 Main St, Boston, MA',
        'Hypertension, Type 2 Diabetes',
        admin_id
    ))
    
    # Sample patient 2
    cursor.execute('''
        INSERT OR IGNORE INTO patients 
        (patient_id, name, age, gender, phone, address, medical_history, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        'P-2024-0002',
        'Mary Johnson',
        72,
        'F',
        '+1-555-1002',
        '456 Oak Ave, Boston, MA',
        'COPD, Asthma',
        admin_id
    ))
    
    # Sample patient 3
    cursor.execute('''
        INSERT OR IGNORE INTO patients 
        (patient_id, name, age, gender, phone, address, medical_history, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        'P-2024-0003',
        'Robert Williams',
        58,
        'M',
        '+1-555-1003',
        '789 Pine Rd, Cambridge, MA',
        'Smoker, Heart disease',
        admin_id
    ))
    
    print("\n📋 Adding sample visits...")
    
    # Get patient IDs
    cursor.execute("SELECT patient_id FROM patients WHERE name = 'John Doe'")
    patient1 = cursor.fetchone()[0]
    cursor.execute("SELECT patient_id FROM patients WHERE name = 'Mary Johnson'")
    patient2 = cursor.fetchone()[0]
    
    # Get doctor IDs
    cursor.execute("SELECT id FROM users WHERE username = 'dr.smith'")
    dr_smith = cursor.fetchone()[0]
    
    # Sample visits
    cursor.execute('''
        INSERT INTO visits 
        (patient_id, visit_type, symptoms, clinical_notes, doctor_id, visit_date)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        patient1,
        'initial',
        'Fever, productive cough for 5 days, shortness of breath',
        'Patient presents with classic pneumonia symptoms. Crackles heard in left lower lobe.',
        dr_smith,
        '2024-01-15 10:30:00'
    ))
    
    cursor.execute('''
        INSERT INTO visits 
        (patient_id, visit_type, symptoms, clinical_notes, doctor_id, visit_date)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        patient1,
        'follow-up',
        'Cough improving, still some fatigue',
        'Patient responding well to antibiotics. Lung sounds clearing.',
        dr_smith,
        '2024-01-22 14:15:00'
    ))
    
    cursor.execute('''
        INSERT INTO visits 
        (patient_id, visit_type, symptoms, clinical_notes, doctor_id, visit_date)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (
        patient2,
        'initial',
        'Wheezing, chest tightness, difficulty breathing',
        'COPD exacerbation. Oxygen saturation 89% on room air.',
        dr_smith,
        '2024-01-20 09:00:00'
    ))
    
    # Commit all changes
    conn.commit()
    
    # =========================================================
    # VERIFICATION
    # =========================================================
    print("\n" + "="*60)
    print("✅ DATABASE CREATED SUCCESSFULLY!")
    print("="*60)
    
    # Count records
    cursor.execute("SELECT COUNT(*) FROM users")
    user_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM patients")
    patient_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM visits")
    visit_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM xray_records")
    xray_count = cursor.fetchone()[0]
    
    print(f"\n📊 DATABASE STATISTICS:")
    print(f"   👥 Users: {user_count} (admin + 2 doctors)")
    print(f"   🧑 Patients: {patient_count}")
    print(f"   📅 Visits: {visit_count}")
    print(f"   🖼️  X-Ray Records: {xray_count}")
    
    print(f"\n📁 Database location: {os.path.abspath(DB_PATH)}")
    print(f"📦 Database size: {os.path.getsize(DB_PATH) / 1024:.1f} KB")
    
    conn.close()
    
    return True

# =========================================================
# DATABASE HELPER FUNCTIONS
# =========================================================

def authenticate_user(username, password):
    """Authenticate user login"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    hashed = hash_password(password)
    cursor.execute('''
        SELECT * FROM users 
        WHERE username = ? AND password = ? AND is_active = 1
    ''', (username, hashed))
    
    user = cursor.fetchone()
    conn.close()
    
    if user:
        # Update last login
        update_last_login(user['id'])
        return dict(user)
    return None

def update_last_login(user_id):
    """Update user's last login timestamp"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE users SET last_login = CURRENT_TIMESTAMP
        WHERE id = ?
    ''', (user_id,))
    conn.commit()
    conn.close()

def get_patient_by_id(patient_id):
    """Get patient details by ID"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM patients WHERE patient_id = ?', (patient_id,))
    patient = cursor.fetchone()
    conn.close()
    return dict(patient) if patient else None

def get_patient_visits(patient_id):
    """Get all visits for a patient"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT v.*, u.full_name as doctor_name 
        FROM visits v
        LEFT JOIN users u ON v.doctor_id = u.id
        WHERE v.patient_id = ?
        ORDER BY v.visit_date DESC
    ''', (patient_id,))
    visits = cursor.fetchall()
    conn.close()
    return [dict(visit) for visit in visits]

def get_patient_xrays(patient_id):
    """Get all X-ray records for a patient"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT x.*, u.full_name as analyzed_by_name
        FROM xray_records x
        LEFT JOIN users u ON x.analyzed_by = u.id
        WHERE x.patient_id = ?
        ORDER BY x.created_at DESC
    ''', (patient_id,))
    xrays = cursor.fetchall()
    conn.close()
    return [dict(xray) for xray in xrays]

def add_visit(visit_data):
    """Add a new patient visit"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO visits 
        (patient_id, visit_type, symptoms, clinical_notes, doctor_id, is_emergency, follow_up_date)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        visit_data['patient_id'],
        visit_data.get('visit_type', 'routine'),
        visit_data.get('symptoms'),
        visit_data.get('clinical_notes'),
        visit_data.get('doctor_id'),
        visit_data.get('is_emergency', 0),
        visit_data.get('follow_up_date')
    ))
    
    visit_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return visit_id

def add_xray_record(xray_data):
    """Save X-ray analysis results"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO xray_records (
            visit_id, patient_id,
            image_filename, image_path,
            enhanced_filename, enhanced_path,
            original_noise, original_contrast, original_sharpness, original_snr,
            enhanced_noise, enhanced_contrast, enhanced_sharpness, enhanced_snr,
            original_prediction, original_confidence,
            enhanced_prediction, enhanced_confidence, confidence_delta,
            heatmap_filename, heatmap_path, heatmap_activation_mean, heatmap_iou,
            severity_percent, severity_level,
            lung_mask_filename, lung_mask_path,
            analyzed_by, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        xray_data.get('visit_id'),
        xray_data['patient_id'],
        xray_data.get('image_filename'),
        xray_data.get('image_path'),
        xray_data.get('enhanced_filename'),
        xray_data.get('enhanced_path'),
        xray_data.get('original_noise'),
        xray_data.get('original_contrast'),
        xray_data.get('original_sharpness'),
        xray_data.get('original_snr'),
        xray_data.get('enhanced_noise'),
        xray_data.get('enhanced_contrast'),
        xray_data.get('enhanced_sharpness'),
        xray_data.get('enhanced_snr'),
        xray_data.get('original_prediction'),
        xray_data.get('original_confidence'),
        xray_data.get('enhanced_prediction'),
        xray_data.get('enhanced_confidence'),
        xray_data.get('confidence_delta'),
        xray_data.get('heatmap_filename'),
        xray_data.get('heatmap_path'),
        xray_data.get('heatmap_activation_mean'),
        xray_data.get('heatmap_iou'),
        xray_data.get('severity_percent'),
        xray_data.get('severity_level'),
        xray_data.get('lung_mask_filename'),
        xray_data.get('lung_mask_path'),
        xray_data.get('analyzed_by'),
        xray_data.get('notes')
    ))
    
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return record_id

def log_audit(user_id, username, action, details="", ip_address=None):
    """Log user activity"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO audit_log (user_id, username, action, details, ip_address)
        VALUES (?, ?, ?, ?, ?)
    ''', (user_id, username, action, details, ip_address))
    
    conn.commit()
    conn.close()

def search_patients(search_term):
    """Search patients by ID or name"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM patients 
        WHERE patient_id LIKE ? OR name LIKE ? OR phone LIKE ?
        ORDER BY name
        LIMIT 20
    ''', (f'%{search_term}%', f'%{search_term}%', f'%{search_term}%'))
    
    results = cursor.fetchall()
    conn.close()
    return [dict(row) for row in results]

def get_dashboard_stats(doctor_id=None):
    """Get statistics for dashboard"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    stats = {}
    
    # Total patients
    cursor.execute("SELECT COUNT(*) FROM patients WHERE is_active = 1")
    stats['total_patients'] = cursor.fetchone()[0]
    
    # Total X-rays
    cursor.execute("SELECT COUNT(*) FROM xray_records")
    stats['total_xrays'] = cursor.fetchone()[0]
    
    # Today's visits
    cursor.execute('''
        SELECT COUNT(*) FROM visits 
        WHERE date(visit_date) = date('now')
    ''')
    stats['today_visits'] = cursor.fetchone()[0]
    
    # Severe cases (last 30 days)
    cursor.execute('''
        SELECT COUNT(*) FROM xray_records 
        WHERE severity_level = 'Severe' 
        AND created_at >= date('now', '-30 days')
    ''')
    stats['severe_cases'] = cursor.fetchone()[0]
    
    # Recent activity
    cursor.execute('''
        SELECT action, timestamp, username 
        FROM audit_log 
        ORDER BY timestamp DESC 
        LIMIT 10
    ''')
    stats['recent_activity'] = [dict(row) for row in cursor.fetchall()]
    
    conn.close()
    return stats

# =========================================================
# MAIN EXECUTION
# =========================================================
if __name__ == "__main__":
    # Initialize database
    init_database()
    
    # Test connection
    print("\n🔌 Testing database connection...")
    conn = get_db_connection()
    if conn:
        print("✅ Database connection successful!")
        conn.close()
    
    # Test authentication
    print("\n🔐 Testing login with sample users:")
    test_users = ['admin', 'dr.smith', 'dr.patel']
    for username in test_users:
        user = authenticate_user(username, 'doctor123' if 'dr.' in username else 'admin123')
        if user:
            print(f"   ✅ {username} login successful (Role: {user['role']})")
        else:
            print(f"   ❌ {username} login failed")
    
    print("\n" + "="*60)
    print("🚀 DATABASE READY FOR ACTION!")
    print("="*60)
    print("\n📝 Login credentials:")
    print("   Admin:  admin / admin123")
    print("   Doctor: dr.smith / doctor123")
    print("   Doctor: dr.patel / doctor123")
    print("\n📁 Database file: database/xray_system.db")
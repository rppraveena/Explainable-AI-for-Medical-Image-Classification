import sqlite3
conn = sqlite3.connect('database/xray_system.db')
cursor = conn.cursor()

# Add clinical data table
cursor.execute('''
CREATE TABLE IF NOT EXISTS clinical_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    visit_id INTEGER,
    recorded_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Vital Signs
    blood_pressure_systolic INTEGER,
    blood_pressure_diastolic INTEGER,
    heart_rate INTEGER,
    temperature REAL,
    oxygen_saturation INTEGER,
    respiratory_rate INTEGER,
    
    -- Lab Results
    wbc_count REAL,
    crp_level REAL,
    esr_level REAL,
    hemoglobin REAL,
    platelet_count INTEGER,
    sputum_result TEXT,
    
    -- Treatment
    medications TEXT,
    treatment_notes TEXT,
    follow_up_date DATE,
    
    recorded_by INTEGER,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
    FOREIGN KEY (recorded_by) REFERENCES users(id)
)
''')
print("✅ Clinical data table created!")

# Add sample clinical data for existing patients
cursor.execute('SELECT patient_id FROM patients')
patients = cursor.fetchall()

for patient in patients:
    cursor.execute('''
    INSERT INTO clinical_data (patient_id, blood_pressure_systolic, blood_pressure_diastolic, 
                                heart_rate, temperature, oxygen_saturation, 
                                wbc_count, crp_level, medications, treatment_notes)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (patient[0], 120, 80, 78, 98.6, 97, 8.5, 2.3, 
          'Amoxicillin 500mg TID', 'Patient responding well to treatment'))

conn.commit()
conn.close()
print("✅ Sample clinical data added!")
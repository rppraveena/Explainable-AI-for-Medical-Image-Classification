"""
Setup Clinical Database with Complete Medical Records
"""

import sqlite3
from datetime import datetime

conn = sqlite3.connect('database/xray_system.db')
cursor = conn.cursor()

# Drop existing table to recreate fresh
cursor.execute("DROP TABLE IF EXISTS clinical_data")
print("✅ Dropped existing clinical_data table")

# Create clinical_data table with correct schema
cursor.execute('''
CREATE TABLE clinical_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    visit_date TEXT,
    
    -- Vital Signs
    bp_systolic INTEGER,
    bp_diastolic INTEGER,
    heart_rate INTEGER,
    temperature REAL,
    oxygen_saturation INTEGER,
    respiratory_rate INTEGER,
    weight REAL,
    height REAL,
    
    -- Lab Results
    wbc REAL,
    hemoglobin REAL,
    platelet REAL,
    crp REAL,
    esr REAL,
    sputum_afb TEXT,
    sputum_geneXpert TEXT,
    
    -- Clinical Assessment
    symptoms TEXT,
    clinical_impression TEXT,
    severity_assessment TEXT,
    risk_level TEXT,
    
    -- Treatment
    medications TEXT,
    dosage TEXT,
    duration TEXT,
    treatment_plan TEXT,
    
    -- Follow-up
    follow_up_date TEXT,
    next_visit_notes TEXT,
    
    recorded_by INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
''')
print("✅ Clinical data table created")

# Get patient IDs
cursor.execute('SELECT patient_id FROM patients')
patients = cursor.fetchall()

if not patients:
    print("⚠️ No patients found. Please add patients first.")
    conn.close()
    exit()

print(f"\n📋 Adding clinical data for {len(patients)} patients...")

# Add sample clinical data for each patient
today = datetime.now().strftime('%Y-%m-%d')

for patient in patients:
    patient_id = patient[0]
    
    # Different data based on patient
    if patient_id == 'P-2024-001':
        data = (
            patient_id, today,
            135, 85, 88, 38.2, 92, 22, 72, 165,
            12.5, 12.5, 350, 45, 65, 'Negative', 'Not Done',
            'Fever, cough, sputum production', 'Community acquired pneumonia, left lower lobe',
            'Moderate', 'Medium',
            'Amoxicillin + Clavulanic acid', '875mg/125mg BD', '7 days',
            'Complete antibiotics, follow-up in 2 weeks', '2025-04-03',
            'Repeat X-ray in 2 weeks'
        )
    elif patient_id == 'P-2024-002':
        data = (
            patient_id, today,
            118, 76, 72, 36.8, 98, 18, 68, 158,
            6.2, 13.2, 280, 2.1, 22, 'Negative', 'Not Done',
            'No symptoms', 'Normal chest X-ray, no abnormalities',
            'None', 'Low',
            'None', '-', '-',
            'Routine follow-up in 6 months', '2025-09-18',
            'Continue regular health maintenance'
        )
    elif patient_id == 'P-2024-003':
        data = (
            patient_id, today,
            128, 82, 92, 37.8, 94, 24, 70, 170,
            14.2, 11.2, 420, 78, 85, 'Positive (1+)', 'Detected',
            'Cough, night sweats, weight loss', 'Pulmonary tuberculosis, upper lobe',
            'Moderate', 'High',
            'Rifampicin + Isoniazid + Pyrazinamide + Ethambutol', 'RIPE regimen', '6 months',
            'Directly Observed Therapy (DOT) recommended', '2025-04-15',
            'Sputum follow-up at 2 months'
        )
    else:
        # Default data for other patients
        data = (
            patient_id, today,
            120, 80, 78, 36.8, 97, 18, 70, 170,
            7.5, 13.5, 300, 5.0, 25, 'Negative', 'Not Done',
            'No significant symptoms', 'Awaiting assessment',
            'None', 'Low',
            'None', '-', '-',
            'Routine check-up', '2025-04-30',
            'Regular follow-up'
        )
    
    try:
        cursor.execute('''
            INSERT INTO clinical_data (
                patient_id, visit_date, bp_systolic, bp_diastolic, heart_rate,
                temperature, oxygen_saturation, respiratory_rate, weight, height,
                wbc, hemoglobin, platelet, crp, esr, sputum_afb, sputum_geneXpert,
                symptoms, clinical_impression, severity_assessment, risk_level,
                medications, dosage, duration, treatment_plan, follow_up_date, next_visit_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', data)
        print(f"✅ Added clinical data for {patient_id}")
    except Exception as e:
        print(f"⚠️ Error for {patient_id}: {e}")

conn.commit()
conn.close()

print("\n" + "="*50)
print("✅ Clinical database setup complete!")
print("="*50)
"""
firebase_config.py
──────────────────
Firebase initialization for PneumoScan.
Provides three ready-to-use clients:
  • auth    – Firebase Authentication
  • db      – Firestore database
  • bucket  – Cloud Storage bucket

HOW TO CONFIGURE
─────────────────
1. Go to console.firebase.google.com → your project
2. Project Settings (gear icon) → Service accounts
3. Click "Generate new private key" → download JSON
4. Save it as  serviceAccountKey.json  in the pneumoscan/ folder
5. Replace YOUR-PROJECT-ID below with your actual Firebase project ID
   (visible in Project Settings → General → Project ID)
"""

import firebase_admin
from firebase_admin import credentials, firestore, storage, auth as fb_auth

# ── Only initialise once (Streamlit re-runs the script on every interaction)
if not firebase_admin._apps:
    cred = credentials.Certificate(
        "pneumonia-scan-firebase-adminsdk-fbsvc-5a04b91c39.json")
    firebase_admin.initialize_app(cred, {
        # Format: "<project-id>.appspot.com"
        "storageBucket": "pneumonia-scan.firebasestorage.app"
    })

# ── Exported clients used by app.py
db = firestore.client()   # Firestore NoSQL database
bucket = storage.bucket()     # Cloud Storage bucket

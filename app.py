from flask import Flask, request, redirect, session, send_file
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sqlite3
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime

# ================= APP =================
app = Flask(__name__)
app.secret_key = "hpv_secret_key"

DATABASE = "users.db"
MODEL_PATH = "hpv_model.pkl"

# ================= STATIC =================
if not os.path.exists("static"):
    os.makedirs("static")

# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()

    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        email TEXT DEFAULT '',
        mobile TEXT DEFAULT ''
    )''')

    c.execute('''CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        patient_name TEXT,
        age TEXT,
        gender TEXT,
        sample_id TEXT,
        test_date TEXT,
        result TEXT,
        confidence REAL,
        risk TEXT,
        notes TEXT,
        image TEXT,
        created_at TEXT
    )''')

    conn.commit()

    # Safe migrations for old DB
    def add_col(table, col_def):
        try:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
            conn.commit()
        except:
            pass

    add_col("users", "email TEXT DEFAULT ''")
    add_col("users", "mobile TEXT DEFAULT ''")

    add_col("history", "patient_name TEXT DEFAULT ''")
    add_col("history", "age TEXT DEFAULT ''")
    add_col("history", "gender TEXT DEFAULT ''")
    add_col("history", "sample_id TEXT DEFAULT ''")
    add_col("history", "test_date TEXT DEFAULT ''")
    add_col("history", "risk TEXT DEFAULT ''")
    add_col("history", "notes TEXT DEFAULT ''")
    add_col("history", "image TEXT DEFAULT ''")
    add_col("history", "created_at TEXT DEFAULT ''")

    conn.close()

init_db()

# ================= GENES =================
TOP_GENES = [
    'CXCL8','CXCL10','CCL20','IFIT1','MX1','OAS1','ISG15',
    'RSAD2','IFIT2','IFIT3','BST2','XAF1','CXCL9','CXCL11',
    'IRF7','STAT1','IRF1','GBP1','HLA-F','TAP1','PSMB9',
    'SAMD9','USP18','DDX58','IFIH1','MDA5','CXCL2','CXCR4'
]

# ================= MODEL =================
class VirusDetector:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.used_genes = None
        self.is_trained = False
        self.load_model()

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            data = joblib.load(MODEL_PATH)
            self.model = data["model"]
            self.scaler = data["scaler"]
            self.used_genes = data["genes"]
            self.is_trained = True

    def train_model(self, file):
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        if "HPV_Status" not in df.columns:
            return "HPV_Status column missing"

        genes = [g for g in TOP_GENES if g in df.columns]
        if len(genes) < 5:
            return "Not enough gene columns"

        X = df[genes]
        y = df["HPV_Status"]

        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)

        self.model = HistGradientBoostingClassifier()
        self.model.fit(X_train, y_train)

        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "genes": genes
        }, MODEL_PATH)

        self.used_genes = genes
        self.is_trained = True
        return "Model Trained Successfully"

    def predict(self, file):
        if not self.is_trained:
            return None, None

        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        df[self.used_genes] = df[self.used_genes].apply(pd.to_numeric, errors='coerce')
        df = df.dropna()

        sample = df[self.used_genes].iloc[0].values.reshape(1, -1)
        sample = self.scaler.transform(sample)

        return float(self.model.predict_proba(sample)[0][1]), df[self.used_genes].iloc[0]

detector = VirusDetector()

# ================= HEATMAP =================
def generate_heatmap(values, username):
    filename = f"{username}_{int(datetime.now().timestamp())}.png"
    path = os.path.join("static", filename)

    plt.figure(figsize=(10, 2))
    plt.imshow([values], aspect='auto')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return filename

# ================= PDF =================
def create_pdf(row):
    pdf_file = f"report_{row[0]}.pdf"
    doc = SimpleDocTemplate(pdf_file)
    styles = getSampleStyleSheet()
    items = []

    items.append(Paragraph("AI-Based HPV16 Detection Report", styles['Title']))
    items.append(Spacer(1, 12))
    items.append(Paragraph(f"Patient Name: {row[2]}", styles['Normal']))
    items.append(Paragraph(f"Age: {row[3]}", styles['Normal']))
    items.append(Paragraph(f"Gender: {row[4]}", styles['Normal']))
    items.append(Paragraph(f"Sample ID: {row[5]}", styles['Normal']))
    items.append(Paragraph(f"Test Date: {row[6]}", styles['Normal']))
    items.append(Spacer(1, 10))
    items.append(Paragraph(f"Prediction: {row[7]}", styles['Normal']))
    items.append(Paragraph(f"Confidence: {row[8]}%", styles['Normal']))
    items.append(Paragraph(f"Risk Level: {row[9]}", styles['Normal']))
    items.append(Paragraph(f"Doctor Notes: {row[10]}", styles['Normal']))
    items.append(Spacer(1, 12))

    img_path = os.path.join("static", row[11])
    if os.path.exists(img_path):
        items.append(Image(img_path, width=420, height=140))

    items.append(Spacer(1, 12))
    items.append(Paragraph(f"Generated On: {row[12]}", styles['Normal']))

    doc.build(items)
    return pdf_file

# ================= UI =================
STYLE = """
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
<style>
body {background:#0f172a;color:white;font-family:Segoe UI;}
.sidebar{width:250px;height:100vh;position:fixed;left:0;top:0;background:#111827;padding:20px;}
.sidebar a{display:block;color:#fff;text-decoration:none;padding:12px;border-radius:10px;margin-bottom:8px;background:#1f2937;}
.sidebar a:hover{background:#374151;}
.main{margin-left:270px;padding:25px;}
.card{background:#1e293b;border:none;border-radius:20px;color:white;}
input,select,textarea{margin-top:10px!important;}
</style>
"""

def sidebar():
    return """
    <div class='sidebar'>
        <h3>🧬 HPV DetectAI</h3>
        <a href='/dashboard'>Dashboard</a>
        <a href='/profile'>Profile</a>
        <a href='/history'>History</a>
        <a href='/logout'>Logout</a>
    </div>
    """

# ================= HOME =================
@app.route('/')
def home():
    return STYLE + """
    <div class='container text-center mt-5'>
        <h1>AI-Based HPV16 Detection</h1>
        <p>Fast and accurate HPV prediction using gene expression data</p>
        <a href='/login' class='btn btn-primary'>Login</a>
        <a href='/register' class='btn btn-light'>Register</a>
    </div>
    """

# ================= REGISTER =================
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute("INSERT INTO users (username,password,email,mobile) VALUES (?,?,?,?)",
                  (request.form['username'], request.form['password'],
                   request.form['email'], request.form['mobile']))
        conn.commit()
        conn.close()
        return redirect('/login')

    return STYLE + """
    <div class='container mt-5' style='max-width:500px'>
        <div class='card p-4'>
            <h3>Register</h3>
            <form method='post'>
                <input class='form-control' name='username' placeholder='Username' required>
                <input class='form-control' name='password' type='password' placeholder='Password' required>
                <input class='form-control' name='email' placeholder='Email'>
                <input class='form-control' name='mobile' placeholder='Phone Number'>
                <button class='btn btn-primary mt-3 w-100'>Register</button>
            </form>
        </div>
    </div>
    """

# ================= LOGIN =================
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?",
                  (request.form['username'], request.form['password']))
        user = c.fetchone()
        conn.close()
        if user:
            session['user'] = request.form['username']
            return redirect('/dashboard')

    return STYLE + """
    <div class='container mt-5' style='max-width:500px'>
        <div class='card p-4'>
            <h3>Login</h3>
            <form method='post'>
                <input class='form-control' name='username' placeholder='Username'>
                <input class='form-control' name='password' type='password' placeholder='Password'>
                <button class='btn btn-primary mt-3 w-100'>Login</button>
            </form>
        </div>
    </div>
    """

# ================= DASHBOARD =================
@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect('/login')

    trained = "🟢 Model Ready" if detector.is_trained else "🔴 Train Model First"

    return STYLE + sidebar() + f"""
    <div class='main'>
        <h2>Welcome, {session['user']}</h2>
        <p>{trained}</p>

        <div class='card p-4 mb-4'>
            <h4>Train Model</h4>
            <form action='/train' method='post' enctype='multipart/form-data'>
                <input class='form-control' type='file' name='file' required>
                <button class='btn btn-warning mt-3'>Train Model</button>
            </form>
        </div>

        <div class='card p-4'>
            <h4>Patient Prediction</h4>
            <form action='/predict' method='post' enctype='multipart/form-data'>
                <input class='form-control' name='patient_name' placeholder='Patient Name' required>
                <input class='form-control' name='age' placeholder='Age' required>
                <select class='form-control' name='gender'>
                    <option>Male</option>
                    <option>Female</option>
                    <option>Other</option>
                </select>
                <input class='form-control' name='sample_id' placeholder='Sample ID' required>
                <input class='form-control' type='date' name='test_date' required>
                <textarea class='form-control' name='notes' placeholder='Doctor Notes'></textarea>
                <input class='form-control' type='file' name='file' required>
                <button class='btn btn-success mt-3'>Predict</button>
            </form>
        </div>
    </div>
    """

# ================= TRAIN =================
@app.route('/train', methods=['POST'])
def train():
    msg = detector.train_model(request.files['file'])
    return redirect('/dashboard')

# ================= PROFILE =================
@app.route('/profile', methods=['GET', 'POST'])
def profile():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()

    if request.method == 'POST':
        c.execute(
            "UPDATE users SET email=?, mobile=? WHERE username=?",
            (request.form['email'], request.form['mobile'], session['user'])
        )
        conn.commit()

    c.execute("SELECT username,email,mobile FROM users WHERE username=?", (session['user'],))
    user = c.fetchone()
    conn.close()

    username = user[0] if user[0] else ""
    email = user[1] if user[1] else ""
    mobile = user[2] if user[2] else ""

    completed = 0
    if username: completed += 34
    if email: completed += 33
    if mobile: completed += 33

    return STYLE + sidebar() + f"""
    <div class='main'>
        <div class='d-flex justify-content-between align-items-center mb-4'>
            <div>
                <h2 class='fw-bold'>User Profile</h2>
                <p class='text-light mb-0'>Manage your account information and preferences</p>
            </div>

            <div>
                <button class='btn btn-outline-light me-2' onclick='toggleTheme()'>
                    🌙 / ☀ Toggle Theme
                </button>
                <button class='btn btn-info' onclick='toggleEditForm()'>
                    ✏ Edit Profile
                </button>
            </div>
        </div>

        <div class='row g-4'>

            <div class='col-lg-4'>
                <div class='card p-4 text-center shadow-lg'>
                    <div class='mx-auto mb-3'
                        style='width:110px;height:110px;border-radius:50%;
                        background:linear-gradient(135deg,#3b82f6,#06b6d4);
                        display:flex;align-items:center;justify-content:center;
                        font-size:42px;font-weight:bold;'>
                        {username[:1].upper()}
                    </div>

                    <h4 class='fw-bold mb-1'>{username}</h4>
                    <p class='text-secondary'>HPV DetectAI User</p>

                    <div class='mt-4 text-start'>
                        <label class='small text-secondary'>Profile Completion</label>
                        <div class='progress mt-2' style='height:10px;border-radius:20px;'>
                            <div class='progress-bar bg-info' style='width:{completed}%'></div>
                        </div>
                        <small class='text-secondary'>{completed}% completed</small>
                    </div>
                </div>
            </div>

            <div class='col-lg-8'>
                <div class='card p-4 shadow-lg'>
                    <h4 class='fw-bold mb-4'>Personal Information</h4>

                    <div id='profileView'>
                        <div class='row mb-3'>
                            <div class='col-md-4 text-secondary fw-semibold'>Username</div>
                            <div class='col-md-8'>{username}</div>
                        </div>

                        <div class='row mb-3'>
                            <div class='col-md-4 text-secondary fw-semibold'>Email Address</div>
                            <div class='col-md-8'>{email if email else "Not Added"}</div>
                        </div>

                        <div class='row mb-3'>
                            <div class='col-md-4 text-secondary fw-semibold'>Phone Number</div>
                            <div class='col-md-8'>{mobile if mobile else "Not Added"}</div>
                        </div>

                        <div class='row mb-3'>
                            <div class='col-md-4 text-secondary fw-semibold'>Role</div>
                            <div class='col-md-8'>Diagnostic User</div>
                        </div>

                        <div class='row mb-3'>
                            <div class='col-md-4 text-secondary fw-semibold'>System Access</div>
                            <div class='col-md-8'>Prediction • Reports • History</div>
                        </div>
                    </div>

                    <form method='POST' id='editForm' style='display:none;'>
                        <div class='mb-3'>
                            <label class='form-label'>Email Address</label>
                            <input type='email' name='email' value='{email}' class='form-control'>
                        </div>

                        <div class='mb-3'>
                            <label class='form-label'>Phone Number</label>
                            <input type='text' name='mobile' value='{mobile}' class='form-control'>
                        </div>

                        <button type='submit' class='btn btn-success'>Save Changes</button>
                        <button type='button' class='btn btn-secondary ms-2' onclick='toggleEditForm()'>Cancel</button>
                    </form>

                    <hr class='border-secondary my-4'>

                    <h5 class='fw-bold mb-3'>Account Status</h5>
                    <span class='badge bg-success px-3 py-2'>Active</span>
                    <span class='badge bg-info px-3 py-2 ms-2'>Verified User</span>
                </div>
            </div>

        </div>
    </div>

    <script>
    function toggleEditForm() {{
        const view = document.getElementById('profileView');
        const form = document.getElementById('editForm');

        if (form.style.display === 'none') {{
            form.style.display = 'block';
            view.style.display = 'none';
        }} else {{
            form.style.display = 'none';
            view.style.display = 'block';
        }}
    }}

    function toggleTheme() {{
        const body = document.body;
        const cards = document.querySelectorAll('.card');
        const sidebar = document.querySelector('.sidebar');

        if (body.style.background === 'white') {{
            body.style.background = '#0f172a';
            body.style.color = 'white';
            sidebar.style.background = '#111827';

            cards.forEach(card => {{
                card.style.background = '#1e293b';
                card.style.color = 'white';
            }});
        }} else {{
            body.style.background = 'white';
            body.style.color = '#111827';
            sidebar.style.background = '#e5e7eb';

            cards.forEach(card => {{
                card.style.background = '#f8fafc';
                card.style.color = '#111827';
            }});
        }}
    }}
    </script>
    """

# ================= PREDICT =================
@app.route('/predict', methods=['POST'])
def predict():
    prob, values = detector.predict(request.files['file'])
    if prob is None:
        return redirect('/dashboard')

    result = "HPV Positive" if prob > 0.5 else "HPV Negative"
    confidence = round(prob * 100, 2)

    if confidence >= 75:
        risk = "High Risk"
    elif confidence >= 45:
        risk = "Moderate Risk"
    else:
        risk = "Low Risk"

    image_file = generate_heatmap(values, session['user'])
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute("""INSERT INTO history 
        (username,patient_name,age,gender,sample_id,test_date,result,confidence,risk,notes,image,created_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            session['user'],
            request.form['patient_name'],
            request.form['age'],
            request.form['gender'],
            request.form['sample_id'],
            request.form['test_date'],
            result,
            confidence,
            risk,
            request.form['notes'],
            image_file,
            created_at
        ))
    conn.commit()
    conn.close()

    return redirect('/history')

# ================= HISTORY =================
@app.route('/history')
def history():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute("""SELECT id, patient_name, result, confidence, risk, image, created_at
                 FROM history WHERE username=? ORDER BY id DESC""", (session['user'],))
    rows = c.fetchall()
    conn.close()

    html = STYLE + sidebar() + "<div class='main'><h2>Prediction History</h2>"

    for row in rows:
        html += f"""
        <div class='card p-3 mb-3'>
            <h4>{row[1]}</h4>
            <p><b>{row[2]}</b> ({row[4]})</p>
            <p>Confidence: {row[3]}%</p>
            <img src='/static/{row[5]}' width='300'><br><br>
            <small>{row[6]}</small><br><br>
            <a href='/download/{row[0]}' class='btn btn-success btn-sm'>Download PDF</a>
            <a href='/delete/{row[0]}' class='btn btn-danger btn-sm'>Delete</a>
        </div>
        """

    html += "</div>"
    return html

# ================= DELETE =================
@app.route('/delete/<int:id>')
def delete(id):
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute("DELETE FROM history WHERE id=?", (id,))
    conn.commit()
    conn.close()
    return redirect('/history')

# ================= DOWNLOAD =================
@app.route('/download/<int:id>')
def download(id):
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute("SELECT * FROM history WHERE id=?", (id,))
    row = c.fetchone()
    conn.close()

    pdf = create_pdf(row)
    return send_file(pdf, as_attachment=True)

# ================= LOGOUT =================
@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/')

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
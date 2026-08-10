from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import base64
from PIL import Image
import io
import re
import time
import os
import json
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
import jwt
from functools import wraps
from name_resolver import disambiguate_for_alert
from integrity_report import class_report

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'your-secret-key-change-this-in-production')
app.config['JWT_SECRET_KEY'] = os.environ.get('JWT_SECRET_KEY', 'jwt-secret-key-change-this')
app.config['USERS_FILE'] = 'users.json'
app.config['EVIDENCE_DIR'] = 'evidence'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

os.makedirs(app.config['EVIDENCE_DIR'], exist_ok=True)
EVIDENCE_FILENAME_RE = re.compile(r'^[A-Za-z0-9_\-]+\.jpg$')

socketio = SocketIO(app, cors_allowed_origins="*", max_http_buffer_size=10e6)

# Global variables
active_students = {}  # Dictionary to track connected students {session_id: user_info}
malpractice_log = []

print("=" * 60)
print("DIGITAL EXAM INVIGILATION SYSTEM v2.0")
print("=" * 60)

# Load face detection model
print("\n[1/2] Loading face detection model...")
try:
    # Try using Haar Cascade (built into OpenCV, no download needed)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    print("✓ Face detection model loaded (Haar Cascade)")
except Exception as e:
    print(f"✗ Error loading face model: {e}")
    exit(1)

print("\n[2/2] Server starting...")

# ==================== JWT TOKEN FUNCTIONS ====================

def generate_token(user_id, name, email, role):
    """Generate JWT token for authentication"""
    payload = {
        'user_id': user_id,
        'name': name,
        'email': email,
        'role': role,
        'exp': datetime.utcnow() + timedelta(hours=24)
    }
    return jwt.encode(payload, app.config['JWT_SECRET_KEY'], algorithm='HS256')

def verify_token(token):
    """Verify JWT token"""
    try:
        payload = jwt.decode(token, app.config['JWT_SECRET_KEY'], algorithms=['HS256'])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

# Login required decorator
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        if not token:
            return jsonify({'error': 'No token provided'}), 401
        
        token = token.replace('Bearer ', '')
        payload = verify_token(token)
        if not payload:
            return jsonify({'error': 'Invalid or expired token'}), 401
        
        request.user = payload
        return f(*args, **kwargs)
    return decorated

# ==================== USER MANAGEMENT FUNCTIONS ====================

def load_users():
    """Load users from JSON file"""
    if not os.path.exists(app.config['USERS_FILE']):
        return []
    with open(app.config['USERS_FILE'], 'r') as f:
        return json.load(f)

def save_users(users):
    """Save users to JSON file"""
    with open(app.config['USERS_FILE'], 'w') as f:
        json.dump(users, f, indent=2)

def find_user_by_email(email):
    """Find user by email"""
    users = load_users()
    for user in users:
        if user['email'] == email:
            return user
    return None

def create_user(name, email, password, role='student'):
    """Create a new user"""
    users = load_users()
    
    # Check if user already exists
    if find_user_by_email(email):
        return None
    
    # Create new user
    new_user = {
        'id': len(users) + 1,
        'name': name,
        'email': email,
        'password': generate_password_hash(password),
        'role': role,
        'created_at': datetime.now().isoformat(),
        'exams_taken': [],
        'malpractice_history': []  # Track malpractice incidents
    }
    
    users.append(new_user)
    save_users(users)
    return new_user

def update_user_malpractice(user_id, incident):
    """Add malpractice incident to user's history"""
    users = load_users()
    for user in users:
        if user['id'] == user_id:
            if 'malpractice_history' not in user:
                user['malpractice_history'] = []
            user['malpractice_history'].append(incident)
            save_users(users)
            return True
    return False

# ==================== DETECTION FUNCTIONS ====================

def detect_faces(frame):
    """Detect faces using Haar Cascade"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Equalize contrast so dim/uneven room lighting doesn't cause missed detections
    gray = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Convert to same format as before
    face_boxes = [(x, y, x+w, y+h) for (x, y, w, h) in faces]
    return face_boxes

def detect_phones(frame):
    """Simplified phone detection using color and shape analysis"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define range for black/silver colors (common phone colors)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 50])

    # Create mask
    mask = cv2.inRange(hsv, lower_black, upper_black)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    phones = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # Filter by size (not too small, not too big)
        if 1000 < area < 50000:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            # Phones typically have aspect ratio between 0.4 and 0.6 (portrait) or 1.8-2.2 (landscape)
            if 0.4 < aspect_ratio < 0.6 or 1.8 < aspect_ratio < 2.2:
                # Reject the most scattered/fragmented dark blobs (hair strands,
                # patchy shadow) that merely happen to bound a phone-shaped
                # rectangle. Kept low (not e.g. 0.75) because JPEG compression,
                # screen glare and bezel highlights already chip away at a real
                # phone's contour fill - a strict bar rejects real phones too.
                solidity = area / (w * h) if w * h > 0 else 0
                if solidity > 0.5:
                    phones.append((x, y, x+w, y+h))

    return phones

def detect_eyes(frame, face_box):
    """Check whether eyes are visible within a single detected face region.

    Only meaningful for exactly one clean face - not called otherwise.
    """
    x, y, x2, y2 = face_box
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face_roi = gray[max(y, 0):y2, max(x, 0):x2]
    if face_roi.size == 0:
        return []
    return eye_cascade.detectMultiScale(face_roi, 1.1, 5, minSize=(15, 15))

# ==================== ROUTES ====================

@app.route('/')
def index():
    """Homepage"""
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration page"""
    if request.method == 'GET':
        return render_template('register.html')
    
    # Handle POST request (API endpoint)
    data = request.get_json()
    
    # Validate input
    if not data or not data.get('name') or not data.get('email') or not data.get('password'):
        return jsonify({'error': 'Missing required fields'}), 400
    
    # Create user
    user = create_user(
        name=data['name'],
        email=data['email'],
        password=data['password'],
        role=data.get('role', 'student')
    )
    
    if not user:
        return jsonify({'error': 'User already exists'}), 400
    
    # Generate token with name included
    token = generate_token(user['id'], user['name'], user['email'], user['role'])
    
    return jsonify({
        'message': 'Registration successful',
        'token': token,
        'user': {
            'id': user['id'],
            'name': user['name'],
            'email': user['email'],
            'role': user['role']
        }
    }), 201

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login page"""
    if request.method == 'GET':
        return render_template('login.html')
    
    # Handle POST request (API endpoint)
    data = request.get_json()
    
    if not data or not data.get('email') or not data.get('password'):
        return jsonify({'error': 'Missing email or password'}), 400
    
    # Find user
    user = find_user_by_email(data['email'])
    if not user or not check_password_hash(user['password'], data['password']):
        return jsonify({'error': 'Invalid email or password'}), 401
    
    # Generate token with name included
    token = generate_token(user['id'], user['name'], user['email'], user['role'])
    
    return jsonify({
        'message': 'Login successful',
        'token': token,
        'user': {
            'id': user['id'],
            'name': user['name'],
            'email': user['email'],
            'role': user['role']
        }
    }), 200

@app.route('/student')
def student():
    """Student exam page"""
    return render_template('student.html')

@app.route('/invigilator')
def invigilator():
    """Invigilator dashboard"""
    return render_template('invigilator.html')

@app.route('/api/active_students')
@token_required
def get_active_students():
    """Get list of currently active students (for invigilator)"""
    if request.user['role'] != 'invigilator':
        return jsonify({'error': 'Unauthorized'}), 403
    
    students = []
    for sid, info in active_students.items():
        students.append({
            'name': info['name'],
            'email': info['email'],
            'connected_at': info['connected_at'],
            'socket_id': sid
        })
    
    return jsonify({'students': students})

@app.route('/api/malpractice_history')
@token_required
def get_malpractice_history():
    """Get malpractice history for all students"""
    if request.user['role'] != 'invigilator':
        return jsonify({'error': 'Unauthorized'}), 403
    
    users = load_users()
    history = []
    for user in users:
        if user['role'] == 'student' and 'malpractice_history' in user:
            for incident in user['malpractice_history']:
                history.append({
                    'student_name': user['name'],
                    'incident': incident['incident'],
                    'timestamp': incident['timestamp'],
                    'date': incident['date']
                })
    
    return jsonify({'history': history})

@app.route('/api/integrity_report')
@token_required
def get_integrity_report():
    """Get per-student integrity scores and incident breakdown (for invigilator)"""
    if request.user['role'] != 'invigilator':
        return jsonify({'error': 'Unauthorized'}), 403

    users = load_users()
    return jsonify({'reports': class_report(users)})

@app.route('/api/evidence/<filename>')
@token_required
def get_evidence(filename):
    """Serve a saved evidence snapshot (for invigilator)"""
    if request.user['role'] != 'invigilator':
        return jsonify({'error': 'Unauthorized'}), 403
    if not EVIDENCE_FILENAME_RE.match(filename):
        return jsonify({'error': 'Invalid filename'}), 400

    return send_from_directory(app.config['EVIDENCE_DIR'], filename)

# ==================== SOCKET.IO EVENTS ====================

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print(f'Client connected: {request.sid}')

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print(f'Client disconnected: {request.sid}')
    if request.sid in active_students:
        # Notify invigilator that student disconnected
        student_info = active_students[request.sid]
        socketio.emit('student_disconnected', {
            'student_name': student_info['name'],
            'timestamp': time.strftime('%H:%M:%S')
        })
        del active_students[request.sid]

@socketio.on('student_authenticate')
def handle_student_auth(data):
    """Authenticate student and store their info"""
    token = data.get('token')
    if not token:
        return
    
    payload = verify_token(token)
    if payload and payload.get('role') == 'student':
        # Store student info with their socket ID
        active_students[request.sid] = {
            'id': payload['user_id'],
            'name': payload['name'],
            'email': payload['email'],
            'connected_at': time.strftime('%H:%M:%S'),
            # Consecutive-frame streaks + "already alerted" flags, so a
            # sustained issue fires one alert instead of one every frame.
            'no_face_streak': 0,
            'multi_face_streak': 0,
            'phone_streak': 0,
            'gaze_streak': 0,
            'no_face_alerted': False,
            'multi_face_alerted': False,
            'phone_alerted': False,
            'gaze_alerted': False
        }
        print(f"✅ Student authenticated: {payload['name']}")
        
        # Notify invigilator that student connected
        socketio.emit('student_connected', {
            'student_name': payload['name'],
            'timestamp': time.strftime('%H:%M:%S')
        })
        
        # Send confirmation to student
        emit('auth_success', {
            'message': f'Welcome {payload["name"]}!'
        })

@socketio.on('video_frame')
def handle_video_frame(data):
    """Process incoming video frames"""
    try:
        # Get student info
        student_info = active_students.get(request.sid)
        if not student_info:
            print("⚠️ Unauthorized frame from unknown student")
            return

        active_names = [s['name'] for s in active_students.values()]
        identity = disambiguate_for_alert(student_info['name'], active_names)

        # Decode frame
        if 'frame' not in data:
            return
            
        img_data = data['frame']
        if ',' in img_data:
            img_data = img_data.split(',')[1]
            
        img_bytes = base64.b64decode(img_data)
        img = Image.open(io.BytesIO(img_bytes))
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        
        # Run detections
        faces = detect_faces(frame)
        phones = detect_phones(frame)
        
        malpractice_events = []
        student_name = identity['display_name']

        # Require 2 consecutive frames before alerting (filters out a single
        # bad frame - a blink, brief head turn) and only fire once per
        # sustained occurrence instead of once every frame (edge-triggered).
        STREAK_THRESHOLD = 2
        # Eye-cascade detection is noisier than face detection, so require a
        # longer sustained absence before treating it as "looking away".
        GAZE_STREAK_THRESHOLD = 3

        # 1. Face Detection
        num_faces = len(faces)

        if num_faces == 0:
            student_info['no_face_streak'] += 1
            student_info['multi_face_streak'] = 0
            student_info['multi_face_alerted'] = False
            student_info['gaze_streak'] = 0
            student_info['gaze_alerted'] = False
            if student_info['no_face_streak'] >= STREAK_THRESHOLD and not student_info['no_face_alerted']:
                event_msg = f"No face detected - {student_name} not visible"
                malpractice_events.append(event_msg)
                student_info['no_face_alerted'] = True
        elif num_faces > 1:
            student_info['multi_face_streak'] += 1
            student_info['no_face_streak'] = 0
            student_info['no_face_alerted'] = False
            student_info['gaze_streak'] = 0
            student_info['gaze_alerted'] = False
            if student_info['multi_face_streak'] >= STREAK_THRESHOLD and not student_info['multi_face_alerted']:
                event_msg = f"⚠️ Multiple faces detected - {student_name} has {num_faces} people in frame"
                malpractice_events.append(event_msg)
                student_info['multi_face_alerted'] = True
        else:
            student_info['no_face_streak'] = 0
            student_info['multi_face_streak'] = 0
            student_info['no_face_alerted'] = False
            student_info['multi_face_alerted'] = False

            # 1b. Gaze/eye-visibility check - only meaningful with exactly
            # one clean face in frame.
            eyes = detect_eyes(frame, faces[0])
            if len(eyes) == 0:
                student_info['gaze_streak'] += 1
                if student_info['gaze_streak'] >= GAZE_STREAK_THRESHOLD and not student_info['gaze_alerted']:
                    event_msg = f"👀 Gaze away detected - {student_name} not looking at screen"
                    malpractice_events.append(event_msg)
                    student_info['gaze_alerted'] = True
            else:
                student_info['gaze_streak'] = 0
                student_info['gaze_alerted'] = False

        # 2. Phone Detection
        if phones:
            student_info['phone_streak'] += 1
            if student_info['phone_streak'] >= STREAK_THRESHOLD and not student_info['phone_alerted']:
                event_msg = f"📱 Mobile phone detected - {student_name} using phone"
                malpractice_events.append(event_msg)
                student_info['phone_alerted'] = True
        else:
            student_info['phone_streak'] = 0
            student_info['phone_alerted'] = False
        
        # Draw annotations on frame
        for (x, y, x2, y2) in faces:
            cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'{student_name}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        for (x, y, x2, y2) in phones:
            cv2.rectangle(frame, (x, y), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f'⚠️ {student_name} PHONE!', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Add status text with student name
        status = f"{student_name} | Faces: {num_faces} | Phones: {len(phones)}"
        cv2.putText(frame, status, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Convert back to base64
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        annotated_frame = base64.b64encode(buffer).decode('utf-8')
        
        # Send annotated frame to invigilator with student info
        socketio.emit('annotated_frame', {
            'frame': f'data:image/jpeg;base64,{annotated_frame}',
            'student_name': student_name,
            'timestamp': time.strftime('%H:%M:%S')
        })
        
        # Emit malpractice events with student name
        for idx, event in enumerate(malpractice_events):
            # Save the annotated frame as evidence so invigilators have
            # something to review after the fact, not just the live stream.
            evidence_filename = f"{student_info['id']}_{int(time.time() * 1000)}_{idx}.jpg"
            with open(os.path.join(app.config['EVIDENCE_DIR'], evidence_filename), 'wb') as f:
                f.write(buffer.tobytes())

            event_data = {
                'student_name': student_name,
                'display_name': identity['display_name'],
                'is_ambiguous': identity['is_ambiguous'],
                'note': identity['note'],
                'message': event,
                'timestamp': time.strftime('%H:%M:%S'),
                'sid': request.sid,
                'evidence': evidence_filename
            }

            # Send to all invigilators
            socketio.emit('malpractice_event', event_data)

            # Also send warning back to specific student
            socketio.emit('malpractice_warning', {
                'message': event.replace(student_name, 'You')
            }, room=request.sid)

            # Log to console
            print(f"[{event_data['timestamp']}] {student_name}: {event}")

            # Store in user's malpractice history
            update_user_malpractice(student_info['id'], {
                'timestamp': event_data['timestamp'],
                'incident': event,
                'date': datetime.now().isoformat(),
                'evidence': evidence_filename
            })
        
    except Exception as e:
        print(f"Error processing frame: {e}")

@socketio.on('tab_switch')
def handle_tab_switch(data):
    """Student's browser tab/window lost focus during the exam"""
    student_info = active_students.get(request.sid)
    if not student_info:
        return

    active_names = [s['name'] for s in active_students.values()]
    identity = disambiguate_for_alert(student_info['name'], active_names)
    student_name = identity['display_name']

    event_msg = f"🔀 Tab switch detected - {student_name} left the exam window"
    timestamp = time.strftime('%H:%M:%S')

    event_data = {
        'student_name': student_name,
        'display_name': identity['display_name'],
        'is_ambiguous': identity['is_ambiguous'],
        'note': identity['note'],
        'message': event_msg,
        'timestamp': timestamp,
        'sid': request.sid,
        'evidence': ''
    }

    # Send to all invigilators (the student already sees their own local
    # warning from the visibilitychange handler, so no malpractice_warning here)
    socketio.emit('malpractice_event', event_data)

    print(f"[{timestamp}] {student_name}: {event_msg}")

    update_user_malpractice(student_info['id'], {
        'timestamp': timestamp,
        'incident': event_msg,
        'date': datetime.now().isoformat(),
        'evidence': ''
    })

@socketio.on('request_logs')
def handle_logs_request():
    """Send malpractice logs to invigilator"""
    emit('logs_data', {'logs': malpractice_log[-50:]})  # Last 50 logs

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 Server starting! Access your app at:")
    print("   http://localhost:5000 - Homepage")
    print("   http://localhost:5000/register - Registration")
    print("   http://localhost:5000/login - Login")
    print("   http://localhost:5000/student - Student view")
    print("   http://localhost:5000/invigilator - Invigilator dashboard")
    print("=" * 60 + "\n")
    
    socketio.run(app, debug=True, port=5000, allow_unsafe_werkzeug=True)
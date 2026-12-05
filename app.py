import os, io, json, base64, cv2
import numpy as np
import face_recognition
from flask import Flask, render_template, request, jsonify, session, send_file, redirect
from ultralytics import YOLO
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

app = Flask(__name__)
app.secret_key = "csc447_secret"
model = YOLO("yolo26n-pose.pt")  # โหลดโมเดล YOLO26-Pose
DB_FILE = "db.json"
ADMIN_PASS = "1234"  # ตั้งรหัสผ่าน Admin ตรงนี้

# =========================================================
# ส่วนที่ 1: จัดการฐานข้อมูล (db.json) และคำนวณมุมข้อต่อ
# =========================================================
def get_db():
    return json.load(open(DB_FILE, encoding="utf-8")) if os.path.exists(DB_FILE) else {}

def save_db(db):
    json.dump(db, open(DB_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

def init_user(db, name):
    if name not in db:
        db[name] = {"encoding": [], "face_img": "", "CURL": {"valid": 0, "inc": 0},
                    "SQUAT": {"valid": 0, "inc": 0}, "PRESS": {"valid": 0, "inc": 0}, "back_warn": 0}
    db[name].setdefault("face_img", "")
    return db

def decode_img(b64):
    arr = np.frombuffer(base64.b64decode(b64.split(",")[1]), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def calc_angle(a, b, c):
    rad = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    ang = np.abs(rad * 180.0 / np.pi)
    return float(360.0 - ang if ang > 180.0 else ang)

# =========================================================
# ส่วนที่ 2: เส้นทางหน้าเว็บหลักทั้ง 3 หน้า และออกจากระบบ
# =========================================================
@app.route("/")
def index():
    return render_template("index.html", users=list(get_db().keys()), user=session.get("user", "Guest"))

@app.route("/workout")
def workout():
    user = session.get("user", "Guest")
    save_db(init_user(get_db(), user))
    return render_template("workout.html", user=user)

@app.route("/report")
def report():
    cur_user = session.get("user", "Guest")
    is_admin = session.get("is_admin", False)
    db = get_db()
    if is_admin and not request.args.get("user") and cur_user not in db and db:
        target = next(iter(db.keys()))
    else:
        target = request.args.get("user", cur_user) if is_admin else cur_user

    if target in db or not is_admin:
        db = init_user(db, target)
        save_db(db)
    for u in db:
        init_user(db, u)

    empty_st = {"encoding": [], "face_img": "", "CURL": {"valid": 0, "inc": 0},
                "SQUAT": {"valid": 0, "inc": 0}, "PRESS": {"valid": 0, "inc": 0}, "back_warn": 0}
    st = db.get(target, empty_st)

    valid = st["CURL"]["valid"] + st["SQUAT"]["valid"] + st["PRESS"]["valid"]
    inc = st["CURL"]["inc"] + st["SQUAT"]["inc"] + st["PRESS"]["inc"]
    kcal = round(st["CURL"]["valid"]*0.18 + st["SQUAT"]["valid"]*0.35 + st["PRESS"]["valid"]*0.25, 2)
    acc = round((valid / (valid + inc) * 100), 1) if (valid + inc) > 0 else 0

    return render_template("report.html", user=cur_user, target=target, is_admin=is_admin,
                           users=list(db.keys()), db=(db if is_admin else {}),
                           st=st, valid=valid, inc=inc, kcal=kcal, acc=acc)

@app.route("/logout")
def logout():
    session.clear()  # ล้างข้อมูลล็อกอินและสิทธิ์ Admin ทั้งหมด
    return redirect("/?logout=1")

# =========================================================
# ส่วนที่ 3: API จดจำใบหน้า (Face Recognition) และตรวจจับท่าทาง (YOLO26)
# =========================================================
@app.route("/api/face", methods=["POST"])
def api_face():
    data = request.json
    name = data.get("name", "").strip()
    frame = decode_img(data["image"])
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb)
    encs = face_recognition.face_encodings(rgb, locs)
    if not encs:
        return jsonify(ok=False, msg="ไม่พบใบหน้า กรุณามองกล้องในที่สว่างค่ะ")

    db = get_db()
    names = [u for u, v in db.items() if v["encoding"]]
    known = [np.array(db[u]["encoding"]) for u in names]
    matched_user = None

    if known:
        matches = face_recognition.compare_faces(known, encs[0], tolerance=0.5)
        if True in matches:
            matched_user = names[matches.index(True)]

    if name:  # มีชื่อส่งมา = ลงทะเบียนใบหน้าใหม่
        if name.lower() == "guest":
            return jsonify(ok=False, msg="ไม่สามารถใช้ชื่อ Guest ลงทะเบียนได้ค่ะ")
        if name in db and matched_user != name:
            return jsonify(ok=False, msg=f"ชื่อ '{name}' มีผู้ใช้งานแล้ว กรุณาใช้ชื่ออื่นค่ะ")
        if matched_user and matched_user != name:
            return jsonify(ok=False, msg=f"ใบหน้านี้ลงทะเบียนไว้แล้วในชื่อ '{matched_user}' ไม่สามารถใช้ชื่อซ้ำได้ค่ะ")

        # ตัดภาพเฉพาะกรอบใบหน้า + เผื่อขอบ 25% ย่อขนาด 160x160 px
        top, right, bottom, left = locs[0]
        h, w, _ = frame.shape
        pad_h, pad_w = int((bottom - top) * 0.25), int((right - left) * 0.25)
        crop = frame[max(0, top - pad_h):min(h, bottom + pad_h), max(0, left - pad_w):min(w, right + pad_w)]
        thumb = cv2.resize(crop, (160, 160))
        _, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

        db = init_user(db, name)
        db[name]["encoding"] = encs[0].tolist()
        db[name]["face_img"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")
        save_db(db)
        session["user"] = name
        return jsonify(ok=True, msg=f"บันทึกใบหน้า '{name}' สำเร็จ!")

    # ไม่มีชื่อส่งมา = สแกนเปรียบเทียบใบหน้าเพื่อเข้าสู่ระบบ
    if matched_user:
        session["user"] = matched_user
        return jsonify(ok=True, msg=f"ยืนยันตัวตนสำเร็จ: {matched_user}")
    return jsonify(ok=False, msg="ไม่พบข้อมูลใบหน้า กรุณาลงทะเบียนก่อนค่ะ")

@app.route("/api/pose", methods=["POST"])
def api_pose():
    mode = request.json.get("mode", "CURL")
    frame = decode_img(request.json["image"])
    h, w, _ = frame.shape
    res = model(frame, verbose=False)[0]

    if res.keypoints is None or res.keypoints.conf is None or len(res.keypoints.xy) == 0:
        return jsonify(ok=False)

    pts, confs = res.keypoints.xy[0].cpu().numpy(), res.keypoints.conf[0].cpu().numpy()

    # เลือกจุดข้อต่อตามท่า (เลือกฝั่งซ้าย/ขวาที่กล้องเห็นชัดกว่าอัตโนมัติ)
    pairs = {"CURL": ([6,8,10], [5,7,9]), "PRESS": ([6,8,10], [5,7,9]), "SQUAT": ([6,12,14,16], [5,11,13,15])}
    r_idx, l_idx = pairs[mode]
    idx = r_idx if np.mean(confs[r_idx]) >= np.mean(confs[l_idx]) else l_idx

    if not np.all(confs[idx] > 0.5):
        return jsonify(ok=False)

    if mode in ["CURL", "PRESS"]:
        angle = calc_angle(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        prog = np.interp(angle, (50, 155), (100, 0)) if mode == "CURL" else np.interp(angle, (85, 160), (0, 100))
        bad_back = False
    else:  # SQUAT: เช็กทั้งมุมเข่าและมุมหลังตรง (ไหล่-สะโพก-เข่า)
        angle = calc_angle(pts[idx[1]], pts[idx[2]], pts[idx[3]])
        torso = calc_angle(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        prog = np.interp(angle, (95, 160), (100, 0))
        bad_back = bool(angle < 145 and torso < 65)

    norm_pts = [[float(pts[i][0]/w), float(pts[i][1]/h)] for i in idx]
    return jsonify(ok=True, pts=norm_pts, angle=round(angle, 1), prog=round(float(prog), 1), bad_back=bad_back)

@app.route("/api/save", methods=["POST"])
def api_save():
    user = session.get("user", "Guest")
    mode, ev = request.json["mode"], request.json["event"]
    db = init_user(get_db(), user)
    if ev == "back_warn":
        db[user]["back_warn"] += 1
    else:
        db[user][mode][ev] += 1
    save_db(db)
    return jsonify(ok=True)

@app.route("/api/reset", methods=["POST"])
def api_reset():
    cur_user = session.get("user", "Guest")
    target = request.json.get("user", cur_user) if session.get("is_admin") else cur_user
    db = get_db()
    if target in db:
        enc = db[target]["encoding"]
        del db[target]
        db = init_user(db, target)
        db[target]["encoding"] = enc
        save_db(db)
    return jsonify(ok=True)

@app.route("/api/delete_user", methods=["POST"])
def api_delete_user():
    if not session.get("is_admin"):
        return jsonify(ok=False, msg="เฉพาะ Admin เท่านั้นที่ลบสมาชิกได้")
    
    target = request.json.get("user", "")
    db = get_db()
    if target and target in db:
        del db[target]
        save_db(db)
        if session.get("user") == target:
            session["user"] = "Guest"
        return jsonify(ok=True)
    return jsonify(ok=False, msg="ไม่พบข้อมูลผู้ใช้นี้")

@app.route("/api/rename_user", methods=["POST"])
def api_rename_user():
    data = request.json
    old_name = data.get("old_name", "").strip()
    new_name = data.get("new_name", "").strip()
    cur_user = session.get("user", "Guest")
    is_admin = session.get("is_admin", False)

    # อนุญาตให้แก้ชื่อได้เฉพาะ Admin หรือเจ้าของบัญชีนั้นเอง
    if not is_admin and cur_user != old_name:
        return jsonify(ok=False, msg="ไม่มีสิทธิ์แก้ไขชื่อผู้ใช้นี้ค่ะ")
    if not new_name:
        return jsonify(ok=False, msg="กรุณากรอกชื่อใหม่ค่ะ")
    if old_name == "Guest" or new_name.lower() == "guest":
        return jsonify(ok=False, msg="ไม่สามารถแก้ไขชื่อบัญชี Guest ได้ค่ะ")
    if old_name == new_name:
        return jsonify(ok=True, new_name=new_name)

    db = get_db()
    if old_name not in db:
        return jsonify(ok=False, msg="ไม่พบข้อมูลผู้ใช้เดิมในระบบค่ะ")
    if new_name in db:
        return jsonify(ok=False, msg=f"ชื่อ '{new_name}' มีผู้ใช้งานแล้ว กรุณาใช้ชื่ออื่นค่ะ")

    # ย้ายข้อมูลทั้งหมด (สถิติ + รหัสใบหน้า + รูปย่อ) ไปยังชื่อใหม่
    db[new_name] = db.pop(old_name)
    save_db(db)

    # หากผู้ใช้กำลังล็อกอินชื่อนี้อยู่ ให้อัปเดตชื่อใน Session ตามไปด้วย
    if cur_user == old_name:
        session["user"] = new_name

    return jsonify(ok=True, new_name=new_name)

@app.route("/api/admin", methods=["POST"])
def api_admin():
    data = request.json
    if data.get("action") == "logout":
        session["is_admin"] = False
        return jsonify(ok=True)
    if data.get("password") == ADMIN_PASS:
        session["is_admin"] = True
        return jsonify(ok=True)
    return jsonify(ok=False, msg="รหัสผ่าน Admin ไม่ถูกต้อง!")

import csv

@app.route("/export.csv")
def export_csv():
    if not session.get("is_admin"):
        return redirect("/report")

    db = get_db()
    target = request.args.get("user", "").strip()
    user_list = [target] if (target and target in db) else list(db.keys())

    si = io.StringIO()
    writer = csv.writer(si)
    writer.writerow([
        "ชื่อสมาชิก", "Curl (สมบูรณ์)", "Curl (ไม่สุด)",
        "Squat (สมบูรณ์)", "Squat (ไม่สุด)", "Press (สมบูรณ์)", "Press (ไม่สุด)",
        "รวมสมบูรณ์ (ครั้ง)", "รวมไม่สุดมุม (ครั้ง)", "เตือนหลังค่อม (ครั้ง)",
        "พลังงาน (kcal)", "ความแม่นยำ (%)"
    ])

    for u in user_list:
        st = init_user(db, u)[u]
        v = st["CURL"]["valid"] + st["SQUAT"]["valid"] + st["PRESS"]["valid"]
        inc = st["CURL"]["inc"] + st["SQUAT"]["inc"] + st["PRESS"]["inc"]
        kcal = round(st["CURL"]["valid"]*0.18 + st["SQUAT"]["valid"]*0.35 + st["PRESS"]["valid"]*0.25, 2)
        acc = round((v / (v + inc) * 100), 1) if (v + inc) > 0 else 0
        writer.writerow([
            u, st["CURL"]["valid"], st["CURL"]["inc"],
            st["SQUAT"]["valid"], st["SQUAT"]["inc"], st["PRESS"]["valid"], st["PRESS"]["inc"],
            v, inc, st["back_warn"], kcal, acc
        ])

    fname = f"report_{target}.csv" if (target and target in db) else "fitness_report_all.csv"
    buf = io.BytesIO(si.getvalue().encode("utf-8-sig"))
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name=fname)
# =========================================================
# ส่วนที่ 4: สร้างกราฟสรุปผลด้วย Matplotlib
# =========================================================
@app.route("/chart.png")
def chart():
    cur_user = session.get("user", "Guest")
    target = request.args.get("user", cur_user) if session.get("is_admin") else cur_user
    st = init_user(get_db(), target)[target]
    exs = ["CURL", "SQUAT", "PRESS"]
    v_cnt = [st[e]["valid"] for e in exs]
    i_cnt = [st[e]["inc"] for e in exs]

    fig = Figure(figsize=(9, 3.8), dpi=100)
    ax1, ax2 = fig.subplots(1, 2)
    x = np.arange(3)
    ax1.bar(x - 0.17, v_cnt, 0.34, label="Valid", color="#22c55e")
    ax1.bar(x + 0.17, i_cnt, 0.34, label="Incomplete", color="#ef4444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(exs)
    ax1.set_title("Workout Reps Summary")
    ax1.legend()

    if sum(v_cnt + i_cnt) > 0:
        ax2.pie([sum(v_cnt), sum(i_cnt)], labels=["Valid", "Incomplete"], autopct="%1.0f%%", colors=["#22c55e", "#ef4444"])
        ax2.set_title("Form Accuracy")
    else:
        ax2.text(0.5, 0.5, "No Data", ha="center")
        ax2.axis("off")

    fig.tight_layout()
    buf = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

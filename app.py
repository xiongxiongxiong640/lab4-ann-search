from functools import wraps
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, session, url_for

from ann_index import ANNService
from data_utils import generate_demo_dataset, load_csv, parse_query_vector, save_dataset_csv
from viz_utils import build_visualization_payload


app = Flask(__name__)
app.secret_key = "ann-demo-secret-v2"

USERS = {
    "admin": {"password": "admin123", "role": "管理员"},
    "student": {"password": "123456", "role": "普通用户"},
}

DATA_DIR = Path("data")
service = ANNService()
dataset = {"name": "", "genes": [], "ids": []}


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapper


def load_demo_data() -> None:
    ids, vectors, genes = generate_demo_dataset()
    service.build(ids, vectors, metric="cosine")
    dataset.update({"name": "demo_single_cell.csv", "genes": genes, "ids": ids})
    save_dataset_csv(DATA_DIR / "demo_single_cell.csv", ids, vectors, genes)


@app.context_processor
def inject_state():
    return {
        "current_user": session.get("username"),
        "current_role": USERS.get(session.get("username"), {}).get("role"),
        "dataset": dataset,
        "service": service,
    }


@app.route("/")
def home():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = USERS.get(username)
        if user and user["password"] == password:
            session["username"] = username
            flash("登录成功")
            return redirect(url_for("dashboard"))
        flash("账号或密码错误")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not username or not password:
            flash("账号和密码不能为空")
        elif username in USERS:
            flash("账号已存在")
        else:
            USERS[username] = {"password": password, "role": "普通用户"}
            session["username"] = username
            flash("注册成功")
            return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    if not service.ready:
        load_demo_data()
    metrics = service.evaluate(sample_size=12, k=5)
    return render_template("dashboard.html", metrics=metrics)


@app.route("/data", methods=["GET", "POST"])
@login_required
def data_page():
    if request.method == "POST":
        action = request.form.get("action")
        try:
            if action == "demo":
                load_demo_data()
                flash("已载入演示单细胞数据集")
            else:
                uploaded = request.files.get("dataset")
                if not uploaded or uploaded.filename == "":
                    flash("请选择 CSV 文件")
                else:
                    ids, vectors, genes = load_csv(uploaded)
                    service.build(ids, vectors, metric=request.form.get("metric", "cosine"))
                    dataset.update({"name": uploaded.filename, "genes": genes, "ids": ids})
                    flash("数据导入并完成索引构建")
        except Exception as exc:
            flash(str(exc))
    if not service.ready:
        load_demo_data()
    preview = list(zip(dataset["ids"][:8], service.vectors[:8].round(4).tolist()))
    return render_template("data.html", preview=preview)


@app.route("/search", methods=["GET", "POST"])
@login_required
def search():
    if not service.ready:
        load_demo_data()

    search_result = None
    query_text = ""
    if request.method == "POST":
        k = max(1, min(50, int(request.form.get("k", 5))))
        index_type = request.form.get("index_type", "lsh")
        query_mode = request.form.get("query_mode", "cell")
        try:
            if query_mode == "cell":
                cell_id = request.form.get("cell_id", "").strip()
                if cell_id not in dataset["ids"]:
                    raise ValueError("细胞编号不存在")
                query = service.vectors[dataset["ids"].index(cell_id)]
                query_text = cell_id
            else:
                query_text = request.form.get("query_vector", "")
                query = parse_query_vector(query_text, service.vectors.shape[1])
            search_result = service.search(query, k, index_type)
        except Exception as exc:
            flash(str(exc))

    return render_template("search.html", search_result=search_result, query_text=query_text)


@app.route("/visualize")
@login_required
def visualize():
    if not service.ready:
        load_demo_data()
    payload = build_visualization_payload(dataset["ids"], service.vectors, dataset["genes"])
    return render_template("visualize.html", viz=payload)


@app.route("/evaluate", methods=["GET", "POST"])
@login_required
def evaluate():
    if not service.ready:
        load_demo_data()
    sample_size = int(request.form.get("sample_size", 20)) if request.method == "POST" else 20
    k = int(request.form.get("k", 5)) if request.method == "POST" else 5
    metrics = service.evaluate(sample_size=sample_size, k=k)
    return render_template("evaluate.html", metrics=metrics)


@app.route("/users")
@login_required
def users():
    if USERS.get(session["username"], {}).get("role") != "管理员":
        flash("只有管理员可以查看用户管理")
        return redirect(url_for("dashboard"))
    return render_template("users.html", users=USERS)


if __name__ == "__main__":
    load_demo_data()
    app.run(host="127.0.0.1", port=8080, debug=False, use_reloader=False)

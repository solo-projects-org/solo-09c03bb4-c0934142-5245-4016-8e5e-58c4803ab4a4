"""Flask 网页应用：旧评/新评 CSV 整表换报与反转对查询。"""

from __future__ import annotations

import os
from pathlib import Path

from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from .db import (
    connect,
    init_db,
    query_range,
    replace_table,
    table_meta,
)
from .scoring import (
    CSVParseError,
    MAX_SCORE,
    MIN_SCORE,
    parse_score_csv,
)

SAMPLE_DIR = Path(__file__).resolve().parent / "static" / "samples"


def create_app(db_path: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key")
    app.config["DB_PATH"] = db_path or os.environ.get(
        "DB_PATH", str(Path(__file__).resolve().parent.parent / "data" / "scores.db")
    )
    Path(app.config["DB_PATH"]).parent.mkdir(parents=True, exist_ok=True)

    def get_conn():
        if "db_conn" not in g:
            g.db_conn = connect(app.config["DB_PATH"])
            init_db(g.db_conn)
        return g.db_conn

    app.get_conn = get_conn  # type: ignore[attr-defined]

    @app.teardown_appcontext
    def close_conn(_exc):
        conn = g.pop("db_conn", None)
        if conn is not None:
            conn.close()

    @app.route("/", methods=["GET"])
    def index():
        with get_conn() as conn:
            meta = table_meta(conn)
        results = _pop_pending_results() or {}
        return render_template(
            "index.html",
            meta=meta,
            form=results.get("form"),
            stats=results.get("stats"),
            example=results.get("example"),
            source=results.get("source"),
        )

    @app.route("/upload/<table_name>", methods=["POST"])
    def upload(table_name: str):
        if table_name not in ("scores_old", "scores_new"):
            flash("未知的评分表类型", "error")
            return redirect(url_for("index"))

        upload = request.files.get("csv_file")
        if upload is None or upload.filename == "":
            flash("请先选择要换报的 CSV 文件", "error")
            return redirect(url_for("index"))

        content = upload.read()
        try:
            rows = parse_score_csv(content)
            with get_conn() as conn:
                count = replace_table(conn, table_name, rows, upload.filename)
        except CSVParseError as exc:
            # 校验失败：不动现有表，照旧出数。
            flash(f"换报失败，已保留原表：{exc}", "error")
            return redirect(url_for("index"))
        except Exception as exc:  # 数据库等异常同样回滚保留旧表
            flash(f"换报失败，已保留原表：{exc}", "error")
            return redirect(url_for("index"))

        label = "旧评" if table_name == "scores_old" else "新评"
        flash(f"{label}表已整表换报成功，共 {count} 条记录", "success")
        return redirect(url_for("index"))

    @app.route("/load-sample", methods=["POST"])
    def load_sample():
        """把随附样例 CSV 走与上传完全相同的校验+换报流程。"""
        loaded = {}
        for table_name, sample_name in (
            ("scores_old", "sample_old.csv"),
            ("scores_new", "sample_new.csv"),
        ):
            path = SAMPLE_DIR / sample_name
            try:
                rows = parse_score_csv(path.read_bytes())
                with get_conn() as conn:
                    loaded[table_name] = replace_table(
                        conn, table_name, rows, sample_name
                    )
            except Exception as exc:
                flash(f"样例加载失败（{sample_name}）：{exc}", "error")
                return redirect(url_for("index"))
        flash(
            "已载入随附样例：旧评 "
            f"{loaded['scores_old']} 条、新评 {loaded['scores_new']} 条，可直接查询",
            "success",
        )
        return redirect(url_for("index"))

    @app.route("/query", methods=["POST"])
    def query():
        low_text = request.form.get("low", "").strip()
        high_text = request.form.get("high", "").strip()
        try:
            low = int(low_text)
            high = int(high_text)
        except ValueError:
            flash("区间首尾必须是 0～100 的整数", "error")
            return redirect(url_for("index"))
        if not (MIN_SCORE <= low <= MAX_SCORE and MIN_SCORE <= high <= MAX_SCORE):
            flash("区间首尾必须落在 0～100 之间", "error")
            return redirect(url_for("index"))
        if low > high:
            flash("区间起点不能大于终点", "error")
            return redirect(url_for("index"))

        with get_conn() as conn:
            result = query_range(conn, low, high)

        # 结果暂存在 session 中，首页渲染一次后即清空（Post/Redirect/Get）。
        _store_pending_results(
            {
                "form": {"low": low, "high": high},
                "stats": {
                    "paper_count": result.paper_count,
                    "reversal_pairs": result.reversal_pairs,
                },
                "example": result.example,
                "source": {
                    "reused": result.reused,
                    "computed_at": result.computed_at,
                    "signature": result.signature,
                },
            }
        )
        return redirect(url_for("index"))

    def _store_pending_results(payload):
        session["pending_results"] = payload

    def _pop_pending_results():
        return session.pop("pending_results", None)

    return app

import os
import sqlite3
import sys
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
import re
import json
import io
import csv

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()
DB_PATH = Path("data/zhixue.db")
DB_PATH.parent.mkdir(exist_ok=True)

st.set_page_config(page_title="智学AI", page_icon="🎓", layout="wide")

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS learning_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                module TEXT NOT NULL,
                prompt TEXT NOT NULL,
                result TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS wrong_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                code TEXT NOT NULL,
                error TEXT,
                diagnosis TEXT,
                corrected_code TEXT,
                topic TEXT,
                status TEXT NOT NULL DEFAULT '未复习'
            )
        """)
                # 自动检查并升级错题数据库结构
        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(wrong_answers)"
            ).fetchall()
        }

        if "knowledge_point" not in columns:
            conn.execute(
                "ALTER TABLE wrong_answers ADD COLUMN knowledge_point TEXT"
            )

        if "error_type" not in columns:
            conn.execute(
                "ALTER TABLE wrong_answers ADD COLUMN error_type TEXT"
            )

        # 第11项：学生学习成绩管理。使用独立数据表，不修改原有业务表。
        conn.execute("""
            CREATE TABLE IF NOT EXISTS exam_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                exam_date TEXT NOT NULL,
                exam_name TEXT NOT NULL,
                subject TEXT NOT NULL DEFAULT 'Python',
                total_questions INTEGER NOT NULL,
                correct_questions INTEGER NOT NULL,
                duration_minutes REAL NOT NULL DEFAULT 0,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)

def save_log(module, prompt, result):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO learning_log(created_at,module,prompt,result) VALUES(?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), module, prompt[:1000], result[:4000])
        )


def save_wrong_answer(
    code,
    error,
    diagnosis,
    corrected_code="",
    topic="未分类",
    knowledge_point="待识别",
    error_type="其他"
):
    """保存学生的错题记录"""

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO wrong_answers
            (
                created_at,
                code,
                error,
                diagnosis,
                corrected_code,
                topic,
                status,
                knowledge_point,
                error_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                str(code)[:10000],
                str(error)[:4000],
                str(diagnosis)[:8000],
                str(corrected_code)[:10000],
                str(topic)[:100],
                "未复习",
                str(knowledge_point)[:100],
                str(error_type)[:100]
            )
        )

def get_client():
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    model = os.getenv("OPENAI_MODEL", "").strip()
    if not api_key or not model:
        return None, model
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs), model

def ask_ai(system_prompt, user_prompt):
    client, model = get_client()
    if client is None:
        return ("尚未配置模型API。请复制 .env.example 为 .env，并填写 OPENAI_API_KEY、"
                "OPENAI_MODEL；如服务商提供兼容地址，再填写 OPENAI_BASE_URL。")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            timeout=45,
        )
        return response.choices[0].message.content or "模型没有返回内容。"
    except Exception as e:
        return f"AI接口调用失败（{type(e).__name__}）：{e}"


def classify_knowledge_point(*parts):
    """根据错题现有字段进行轻量级知识点归类，不额外调用模型API。"""
    text = " ".join(str(part or "") for part in parts).lower()
    rules = [
        ("列表", ["列表", "list", "append", "extend", "insert", "remove", "pop", "切片", "索引"]),
        ("字典", ["字典", "dict", "keys", "values", "items", "get(", "键值"]),
        ("循环与迭代", ["循环", "for ", "while ", "迭代", "range("]),
        ("函数", ["函数", "def ", "return", "参数", "形参", "实参"]),
        ("字符串", ["字符串", "string", "split(", "join(", "strip(", "replace("]),
        ("文件读写", ["文件", "open(", "read(", "write(", "with open"]),
        ("异常处理", ["异常", "try:", "except", "finally", "traceback"]),
        ("递归", ["递归", "recursion"]),
        ("排序与查找", ["排序", "sort(", "sorted(", "查找", "二分"]),
        ("集合与元组", ["集合", "set(", "元组", "tuple"]),
        ("语法与变量", ["nameerror", "syntaxerror", "变量", "未定义", "缩进", "indentation"]),
        ("代码调试", ["代码调试", "运行错误", "typeerror", "indexerror", "keyerror"]),
    ]
    for label, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return label
    return "其他/待归类"


def build_weak_point_report(rows):
    """按错题出现次数和未复习数量计算薄弱点，返回可解释的排序结果。"""
    stats = {}
    for row in rows:
        # row: knowledge_point, topic, diagnosis, error, code, status, error_type
        point = classify_knowledge_point(*row[:5], row[6])
        if point == "其他/待归类" and row[0] and row[0] not in ("待识别", "未分类"):
            point = str(row[0])[:40]
        item = stats.setdefault(point, {"total": 0, "unreviewed": 0})
        item["total"] += 1
        if row[5] != "已复习":
            item["unreviewed"] += 1

    ranked = []
    for point, values in stats.items():
        # 未复习错题权重更高；同分时优先显示错题总数更多的知识点。
        score = values["total"] + values["unreviewed"] * 1.5
        ranked.append({
            "point": point,
            "total": values["total"],
            "unreviewed": values["unreviewed"],
            "score": score,
        })
    return sorted(ranked, key=lambda item: (item["score"], item["total"]), reverse=True)



def set_recommended_quiz_topic(point):
    """在下一次Streamlit脚本运行前设置智能出题输入框的知识点。"""
    st.session_state["quiz_topic"] = point

def recommendation_for_point(point):
    """提供可执行的本地练习建议，避免仅凭模型生成空泛建议。"""
    plans = {
        "列表": "复习索引、切片、append/extend、insert/remove/pop；完成 5 道列表操作题，并手写一个去重与统计小程序。",
        "字典": "复习键值对、get、keys/values/items 和遍历；完成 5 道字典题，并实现一个词频统计程序。",
        "循环与迭代": "复习 for、while、range 和循环边界；完成 5 道循环跟踪题，并编写一个数字统计程序。",
        "函数": "复习定义、参数、返回值和作用域；完成 5 道函数题，并把一个长程序拆成 3 个函数。",
        "字符串": "复习索引、切片、split、join、strip；完成 5 道字符串处理题，并实现文本清洗。",
        "文件读写": "复习 open、with、read、write 和文件路径；完成一个读取文本并统计行数的小程序。",
        "异常处理": "复习 try/except/else/finally；编写能处理输入错误和文件不存在的程序。",
        "递归": "复习递归出口和递归关系；手工跟踪阶乘与斐波那契调用过程，再完成 3 道递归题。",
        "排序与查找": "复习 sort、sorted 和查找思路；比较冒泡排序与二分查找的适用条件，并完成 3 道练习。",
        "集合与元组": "复习可变性、去重、成员判断和元组解包；完成集合去重与数据转换练习。",
        "语法与变量": "重点检查变量命名、赋值、冒号、缩进和变量定义位置；逐行运行 3 个短程序。",
        "代码调试": "按报错类型练习定位行号、变量、索引和类型；每次先读 Traceback，再做最小修改。",
    }
    return plans.get(point, "回看相关错题的错误信息与AI解析，先独立重做，再完成 3 道同类基础题。")

def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[第{i+1}页]\n{text}")
    return "\n\n".join(pages)


def relevant_chunks(text, question, top_k=4):
    """按PDF页码检索相关内容，支持基础中文关键词匹配。"""

    # 1. 按PDF页码拆分内容
    page_blocks = re.findall(
        r"(?ms)^\[第(\d+)页\]\s*(.*?)(?=^\[第\d+页\]|\Z)",
        text
    )

    if not page_blocks:
        return "未识别到PDF页码标记，暂时无法准确引用来源。"

    # 2. 提取英文关键词
    english_terms = re.findall(
        r"[a-zA-Z_][a-zA-Z_0-9]*",
        question.lower()
    )

    # 3. 提取中文连续字符
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", question)

    # 4. 将中文转换为相邻双字关键词
    chinese_terms = [
        chinese_chars[i] + chinese_chars[i + 1]
        for i in range(len(chinese_chars) - 1)
    ]

    # 过滤常见提问用语
    stopwords = {
        "请根", "根据", "课程", "资料", "回答",
        "什么", "如何", "请给", "一个", "并且",
        "展示", "说明", "页码", "每个", "要求"
    }

    terms = set(english_terms + chinese_terms) - stopwords

    if not terms:
        return "没有提取到有效检索关键词，请换一种问法。"

    # 5. 对每一页计算关键词匹配分数
    scored_pages = []

    for page_num, page_text in page_blocks:
        lower_text = page_text.lower()

        score = sum(
            lower_text.count(term)
            for term in terms
        )

        if score > 0:
            scored_pages.append(
                (score, int(page_num), page_text.strip())
            )

    # 6. 没有找到相关内容时，不随意返回其他页面
    if not scored_pages:
        return (
            "未在已上传的课程资料中检索到明确相关内容。"
            "请检查资料或换一种问法。"
        )

    # 7. 按匹配分数排序
    scored_pages.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # 8. 返回相关页面，并保留原始页码
    results = []

    for score, page_num, page_text in scored_pages[:top_k]:
        results.append(
            f"[第{page_num}页]\n{page_text}"
        )

    return "\n\n".join(results)

def run_python_code(code, timeout=5):
    """自动运行Python代码"""
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            script_path = Path(temp_dir) / "student_code.py"
            script_path.write_text(code, encoding="utf-8")

            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout
            )

            if result.returncode == 0:
                return True, result.stdout.strip() or "运行成功"

            return False, result.stderr.strip()

    except subprocess.TimeoutExpired:
        return False, "运行超时，超过5秒"

    except Exception as e:
        return False, str(e)
    init_db()

init_db()
st.title("🎓 智学AI")
st.caption("面向计算机专业学生的智能学习与代码辅导平台 · 竞赛原型 · V5.3 学生成长报告版")

with st.sidebar:
    st.subheader("项目导航")
    st.write("课程知识库 · 代码解释 · 代码诊断 · 智能出题 · 学习计划 · 学习记录")
    st.divider()
    st.info("提示：本系统是竞赛开发原型。AI回答需由学生核验，不应直接视为标准答案。")
    client, model = get_client()
    st.caption("模型状态：" + ("已配置" if client else "未配置API"))

tabs = st.tabs(["📚 课程知识库", "💻 代码解释", "🛠️ 代码诊断", "📝 智能出题", "🗓️ 学习计划", "📈 学习记录", "📕 AI智能错题本", "📊 学习数据看板", "🧠 薄弱知识点分析", "🎯 学生能力画像", "🏆 学习成绩管理", "🛡️ 数据安全与导出"])

with tabs[0]:
    st.subheader("AI课程知识库")
    st.write("上传课程PDF，围绕资料内容提问。")
    pdf = st.file_uploader("上传课程资料（PDF）", type=["pdf"], key="course_pdf")
    if pdf:
        try:
            course_text = extract_pdf(pdf)
            st.session_state["course_text"] = course_text
            st.success(f"已读取资料，提取文本约 {len(course_text)} 个字符。")
        except Exception as e:
            st.error(f"PDF读取失败：{e}")
    question = st.text_area("你想了解什么？", placeholder="例如：解释栈和队列的区别，并举例。", key="kb_question")
    if st.button("根据课程资料回答", key="kb_btn"):
        if not st.session_state.get("course_text"):
            st.warning("请先上传PDF课程资料。")
        elif not question.strip():
            st.warning("请先输入问题。")
        else:
            context = relevant_chunks(st.session_state["course_text"], question)
            prompt = f"请优先依据以下课程资料回答。若资料没有涉及，请明确说明，不要编造。\n\n课程资料片段：\n{context}\n\n学生问题：{question}"
            with st.spinner("正在分析课程资料..."):
                answer = ask_ai("你是一名严谨的计算机课程助教。回答要清晰、分点，并指出依据和不确定之处。", prompt)
            st.markdown(answer)
            save_log("课程知识库", question, answer)

with tabs[1]:
    st.subheader("AI代码解释")
    code = st.text_area("粘贴Python代码", height=230, placeholder="def hello():\n    print('Hello')")
    audience = st.selectbox("解释深度", ["初学者", "有基础的学生", "进阶学习者"])
    if st.button("解释代码"):
        if not code.strip():
            st.warning("请先粘贴代码。")
        else:
            prompt = f"请面向{audience}解释下面的Python代码。说明整体功能、关键语句、执行流程、输入输出，并给一个学习建议。\n\n代码：\n```python\n{code}\n```"
            with st.spinner("正在解释..."):
                answer = ask_ai("你是一名耐心的Python编程导师。", prompt)
            st.markdown(answer)
            save_log("代码解释", code, answer)

with tabs[2]:
    st.subheader("AI代码诊断")
    code = st.text_area("粘贴出现问题的Python代码", height=200, key="debug_code")
    error = st.text_area("粘贴报错信息（如有）", height=100, key="debug_error")
    
    if st.button("诊断代码"):
        if not code.strip():
            st.warning("请先粘贴Python代码。")
        else:
            with st.spinner("正在自动运行并诊断..."):

                # 1. 自动运行代码
                run_ok, run_result = run_python_code(code)

                # 2. 显示运行结果
                st.markdown("### 自动运行结果")

                if run_ok:
                    st.success("代码运行成功")
                    st.code(run_result)
                else:
                    st.error("代码运行失败")
                    st.code(run_result)

                # 3. 整理AI诊断内容
                prompt = f"""
请诊断下面的Python代码。

【原始代码】
{code}

【用户提供的错误信息】
{error if error.strip() else "没有提供"}

【系统自动运行结果】
{run_result}

请完成：
1. 判断是否存在错误。
2. 解释错误原因。
3. 给出最小修改方案。
4. 给出完整修复后的代码。
请在回答最后单独输出以下格式：

<修复代码开始>
这里放完整修复后的Python代码
<修复代码结束>
5. 给出测试方法和预期输出。

请用适合Python初学者的语言回答。
"""

                # 4. AI分析
                answer = ask_ai(
                    "你是一名专业的Python程序调试工程师。",
                    prompt
                )
                start_tag = "<修复代码开始>"
                end_tag = "<修复代码结束>"

                corrected_code = ""

                if start_tag in answer and end_tag in answer:
                    corrected_code = answer.split(start_tag, 1)[1].split(end_tag, 1)[0].strip()

            # 5. 显示诊断结果
            st.markdown("### AI诊断结论")
            st.markdown(answer)

            # 6. 保存学习记录
            save_log(
                "代码诊断",
                code + "\n" + run_result,
                answer
            )
# 7. 自动保存错题
            if not run_ok:
                save_wrong_answer(
    code=code,
    error=run_result,
    diagnosis=answer,
    corrected_code=corrected_code,
    topic="Python代码诊断",
    knowledge_point="Python代码调试",
    error_type="运行错误"
)


with tabs[3]:
    st.subheader("AI智能出题")

    topic = st.text_input(
        "知识点",
        placeholder="例如：Python列表、递归、数据结构中的栈",
        key="quiz_topic"
    )

    difficulty = st.select_slider(
        "难度",
        options=["入门", "基础", "中等", "挑战"]
    )

    count = st.slider("题目数量", 3, 10, 5)

    if st.button("生成练习题"):
        if not topic.strip():
            st.warning("请填写知识点。")
        else:
            prompt = f"""
请围绕{topic}生成{count}道{difficulty}难度的Python选择题。

必须只返回合法JSON数组，不要使用Markdown代码块。

每道题包含以下字段：
question：题目内容
options：选项数组，格式为A. xxx、B. xxx、C. xxx、D. xxx
answer：正确选项字母，只能是A、B、C、D
explanation：详细解析

格式示例：
[
  {{
    "question": "Python列表的第一个索引是多少？",
    "options": ["A. 0", "B. 1", "C. -1", "D. 2"],
    "answer": "A",
    "explanation": "Python列表索引从0开始。"
  }}
]

请确保答案准确，题目与知识点相关。
"""

            try:
                with st.spinner("AI正在生成题目..."):
                    raw = ask_ai(
                        "你是一名专业的Python计算机课程命题教师。",
                        prompt
                    )

                raw = raw.strip()

                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[1]
                    raw = raw.rsplit("```", 1)[0].strip()

                questions = json.loads(raw)

                if not isinstance(questions, list) or not questions:
                    raise ValueError("AI返回的题目格式不正确")

                st.session_state["quiz_questions"] = questions
                st.session_state["quiz_submitted"] = False

                st.success(f"成功生成 {len(questions)} 道题目！")

            except Exception as e:
                st.error(f"题目生成失败：{e}")

    # 显示练习题
    questions = st.session_state.get("quiz_questions", [])

    if questions:
        st.markdown("## 练习题")

        if not st.session_state.get("quiz_submitted", False):

            with st.form("quiz_form"):

                for i, q in enumerate(questions):
                    st.markdown(f"### 第{i + 1}题")
                    st.write(q["question"])

                    st.radio(
                        "请选择答案",
                        q["options"],
                        key=f"quiz_answer_{i}"
                    )

                submitted = st.form_submit_button("提交答案")

            if submitted:
                score = 0
                results = []

                for i, q in enumerate(questions):
                    selected = st.session_state[f"quiz_answer_{i}"]
                    selected_letter = selected[0].upper()
                    correct = q["answer"].strip().upper()

                    is_correct = selected_letter == correct

                    if is_correct:
                        score += 1
                    else:
                        save_wrong_answer(
                            code=q["question"],
                            error=f"学生选择：{selected}",
                            diagnosis=q["explanation"],
                            corrected_code=f"正确答案：{correct}",
                            topic="AI智能出题",
                            knowledge_point=topic,
                            error_type="答题错误"
                        )

                    results.append({
                        "correct": is_correct,
                        "selected": selected,
                        "answer": correct,
                        "explanation": q["explanation"]
                    })

                st.session_state["quiz_results"] = results
                st.session_state["quiz_score"] = score
                st.session_state["quiz_submitted"] = True
                st.rerun()

        else:
            results = st.session_state["quiz_results"]
            score = st.session_state["quiz_score"]

            st.success(
                f"答题完成！得分：{score * 100 // len(questions)}分"
            )

            st.write(f"答对：{score}题")
            st.write(f"答错：{len(questions) - score}题")

            for i, (q, result) in enumerate(zip(questions, results)):
                with st.expander(f"第{i + 1}题：{'正确' if result['correct'] else '错误'}"):

                    st.write(q["question"])
                    st.write(f"你的答案：{result['selected']}")
                    st.write(f"正确答案：{result['answer']}")
                    st.write(f"解析：{result['explanation']}")

            if st.button("重新练习"):
                st.session_state["quiz_submitted"] = False
                st.rerun()

        save_log("智能出题", topic, "练习题已生成")



with tabs[4]:
    st.subheader("个性化学习计划")

    goal = st.text_input(
        "学习目标",
        placeholder="例如：两周掌握Python基础并完成一个小项目"
    )

    hours = st.number_input(
        "每天可投入学习时间（小时）",
        min_value=0.5,
        max_value=12.0,
        value=2.0,
        step=0.5
    )

    weak = st.text_area(
        "目前薄弱的知识点",
        placeholder="例如：函数、文件读写、异常处理"
    )

    if st.button("制定学习计划"):
        if not goal.strip():
            st.warning("请填写学习目标。")
        else:
            prompt = f"""
请为计算机专业学生制定一份可执行、循序渐进的学习计划。
学习目标：{goal}
每天可投入时间：{hours}小时
目前薄弱知识点：{weak.strip() if weak.strip() else "暂未填写，请先安排基础摸底"}

请按以下结构回答：
1. 目标拆解：把目标拆成可检查的小目标。
2. 阶段安排：按周或学习阶段安排内容。
3. 每日任务：给出学习内容、练习任务和预计用时，确保每天总时长不超过所给时间。
4. 检查标准：说明如何判断每个阶段是否掌握。
5. 项目实践：安排一个与目标匹配的小型编程实践。
6. 调整建议：如果某天没有完成任务，如何补救。

要求：具体、适合初学者，不要只给空泛建议。
"""
            with st.spinner("正在制定个性化学习计划..."):
                answer = ask_ai(
                    "你是一名熟悉计算机专业课程与Python教学的学习规划导师。请制定现实、可执行的计划。",
                    prompt
                )
            st.markdown("### 你的个性化学习计划")
            st.markdown(answer)
            save_log("学习计划", goal, answer)


with tabs[5]:
    st.subheader("学习记录")
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT created_at,module,prompt,result FROM learning_log ORDER BY id DESC LIMIT 30"
        ).fetchall()
    if not rows:
        st.info("暂时没有学习记录。使用其他功能后，这里会自动保存记录。")
    else:
        for created_at, module, prompt, result in rows:
            with st.expander(f"{created_at} · {module}"):
                st.markdown("**输入内容**")
                st.write(prompt[:1000])
                st.markdown("**AI结果**")
                st.write(result[:3000])

# ==============================
# 第七个功能：AI智能错题本
# ==============================
with tabs[6]:
    st.subheader("📕 AI智能错题本")
    st.write("自动保存代码错误，分析错误原因，帮助你复习和提高。")
    # 读取错题数据库
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT id, created_at, code, error,
                   diagnosis, corrected_code, topic, status
            FROM wrong_answers
            ORDER BY id DESC
        """).fetchall()
    # 错题统计
    total = len(rows)
    reviewed = sum(1 for row in rows if row[7] == "已复习")
    unreviewed = total - reviewed
    col1, col2, col3 = st.columns(3)
    col1.metric("错题总数", total)
    col2.metric("未复习", unreviewed)
    col3.metric("已复习", reviewed)
    st.divider()
    # 错题筛选
    status_filter = st.selectbox(
        "筛选错题",
        ["全部", "未复习", "已复习"],
        key="wrongbook_filter"
    )
    if not rows:
        st.info("目前还没有错题。请先使用代码诊断功能。")
    else:
        filtered_rows = [
            row for row in rows
            if status_filter == "全部" or row[7] == status_filter
        ]
        if not filtered_rows:
            st.info("当前筛选条件下没有错题。")
        for row in filtered_rows:
            (wrong_id, created_at, code, error,
             diagnosis, corrected_code, topic, status) = row
            with st.expander(
                f"错题 #{wrong_id} | {topic} | {status} | {created_at}"
            ):
                st.markdown("### 原始错误代码")
                st.code(code or "", language="python")
                st.markdown("### 错误信息")
                st.code(error or "没有提供错误信息")
                st.markdown("### AI诊断结果")
                st.markdown(diagnosis or "暂无诊断结果")
                st.markdown("### 修复后的代码")
                if corrected_code and corrected_code.strip():
                    st.code(corrected_code, language="python")
                else:
                    st.info("暂无单独保存的修复代码，请查看AI诊断结果。")
                col_a, col_b = st.columns(2)
                if status != "已复习":
                    if col_a.button(
                        "✅ 标记已复习",
                        key=f"review_{wrong_id}"
                    ):
                        with sqlite3.connect(DB_PATH) as conn:
                            conn.execute(
                                "UPDATE wrong_answers SET status=? WHERE id=?",
                                ("已复习", wrong_id)
                            )
                        st.rerun()
                if col_b.button(
                    "🗑️ 删除错题",
                    key=f"delete_{wrong_id}"
                ):
                    with sqlite3.connect(DB_PATH) as conn:
                        conn.execute(
                            "DELETE FROM wrong_answers WHERE id=?",
                            (wrong_id,)
                        )
                    st.rerun()

# ==============================
# 第八个功能：学习数据看板（竞赛优化）
# ==============================
with tabs[7]:
    st.subheader("📊 学习数据看板")
    st.write("汇总学习活动与错题复习情况，帮助学生了解学习进度。")

    with sqlite3.connect(DB_PATH) as conn:
        learning_total = conn.execute(
            "SELECT COUNT(*) FROM learning_log"
        ).fetchone()[0]
        wrong_total = conn.execute(
            "SELECT COUNT(*) FROM wrong_answers"
        ).fetchone()[0]
        reviewed_total = conn.execute(
            "SELECT COUNT(*) FROM wrong_answers WHERE status=?",
            ("已复习",)
        ).fetchone()[0]
        module_rows = conn.execute(
            "SELECT module, COUNT(*) FROM learning_log GROUP BY module ORDER BY COUNT(*) DESC"
        ).fetchall()
        daily_rows = conn.execute(
            """SELECT substr(created_at, 1, 10) AS day, COUNT(*)
               FROM learning_log GROUP BY day ORDER BY day DESC LIMIT 14"""
        ).fetchall()
        recent_rows = conn.execute(
            "SELECT created_at, module, prompt FROM learning_log ORDER BY id DESC LIMIT 10"
        ).fetchall()

    not_reviewed = wrong_total - reviewed_total
    review_rate = (reviewed_total / wrong_total * 100) if wrong_total else 0

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("学习活动总次数", learning_total)
    metric2.metric("错题总数", wrong_total)
    metric3.metric("已复习错题", reviewed_total)
    metric4.metric("错题复习率", f"{review_rate:.1f}%")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("#### 各功能使用次数")
        if module_rows:
            st.bar_chart(
                {"功能": [module for module, _ in module_rows], "使用次数": [count for _, count in module_rows]},
                x="功能", y="使用次数"
            )
        else:
            st.info("暂时没有学习活动数据。使用其他功能后，这里会自动生成统计。")

    with right:
        st.markdown("#### 错题复习情况")
        st.write(f"未复习：{not_reviewed} 道")
        st.write(f"已复习：{reviewed_total} 道")
        if wrong_total:
            st.progress(review_rate / 100, text=f"复习完成率：{review_rate:.1f}%")
        else:
            st.info("目前还没有错题记录。")

    st.markdown("#### 最近14天学习活动")
    if daily_rows:
        daily_data = {
            "日期": [day for day, _ in reversed(daily_rows)],
            "学习活动次数": [count for _, count in reversed(daily_rows)],
        }
        st.line_chart(daily_data, x="日期", y="学习活动次数")
    else:
        st.info("暂时没有可展示的学习趋势。")

    st.markdown("#### 最近10条学习记录")
    if recent_rows:
        st.dataframe(
            [
                {"时间": created_at, "功能": module, "学习内容": prompt[:120]}
                for created_at, module, prompt in recent_rows
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("暂无学习记录。")

    st.caption("统计数据来自本地 SQLite 学习记录与错题本；清理数据库后，统计结果也会相应变化。")


# ==============================
# 第九个功能：AI薄弱知识点分析与智能推荐
# ==============================
with tabs[8]:
    st.subheader("🧠 AI薄弱知识点分析与智能推荐")
    st.write("根据错题本中的历史错题，识别高频薄弱知识点，并给出可执行的复习建议。")

    with sqlite3.connect(DB_PATH) as conn:
        weak_rows = conn.execute("""
            SELECT knowledge_point, topic, diagnosis, error, code, status, error_type
            FROM wrong_answers
            ORDER BY id DESC
        """).fetchall()

    if not weak_rows:
        st.info("目前还没有错题数据。请先使用「AI智能出题」或「代码诊断」，系统会根据错题生成分析。")
    else:
        report = build_weak_point_report(weak_rows)
        total_wrong = len(weak_rows)
        pending_wrong = sum(1 for row in weak_rows if row[5] != "已复习")

        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("纳入分析的错题", total_wrong)
        metric_b.metric("尚未复习", pending_wrong)
        metric_c.metric("识别出的知识点类别", len(report))

        st.markdown("### 薄弱知识点排名")
        st.caption("排序依据：错题总数 + 未复习错题加权分。该规则透明可解释，不代表对学生能力的绝对评价。")

        for index, item in enumerate(report[:5], start=1):
            point = item["point"]
            with st.container(border=True):
                col_info, col_action = st.columns([5, 2])
                with col_info:
                    st.markdown(f"**{index}. {point}**")
                    st.write(
                        f"错题 {item['total']} 道 · 未复习 {item['unreviewed']} 道"
                    )
                    st.progress(
                        item["unreviewed"] / item["total"] if item["total"] else 0,
                        text="该知识点错题未复习比例"
                    )
                    st.caption(recommendation_for_point(point))
                with col_action:
                    if st.button(
                        "带入智能出题",
                        key=f"recommend_quiz_{index}_{point}",
                        on_click=set_recommended_quiz_topic,
                        args=(point,)
                    ):
                        st.success(f"已将「{point}」带入智能出题。请切换到「智能出题」生成针对性练习。")

        st.markdown("### 下一步学习建议")
        top_points = [item["point"] for item in report[:3]]
        if top_points:
            st.info(
                "建议优先复习：" + "、".join(top_points) +
                "。完成针对性练习后，再回到错题本标记已复习，系统会更新后续分析。"
            )

        if st.button("生成个性化薄弱点复习方案", key="build_weak_plan"):
            summary = "\n".join(
                f"- {item['point']}：错题{item['total']}道，未复习{item['unreviewed']}道"
                for item in report[:5]
            )
            prompt = f"""
请根据以下真实错题统计，为Python初学者制定一份简洁、可执行的薄弱知识点复习方案。
错题统计：
{summary}

请输出：
1. 最优先复习的知识点及原因；
2. 每个知识点的复习任务；
3. 每项任务的建议用时；
4. 学完后的自测标准；
5. 一项综合小练习。
不要编造学生没有提供的成绩或学习行为。
"""
            with st.spinner("正在生成复习方案..."):
                plan = ask_ai(
                    "你是一名严谨的Python个性化学习导师。请只依据提供的错题统计制定复习方案。",
                    prompt
                )
            st.markdown("### 个性化复习方案")
            st.markdown(plan)
            save_log("薄弱知识点分析", "；".join(top_points), plan)


# ==============================
# 第十个功能：学生智能能力画像与成长评估
# ==============================
with tabs[9]:
    st.subheader("🎯 学生智能能力画像与成长评估")
    st.write(
        "基于本地学习记录与错题本，展示学习参与情况、知识点错误分布和复习进度。"
        "当前指标是学习行为与错题表现的参考，不等同于标准化能力测评。"
    )

    with sqlite3.connect(DB_PATH) as conn:
        profile_wrong_rows = conn.execute("""
            SELECT knowledge_point, topic, diagnosis, error, code, status, error_type
            FROM wrong_answers
            ORDER BY id DESC
        """).fetchall()
        profile_log_rows = conn.execute("""
            SELECT created_at, module, prompt
            FROM learning_log
            ORDER BY id DESC
        """).fetchall()
        profile_score_rows = conn.execute("""
            SELECT exam_date, exam_name, total_questions, correct_questions
            FROM exam_scores
            ORDER BY exam_date ASC, id ASC
        """).fetchall()

    profile_report = build_weak_point_report(profile_wrong_rows) if profile_wrong_rows else []
    activity_total = len(profile_log_rows)
    wrong_total_profile = len(profile_wrong_rows)
    reviewed_profile = sum(1 for row in profile_wrong_rows if row[5] == "已复习")
    pending_profile = wrong_total_profile - reviewed_profile
    review_rate_profile = reviewed_profile / wrong_total_profile if wrong_total_profile else 0

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("学习活动记录", activity_total)
    p2.metric("累计错题", wrong_total_profile)
    p3.metric("已复习错题", reviewed_profile)
    p4.metric("错题复习率", f"{review_rate_profile * 100:.1f}%")

    # 第12项：基于真实本地记录生成可解释的学习行为雷达图。
    st.markdown("### 🕸️ 学习行为能力雷达图")
    if profile_score_rows:
        score_total_questions = sum(row[2] for row in profile_score_rows)
        score_total_correct = sum(row[3] for row in profile_score_rows)
        test_accuracy = (score_total_correct / score_total_questions * 100) if score_total_questions else 0
    else:
        test_accuracy = 0

    knowledge_points_seen = {
        str(row[0]).strip()
        for row in profile_wrong_rows
        if row[0] and str(row[0]).strip() and str(row[0]).strip() != "待识别"
    }
    # 归一化基准公开写明：20条学习活动、5次测验、5个已识别知识点。
    radar_labels = ["测验正确率", "错题复习率", "学习活动量", "测验参与度", "知识点记录广度"]
    radar_values = [
        round(test_accuracy, 1),
        round(review_rate_profile * 100, 1),
        min(100, round(activity_total / 20 * 100, 1)),
        min(100, round(len(profile_score_rows) / 5 * 100, 1)),
        min(100, round(len(knowledge_points_seen) / 5 * 100, 1)),
    ]
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        # 中文字体优先使用 Windows 常见字体，避免雷达图标签显示为方框
        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"
        ]
        plt.rcParams["axes.unicode_minus"] = False

        angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
        radar_plot_values = radar_values + radar_values[:1]
        radar_plot_angles = angles + angles[:1]

        # 缩小画布，并放在页面中间，避免雷达图占满整页
        fig = plt.figure(figsize=(4.8, 4.2), dpi=100)
        ax = fig.add_subplot(111, polar=True)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles), radar_labels, fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8)
        ax.plot(radar_plot_angles, radar_plot_values, linewidth=2, marker="o")
        ax.fill(radar_plot_angles, radar_plot_values, alpha=0.18)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()

        left_col, chart_col, right_col = st.columns([1, 2, 1])
        with chart_col:
            st.pyplot(fig, use_container_width=False)
        plt.close(fig)
    except Exception as chart_error:
        st.warning(f"雷达图暂时无法绘制：{chart_error}。下方仍显示各项指标。")

    st.dataframe(
        [{"指标": label, "当前值": f"{value:.1f}%"} for label, value in zip(radar_labels, radar_values)],
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "指标口径：测验正确率按全部测验答题数加权；错题复习率按已复习错题占比；"
        "学习活动量以20条记录为100%；测验参与度以5次测验为100%；"
        "知识点记录广度以5个已识别错题知识点为100%。这些是学习行为参考指标，不是标准化能力测评。"
    )

    # 第12项：综合学习表现评分。只对已有数据的指标计分，并按有效权重重新归一化。
    st.markdown("### 🏅 学习能力综合评分与等级评价")
    weighted_indicators = [
        ("测验正确率", radar_values[0], 35, bool(profile_score_rows)),
        ("错题复习率", radar_values[1], 25, bool(wrong_total_profile)),
        ("学习活动量", radar_values[2], 15, True),
        ("测验参与度", radar_values[3], 15, bool(profile_score_rows)),
        ("知识点记录广度", radar_values[4], 10, bool(knowledge_points_seen)),
    ]
    available_indicators = [item for item in weighted_indicators if item[3]]
    available_weight = sum(item[2] for item in available_indicators)
    data_coverage = len(available_indicators)

    if profile_score_rows and data_coverage >= 3 and available_weight > 0:
        composite_score = round(
            sum(value * weight for _, value, weight, _ in available_indicators) / available_weight
        )
        if composite_score >= 90:
            ability_grade, grade_label = "A", "优秀"
            grade_advice = "保持稳定练习，尝试综合应用与项目实践。"
        elif composite_score >= 80:
            ability_grade, grade_label = "B", "良好"
            grade_advice = "巩固已有优势，针对低分指标安排专项训练。"
        elif composite_score >= 70:
            ability_grade, grade_label = "C", "达标提升"
            grade_advice = "建议按薄弱知识点制定短周期练习，并定期复测。"
        else:
            ability_grade, grade_label = "D", "需要加强"
            grade_advice = "先回到基础知识与典型例题，完成练习后再进行阶段测验。"

        score_col, grade_col, coverage_col = st.columns(3)
        score_col.metric("综合学习表现分", f"{composite_score}/100")
        grade_col.metric("参考等级", f"{ability_grade} · {grade_label}")
        coverage_col.metric("有效指标", f"{data_coverage}/5 项")
        st.progress(composite_score / 100, text=f"综合表现：{composite_score} 分")

        st.markdown("**各项指标及权重**")
        st.dataframe(
            [
                {
                    "指标": name,
                    "当前得分": f"{value:.1f}",
                    "原始权重": f"{weight}%",
                    "计入评分": "是" if is_available else "数据不足，暂不计入",
                }
                for name, value, weight, is_available in weighted_indicators
            ],
            use_container_width=True,
            hide_index=True,
        )

        strengths = sorted(available_indicators, key=lambda item: item[1], reverse=True)
        priorities = sorted(available_indicators, key=lambda item: item[1])
        st.markdown("**优势与提升方向**")
        st.write(f"优势指标：{strengths[0][0]}（{strengths[0][1]:.1f}分）")
        st.write(f"优先提升：{priorities[0][0]}（{priorities[0][1]:.1f}分）")
        st.info(grade_advice)
        st.caption(
            "评分规则：测验正确率35%、错题复习率25%、学习活动量15%、测验参与度15%、"
            "知识点记录广度10%。缺少数据的指标不按0分处理，其权重从本次计算中剔除并对剩余权重归一化。"
            "等级阈值：A≥90，B≥80，C≥70，D＜70。该等级仅为系统内学习行为参考，不是正式能力认证。"
        )
    elif not profile_score_rows:
        st.info("请先在「学习成绩管理」中录入至少一次真实测验成绩。达到数据条件后，系统会自动生成综合评分和参考等级。")
    else:
        st.info(f"当前仅有 {data_coverage}/5 项指标具备可用数据。至少需要3项有效指标，才能生成综合评分；请继续积累学习记录和错题复习数据。")

    st.divider()
    left_profile, right_profile = st.columns(2)

    with left_profile:
        st.markdown("### 知识点错题分布")
        if profile_report:
            chart_rows = [
                {"知识点": item["point"], "错题数": item["total"]}
                for item in profile_report[:8]
            ]
            st.bar_chart(chart_rows, x="知识点", y="错题数")
            st.caption("错题数越多，表示该知识点在当前错题记录中出现得越频繁；不直接代表能力分数。")
        else:
            st.info("还没有错题数据。完成练习或代码诊断后，这里会逐步形成知识点分布。")

    with right_profile:
        st.markdown("### 复习状态")
        if wrong_total_profile:
            st.write(f"待复习：{pending_profile} 道")
            st.write(f"已复习：{reviewed_profile} 道")
            st.progress(review_rate_profile, text=f"复习完成率：{review_rate_profile * 100:.1f}%")
        else:
            st.info("还没有错题复习数据。")

    st.markdown("### 学习活动趋势")
    if profile_log_rows:
        daily_profile = {}
        for created_at, module, prompt_text in profile_log_rows:
            day = str(created_at)[:10]
            daily_profile[day] = daily_profile.get(day, 0) + 1
        trend_rows = [
            {"日期": day, "学习活动次数": count}
            for day, count in sorted(daily_profile.items())[-30:]
        ]
        st.line_chart(trend_rows, x="日期", y="学习活动次数")
        st.caption("该趋势统计学习记录条数，不是考试成绩曲线。")
    else:
        st.info("还没有学习活动记录。")

    st.markdown("### 当前学习建议")
    if profile_report:
        for item in profile_report[:3]:
            st.markdown(
                f"- **{item['point']}**：当前记录中有 {item['total']} 道错题，"
                f"其中 {item['unreviewed']} 道尚未复习。"
            )
            st.caption(recommendation_for_point(item["point"]))
    else:
        st.info("建议先完成几次不同知识点的练习，积累数据后再查看能力画像。")

    st.info(
        "数据说明：能力雷达图由本地学习活动、错题复习和手动录入的测验成绩计算。"
        "样本数量较少时，指标会随新记录变化；它用于辅助学习规划，不代表标准化能力等级或正式考试评价。"
    )

    # V5.3：学生成长报告、阶段对比与PDF导出。所有结论仅基于本地已有记录。
    st.divider()
    st.markdown("### 📘 学生成长报告与阶段对比")
    st.caption("报告仅汇总系统中已经记录的学习活动、错题复习和手动录入测验成绩；数据不足时会明确提示，不推测缺失成绩。")

    comparison_mode = st.selectbox(
        "成长对比方式",
        ["最近两次测验", "最近7天 vs 前7天", "最近30天 vs 前30天"],
        key="growth_comparison_mode"
    )

    comparison_summary = []
    if comparison_mode == "最近两次测验":
        if len(profile_score_rows) >= 2:
            previous_exam = profile_score_rows[-2]
            latest_exam = profile_score_rows[-1]
            previous_rate = (previous_exam[3] / previous_exam[2] * 100) if previous_exam[2] else 0
            latest_exam_rate = (latest_exam[3] / latest_exam[2] * 100) if latest_exam[2] else 0
            delta = latest_exam_rate - previous_rate
            comparison_summary = [
                f"前一次测验：{previous_exam[1]}，{previous_rate:.1f}%",
                f"最近一次测验：{latest_exam[1]}，{latest_exam_rate:.1f}%",
                f"正确率变化：{delta:+.1f} 个百分点",
            ]
            st.metric("最近两次测验正确率变化", f"{delta:+.1f} 个百分点")
            st.caption("该比较基于最近两条测验记录；测验题目难度可能不同，不能单独作为能力提升的证明。")
        else:
            st.info("至少录入两次测验成绩后，才能比较最近两次测验。")
    else:
        days = 7 if comparison_mode == "最近7天 vs 前7天" else 30
        today = datetime.now().date()
        recent_start = today - __import__("datetime").timedelta(days=days - 1)
        previous_start = recent_start - __import__("datetime").timedelta(days=days)
        previous_end = recent_start - __import__("datetime").timedelta(days=1)

        def _count_logs_between(start_day, end_day):
            total = 0
            for log_row in profile_log_rows:
                try:
                    log_day = datetime.fromisoformat(str(log_row[0])).date()
                    if start_day <= log_day <= end_day:
                        total += 1
                except (TypeError, ValueError):
                    continue
            return total

        recent_activity = _count_logs_between(recent_start, today)
        previous_activity = _count_logs_between(previous_start, previous_end)
        activity_delta = recent_activity - previous_activity
        comparison_summary = [
            f"前一阶段学习活动：{previous_activity} 条（{previous_start.isoformat()} 至 {previous_end.isoformat()}）",
            f"最近阶段学习活动：{recent_activity} 条（{recent_start.isoformat()} 至 {today.isoformat()}）",
            f"学习活动变化：{activity_delta:+d} 条",
        ]
        c1, c2, c3 = st.columns(3)
        c1.metric("前一阶段活动", previous_activity)
        c2.metric("最近阶段活动", recent_activity)
        c3.metric("活动变化", f"{activity_delta:+d}")
        st.caption("此处比较的是学习活动记录条数，不代表学习时长、学习质量或考试能力变化。")

    if comparison_summary:
        for line in comparison_summary:
            st.write(f"- {line}")

    st.markdown("#### 本阶段成长摘要")
    if profile_score_rows:
        latest_score_rate = (
            profile_score_rows[-1][3] / profile_score_rows[-1][2] * 100
            if profile_score_rows[-1][2] else 0
        )
        growth_summary = [
            f"累计测验 {len(profile_score_rows)} 次，累计答题 {sum(row[2] for row in profile_score_rows)} 题。",
            f"全部测验加权正确率为 {test_accuracy:.1f}%，最近一次测验正确率为 {latest_score_rate:.1f}%。",
            f"错题共 {wrong_total_profile} 道，已复习 {reviewed_profile} 道，复习率 {review_rate_profile * 100:.1f}%。",
            f"学习活动记录 {activity_total} 条，识别到 {len(knowledge_points_seen)} 个知识点类别。",
        ]
        for line in growth_summary:
            st.write(f"- {line}")
    else:
        growth_summary = [
            f"学习活动记录 {activity_total} 条。",
            f"错题共 {wrong_total_profile} 道，已复习 {reviewed_profile} 道。",
            "尚无测验成绩记录，因此暂不能形成基于测验成绩的成长结论。",
        ]
        for line in growth_summary:
            st.write(f"- {line}")

    if profile_report:
        st.markdown("#### 建议优先提升的知识点")
        for item in profile_report[:3]:
            st.write(f"- {item['point']}：错题 {item['total']} 道，未复习 {item['unreviewed']} 道。")
    else:
        st.caption("当前没有足够的错题知识点数据生成针对性知识点建议。")

    def _build_growth_pdf():
        try:
            from reportlab.lib import colors
            from reportlab.lib.enums import TA_CENTER
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import mm
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.cidfonts import UnicodeCIDFont
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
            )
        except ImportError as exc:
            raise RuntimeError("缺少PDF导出依赖 reportlab，请在终端执行：pip install reportlab") from exc

        buffer = io.BytesIO()
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ZhixueTitle", parent=styles["Title"], fontName="STSong-Light",
            fontSize=20, leading=26, alignment=TA_CENTER, textColor=colors.HexColor("#24324A"),
            spaceAfter=8
        )
        heading_style = ParagraphStyle(
            "ZhixueHeading", parent=styles["Heading2"], fontName="STSong-Light",
            fontSize=13, leading=18, textColor=colors.HexColor("#24324A"),
            spaceBefore=10, spaceAfter=5
        )
        body_style = ParagraphStyle(
            "ZhixueBody", parent=styles["BodyText"], fontName="STSong-Light",
            fontSize=9, leading=14, wordWrap="CJK", spaceAfter=4
        )
        small_style = ParagraphStyle(
            "ZhixueSmall", parent=body_style, fontSize=8, leading=12,
            textColor=colors.HexColor("#666666")
        )

        doc = SimpleDocTemplate(
            buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
            topMargin=16*mm, bottomMargin=16*mm,
            title="智学AI学生成长报告", author="智学AI"
        )
        story = [
            Paragraph("智学AI · 学生成长报告", title_style),
            Paragraph(f"生成日期：{datetime.now().strftime('%Y-%m-%d %H:%M')}", small_style),
            Spacer(1, 5*mm),
            Paragraph("一、学习数据概览", heading_style),
        ]

        overview_data = [
            ["指标", "当前记录"],
            ["学习活动记录", str(activity_total)],
            ["累计错题", str(wrong_total_profile)],
            ["已复习错题", str(reviewed_profile)],
            ["错题复习率", f"{review_rate_profile * 100:.1f}%"],
            ["测验次数", str(len(profile_score_rows))],
            ["测验加权正确率", f"{test_accuracy:.1f}%" if profile_score_rows else "暂无测验数据"],
        ]
        overview_table = Table(overview_data, colWidths=[55*mm, 105*mm], repeatRows=1)
        overview_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0F7")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5DCE5")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("LEADING", (0, 0), (-1, -1), 14),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(overview_table)

        story.append(Paragraph("二、阶段对比", heading_style))
        if comparison_summary:
            story.extend(Paragraph(line, body_style) for line in comparison_summary)
        else:
            story.append(Paragraph("当前数据不足，暂不能进行阶段对比。", body_style))

        story.append(Paragraph("三、测验成绩记录", heading_style))
        if profile_score_rows:
            score_data = [["日期", "测验名称", "答对/总题数", "正确率"]]
            for row in reversed(profile_score_rows[-10:]):
                rate = row[3] / row[2] * 100 if row[2] else 0
                score_data.append([
                    str(row[0]), str(row[1])[:24], f"{row[3]}/{row[2]}", f"{rate:.1f}%"
                ])
            score_table = Table(score_data, colWidths=[27*mm, 65*mm, 35*mm, 30*mm], repeatRows=1)
            score_table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF0F7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5DCE5")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(score_table)
        else:
            story.append(Paragraph("尚无手动录入的测验成绩。", body_style))

        story.append(Paragraph("四、薄弱知识点与复习建议", heading_style))
        if profile_report:
            for item in profile_report[:5]:
                point_text = (
                    f"{item['point']}：错题 {item['total']} 道，"
                    f"未复习 {item['unreviewed']} 道。{recommendation_for_point(item['point'])}"
                )
                story.append(Paragraph(point_text, body_style))
        else:
            story.append(Paragraph("暂无足够的错题知识点数据。", body_style))

        story.append(Paragraph("五、数据口径与使用说明", heading_style))
        story.append(Paragraph(
            "本报告仅根据智学AI本地数据库中已保存的学习活动、错题和手动录入测验成绩生成。"
            "学习活动条数不等于学习时长或学习质量；错题复习率反映错题状态；测验正确率按答题总数加权计算。"
            "报告用于辅助学习规划，不属于标准化能力测评、正式成绩证明或竞赛评审认证。",
            small_style
        ))
        doc.build(story)
        return buffer.getvalue()

    try:
        pdf_report = _build_growth_pdf()
        st.download_button(
            "📄 下载学生成长报告（PDF）",
            data=pdf_report,
            file_name=f"智学AI_学生成长报告_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf",
            key="download_growth_report_pdf",
        )
    except RuntimeError as pdf_error:
        st.warning(str(pdf_error))



# ==============================
# 第十一项：学生学习成绩管理
# ==============================
with tabs[10]:
    st.subheader("🏆 学生学习成绩管理")
    st.write("记录每次测验成绩，自动统计正确率与成绩变化，为后续能力画像提供真实测验数据。")
    st.caption("说明：当前成绩由学生手动录入；系统不会将未参加的考试或未提供的成绩推测为真实数据。")

    with st.form("exam_score_form", clear_on_submit=True):
        st.markdown("### 录入一次测验")
        col_date, col_name = st.columns(2)
        with col_date:
            exam_date = st.date_input("考试日期", value=datetime.now().date())
        with col_name:
            exam_name = st.text_input("考试/测验名称", placeholder="例如：Python列表基础测验")
        col_subject, col_duration = st.columns(2)
        with col_subject:
            subject = st.selectbox("科目/课程", ["Python", "数据结构", "程序设计基础", "其他"])
        with col_duration:
            duration = st.number_input("用时（分钟）", min_value=0.0, max_value=600.0, value=0.0, step=5.0)
        col_total, col_correct = st.columns(2)
        with col_total:
            total_questions = st.number_input("总题数", min_value=1, max_value=500, value=10, step=1)
        with col_correct:
            correct_questions = st.number_input("答对题数", min_value=0, max_value=500, value=8, step=1)
        notes = st.text_area("备注（选填）", placeholder="例如：列表切片掌握较好，append和extend还需复习。")
        submitted_score = st.form_submit_button("保存本次成绩")

    if submitted_score:
        if not exam_name.strip():
            st.error("请填写考试/测验名称。")
        elif correct_questions > total_questions:
            st.error("答对题数不能大于总题数，请检查录入。")
        else:
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """INSERT INTO exam_scores
                    (exam_date, exam_name, subject, total_questions, correct_questions,
                     duration_minutes, notes, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (exam_date.isoformat(), exam_name.strip(), subject,
                     int(total_questions), int(correct_questions), float(duration),
                     notes.strip()[:1000], datetime.now().isoformat(timespec="seconds"))
                )
            save_log("学习成绩管理", exam_name.strip(),
                     f"{correct_questions}/{total_questions}，正确率 {correct_questions / total_questions * 100:.1f}%")
            st.success("成绩已保存！")
            st.rerun()

    with sqlite3.connect(DB_PATH) as conn:
        score_rows = conn.execute(
            """SELECT id, exam_date, exam_name, subject, total_questions,
                      correct_questions, duration_minutes, notes
               FROM exam_scores ORDER BY exam_date ASC, id ASC"""
        ).fetchall()

    st.divider()
    st.markdown("### 成绩概览")
    if not score_rows:
        st.info("还没有成绩记录。录入第一次测验后，这里会自动生成成绩统计和趋势图。")
    else:
        score_count = len(score_rows)
        total_q = sum(row[4] for row in score_rows)
        total_correct = sum(row[5] for row in score_rows)
        average_rate = (total_correct / total_q * 100) if total_q else 0
        rates = [(row[5] / row[4] * 100) for row in score_rows if row[4] > 0]
        best_rate = max(rates) if rates else 0
        latest_rate = rates[-1] if rates else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("测验次数", score_count)
        m2.metric("累计答题", total_q)
        m3.metric("总体正确率", f"{average_rate:.1f}%")
        m4.metric("最近一次正确率", f"{latest_rate:.1f}%")

        st.markdown("### 成绩变化趋势")
        trend = [
            {"测验": f"{row[1]} · {row[2]}", "正确率(%)": round(row[5] / row[4] * 100, 1)}
            for row in score_rows
        ]
        st.line_chart(trend, x="测验", y="正确率(%)")
        st.caption("趋势按考试日期和录入顺序展示；总体正确率按所有测验的答题总数加权计算。")

        st.markdown("### 历史成绩记录")
        st.dataframe(
            [{"日期": row[1], "测验名称": row[2], "科目": row[3],
              "答对/总题数": f"{row[5]}/{row[4]}",
              "正确率": f"{row[5] / row[4] * 100:.1f}%",
              "用时(分钟)": row[6], "备注": row[7] or ""}
             for row in reversed(score_rows)],
            use_container_width=True, hide_index=True
        )

        st.markdown("### 删除错误录入")
        score_options = {
            f"{row[1]} | {row[2]} | {row[5]}/{row[4]}": row[0]
            for row in reversed(score_rows)
        }
        selected_score = st.selectbox("选择需要删除的成绩记录", list(score_options.keys()), key="delete_score_choice")
        if st.button("删除选中的成绩记录", key="delete_exam_score"):
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("DELETE FROM exam_scores WHERE id=?", (score_options[selected_score],))
            st.success("已删除选中的成绩记录。")
            st.rerun()


# ==============================
# 第十二项：数据安全与竞赛演示保障
# ==============================
with tabs[11]:
    st.subheader("🛡️ 数据安全与导出中心")
    st.write("集中查看本地数据状态，并在竞赛演示或更换电脑前备份学习记录。")

    table_specs = {
        "learning_log": ("学习活动记录", "学习活动记录.csv"),
        "wrong_answers": ("AI智能错题本", "AI智能错题本.csv"),
        "exam_scores": ("学习成绩记录", "学习成绩记录.csv"),
    }

    counts = {}
    table_columns = {}
    with sqlite3.connect(DB_PATH) as conn:
        for table_name, (display_name, _) in table_specs.items():
            info = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
            table_columns[table_name] = [item[1] for item in info]
            counts[table_name] = conn.execute(
                f"SELECT COUNT(*) FROM {table_name}"
            ).fetchone()[0]

    st.markdown("### 本地数据状态")
    metric_cols = st.columns(3)
    for col, table_name in zip(metric_cols, table_specs):
        col.metric(table_specs[table_name][0], counts[table_name])

    st.caption(f"数据库位置：{DB_PATH.as_posix()} · 数据保存在本机项目目录中。")
    st.divider()

    st.markdown("### 一键备份完整数据库")
    st.write("备份文件包含学习记录、错题本和成绩记录。请妥善保存，不要公开分享含有个人学习内容的数据库。")

    if DB_PATH.exists():
        backup_buffer = io.BytesIO()
        fd, backup_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)  # Windows下先关闭临时文件句柄，再交给SQLite打开
        try:
            with sqlite3.connect(DB_PATH) as source_conn:
                with sqlite3.connect(backup_path) as backup_conn:
                    source_conn.backup(backup_conn)
            with open(backup_path, "rb") as backup_file:
                backup_buffer.write(backup_file.read())
        finally:
            try:
                os.remove(backup_path)
            except OSError:
                pass
        backup_buffer.seek(0)
        st.download_button(
            "⬇️ 下载完整数据库备份",
            data=backup_buffer.getvalue(),
            file_name=f"zhixue_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db",
            mime="application/x-sqlite3",
            key="download_full_db_backup",
        )
    else:
        st.warning("尚未找到数据库文件，暂时无法生成备份。")

    st.divider()
    st.markdown("### 分表导出 CSV")
    st.write("CSV文件可使用Excel打开，便于整理学习过程数据或制作竞赛展示材料。")
    for table_name, (display_name, filename) in table_specs.items():
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.execute(f"SELECT * FROM {table_name} ORDER BY id ASC")
            rows = cursor.fetchall()
            headers = [item[0] for item in cursor.description]

        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(headers)
        writer.writerows(rows)
        st.download_button(
            f"导出{display_name}（CSV，{len(rows)}条）",
            data="\ufeff" + csv_buffer.getvalue(),
            file_name=filename,
            mime="text/csv",
            key=f"export_{table_name}_csv",
            disabled=not rows,
        )

    st.divider()
    st.markdown("### 竞赛演示前检查")
    checks = [
        "确认 .env 中的模型配置可用，且没有把API密钥放进公开代码。",
        "确认 data/zhixue.db 已备份，演示数据不包含真实个人隐私。",
        "准备一份可公开展示的课程PDF和一段简单Python错误代码。",
        "提前准备智能出题、错题复习、成绩录入和成长报告的演示流程。",
        "演示前重新启动应用，检查页面加载、数据库读写和PDF导出。",
    ]
    for item in checks:
        st.write(f"- {item}")

    st.info(
        "安全提示：当前备份功能只负责下载备份，不会自动覆盖或恢复数据库。"
        "恢复数据前请先关闭应用并保留一份当前数据库副本，避免误覆盖。"
    )


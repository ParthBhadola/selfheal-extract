"""
Generates the synthetic benchmark: 50 messy resumes + ground-truth JSON.

How it works (important for the viva):
1. Build the GROUND TRUTH first, as a clean dict that fits src/schema.py.
2. RENDER that dict into messy text using one of 10 styles.
So the label is never "guessed from the text". The text is made from the label.
tests/test_dataset.py then checks every pair: the ground truth must pass the
schema AND every grounded value must appear in the rendered text.

Seeded with random.Random(42): run it twice and you get byte-identical files.

Run from the repo root:
    python data/generate_synthetic.py
Outputs:
    data/raw/syn_XXX.txt  (or .pdf for the two_column style)
    data/ground_truth/syn_XXX.json
    data/manifest.csv     (id, source, style, file, notes)
"""

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW, GT = ROOT / "raw", ROOT / "ground_truth"
SEED = 42
PER_STYLE = 5

STYLES = [
    "clean",             # control group: tidy, standard sections
    "table",             # education/experience as pipe tables
    "two_column",        # real 2-column PDF; pdfplumber merges the columns line by line
    "hinglish",          # Hinglish headers and descriptions
    "odd_dates",         # Aug '21, 08/2021, 2021.08, Till Date ...
    "missing_sections",  # no phone / no experience / no projects
    "noisy",             # spaced-out caps headers, bullets, page footers, broken lines
    "percentage",        # marks as % (ground truth cgpa = null, per prompt rule 4)
    "dense_paragraph",   # everything in one block of prose
    "traps",             # objective names other companies, LinkedIn, hobbies, referees
]

# ---------------- pools ----------------

FIRST = ["Aarav", "Ananya", "Rohan", "Priya", "Karan", "Sneha", "Vikram", "Isha", "Arjun", "Meera",
         "Rahul", "Kavya", "Aditya", "Pooja", "Siddharth", "Neha", "Harsh", "Tanvi", "Yash", "Divya",
         "Nikhil", "Riya", "Manish", "Shreya", "Kunal", "Aisha", "Farhan", "Gurpreet", "Lakshmi", "Arnav"]
LAST = ["Sharma", "Verma", "Iyer", "Nair", "Gupta", "Reddy", "Singh", "Khan", "Patel", "Mehta",
        "Das", "Joshi", "Kulkarni", "Menon", "Chatterjee", "Bhatt", "Rao", "Kapoor", "Saxena", "Mishra"]

INSTITUTIONS = ["UPES Dehradun", "VIT Vellore", "IIT Delhi", "NIT Trichy", "BITS Pilani",
                "Amity University Noida", "Manipal Institute of Technology", "SRM Institute of Science and Technology",
                "Delhi Technological University", "Jadavpur University", "Christ University Bangalore",
                "Graphic Era University"]
SCHOOLS = ["Delhi Public School R.K. Puram", "Kendriya Vidyalaya Dehradun", "St. Xavier's School Jaipur",
           "Doon International School", "Ryan International School Mumbai"]
DEGREES = ["B.Tech in Computer Science and Engineering", "B.Tech CSE (Data Science)", "B.E. Information Technology",
           "BCA", "B.Sc. Data Science", "M.Tech in Artificial Intelligence", "MCA"]
COMPANIES = ["Infosys Limited", "Tata Consultancy Services", "Wipro", "Accenture", "Zomato", "Swiggy",
             "Flipkart", "Razorpay", "Freshworks", "Zoho Corporation", "HCLTech", "Tech Mahindra", "Paytm",
             "Meesho", "Deloitte", "Fractal Analytics", "Mu Sigma", "ShareChat", "Bytecraft Labs", "Navikenz"]
TRAP_COMPANIES = ["Google", "Microsoft", "Amazon", "Goldman Sachs"]
ROLES = ["Software Engineer Intern", "Data Analyst", "ML Engineer Intern", "Backend Developer",
         "Data Science Intern", "Associate Software Engineer", "Business Analyst", "Research Intern",
         "Full Stack Developer", "Systems Engineer"]
SKILLS = ["Python", "Java", "C++", "SQL", "JavaScript", "React", "Node.js", "Docker", "Kubernetes", "AWS",
          "Git", "TensorFlow", "PyTorch", "Pandas", "NumPy", "Scikit-learn", "Power BI", "Tableau", "FastAPI",
          "Django", "Flask", "MongoDB", "PostgreSQL", "Excel", "Spark", "LangChain"]
# (title, English description, Hinglish description, plausible tech stack)
PROJECTS = [
    ("Movie Recommender", "content-based movie recommendations from user ratings", "movie suggestions dene wala system", ["Python", "Pandas", "Scikit-learn"]),
    ("Expense Tracker App", "tracks daily spending with monthly reports", "daily kharcha track karne wala app", ["React", "Node.js", "MongoDB"]),
    ("Fake News Detector", "classifies news headlines as real or fake", "fake news pakadne wala model", ["Python", "Scikit-learn", "Flask"]),
    ("Crop Yield Predictor", "predicts crop yield from weather and soil data", "fasal ki paidavaar predict karne wala model", ["Python", "Pandas", "TensorFlow"]),
    ("Chat Application", "real-time chat with group rooms", "real-time chatting app", ["JavaScript", "Node.js", "MongoDB"]),
    ("Face Recognition Attendance System", "marks attendance from classroom camera feed", "camera se attendance lagane wala system", ["Python", "PyTorch", "Flask"]),
    ("Stock Price Forecaster", "forecasts closing prices with an LSTM model", "LSTM se share price forecast karne wala model", ["Python", "TensorFlow", "Pandas"]),
    ("College Event Portal", "event registration and ticketing for college fests", "college fest ke liye registration portal", ["Django", "PostgreSQL", "JavaScript"]),
    ("Resume Screening Tool", "ranks resumes against a job description", "resumes ko JD ke hisaab se rank karne wala tool", ["Python", "LangChain", "FastAPI"]),
    ("Traffic Sign Classifier", "CNN that recognises Indian traffic signs", "Indian traffic signs pehchanne wala CNN", ["Python", "PyTorch", "NumPy"]),
    ("Sales Dashboard", "interactive dashboard for regional sales KPIs", "regional sales KPIs ka interactive dashboard", ["Power BI", "SQL", "Excel"]),
    ("Hindi Sentiment Analyzer", "sentiment analysis of Hindi tweets", "Hindi tweets ka sentiment analysis", ["Python", "PyTorch", "Pandas"]),
]

# Work descriptions depend on the kind of skill, so they read sensibly.
SKILL_CATEGORY = {
    **dict.fromkeys(["SQL", "Pandas", "NumPy", "Excel", "Power BI", "Tableau", "Spark", "PostgreSQL", "MongoDB"], "data"),
    **dict.fromkeys(["Python", "Java", "C++", "FastAPI", "Django", "Flask", "Node.js"], "backend"),
    **dict.fromkeys(["JavaScript", "React"], "frontend"),
    **dict.fromkeys(["TensorFlow", "PyTorch", "Scikit-learn", "LangChain"], "ml"),
    **dict.fromkeys(["Docker", "Kubernetes", "AWS", "Git"], "devops"),
}
WORK = {
    "en": {
        "data": ["Cleaned and analysed customer data using {s}.", "Built {s} reports that cut weekly reporting time by 30%."],
        "backend": ["Developed REST APIs in {s} used by 3 internal teams.", "Wrote {s} services for order processing."],
        "frontend": ["Built responsive UI screens in {s}.", "Rebuilt the admin dashboard frontend in {s}."],
        "ml": ["Trained and evaluated ML models with {s}.", "Built a churn prediction model using {s}."],
        "devops": ["Containerised and deployed services using {s}.", "Set up CI workflows with {s}."],
    },
    "hi": {
        "data": ["Customer data ko {s} se clean aur analyse kiya.", "{s} se weekly reports banaye jisse 30% time bacha."],
        "backend": ["{s} mein REST APIs develop kiye jo 3 teams use karti thi.", "Order processing ke liye {s} services likhi."],
        "frontend": ["{s} mein responsive UI screens banaye.", "Admin dashboard ka frontend {s} mein dobara banaya."],
        "ml": ["{s} ke saath ML models train aur evaluate kiye.", "{s} use karke churn prediction model banaya."],
        "devops": ["{s} se services containerise aur deploy ki.", "{s} ke saath CI workflows set up kiye."],
    },
}


def work_description(r, skills, lang):
    s = r.choice(skills)
    return r.choice(WORK[lang][SKILL_CATEGORY[s]]).format(s=s)


def sentence(text):
    """Capitalise the first letter only (str.capitalize() would turn 'LSTM' into 'lstm')."""
    return text[0].upper() + text[1:] + "."


MON = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH = ["", "January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December"]
NORMAL_DATE_STYLES = ["mon_yyyy", "month_yyyy", "mm/yyyy"]
ODD_DATE_STYLES = ["mon_'yy", "yyyy.mm", "mon-yy", "m/yy", "month,_yyyy", "monyy"]
PRESENT_WORDS = ["Till Date", "Currently", "Ongoing", "Now", "Present"]


def fmt_date(ym, style, present_word="Present"):
    if ym == "Present":
        return present_word
    y, m = int(ym[:4]), int(ym[5:])
    return {
        "mon_yyyy": f"{MON[m]} {y}",
        "month_yyyy": f"{MONTH[m]} {y}",
        "mm/yyyy": f"{m:02d}/{y}",
        "mon_'yy": f"{MON[m]} '{y % 100:02d}",
        "yyyy.mm": f"{y}.{m:02d}",
        "mon-yy": f"{MON[m]}-{y % 100:02d}",
        "m/yy": f"{m}/{y % 100:02d}",
        "month,_yyyy": f"{MONTH[m]}, {y}",
        "monyy": f"{MON[m]}{y % 100:02d}",
    }[style]


# ---------------- 1. build ground truth ----------------

def make_record(r, name, style):
    first, last = name.split()
    lang = "hi" if style == "hinglish" else "en"
    email = r.choice([f"{first}.{last}".lower() + "@gmail.com",
                      f"{first.lower()}{last[0].lower()}{r.randint(10, 99)}@gmail.com",
                      f"{first.lower()}_{last.lower()}@outlook.com",
                      f"{first[0].lower()}{last.lower()}@yahoo.in"])
    num = f"9{r.randint(100000000, 999999999)}"
    phone = r.choice([f"+91 {num[:5]} {num[5:]}", num, f"+91-{num}", f"({num[:3]}) {num[3:6]}-{num[6:]}"])

    grad = r.choice([2022, 2023, 2024, 2025, 2026, 2027])
    cgpa = round(r.uniform(6.5, 9.7), 1)
    education = [{
        "degree": r.choice(DEGREES),
        "institution": r.choice(INSTITUTIONS),
        "start_date": f"{grad - 4}-{r.choice(['07', '08'])}",
        "end_date": f"{grad}-{r.choice(['05', '06'])}",
        "cgpa": None if style == "percentage" else cgpa,
    }]
    pct_degree = round(cgpa * 9.5, 1)   # shown in the text only when cgpa is null
    school_pct = None
    if r.random() < 0.4 or style == "percentage":
        school_pct = round(r.uniform(72, 96), 1)
        education.append({
            "degree": "Class XII (CBSE)",
            "institution": r.choice(SCHOOLS),
            "start_date": None,
            "end_date": f"{grad - 4}-03",
            "cgpa": None,
        })

    chosen_projects = r.sample(PROJECTS, r.choice([0, 1, 2, 2, 3]))
    projects = []
    for title, desc_en, desc_hi, stack in chosen_projects:
        projects.append({"title": title, "description": desc_hi if style == "hinglish" else desc_en,
                         "technologies": r.sample(stack, r.randint(2, 3))})
    skills = r.sample(SKILLS, r.randint(3, 6))
    for p in projects:                      # anything used in a project is also listed as a skill
        skills += [t for t in p["technologies"] if t not in skills]
    companies = r.sample(COMPANIES, 3)
    experience = []
    n_exp = r.choice([0, 1, 1, 2, 2, 3])
    years = sorted(r.sample(range(grad - 3, grad), min(n_exp, 3)), reverse=True)
    for i, year in enumerate(years):
        experience.append({
            "role": r.choice([x for x in ROLES if "Intern" in x]),
            "company": companies[i],
            "start_date": f"{year}-06",
            "end_date": f"{year}-{r.choice(['07', '08'])}",
            "description": work_description(r, skills, lang),
        })
    if grad <= 2025 and r.random() < 0.6:  # graduated: has a current job
        experience.insert(0, {
            "role": r.choice([x for x in ROLES if "Intern" not in x]),
            "company": r.choice([c for c in COMPANIES if c not in companies]),
            "start_date": f"{grad}-07",
            "end_date": "Present",
            "description": work_description(r, skills, lang),
        })

    record = {"name": name, "email": email, "phone": phone, "education": education,
              "experience": experience, "skills": skills, "projects": projects}
    meta = {"pct_degree": pct_degree, "school_pct": school_pct, "notes": []}

    if style == "missing_sections":
        drop = r.choice(["phone", "experience", "projects", "phone+projects"])
        if "phone" in drop:
            record["phone"] = None
        if "experience" in drop:
            record["experience"] = []
        if "projects" in drop:
            record["projects"] = []
        meta["notes"].append(f"dropped {drop}")
    return record, meta


def ground_truth(record):
    return json.loads(json.dumps(record))  # deep copy


# ---------------- 2. render ----------------

def edu_score(e, meta, idx):
    if e["cgpa"] is not None:
        return f"CGPA: {e['cgpa']}"
    return f"Percentage: {meta['school_pct'] if idx > 0 else meta['pct_degree']}%"


def date_range(item, d, sep=" - "):
    if item["start_date"] is None:
        return f"Passed: {d(item['end_date'])}"
    end = d(item["end_date"])
    if item["end_date"] != "Present" and item["end_date"] > "2026-11":
        end += " (Expected)"
    return f"{d(item['start_date'])}{sep}{end}"


def render_clean(rec, meta, d, headers=("EDUCATION", "EXPERIENCE", "PROJECTS", "SKILLS")):
    out = [rec["name"], " | ".join(x for x in [rec["email"], rec["phone"]] if x), ""]
    out.append(headers[0])
    for i, e in enumerate(rec["education"]):
        out += [e["degree"], f"{e['institution']} | {date_range(e, d)} | {edu_score(e, meta, i)}", ""]
    if rec["experience"]:
        out.append(headers[1])
        for x in rec["experience"]:
            out += [f"{x['role']} - {x['company']}", date_range(x, d), x["description"], ""]
    if rec["projects"]:
        out.append(headers[2])
        for p in rec["projects"]:
            out += [f"{p['title']} ({', '.join(p['technologies'])})", sentence(p["description"]), ""]
    out += [headers[3], ", ".join(rec["skills"])]
    return "\n".join(out)


def render_table(rec, meta, d):
    out = [rec["name"].upper(), f"Email: {rec['email']}", f"Mobile: {rec['phone']}", "", "ACADEMIC DETAILS",
           "| Degree | Institution | Duration | Score |", "|---|---|---|---|"]
    for i, e in enumerate(rec["education"]):
        out.append(f"| {e['degree']} | {e['institution']} | {date_range(e, d)} | {edu_score(e, meta, i)} |")
    if rec["experience"]:
        out += ["", "WORK EXPERIENCE", "| Company | Role | Duration | Work Done |", "|---|---|---|---|"]
        for x in rec["experience"]:
            out.append(f"| {x['company']} | {x['role']} | {date_range(x, d)} | {x['description']} |")
    if rec["projects"]:
        out += ["", "PROJECTS", "| Title | Tech Stack | Summary |", "|---|---|---|"]
        for p in rec["projects"]:
            out.append(f"| {p['title']} | {' / '.join(p['technologies'])} | {p['description']} |")
    out += ["", "| Technical Skills | " + "; ".join(rec["skills"]) + " |"]
    return "\n".join(out)


def render_hinglish(rec, meta, d):
    out = [f"Naam: {rec['name']}", f"Contact: {rec['email']}" + (f", phone {rec['phone']}" if rec["phone"] else ""), "",
           "Padhai Likhai (Education):"]
    for i, e in enumerate(rec["education"]):
        when = (f"{d(e['end_date'])} mein pass kiya" if e["start_date"] is None
                else f"{d(e['start_date'])} se {d(e['end_date'])} tak")
        out.append(f"- {e['degree']}, {e['institution']} se ({when}), {edu_score(e, meta, i)}")
    if rec["experience"]:
        out += ["", "Kaam ka Anubhav:"]
        for x in rec["experience"]:
            end = "abhi tak" if x["end_date"] == "Present" else d(x["end_date"])
            out.append(f"- {x['company']} mein {x['role']} ({d(x['start_date'])} se {end}). {x['description']}")
    if rec["projects"]:
        out += ["", "Projects jo maine banaye:"]
        for p in rec["projects"]:
            out.append(f"- {p['title']}: ek {p['description']}. Tech: {', '.join(p['technologies'])}")
    out += ["", "Skills jo aate hain: " + ", ".join(rec["skills"])]
    return "\n".join(out)


def render_noisy(rec, meta, d, r):
    spaced = lambda w: " ".join(w)
    text = render_clean(rec, meta, d, headers=tuple(spaced(h) for h in ("EDUCATION", "EXPERIENCE", "PROJECTS", "SKILLS")))
    lines = []
    for line in text.split("\n"):
        if line and r.random() < 0.3 and len(line.split()) > 6:  # break a long line mid-sentence
            words = line.split()
            cut = len(words) // 2
            lines += [" ".join(words[:cut]), " ".join(words[cut:])]
        elif line.endswith(".") and r.random() < 0.7:
            lines.append("●  " + line)
        else:
            lines.append(line)
    mid = len(lines) // 2
    lines.insert(mid, "Page 1 of 2")
    lines.append("Page 2 of 2")
    lines.insert(1, "Curriculum  Vitae")
    return "\n".join(lines)


def render_dense(rec, meta, d):
    parts = [f"I am {rec['name']} and you can reach me at {rec['email']}"
             + (f" or on {rec['phone']}" if rec["phone"] else "") + "."]
    for i, e in enumerate(rec["education"]):
        if e["start_date"] is None:
            parts.append(f"I completed {e['degree']} at {e['institution']} in {d(e['end_date'])} with {edu_score(e, meta, i).split(': ')[1]}.")
        else:
            parts.append(f"I studied {e['degree']} at {e['institution']} from {d(e['start_date'])} to "
                         f"{d(e['end_date'])}, scoring a {edu_score(e, meta, i).replace(': ', ' of ')}.")
    for x in rec["experience"]:
        until = "till now" if x["end_date"] == "Present" else f"until {d(x['end_date'])}"
        parts.append(f"I worked as {x['role']} at {x['company']} from {d(x['start_date'])} {until}, where I "
                     f"{x['description'][0].lower() + x['description'][1:]}")
    for p in rec["projects"]:
        parts.append(f"One of my projects is {p['title']}, which {p['description']}, built with {' and '.join(p['technologies'])}.")
    parts.append(f"My skills include {', '.join(rec['skills'][:-1])} and {rec['skills'][-1]}.")
    return " ".join(parts)


def render_traps(rec, meta, d, r):
    trap = r.choice(TRAP_COMPANIES)
    first, last = rec["name"].lower().split()
    head = [f"CAREER OBJECTIVE: Seeking a challenging role at a top company like {trap} where I can grow.",
            f"LinkedIn: linkedin.com/in/{first}-{last}", ""]
    tail = ["", "HOBBIES", "Cricket, chess, reading", "",
            "LANGUAGES", "English, Hindi", "",
            "REFERENCES", f"Dr. A. K. Singh, Professor, {rec['education'][0]['institution']}", "",
            f"DECLARATION: I hereby declare that the above information is true. - {rec['name']}"]
    meta["notes"].append(f"trap company {trap}")
    body = render_clean(rec, meta, d).split("\n")
    return "\n".join(body[:2] + head + body[2:] + tail)


def render_two_column_pdf(rec, meta, d, path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfgen import canvas

    font, size, lead = "Helvetica", 9, 12
    left_w, right_w = 220, 270

    def wrap(text, width):
        return simpleSplit(text, font, size, width)

    left = [rec["email"]] + ([rec["phone"]] if rec["phone"] else []) + ["", "SKILLS"] + rec["skills"] + ["", "EDUCATION"]
    for i, e in enumerate(rec["education"]):
        left += wrap(e["degree"], left_w) + [e["institution"], date_range(e, d), edu_score(e, meta, i), ""]
    right = []
    if rec["experience"]:
        right.append("EXPERIENCE")
        for x in rec["experience"]:
            right += [x["role"], x["company"], date_range(x, d)] + wrap(x["description"], right_w) + [""]
    if rec["projects"]:
        right.append("PROJECTS")
        for p in rec["projects"]:
            right += [p["title"], "Tech: " + ", ".join(p["technologies"])] + wrap(sentence(p["description"]), right_w) + [""]

    c = canvas.Canvas(str(path), pagesize=A4, invariant=1)   # invariant: no timestamp, so reruns are byte-identical
    c.setTitle("resume")
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, 800, rec["name"])
    c.setFont(font, size)
    y0 = 775
    for col_x, lines in ((40, left), (300, right)):
        y = y0
        for line in lines:
            c.drawString(col_x, y, line)
            y -= lead
    c.save()


# ---------------- main ----------------

def main():
    r = random.Random(SEED)
    RAW.mkdir(parents=True, exist_ok=True)
    GT.mkdir(parents=True, exist_ok=True)
    for old in list(RAW.glob("syn_*")) + list(GT.glob("syn_*")):
        old.unlink()

    names = r.sample([f"{f} {l}" for f in FIRST for l in LAST], len(STYLES) * PER_STYLE)
    rows, idx = [], 0
    for style in STYLES:
        for _ in range(PER_STYLE):
            idx += 1
            rid = f"syn_{idx:03d}"
            rec, meta = make_record(r, names[idx - 1], style)

            if style == "odd_dates":
                present = r.choice(PRESENT_WORDS)
                d = lambda ym, _p=present: fmt_date(ym, r.choice(ODD_DATE_STYLES), _p)
            else:
                ds = r.choice(NORMAL_DATE_STYLES)
                d = lambda ym, _s=ds: fmt_date(ym, _s)

            if style == "two_column":
                file = RAW / f"{rid}.pdf"
                render_two_column_pdf(rec, meta, d, file)
            else:
                text = {
                    "clean": lambda: render_clean(rec, meta, d),
                    "table": lambda: render_table(rec, meta, d),
                    "hinglish": lambda: render_hinglish(rec, meta, d),
                    "odd_dates": lambda: render_clean(rec, meta, d),
                    "missing_sections": lambda: render_clean(rec, meta, d),
                    "noisy": lambda: render_noisy(rec, meta, d, r),
                    "percentage": lambda: render_clean(rec, meta, d),
                    "dense_paragraph": lambda: render_dense(rec, meta, d),
                    "traps": lambda: render_traps(rec, meta, d, r),
                }[style]()
                file = RAW / f"{rid}.txt"
                file.write_text(text + "\n", encoding="utf-8")

            (GT / f"{rid}.json").write_text(json.dumps(ground_truth(rec), indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
            rows.append({"id": rid, "source": "synthetic", "style": style,
                         "file": f"raw/{file.name}", "notes": "; ".join(meta["notes"])})

    # keep any real rows the user has already added to the manifest
    manifest = ROOT / "manifest.csv"
    real_rows = []
    if manifest.exists():
        with manifest.open(encoding="utf-8") as f:
            real_rows = [row for row in csv.DictReader(f) if row["source"] == "real"]
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "source", "style", "file", "notes"])
        writer.writeheader()
        writer.writerows(rows + real_rows)
    print(f"Wrote {len(rows)} synthetic resumes (+{len(real_rows)} real rows kept) -> {manifest}")


if __name__ == "__main__":
    sys.exit(main())
